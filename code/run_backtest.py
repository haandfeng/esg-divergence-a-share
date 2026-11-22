"""样本外回测：等权打分、Ridge和XGBoost，三类信息集，扣费后与中证800全收益指数比较。

规则见docs/adr/0003-rolling-training-and-portfolio-rules.md：
- 样本为主口径的共同有效样本，三类信息集用同一样本；因子每月在截面换成排名百分位。
- 扩展窗口，每年1月末重训，样本外期为2022年1月至2025年11月。等权打分按训练期平均秩IC判断各因子方向；
  Ridge和XGBoost以下月收益的截面排名百分位为目标，超参数在2020-01至2021-06训练、2021-07至12验证，
  只调一次（models.tune），XGBoost用5个固定种子取平均。
- 剔除月末涨停后买入预测得分前20%，等权持有一个月；卖出按收盘价；单边0.15%加卖出印花税。
- 辅助结果：信息集之间月度扣费后收益差的Newey-West检验，样本外秩IC，五分组检验，
  以及调仓日停牌或跌停、实际卖不出的持仓。
传统因子按dataset.available_factors取（缺失率不超过30%的因子），列在summary.md里。

输出：results/backtest/下的CSV和summary.md。每种模型一组CSV，文件名以ew_、ridge_、xgb_开头；
tuning.csv是两种模型在验证期的全部网格结果。
运行：uv run python code/run_backtest.py（先运行build_panel.py和build_esg.py）
"""
from functools import partial

import pandas as pd

from backtest import (fit_equal_weight, paired_difference, performance, predict_equal_weight, rank_pct,
                      ranges_table, rebalance_trades, run_portfolio, select_portfolio, summary_ranges, unsellable,
                      walk_forward)
from common import PROCESSED, ROOT
from dataset import available_factors, common_sample, load_months
from factor_tests import ic_summary, monthly_ic, nw_mean_t, quintile_returns
from factors import stock_monthly
from models import (LABEL, RIDGE_GRID, SEEDS, TUNE_TRAIN, TUNE_VALID, XGB_FIXED, XGB_GRID, fit_ridge, fit_xgb,
                    predict, tune)
from run_factor_tests import NAMES, to_markdown

OUT_DIR = ROOT / "results" / "backtest"
FIRST_TEST, LAST_TEST = "2022-01", "2025-11"
INFO_SETS = {"基准信息集": [], "评分信息集": ["esg_level"], "分歧信息集": ["esg_level", "esg_div"]}
# 增量检验：后一个信息集减前一个信息集
COMPARISONS = [("评分信息集", "基准信息集"), ("分歧信息集", "评分信息集")]
MODELS = {"等权打分": "ew", "Ridge": "ridge", "XGBoost": "xgb"}     # 模型名和结果文件的前缀
TUNED = {"Ridge": (fit_ridge, RIDGE_GRID), "XGBoost": (fit_xgb, XGB_GRID)}


def evaluate(scores: pd.DataFrame, sample: pd.DataFrame, bench: pd.Series) -> dict:
    """一个信息集的样本外评价，只用预测得分，任何模型都适用。

    scores：month_end、code、score，覆盖样本外期共同有效样本的全部股票月份。
    返回组合月度收益、调仓明细、持仓、扣费后绩效、秩IC序列、五分组月度收益，以及合并了can_buy的全部预测得分。
    """
    returns = sample[["month_end", "code", "ret_next"]]
    scores = scores.merge(sample[["month_end", "code", "can_buy", "ret_next"]], on=["month_end", "code"])
    weights = select_portfolio(scores)
    port = run_portfolio(weights, returns)
    return {
        "port": port,
        "trades": rebalance_trades(weights, returns),
        "holdings": weights.merge(scores.drop(columns="ret_next"), on=["month_end", "code"]),
        "metrics": performance(port, bench),
        "ic": monthly_ic(scores, "score"),
        "quintiles": quintile_returns(scores, "score", excess=False),
        "scores": scores,
    }


def trade_status(keys: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """调仓日应卖出持仓的交易状态（traded、limit_down）。

    持仓可能在调仓日已调出中证800，月度面板里没有这一行，所以按factors.stock_monthly的同一规则
    直接从日线判断。已退市的股票没有这一行，unsellable会把它当作停牌。
    """
    codes = sorted(keys["code"].unique())
    daily = pd.read_parquet(PROCESSED / "daily.parquet", filters=[("code", "in", codes)])
    parts = []
    for code, g in daily.groupby("code", sort=False):
        status = stock_monthly(g, calendar)[["traded", "limit_down"]]
        parts.append(status.assign(code=code).reset_index())
    status = pd.concat(parts, ignore_index=True)
    return keys[["month_end", "code"]].drop_duplicates().merge(status, on=["month_end", "code"], how="left")


def run_comparison(df: pd.DataFrame, traditional: list[str], bench: pd.Series, chosen: dict | None = None,
                   first_test: str = FIRST_TEST, tune_train=TUNE_TRAIN, tune_valid=TUNE_VALID) -> dict:
    """一个评级口径下三种模型、三类信息集的样本外对照，从共同有效样本到每个组合的评价。

    df：load_months的月度面板，评级变量放在esg_level、esg_div、ok三列（稳健性检验换口径时先把这三列换掉）。
    chosen：{(模型, 信息集): 超参数}。为None时在验证期调参（models.tune）；给定时直接沿用，不调参。
    first_test、tune_train、tune_valid：样本外期的首月和调参的训练段、验证段，默认是ADR 0003的设定，
    只有补充分析（ADR 0004）改动它们。
    返回sample（共同有效样本）、results（每个模型和信息集的evaluate结果）、directions（等权打分各次重训的因子方向）、
    coefs（Ridge各次重训的系数）、tuning（调参时才有，否则为None）和picked（实际用到的超参数）。
    """
    features_all = traditional + ["esg_level", "esg_div"]
    sample = common_sample(df, features_all)
    ranked = sample.copy()
    ranked[features_all] = rank_pct(sample, features_all)
    ranked[LABEL] = rank_pct(sample, ["ret_next"])["ret_next"]

    results, directions, coefs, tuning, picked = {}, [], [], [], {}
    for name, extra in INFO_SETS.items():
        features = traditional + extra
        specs = {"等权打分": (fit_equal_weight, predict_equal_weight)}
        for model, (fit, grid) in TUNED.items():
            if chosen is None:
                best, table = tune(ranked, features, fit, predict, grid, train=tune_train, valid=tune_valid)
                tuning.append(table.assign(选中=[g == best for g in grid]).assign(模型=model, 信息集=name))
            else:
                best = chosen[model, name]
            picked[model, name] = best
            specs[model] = (partial(fit, **best), predict)
        for model, (fit, pred) in specs.items():
            print(f"{model}，{name}")
            scores, windows = walk_forward(ranked, features, fit, pred, first_test, LAST_TEST)
            results[model, name] = evaluate(scores, sample, bench)
            for w in windows.itertuples():
                info = {"信息集": name, "重训年份": w.year, "训练期": f"{w.train_first:%Y-%m}至{w.train_last:%Y-%m}",
                        "训练月数": w.train_months}
                if model == "等权打分":
                    directions.append({**info, **{NAMES[f]: int(d) for f, d in w.model.items()}})
                elif model == "Ridge":
                    m = w.model["models"][0]
                    coefs.append({**info, "截距": m.intercept_,
                                  **{NAMES[f]: c for f, c in zip(w.model["features"], m.coef_)}})
    if tuning:
        tuning = pd.concat(tuning, ignore_index=True)
        tuning = tuning[["模型", "信息集"] + [c for c in tuning.columns if c not in ("模型", "信息集")]]
    return {"sample": sample, "results": results, "directions": pd.DataFrame(directions),
            "coefs": pd.DataFrame(coefs), "tuning": tuning if len(tuning) else None, "picked": picked}


def performance_table(ports: dict, bench: pd.Series) -> pd.DataFrame:
    """每个（模型，信息集）的组合月度收益算出扣费后绩效，ports为{(模型, 信息集): run_portfolio的输出}。"""
    return pd.DataFrame([{"模型": m, "信息集": n, **performance(p, bench)} for (m, n), p in ports.items()])


def incremental_table(ports: dict) -> pd.DataFrame:
    """每种模型的两次增量检验：后一个信息集的月度扣费后收益减前一个，Newey-West检验。"""
    nets = {k: p.set_index("month_end")["net"] for k, p in ports.items()}
    return pd.DataFrame([{"模型": m, "比较": f"{a}减{b}", **paired_difference(nets[m, a], nets[m, b])}
                         for m in MODELS for a, b in COMPARISONS])


def result_tables(results: dict, bench: pd.Series) -> dict:
    """把run_comparison的结果整理成各张表。

    metrics、monthly、holdings、incremental、ic（逐月秩IC）、quintiles（逐月五组收益）、unsellable（逐月卖不出的持仓）
    是写成CSV的明细；ic_summary、quintile_summary、unsellable_summary是写进summary的汇总表。
    """
    def stack(key):
        return pd.concat([r[key].assign(模型=m, 信息集=n) for (m, n), r in results.items()], ignore_index=True)

    def stack_series(key, value):
        return pd.concat([r[key].rename(value).rename_axis("month_end").reset_index().assign(模型=m, 信息集=n)
                          for (m, n), r in results.items()], ignore_index=True)

    metrics = pd.DataFrame([{"模型": m, "信息集": n, **r["metrics"]} for (m, n), r in results.items()])
    ic = pd.DataFrame([{"模型": m, "信息集": n, **ic_summary(r["ic"])} for (m, n), r in results.items()])
    quintiles = pd.concat([r["quintiles"].rename_axis("month_end").reset_index().assign(模型=m, 信息集=n)
                           for (m, n), r in results.items()], ignore_index=True)
    trades = stack("trades")
    status = trade_status(trades[trades["before"] > trades["target"]], pd.DatetimeIndex(bench.index))
    stuck = pd.concat([unsellable(r["trades"], status).assign(模型=m, 信息集=n) for (m, n), r in results.items()],
                      ignore_index=True)
    return {"metrics": metrics, "monthly": stack("port"), "holdings": stack("holdings"),
            "incremental": incremental_table({k: r["port"] for k, r in results.items()}),
            "ic": stack_series("ic", "ic"), "quintiles": quintiles, "unsellable": stuck,
            "ic_summary": ic, "quintile_summary": quintile_table(results),
            "unsellable_summary": unsellable_table(stuck)}


def main():
    df = load_months()
    traditional = available_factors(df[df["ok"]])
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run = run_comparison(df, traditional, bench)
    t = result_tables(run["results"], bench)
    for model, prefix in MODELS.items():
        for key in ["metrics", "monthly", "holdings", "incremental", "ic", "quintiles", "unsellable"]:
            t[key][t[key]["模型"] == model].drop(columns="模型").to_csv(OUT_DIR / f"{prefix}_{key}.csv", index=False)
    run["directions"].to_csv(OUT_DIR / "ew_directions.csv", index=False)
    run["coefs"].to_csv(OUT_DIR / "ridge_coefs.csv", index=False)
    run["tuning"].to_csv(OUT_DIR / "tuning.csv", index=False)
    write_summary(t["metrics"], run["directions"], t["monthly"], run["sample"], traditional, t["incremental"],
                  t["ic_summary"], t["quintile_summary"], t["unsellable_summary"], run["tuning"])
    print(t["metrics"].round(4).to_string(index=False))
    print(t["incremental"].round(4).to_string(index=False))


def quintile_table(results: dict) -> pd.DataFrame:
    """各模型、各信息集五组的月均下月收益和高减低的Newey-West t值，收益以百分比表示。"""
    rows = []
    for (model, name), r in results.items():
        q = r["quintiles"]
        mean, t = nw_mean_t(q["高减低"])
        rows.append({"模型": model, "信息集": name, "月数": len(q),
                     **{f"第{k}组(%)": q[k].mean() * 100 for k in range(1, 6)},
                     "高减低(%)": mean * 100, "高减低NW_t值": t})
    return pd.DataFrame(rows)


def unsellable_table(stuck: pd.DataFrame) -> pd.DataFrame:
    """按模型、信息集和年份汇总卖不出的持仓，每组最后一行为合计，权重以百分比表示。"""
    stuck = stuck.assign(年份=stuck["month_end"].dt.year.astype(str))
    rows = []
    for (model, name), h in stuck.groupby(["模型", "信息集"], sort=False):
        for year, g in [*h.groupby("年份"), ("合计", h)]:
            rows.append({"模型": model, "信息集": name, "年份": year, "调仓月数": len(g),
                         "应卖出次数": int(g["n_sell"].sum()), "停牌卖不出": int(g["n_suspended"].sum()),
                         "跌停卖不出": int(g["n_limit_down"].sum()),
                         "卖不出权重月均(%)": g["stuck_weight"].mean() * 100,
                         "卖不出权重单月最高(%)": g["stuck_weight"].max() * 100,
                         "卖不出占应卖权重(%)": g["stuck_weight"].sum() / g["sell_weight"].sum() * 100})
    return pd.DataFrame(rows)


def tuning_table(tuning: pd.DataFrame) -> pd.DataFrame:
    """各模型、各信息集选中的超参数和验证期平均秩IC。"""
    rows = []
    for (model, name), g in tuning.groupby(["模型", "信息集"], sort=False):
        chosen = g[g["选中"]].iloc[0]
        params = [c for c in g.columns if c not in ("模型", "信息集", "选中", "验证期平均秩IC", "验证月数")]
        params = {c: chosen[c] for c in params if pd.notna(chosen[c])}
        rows.append({"模型": model, "信息集": name,
                     "选中的超参数": "，".join(f"{k}={v:g}" for k, v in params.items()),
                     "验证期平均秩IC": chosen["验证期平均秩IC"],
                     "网格内最低": g["验证期平均秩IC"].min(), "网格内最高": g["验证期平均秩IC"].max()})
    return pd.DataFrame(rows)


def write_summary(metrics, directions, monthly, sample, traditional, incremental, ic, quintiles, stuck, tuning):
    month = sample["month_end"].dt.to_period("M")
    oos = sample[(month >= FIRST_TEST) & (month <= LAST_TEST)]
    per_month = oos.groupby("month_end").size()
    pct = ["年化收益", "年化波动率", "最大回撤", "基准年化收益", "年化超额收益", "月均单边换手率"]
    shown = metrics.copy()
    shown[pct] = (shown[pct] * 100).round(2)
    shown = shown.rename(columns={c: f"{c}(%)" for c in pct})
    fewest = monthly.loc[monthly["n_holdings"].idxmin(), "month_end"]
    limit_up = int((~oos.loc[oos["month_end"] == fewest, "can_buy"]).sum())
    lines = [
        "# 样本外回测：等权打分、Ridge和XGBoost",
        "",
        "按ADR 0003跑一次三种模型、三类信息集的样本外对照。网格、种子和成本参数在看到样本外结果前已写进代码，"
        "不为显著而调整。样本外月数有限，结果按预测关联解读，不作因果表述。",
        "",
        f"- 样本：主口径共同有效样本，样本外期{FIRST_TEST}至{LAST_TEST}，共{per_month.size}个月，"
        f"每月{per_month.min()}至{per_month.max()}只股票。",
        f"- 传统因子：{'、'.join(NAMES[f] for f in traditional)}。评分信息集加ESG评分水平，分歧信息集再加评级分歧。",
        "- 训练：因子每月截面排名；扩展窗口，每年1月末重训。等权打分按训练期平均秩IC定方向，得分为方向调整后排名的平均。"
        "Ridge和XGBoost的目标是下月收益的截面排名百分位；超参数只调一次，2020-01至2021-06训练、2021-07至12验证，"
        "选验证期平均秩IC最高的一组，三类信息集用同一个网格、各自选择。"
        f"XGBoost每次训练用{len(SEEDS)}个固定种子，得分取平均；固定参数为学习率{XGB_FIXED['learning_rate']}、"
        f"行抽样{XGB_FIXED['subsample']}、列抽样{XGB_FIXED['colsample_bytree']}。",
        "- 组合：剔除月末涨停后买入得分前20%等权持有；单边0.15%加卖出印花税（2023-08-28前0.1%，之后0.05%）；卖出按收盘价。",
        "- 口径：年化收益按几何平均；夏普比率为月收益减月度无风险利率（年1.5%折算）后的均值除以标准差乘√12；"
        "最大回撤按月末净值；年化超额收益为组合与中证800全收益指数年化收益之差；信息比率用月度超额收益；"
        "换手率为单边，首月建仓计100%，期末不清仓。",
        f"- 每月持股{monthly['n_holdings'].min()}至{monthly['n_holdings'].max()}只。"
        f"持股最少的是{fewest:%Y-%m-%d}，当月共同有效样本中有{limit_up}只月末涨停、买不进。",
        "",
        "## 主要数字范围",
        "",
        f"由程序从下面各表算出，交接文档和论文直接取这里的数。每项给出{len(metrics)}个模型和信息集的组合"
        f"（增量检验为{len(incremental)}个比较）中的最小值和最大值，以及取到它们的组合；"
        f"换手率按模型分开，只在该模型的{metrics['信息集'].nunique()}个信息集之间取范围；卖不出的持仓取全期合计。",
        "",
        to_markdown(ranges_table(summary_ranges(metrics, ic, incremental, quintiles, stuck))),
        "",
        "## 扣费后绩效",
        "",
        to_markdown(shown),
        "",
        "## 超参数选择",
        "",
        "Ridge的候选为正则化强度alpha取0.1至10000的6个值；XGBoost的候选为树深2或4、树的棵数100或300、"
        "叶子最少样本50或200，共8组。全部网格结果见tuning.csv。",
        "",
        to_markdown(tuning_table(tuning)),
        "",
        "## 增量检验",
        "",
        "后一个信息集的月度扣费后收益减前一个信息集，检验均值是否为0，t值经Newey-West调整，滞后3阶。"
        "样本外只有47个月，检验功效有限。",
        "",
        to_markdown(incremental.assign(月均收益差=incremental["月均收益差"] * 100)
                    .rename(columns={"月均收益差": "月均收益差(%)"})),
        "",
        "## 样本外秩IC",
        "",
        "每月预测得分与下月收益在共同有效样本中的秩相关系数，t值经Newey-West调整，滞后3阶。",
        "",
        to_markdown(ic),
        "",
        "## 五分组检验",
        "",
        "每月把共同有效样本按预测得分从低到高分成五组，含月末涨停的股票，等权计算下月收益，不扣成本。"
        "表中为各组月均收益，高减低只作排序能力的辅助证据。",
        "",
        to_markdown(quintiles),
        "",
        "## 卖不出的持仓",
        "",
        "回测一律按调仓日收盘价卖出。这里统计应卖出（清仓或减仓）的持仓中，调仓日停牌、已退市或收盘跌停、"
        "实际卖不出的次数，以及这些持仓应卖出的权重。应卖出次数包括清仓和减仓，减仓多是权重漂移后调回等权的"
        "小额卖出，所以次数偏多，看偏差大小以权重为准。卖不出占应卖权重为全期卖不出权重之和除以应卖权重之和。",
        "",
        to_markdown(stuck, digits=2),
        "",
        "## 等权打分各次重训的训练期和因子方向",
        "",
        "1为因子值越高得分越高，-1为越低得分越高。Ridge各次重训的系数见ridge_coefs.csv。",
        "",
        to_markdown(directions),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
