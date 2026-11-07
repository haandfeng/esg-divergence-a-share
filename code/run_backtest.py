"""端到端最小回测：等权打分，三类信息集，扣费后与中证800全收益指数比较。

规则见docs/adr/0003-rolling-training-and-portfolio-rules.md：
- 样本为主口径的共同有效样本，三类信息集用同一样本；因子每月在截面换成排名百分位。
- 扩展窗口，每年1月末重训：等权打分按训练期平均秩IC判断各因子方向。样本外期为2022年1月至2025年11月。
- 剔除月末涨停后买入预测得分前20%，等权持有一个月；卖出按收盘价；单边0.15%加卖出印花税。
- 辅助结果：信息集之间月度扣费后收益差的Newey-West检验，样本外秩IC，五分组检验，
  以及调仓日停牌或跌停、实际卖不出的持仓。
当前面板还没有成长和杠杆因子（季度财报未下完），传统因子按dataset.available_factors取，
补齐财报后要重跑。这一步只为跑通流程、检查时点对齐，结果不作结论。

输出：results/backtest/下的CSV和summary.md
运行：uv run python code/run_backtest.py（先运行build_panel.py和build_esg.py）
"""
import pandas as pd

from backtest import (fit_equal_weight, paired_difference, performance, predict_equal_weight, rank_pct,
                      rebalance_trades, run_portfolio, select_portfolio, unsellable, walk_forward)
from common import PROCESSED, ROOT
from dataset import available_factors, common_sample, load_months
from factor_tests import ic_summary, monthly_ic, nw_mean_t, quintile_returns
from factors import stock_monthly
from run_factor_tests import NAMES, to_markdown

OUT_DIR = ROOT / "results" / "backtest"
FIRST_TEST, LAST_TEST = "2022-01", "2025-11"
INFO_SETS = {"基准信息集": [], "评分信息集": ["esg_level"], "分歧信息集": ["esg_level", "esg_div"]}
# 增量检验：后一个信息集减前一个信息集
COMPARISONS = [("评分信息集", "基准信息集"), ("分歧信息集", "评分信息集")]


def evaluate(scores: pd.DataFrame, sample: pd.DataFrame, bench: pd.Series) -> dict:
    """一个信息集的样本外评价，只用预测得分，任何模型都适用。

    scores：month_end、code、score，覆盖样本外期共同有效样本的全部股票月份。
    返回组合月度收益、调仓明细、持仓、扣费后绩效、秩IC序列和五分组月度收益。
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


def main():
    df = load_months()
    traditional = available_factors(df[df["ok"]])
    features_all = traditional + ["esg_level", "esg_div"]
    sample = common_sample(df, features_all)
    ranked = sample.copy()
    ranked[features_all] = rank_pct(sample, features_all)
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results, directions = {}, []
    for name, extra in INFO_SETS.items():
        features = traditional + extra
        scores, windows = walk_forward(ranked, features, fit_equal_weight, predict_equal_weight,
                                       FIRST_TEST, LAST_TEST)
        results[name] = evaluate(scores, sample, bench)
        for w in windows.itertuples():
            directions.append({"信息集": name, "重训年份": w.year,
                               "训练期": f"{w.train_first:%Y-%m}至{w.train_last:%Y-%m}",
                               "训练月数": w.train_months, **{NAMES[f]: int(d) for f, d in w.model.items()}})

    def stack(key):
        return pd.concat([r[key].assign(信息集=name) for name, r in results.items()], ignore_index=True)

    metrics = pd.DataFrame([{"信息集": name, **r["metrics"]} for name, r in results.items()])
    directions = pd.DataFrame(directions)
    monthly = stack("port")
    nets = {name: r["port"].set_index("month_end")["net"] for name, r in results.items()}
    incremental = pd.DataFrame([{"比较": f"{a}减{b}", **paired_difference(nets[a], nets[b])}
                                for a, b in COMPARISONS])
    ic = pd.DataFrame([{"信息集": name, **ic_summary(r["ic"])} for name, r in results.items()])
    quintiles = pd.concat([r["quintiles"].rename_axis("month_end").reset_index().assign(信息集=name)
                           for name, r in results.items()], ignore_index=True)
    trades = stack("trades")
    status = trade_status(trades[trades["before"] > trades["target"]], pd.DatetimeIndex(bench.index))
    stuck = pd.concat([unsellable(r["trades"], status).assign(信息集=name) for name, r in results.items()],
                      ignore_index=True)

    metrics.to_csv(OUT_DIR / "ew_metrics.csv", index=False)
    monthly.to_csv(OUT_DIR / "ew_monthly.csv", index=False)
    directions.to_csv(OUT_DIR / "ew_directions.csv", index=False)
    stack("holdings").to_csv(OUT_DIR / "ew_holdings.csv", index=False)
    incremental.to_csv(OUT_DIR / "ew_incremental.csv", index=False)
    pd.concat([r["ic"].rename("ic").rename_axis("month_end").reset_index().assign(信息集=name)
               for name, r in results.items()], ignore_index=True).to_csv(OUT_DIR / "ew_ic.csv", index=False)
    quintiles.to_csv(OUT_DIR / "ew_quintiles.csv", index=False)
    stuck.to_csv(OUT_DIR / "ew_unsellable.csv", index=False)
    write_summary(metrics, directions, monthly, sample, traditional,
                  incremental, ic, quintile_table(results), unsellable_table(stuck))
    print(metrics.round(4).to_string(index=False))
    print(incremental.round(4).to_string(index=False))


def quintile_table(results: dict) -> pd.DataFrame:
    """各信息集五组的月均下月收益和高减低的Newey-West t值，收益以百分比表示。"""
    rows = []
    for name, r in results.items():
        q = r["quintiles"]
        mean, t = nw_mean_t(q["高减低"])
        rows.append({"信息集": name, "月数": len(q), **{f"第{k}组(%)": q[k].mean() * 100 for k in range(1, 6)},
                     "高减低(%)": mean * 100, "高减低NW_t值": t})
    return pd.DataFrame(rows)


def unsellable_table(stuck: pd.DataFrame) -> pd.DataFrame:
    """按信息集和年份汇总卖不出的持仓，权重以百分比表示。"""
    stuck = stuck.assign(年份=stuck["month_end"].dt.year.astype(str))
    rows = []
    for (name, year), g in pd.concat([stuck, stuck.assign(年份="合计")]).groupby(["信息集", "年份"], sort=False):
        rows.append({"信息集": name, "年份": year, "调仓月数": len(g), "应卖出次数": int(g["n_sell"].sum()),
                     "停牌卖不出": int(g["n_suspended"].sum()), "跌停卖不出": int(g["n_limit_down"].sum()),
                     "卖不出权重月均(%)": g["stuck_weight"].mean() * 100,
                     "卖不出权重单月最高(%)": g["stuck_weight"].max() * 100,
                     "卖不出占应卖权重(%)": g["stuck_weight"].sum() / g["sell_weight"].sum() * 100})
    order = {name: i for i, name in enumerate(INFO_SETS)}
    out = pd.DataFrame(rows)
    return out.sort_values(["信息集", "年份"], key=lambda c: c.map(order) if c.name == "信息集" else c,
                           kind="stable").reset_index(drop=True)


def write_summary(metrics, directions, monthly, sample, traditional, incremental, ic, quintiles, stuck):
    month = sample["month_end"].dt.to_period("M")
    oos = sample[(month >= FIRST_TEST) & (month <= LAST_TEST)]
    per_month = oos.groupby("month_end").size()
    pct = ["年化收益", "年化波动率", "最大回撤", "基准年化收益", "年化超额收益", "月均单边换手率"]
    shown = metrics.copy()
    shown[pct] = (shown[pct] * 100).round(2)
    shown = shown.rename(columns={c: f"{c}(%)" for c in pct})
    holdings = monthly.groupby("信息集")["n_holdings"].agg(["min", "max"]).reindex(list(INFO_SETS))
    fewest = monthly.loc[monthly["n_holdings"].idxmin(), "month_end"]
    limit_up = int((~oos.loc[oos["month_end"] == fewest, "can_buy"]).sum())
    lines = [
        "# 端到端最小回测：等权打分",
        "",
        "按ADR 0003跑通整条样本外流程，检查时点对齐和基准组合。当前面板还没有成长和杠杆因子，"
        "只有等权打分一种模型，结果不作结论，季度财报补齐后要重跑。",
        "",
        f"- 样本：主口径共同有效样本，样本外期{FIRST_TEST}至{LAST_TEST}，共{per_month.size}个月，"
        f"每月{per_month.min()}至{per_month.max()}只股票。",
        f"- 传统因子：{'、'.join(NAMES[f] for f in traditional)}。评分信息集加ESG评分水平，分歧信息集再加评级分歧。",
        "- 规则：因子每月截面排名；每年1月末重训，按训练期平均秩IC定方向，得分为方向调整后排名的平均；"
        "剔除月末涨停后买入得分前20%等权持有；单边0.15%加卖出印花税（2023-08-28前0.1%，之后0.05%）；卖出按收盘价。",
        "- 口径：年化收益按几何平均；夏普比率为月收益减月度无风险利率（年1.5%折算）后的均值除以标准差乘√12；"
        "最大回撤按月末净值；年化超额收益为组合与中证800全收益指数年化收益之差；信息比率用月度超额收益；"
        "换手率为单边，首月建仓计100%，期末不清仓。",
        f"- 每月持股：{'；'.join(f'{k}{v['min']}至{v['max']}只' for k, v in holdings.iterrows())}。"
        f"持股最少的是{fewest:%Y-%m-%d}，当月共同有效样本中有{limit_up}只月末涨停、买不进。",
        "",
        "## 扣费后绩效",
        "",
        to_markdown(shown),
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
        "## 各次重训的训练期和因子方向",
        "",
        "1为因子值越高得分越高，-1为越低得分越高。",
        "",
        to_markdown(directions),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
