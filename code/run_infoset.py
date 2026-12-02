"""实验四：多因子信息集对照，规则见docs/adr/0007-quarterly-rebalancing-and-experiments.md。

- 每年1、4、7、10月末建仓，2019年1月至2025年10月；前8次只用于首次训练，样本外从2021年1月起。
- 共同有效样本：esg_measures的in_common为真（口径变体用对应后缀）且11个传统因子都不缺失。
  特征和标签在每个建仓日的共同有效样本内换成排名百分位，交互项为(评分−0.5)(分歧−0.5)的排名百分位，
  见infoset.build_features。标签是持有期收益ret_3m的截面排名百分位。
- 三个信息集：基准（11个传统因子）、评分（加ESG评分水平）、分歧（再加评级分歧和交互项）。
- 扩展窗口，每次建仓重训，只用此前的建仓日；超参数在前8次建仓内滚动验证一次（infoset.tune_q），
  网格和种子沿用models.py，三类信息集各自选出自己的一组。
- 主检验：Ridge下分歧信息集减评分信息集的每期秩IC差，Newey-West t检验，滞后阶数按infoset.nw_lags。
- 安慰剂：每个建仓日把评级分歧原值在股票之间打乱，交互项随之重算，重新调参、训练和预测，重复N_PLACEBO次，
  随机种子PLACEBO_SEED。评分信息集不用分歧，沿用真实结果。
- 组合：剔除月末涨停后买入得分前20%等权，持有到下次建仓，扣费后与中证800全收益指数比较；多空只作诊断。
- 稳健性：等权打分和XGBoost；分歧换成div_resid、div_fm；三个时点变体；2022年1月起的子样本；成本加倍。
- SHAP：分歧信息集的Ridge和XGBoost在样本外的归因，只说明模型怎样使用评分和分歧。

输出：results/infoset/下的CSV和summary.md。
运行：uv run python code/run_infoset.py（先运行build_panel.py和build_ratings.py）
"""
from functools import partial

import numpy as np
import pandas as pd
import shap

from backtest import COMMISSION, STAMP_AFTER, STAMP_BEFORE, fit_equal_weight, predict_equal_weight, unsellable
from build_panel import FACTORS
from common import PROCESSED, ROOT
from infoset import (DIV, INTERACTION, LABEL, LEVEL, MIN_TRAIN, PERIODS_PER_YEAR, TOP_FRAC, build_features, date_ic, ic_difference, long_short, nw_lags,
                     placebo_position, quarterly_bench, quarterly_performance, quarterly_portfolio, rebalance_dates,
                     shuffle_within_date, tune_q, walk_forward_q)
from factor_tests import nw_mean_t
from models import RIDGE_GRID, SEEDS, XGB_GRID, fit_ridge, fit_xgb, predict
from run_backtest import trade_status
from run_factor_tests import NAMES, to_markdown

OUT_DIR = ROOT / "results" / "infoset"
FIRST, LAST = "2019-01", "2025-10"
N_INIT = 8                     # 首次训练用的建仓次数
SUBSAMPLE_FROM = "2022-01"     # 六家都确定已实时发布
N_PLACEBO, PLACEBO_SEED = 200, 20261122
ESG_NAMES = {LEVEL: "ESG评分水平", DIV: "评级分歧", INTERACTION: "评分乘分歧"}
INFO_SETS = {"基准信息集": [], "评分信息集": [LEVEL], "分歧信息集": [LEVEL, DIV, INTERACTION]}
COMPARISONS = [("分歧信息集", "评分信息集"), ("评分信息集", "基准信息集")]
TUNED = {"Ridge": (fit_ridge, RIDGE_GRID), "XGBoost": (fit_xgb, XGB_GRID)}
VARIANTS = {"": "主口径", "_hz2m": "华证期末后第二个月末起用", "_lag1q": "年度评级推迟一个季度",
            "_backfill": "Wind和富时含回算年份"}
MEASURES = {"div_sd": "主度量div_sd", "div_resid": "辅助一div_resid", "div_fm": "辅助二div_fm"}


def load(measures: pd.DataFrame | None = None, panel_file: str = "monthly_panel.parquet",
         first: str = FIRST) -> pd.DataFrame:
    """建仓日的月度面板合并ESG度量，只留研究样本。measures默认读esg_measures.parquet。

    补充样本（run_long_infoset.py）传入长样本的度量、monthly_panel_long.parquet和first="2015-01"。
    """
    panel = pd.read_parquet(PROCESSED / panel_file)
    if measures is None:
        measures = pd.read_parquet(PROCESSED / "esg_measures.parquet")
    df = panel.merge(measures, on=["month_end", "code"], how="inner")
    dates = rebalance_dates(df["month_end"].unique(), first, LAST)
    return df[df["month_end"].isin(dates) & df["sample"]].reset_index(drop=True)


def common_sample(df: pd.DataFrame, suffix: str = "", div: str = "div_sd") -> pd.DataFrame:
    """某个时点口径的共同有效样本（原始值，未排名）：in_common为真、11个因子和所用ESG变量都不缺失。"""
    cols = FACTORS + [f"esg_level{suffix}", f"{div}{suffix}"]
    keep = df[f"in_common{suffix}"] & df[cols].notna().all(axis=1)
    out = df.loc[keep, ["month_end", "code", "can_buy", "ret_3m"] + cols].reset_index(drop=True)
    return out.rename(columns={f"esg_level{suffix}": "lv_raw", f"{div}{suffix}": "dv_raw"})


def model_spec(model: str, ranked: pd.DataFrame, features: list[str], n_init: int = N_INIT):
    """返回(fit, predict, 选中的超参数, 调参表)。等权打分不调参，方向按训练期平均秩IC（持有期收益）判断。"""
    if model == "等权打分":
        return partial(fit_equal_weight, label="ret_3m"), predict_equal_weight, None, None
    fit, grid = TUNED[model]
    best, table = tune_q(ranked, features, fit, predict, grid, n_init=n_init)
    return partial(fit, **best), predict, best, table


def run_infoset(ranked: pd.DataFrame, model: str, name: str, n_init: int = N_INIT) -> dict:
    """一个模型、一个信息集：调参、扩展窗口训练和预测，返回样本外得分、每期秩IC、窗口和调参结果。

    n_init为首次训练的建仓次数，调参也在这些建仓日内滚动验证；补充样本为24。
    """
    features = FACTORS + INFO_SETS[name]
    fit, pred, best, table = model_spec(model, ranked, features, n_init)
    scores, windows = walk_forward_q(ranked, features, fit, pred, n_init=n_init)
    scores = scores.merge(ranked[["month_end", "code", "can_buy", "ret_3m"]], on=["month_end", "code"])
    return {"scores": scores, "ic": date_ic(scores), "windows": windows, "best": best, "tuning": table,
            "features": features}


def run_config(sample: pd.DataFrame, models: list[str], n_init: int = N_INIT) -> dict:
    """一种数据口径下若干模型、三个信息集的结果，键为(模型, 信息集)。"""
    ranked = build_features(sample, FACTORS, level="lv_raw", div="dv_raw")
    out = {}
    for model in models:
        for name in INFO_SETS:
            print(f"  {model}，{name}", flush=True)
            out[model, name] = run_infoset(ranked, model, name, n_init)
    return out


def diff_rows(res: dict, model: str, label: str, start: str | None = None) -> list[dict]:
    """两次秩IC差检验，start给定时只用该月份起的建仓日。"""
    rows = []
    for a, b in COMPARISONS:
        ia, ib = res[model, a]["ic"], res[model, b]["ic"]
        if start is not None:
            keep = ia.index.to_period("M") >= pd.Period(start, "M")
            ia, ib = ia[keep], ib[keep]
        out = ic_difference(ia, ib, lags=nw_lags(len(ia)))
        rows.append({"检验": label, "模型": model, "比较": f"{a}减{b}", **out})
    return rows


def portfolio_rows(res: dict, model: str, bench_q: pd.Series, label: str, cost_mult: float = 1.0,
                   start: str | None = None) -> tuple[list[dict], dict]:
    """每个信息集的只做多组合绩效和多空诊断，返回表行和组合明细。"""
    rows, details = [], {}
    for name in INFO_SETS:
        scores = res[model, name]["scores"]
        if start is not None:
            scores = scores[scores["month_end"].dt.to_period("M") >= pd.Period(start, "M")]
        p = quarterly_portfolio(scores, cost_mult=cost_mult)
        ls = long_short(scores)
        ls_mean, ls_t = nw_mean_t(ls, lags=nw_lags(len(ls)))
        perf = quarterly_performance(p["port"], bench_q)
        rows.append({"检验": label, "模型": model, "信息集": name, **perf, "多空季均收益": ls_mean, "多空NW_t值": ls_t})
        details[name] = p
    return rows, details


def placebo(sample: pd.DataFrame, real: dict, n_init: int = N_INIT) -> pd.DataFrame:
    """安慰剂：打乱分歧原值后重跑Ridge分歧信息集，与真实的Ridge评分信息集比较秩IC差。"""
    rng = np.random.default_rng(PLACEBO_SEED)
    base_ic = real["Ridge", "评分信息集"]["ic"]
    rows = []
    for i in range(N_PLACEBO):
        shuffled = shuffle_within_date(sample, "dv_raw", rng)
        ranked = build_features(shuffled, FACTORS, level="lv_raw", div="dv_raw")
        res = run_infoset(ranked, "Ridge", "分歧信息集", n_init)
        out = ic_difference(res["ic"], base_ic, lags=nw_lags(len(base_ic)))
        rows.append({"次序": i + 1, "IC差均值": out["IC差均值"], "NW_t值": out["NW_t值"], "alpha": res["best"]["alpha"]})
        if (i + 1) % 20 == 0:
            print(f"  安慰剂{i + 1}/{N_PLACEBO}", flush=True)
    return pd.DataFrame(rows)


def ridge_shap(res: dict, ranked: pd.DataFrame) -> pd.DataFrame:
    """Ridge的SHAP值：系数×(特征−训练期均值)，等于以训练集为背景的线性SHAP。每个样本外股票一行。"""
    parts = []
    for w in res["windows"].itertuples():
        m = w.model["models"][0]
        feats = w.model["features"]
        train = ranked[ranked["month_end"] < w.month_end]
        test = ranked[ranked["month_end"] == w.month_end]
        vals = (test[feats].to_numpy() - train[feats].to_numpy().mean(axis=0)) * m.coef_
        parts.append(pd.DataFrame(vals, columns=feats).assign(month_end=w.month_end))
    return pd.concat(parts, ignore_index=True)


def xgb_shap(res: dict, ranked: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """XGBoost的TreeSHAP值，5个种子的模型取平均，与预测得分的取平均一致。返回SHAP值和对应的特征值。"""
    parts, xs = [], []
    for w in res["windows"].itertuples():
        feats = w.model["features"]
        X = ranked.loc[ranked["month_end"] == w.month_end, feats]
        vals = np.mean([shap.TreeExplainer(m).shap_values(X.to_numpy()) for m in w.model["models"]], axis=0)
        parts.append(pd.DataFrame(vals, columns=feats).assign(month_end=w.month_end))
        xs.append(X.reset_index(drop=True).assign(month_end=w.month_end))
    return pd.concat(parts, ignore_index=True), pd.concat(xs, ignore_index=True)


def shap_table(values: pd.DataFrame, x: pd.DataFrame, model: str) -> pd.DataFrame:
    """每个特征的平均绝对SHAP值、占比，以及特征值与SHAP值的秩相关（正为特征越高得分越高）。"""
    feats = [c for c in values.columns if c != "month_end"]
    mean_abs = values[feats].abs().mean()
    rows = []
    for f in feats:
        rows.append({"模型": model, "特征": ESG_NAMES.get(f, NAMES.get(f, f)), "平均绝对SHAP": mean_abs[f],
                     "占比": mean_abs[f] / mean_abs.sum(),
                     "特征与SHAP秩相关": x[f].rank().corr(values[f].rank())})
    return pd.DataFrame(rows).sort_values("平均绝对SHAP", ascending=False)


def coef_table(res: dict) -> pd.DataFrame:
    """Ridge分歧信息集每次重训的ESG变量系数。"""
    rows = []
    for w in res["windows"].itertuples():
        m = w.model["models"][0]
        coefs = dict(zip(w.model["features"], m.coef_))
        rows.append({"建仓日": f"{w.month_end:%Y-%m-%d}", "训练期数": w.train_dates,
                     **{ESG_NAMES[f]: coefs[f] for f in INFO_SETS["分歧信息集"]}})
    return pd.DataFrame(rows)


def stuck_table(details: dict, model: str) -> pd.DataFrame:
    """建仓日应卖出但停牌或跌停的持仓（回测仍按收盘价卖出），每个信息集合计。"""
    panel_months = pd.read_parquet(PROCESSED / "monthly_panel.parquet", columns=["month_end"])["month_end"]
    calendar = pd.DatetimeIndex(sorted(panel_months.unique()))
    rows = []
    for name, p in details.items():
        trades = p["trades"]
        sells = trades[trades["before"] > trades["target"] + 1e-12]
        status = trade_status(sells, calendar)
        u = unsellable(trades, status)
        rows.append({"模型": model, "信息集": name, "应卖出次数": int(u["n_sell"].sum()),
                     "停牌次数": int(u["n_suspended"].sum()), "跌停次数": int(u["n_limit_down"].sum()),
                     "卖不出权重季均(%)": 100 * u["stuck_weight"].mean(),
                     "卖不出占应卖权重(%)": 100 * u["stuck_weight"].sum() / u["sell_weight"].sum()})
    return pd.DataFrame(rows)


def fmt_p(x: float) -> str:
    return f"{x:.4f}" if x >= 1e-4 else "<0.0001"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]

    print("主口径：三种模型", flush=True)
    main_sample = common_sample(df)
    main_res = run_config(main_sample, ["Ridge", "等权打分", "XGBoost"])
    oos_dates = main_res["Ridge", "基准信息集"]["ic"].index
    bench_q = quarterly_bench(bench_m, oos_dates)

    diffs, perfs, tuning = [], [], []
    for model in ["Ridge", "等权打分", "XGBoost"]:
        label = "主检验设定" if model == "Ridge" else "模型换成" + model
        diffs += diff_rows(main_res, model, label)
        diffs += diff_rows(main_res, model, f"{SUBSAMPLE_FROM}起子样本", start=SUBSAMPLE_FROM)
        rows, details = portfolio_rows(main_res, model, bench_q, "主口径")
        perfs += rows
        if model == "Ridge":
            ridge_details = details
        perfs += portfolio_rows(main_res, model, bench_q, "成本加倍", cost_mult=2)[0]
        perfs += portfolio_rows(main_res, model, bench_q, f"{SUBSAMPLE_FROM}起子样本", start=SUBSAMPLE_FROM)[0]
        for name in INFO_SETS:
            r = main_res[model, name]
            if r["tuning"] is not None:
                tuning.append(r["tuning"].assign(选中=[g == r["best"] for g in (TUNED[model][1])],
                                                 口径="主口径", 模型=model, 信息集=name))

    robust = {}
    for div, dname in MEASURES.items():
        if div == "div_sd":
            continue
        print(f"分歧度量{dname}", flush=True)
        robust[f"分歧换成{dname}"] = run_config(common_sample(df, div=div), ["Ridge"])
    same_as_main = []
    for suffix, vname in VARIANTS.items():
        if suffix == "":
            continue
        print(f"时点变体{vname}", flush=True)
        variant = common_sample(df, suffix=suffix)
        if variant.equals(main_sample):
            same_as_main.append(vname)
        robust[f"时点变体：{vname}"] = run_config(variant, ["Ridge"])
    for label, res in robust.items():
        diffs += diff_rows(res, "Ridge", label)
        perfs += portfolio_rows(res, "Ridge", bench_q, label)[0]
        for name in INFO_SETS:
            r = res["Ridge", name]
            tuning.append(r["tuning"].assign(选中=[g == r["best"] for g in RIDGE_GRID], 口径=label, 模型="Ridge",
                                             信息集=name))

    diffs, perfs = pd.DataFrame(diffs), pd.DataFrame(perfs)
    tuning = pd.concat(tuning, ignore_index=True)

    print("安慰剂", flush=True)
    plc = placebo(main_sample, main_res)
    main = diffs[(diffs["检验"] == "主检验设定") & (diffs["比较"] == "分歧信息集减评分信息集")].iloc[0]
    pos = placebo_position(main["IC差均值"], plc["IC差均值"])
    pos_t = placebo_position(main["NW_t值"], plc["NW_t值"])

    print("SHAP", flush=True)
    ranked = build_features(main_sample, FACTORS, level="lv_raw", div="dv_raw")
    r_vals = ridge_shap(main_res["Ridge", "分歧信息集"], ranked)
    r_x = pd.concat([ranked.loc[ranked["month_end"] == d, r_vals.columns.drop("month_end")].reset_index(drop=True)
                     for d in oos_dates], ignore_index=True)
    x_vals, x_x = xgb_shap(main_res["XGBoost", "分歧信息集"], ranked)
    shap_tab = pd.concat([shap_table(r_vals, r_x, "Ridge"), shap_table(x_vals, x_x, "XGBoost")], ignore_index=True)
    coefs = coef_table(main_res["Ridge", "分歧信息集"])

    print("卖不出统计", flush=True)
    stuck = stuck_table(ridge_details, "Ridge")

    ic_long = pd.concat([r["ic"].rename("秩IC").reset_index().assign(模型=m, 信息集=n)
                         for (m, n), r in main_res.items()], ignore_index=True)
    sample_n = main_sample.groupby("month_end").size()

    diffs.to_csv(OUT_DIR / "ic_diff.csv", index=False)
    perfs.to_csv(OUT_DIR / "performance.csv", index=False)
    tuning.to_csv(OUT_DIR / "tuning.csv", index=False)
    plc.to_csv(OUT_DIR / "placebo.csv", index=False)
    ic_long.to_csv(OUT_DIR / "ic_by_date.csv", index=False)
    shap_tab.to_csv(OUT_DIR / "shap.csv", index=False)
    coefs.to_csv(OUT_DIR / "ridge_esg_coefs.csv", index=False)
    stuck.to_csv(OUT_DIR / "unsellable.csv", index=False)

    write_summary(main, pos, pos_t, plc, diffs, perfs, tuning, shap_tab, coefs, stuck, sample_n, oos_dates,
                  same_as_main)
    print(f"结果写到{OUT_DIR}")


def write_summary(main, pos, pos_t, plc, diffs, perfs, tuning, shap_tab, coefs, stuck, sample_n, oos_dates,
                  same_as_main):
    sig = bool(main["p值_正态"] < 0.05)
    sig_t = bool(main["p值_t分布"] < 0.05)
    p_main = perfs[(perfs["检验"] == "主口径") & (perfs["模型"] == "Ridge")].set_index("信息集")
    ir_higher = bool(p_main.loc["分歧信息集", "信息比率"] > p_main.loc["评分信息集", "信息比率"])
    pct = ["年化收益", "年化波动率", "最大回撤", "基准年化收益", "年化超额收益", "季均单边换手率", "多空季均收益"]

    def perf_view(table):
        t = table.copy()
        for c in pct:
            t[c] = t[c] * 100
        cols = ["检验", "模型", "信息集", "期数", "年化收益", "年化超额收益", "信息比率", "夏普比率", "最大回撤",
                "季均单边换手率", "多空季均收益", "多空NW_t值"]
        return t[cols].rename(columns={c: f"{c}(%)" for c in pct})

    diff_view = diffs.assign(p值_正态=diffs["p值_正态"].map(fmt_p), p值_t分布=diffs["p值_t分布"].map(fmt_p))
    picked = tuning[tuning["选中"]].drop(columns=["选中"])
    keys = ["口径", "模型", "信息集"]
    picked_tables = []
    for model, (_, grid) in TUNED.items():
        part = picked[picked["模型"] == model]
        params = list(grid[0])
        part = part[keys + params + ["验证平均秩IC", "验证期数"]].astype({p: int for p in params if p != "alpha"})
        picked_tables += [to_markdown(part, 4), ""]
    same_note = [f"- 时点变体“{v}”在全部建仓日的共同有效样本和ESG变量与主口径完全相同，结果因此一致。"
                 for v in same_as_main]

    lines = [
        "# 实验四：多因子信息集对照",
        "",
        "由`code/run_infoset.py`生成，规则见`docs/adr/0007-quarterly-rebalancing-and-experiments.md`。",
        "",
        "## 样本",
        "",
        f"- 建仓日{len(sample_n)}次（{sample_n.index.min():%Y-%m}至{sample_n.index.max():%Y-%m}），前{N_INIT}次只用于首次训练；"
        f"样本外{len(oos_dates)}次（{oos_dates.min():%Y-%m}至{oos_dates.max():%Y-%m}）。",
        f"- 主口径共同有效样本每次{sample_n.min()}至{sample_n.max()}只。",
        f"- 传统因子{len(FACTORS)}个：{'、'.join(NAMES.get(f, f) for f in FACTORS)}。",
        *same_note,
        "",
        "## 主检验和安慰剂对照",
        "",
        f"Ridge下分歧信息集减评分信息集的样本外秩IC差：均值{main['IC差均值']:.4f}，"
        f"Newey-West t值{main['NW_t值']:.2f}（滞后{int(main['NW滞后阶数'])}阶，{int(main['期数'])}期），"
        f"双侧p值{fmt_p(main['p值_正态'])}（正态近似），{fmt_p(main['p值_t分布'])}（自由度{int(main['期数']) - 1}的t分布）。",
        "",
        f"安慰剂{pos['安慰剂次数']}次（随机种子{PLACEBO_SEED}，每次重新调参和训练）：IC差均值的安慰剂分布"
        f"均值{plc['IC差均值'].mean():.4f}、95%分位{pos['安慰剂95%分位']:.4f}，真实值位于第{100 * pos['安慰剂分位']:.1f}百分位；"
        f"按t值比较，安慰剂95%分位{pos_t['安慰剂95%分位']:.2f}，真实t值位于第{100 * pos_t['安慰剂分位']:.1f}百分位。",
        "",
        "### 判定规则需要的结论",
        "",
        f"- 主检验在5%水平{'显著' if sig else '不显著'}（正态近似）；按t分布{'显著' if sig_t else '不显著'}。",
        f"- 真实IC差{'超过' if pos['超过95%分位'] else '没有超过'}安慰剂分布的95%分位。",
        f"- Ridge主口径分歧信息集扣费后信息比率{p_main.loc['分歧信息集', '信息比率']:.2f}，"
        f"评分信息集{p_main.loc['评分信息集', '信息比率']:.2f}，前者{'更高' if ir_higher else '不更高'}。",
        f"- 实验六的条件之一“实验四的主检验显著”：{'满足' if sig else '不满足'}。"
        f"ADR的“策略有增量”（显著、超过安慰剂95%分位、信息比率更高）：{'满足' if sig and pos['超过95%分位'] and ir_higher else '不满足'}。",
        "",
        "## 秩IC差：主检验、次要结果和稳健性检验",
        "",
        "每行一次比较，滞后阶数按floor(4×(T/100)^(2/9))。主检验只有第一行；其余为次要结果和事先写定的稳健性检验，"
        "不作验证性结论。",
        "",
        to_markdown(diff_view, 4),
        "",
        "## 组合表现",
        "",
        f"剔除月末涨停后买入得分前{TOP_FRAC:.0%}等权，持有一个季度，扣费后与中证800全收益指数比较；"
        f"年化按每年{PERIODS_PER_YEAR}期。多空为前{TOP_FRAC:.0%}减后{TOP_FRAC:.0%}的季度收益，不扣费，只作诊断。"
        f"成本加倍为佣金和冲击成本单边{2 * COMMISSION:.2%}，印花税{2 * STAMP_BEFORE:.2%}和{2 * STAMP_AFTER:.2%}。",
        "",
        to_markdown(perf_view(perfs), 2),
        "",
        "Ridge主口径建仓日应卖出但停牌或跌停的持仓（回测仍按收盘价卖出，表现可能被高估）：",
        "",
        to_markdown(stuck, 2),
        "",
        "## SHAP：模型怎样使用评分和分歧",
        "",
        "分歧信息集的样本外归因，Ridge为系数×(特征−训练期均值)，XGBoost为5个种子TreeSHAP的平均。"
        "SHAP只解释模型预测，不作增量证据；相关特征之间的归因分配可能变化。",
        "",
        to_markdown(shap_tab, 4),
        "",
        "Ridge分歧信息集每次重训的ESG变量系数（特征为排名百分位，标签为持有期收益排名百分位）：",
        "",
        to_markdown(coefs, 4),
        "",
        "## 选中的超参数",
        "",
        f"前{N_INIT}次建仓内滚动验证，依次用前{MIN_TRAIN}至{N_INIT - 1}次训练、预测下一次，"
        f"取{N_INIT - MIN_TRAIN}次验证秩IC平均最高的一组。",
        "",
        *picked_tables,
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
