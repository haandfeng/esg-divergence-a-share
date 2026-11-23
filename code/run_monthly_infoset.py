"""实验六：每月调仓的信息集对照，规则见docs/adr/0007-quarterly-rebalancing-and-experiments.md的“选定的实验六”。

只改调仓频率，其余沿用实验四（run_infoset.py、infoset.py）：
- 每个月末建仓，2019年1月至2025年12月共84个月末；前24个月（2019-01至2020-12）只用于首次训练，
  样本外为2021年1月至2025年12月共60个月。
- 共同有效样本的定义与实验四相同：in_common为真、11个传统因子和所用ESG变量都不缺失。
  特征和标签在每个月末的共同有效样本内换成排名百分位，标签是下月收益ret_next的截面排名百分位。
- 三类信息集、Ridge和XGBoost的网格与5个种子、等权打分的方向规则（训练期平均秩IC的正负）同实验四。
- 扩展窗口，每月重训，只用下月收益已经实现的月份，即预测当月之前的全部月份（infoset.walk_forward_q）。
- 超参数只调一次：在前24个月内依次用前12至23个月训练、预测下一个月，取12次验证秩IC平均最高的一组。
- 主要比较：Ridge下分歧信息集减评分信息集、评分信息集减基准信息集的样本外秩IC差，Newey-West滞后3阶；
  Ridge的200次安慰剂（打乱方式和随机种子同实验四）；等权打分和XGBoost的同样比较。
- 组合：剔除月末涨停后买入得分前20%等权，持有一个月，卖出按收盘价，扣费后与中证800全收益指数比较；
  多空只作诊断。与季度建仓（results/infoset/performance.csv的主口径）并排列出。

输出：results/monthly_infoset/下的CSV和summary.md。
运行：uv run python code/run_monthly_infoset.py（XGBoost和安慰剂耗时长，宜放后台）。
环境变量MONTHLY_QUICK=1时只做Ridge和等权打分、安慰剂2次，输出到MONTHLY_OUT指定的目录，用于试跑。
"""
import os
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import COMMISSION, STAMP_AFTER, STAMP_BEFORE, fit_equal_weight, predict_equal_weight
from build_panel import FACTORS
from common import PROCESSED, ROOT
from factor_tests import nw_mean_t
from infoset import (TOP_FRAC, build_features, date_ic, ic_difference, long_short, placebo_position, quarterly_bench,
                     quarterly_performance, quarterly_portfolio, rebalance_dates, shuffle_within_date, tune_q,
                     walk_forward_q)
from models import RIDGE_GRID, XGB_GRID, fit_ridge, fit_xgb, predict
from run_factor_tests import NAMES, to_markdown
from run_infoset import COMPARISONS, INFO_SETS, N_PLACEBO, PLACEBO_SEED, fmt_p, stuck_table

N_INIT = 24       # 首次训练的月数，2019-01至2020-12
MIN_TRAIN = 12    # 调参时最少用前12个月训练
FIRST, LAST = "2019-01", "2025-12"
RET = "ret_next"  # 持有期收益：月末到下一个月末
NW_LAGS_M = 3     # 月度序列的Newey-West滞后阶数
PERIODS = 12
QUICK = os.environ.get("MONTHLY_QUICK") == "1"
OUT_DIR = Path(os.environ["MONTHLY_OUT"]) if os.environ.get("MONTHLY_OUT") else ROOT / "results" / "monthly_infoset"
MODELS = ["Ridge", "等权打分"] if QUICK else ["Ridge", "等权打分", "XGBoost"]
N_PLC = 2 if QUICK else N_PLACEBO
TUNED = {"Ridge": (fit_ridge, RIDGE_GRID), "XGBoost": (fit_xgb, XGB_GRID)}
QUARTERLY_PERF = ROOT / "results" / "infoset" / "performance.csv"


def load() -> pd.DataFrame:
    """每个月末的月度面板合并ESG度量，只留研究样本。"""
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    measures = pd.read_parquet(PROCESSED / "esg_measures.parquet")
    df = panel.merge(measures, on=["month_end", "code"], how="inner")
    dates = rebalance_dates(df["month_end"].unique(), FIRST, LAST, months=range(1, 13))
    return df[df["month_end"].isin(dates) & df["sample"]].reset_index(drop=True)


def common_sample(df: pd.DataFrame) -> pd.DataFrame:
    """主口径共同有效样本（原始值，未排名），定义同run_infoset.common_sample，持有期收益换成ret_next。"""
    cols = FACTORS + ["esg_level", "div_sd"]
    keep = df["in_common"] & df[cols].notna().all(axis=1)
    out = df.loc[keep, ["month_end", "code", "can_buy", RET] + cols].reset_index(drop=True)
    if out[RET].isna().any():
        raise ValueError("共同有效样本里有股票月份缺下月收益")
    return out.rename(columns={"esg_level": "lv_raw", "div_sd": "dv_raw"})


def model_spec(model: str, ranked: pd.DataFrame, features: list[str]):
    """返回(fit, predict, 选中的超参数, 调参表)。等权打分不调参，方向按训练期平均秩IC（下月收益）判断。"""
    if model == "等权打分":
        return partial(fit_equal_weight, label=RET), predict_equal_weight, None, None
    fit, grid = TUNED[model]
    best, table = tune_q(ranked, features, fit, predict, grid, n_init=N_INIT, min_train=MIN_TRAIN, ret=RET)
    return partial(fit, **best), predict, best, table


def run_infoset(ranked: pd.DataFrame, model: str, name: str) -> dict:
    features = FACTORS + INFO_SETS[name]
    fit, pred, best, table = model_spec(model, ranked, features)
    scores, windows = walk_forward_q(ranked, features, fit, pred, n_init=N_INIT)
    scores = scores.merge(ranked[["month_end", "code", "can_buy", RET]], on=["month_end", "code"])
    return {"scores": scores, "ic": date_ic(scores, label=RET), "windows": windows, "best": best, "tuning": table}


def placebo(sample: pd.DataFrame, base_ic: pd.Series) -> pd.DataFrame:
    """同run_infoset.placebo：打乱分歧原值后重新调参、训练Ridge分歧信息集，与真实的Ridge评分信息集比较。"""
    rng = np.random.default_rng(PLACEBO_SEED)
    rows = []
    for i in range(N_PLC):
        ranked = build_features(shuffle_within_date(sample, "dv_raw", rng), FACTORS, level="lv_raw", div="dv_raw",
                                ret=RET)
        res = run_infoset(ranked, "Ridge", "分歧信息集")
        out = ic_difference(res["ic"], base_ic, lags=NW_LAGS_M)
        rows.append({"次序": i + 1, "IC差均值": out["IC差均值"], "NW_t值": out["NW_t值"], "alpha": res["best"]["alpha"]})
        if (i + 1) % 20 == 0:
            print(f"  安慰剂{i + 1}/{N_PLC}", flush=True)
    return pd.DataFrame(rows)


def portfolio_rows(res: dict, model: str, bench: pd.Series, label: str, cost_mult: float = 1.0):
    rows, details = [], {}
    for name in INFO_SETS:
        scores = res[model, name]["scores"]
        p = quarterly_portfolio(scores, cost_mult=cost_mult, ret=RET)
        ls_mean, ls_t = nw_mean_t(long_short(scores, ret=RET), lags=NW_LAGS_M)
        perf = quarterly_performance(p["port"], bench, periods_per_year=PERIODS)
        perf["月均单边换手率"] = perf.pop("季均单边换手率")
        rows.append({"检验": label, "模型": model, "信息集": name, **perf, "多空月均收益": ls_mean, "多空NW_t值": ls_t})
        details[name] = p
    return rows, details


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    sample = common_sample(df)
    ranked = build_features(sample, FACTORS, level="lv_raw", div="dv_raw", ret=RET)
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]

    res = {}
    for model in MODELS:
        for name in INFO_SETS:
            print(f"{model}，{name}", flush=True)
            res[model, name] = run_infoset(ranked, model, name)
    oos = res["Ridge", "基准信息集"]["ic"].index
    bench = quarterly_bench(bench_m, oos, horizon=1)

    diffs, perfs, tuning, ic_mean = [], [], [], []
    for model in MODELS:
        for a, b in COMPARISONS:
            out = ic_difference(res[model, a]["ic"], res[model, b]["ic"], lags=NW_LAGS_M)
            diffs.append({"模型": model, "比较": f"{a}减{b}", **out})
        rows, details = portfolio_rows(res, model, bench, "主口径")
        perfs += rows
        if model == "Ridge":
            ridge_details = details
        perfs += portfolio_rows(res, model, bench, "成本加倍", cost_mult=2)[0]
        for name in INFO_SETS:
            r = res[model, name]
            m, t = nw_mean_t(r["ic"], lags=NW_LAGS_M)
            ic_mean.append({"模型": model, "信息集": name, "期数": len(r["ic"]), "秩IC均值": m, "NW_t值": t})
            if r["tuning"] is not None:
                tuning.append(r["tuning"].assign(选中=[g == r["best"] for g in TUNED[model][1]], 模型=model, 信息集=name))
    diffs, perfs, ic_mean = pd.DataFrame(diffs), pd.DataFrame(perfs), pd.DataFrame(ic_mean)
    tuning = pd.concat(tuning, ignore_index=True)

    print("安慰剂", flush=True)
    plc = placebo(sample, res["Ridge", "评分信息集"]["ic"])
    main_row = diffs[(diffs["模型"] == "Ridge") & (diffs["比较"] == "分歧信息集减评分信息集")].iloc[0]
    pos = placebo_position(main_row["IC差均值"], plc["IC差均值"])
    pos_t = placebo_position(main_row["NW_t值"], plc["NW_t值"])

    print("卖不出统计", flush=True)
    stuck = stuck_table(ridge_details, "Ridge").rename(columns={"卖不出权重季均(%)": "卖不出权重月均(%)"})

    ic_long = pd.concat([r["ic"].rename("秩IC").reset_index().assign(模型=m, 信息集=n) for (m, n), r in res.items()],
                        ignore_index=True)
    side = side_by_side(perfs)

    diffs.to_csv(OUT_DIR / "ic_diff.csv", index=False)
    perfs.to_csv(OUT_DIR / "performance.csv", index=False)
    side.to_csv(OUT_DIR / "monthly_vs_quarterly.csv", index=False)
    tuning.to_csv(OUT_DIR / "tuning.csv", index=False)
    plc.to_csv(OUT_DIR / "placebo.csv", index=False)
    ic_long.to_csv(OUT_DIR / "ic_by_date.csv", index=False)
    ic_mean.to_csv(OUT_DIR / "ic_mean.csv", index=False)
    stuck.to_csv(OUT_DIR / "unsellable.csv", index=False)
    write_summary(main_row, pos, pos_t, plc, diffs, perfs, side, tuning, ic_mean, stuck, sample, df, oos)
    print(f"结果写到{OUT_DIR}")


def side_by_side(perfs: pd.DataFrame) -> pd.DataFrame:
    """每月调仓与季度建仓（实验四主口径）的组合表现并排，换手率另给年化值以便比较。"""
    cols = ["模型", "信息集", "期数", "年化收益", "年化超额收益", "信息比率", "夏普比率", "最大回撤"]
    m = perfs[perfs["检验"] == "主口径"]
    m = m[cols].assign(调仓频率="每月调仓", 每期单边换手率=m["月均单边换手率"], 年化单边换手率=m["月均单边换手率"] * PERIODS)
    q = pd.read_csv(QUARTERLY_PERF)
    q = q[q["检验"] == "主口径"]
    q = q[cols].assign(调仓频率="季度建仓", 每期单边换手率=q["季均单边换手率"], 年化单边换手率=q["季均单边换手率"] * 4)
    out = pd.concat([m, q], ignore_index=True)
    order = {k: i for i, k in enumerate(["Ridge", "等权打分", "XGBoost"])}
    sets = {k: i for i, k in enumerate(INFO_SETS)}
    out = out[out["模型"].isin(perfs["模型"].unique())]
    out = out.sort_values(["模型", "信息集", "调仓频率"], key=lambda s: s.map({**order, **sets, "每月调仓": 0, "季度建仓": 1}))
    return out[["模型", "信息集", "调仓频率"] + cols[2:] + ["每期单边换手率", "年化单边换手率"]].reset_index(drop=True)


def write_summary(main, pos, pos_t, plc, diffs, perfs, side, tuning, ic_mean, stuck, sample, df, oos):
    n_by = sample.groupby("month_end").size()
    in_common_any = df[df["in_common"]]
    dropped = len(in_common_any) - len(sample)
    sig = bool(main["p值_正态"] < 0.05)
    sig_t = bool(main["p值_t分布"] < 0.05)
    p_main = perfs[(perfs["检验"] == "主口径") & (perfs["模型"] == "Ridge")].set_index("信息集")
    ir_higher = bool(p_main.loc["分歧信息集", "信息比率"] > p_main.loc["评分信息集", "信息比率"])

    pct = ["年化收益", "年化波动率", "最大回撤", "基准年化收益", "年化超额收益", "月均单边换手率", "多空月均收益"]
    pv = perfs.copy()
    for c in pct:
        pv[c] = pv[c] * 100
    pv = pv[["检验", "模型", "信息集", "期数", "年化收益", "年化超额收益", "信息比率", "夏普比率", "最大回撤",
             "月均单边换手率", "多空月均收益", "多空NW_t值"]].rename(columns={c: f"{c}(%)" for c in pct})
    sv = side.copy()
    for c in ["年化收益", "年化超额收益", "最大回撤", "每期单边换手率", "年化单边换手率"]:
        sv[c] = sv[c] * 100
    sv = sv.rename(columns={c: f"{c}(%)" for c in ["年化收益", "年化超额收益", "最大回撤", "每期单边换手率", "年化单边换手率"]})
    dv = diffs.assign(p值_正态=diffs["p值_正态"].map(fmt_p), p值_t分布=diffs["p值_t分布"].map(fmt_p))

    picked = tuning[tuning["选中"]].drop(columns=["选中"])
    picked_tables = []
    for model, (_, grid) in TUNED.items():
        part = picked[picked["模型"] == model]
        if part.empty:
            continue
        params = list(grid[0])
        part = part[["模型", "信息集"] + params + ["验证平均秩IC", "验证期数"]].astype(
            {p: int for p in params if p != "alpha"})
        picked_tables += [to_markdown(part, 4), ""]
    q_dates = pd.DatetimeIndex(pd.read_csv(QUARTERLY_PERF.parent / "ic_by_date.csv", parse_dates=["month_end"])["month_end"]
                               .unique())
    plc_alpha = plc["alpha"].value_counts().sort_index()
    alpha_note = "、".join(f"{a:g}有{n}次" for a, n in plc_alpha.items())

    lines = [
        "# 实验六：每月调仓的信息集对照",
        "",
        "由`code/run_monthly_infoset.py`生成，规则见`docs/adr/0007-quarterly-rebalancing-and-experiments.md`的"
        "“选定的实验六”。实验六是辅助检验，不提高也不替代实验四主检验的结论。",
        "",
        "## 样本",
        "",
        f"- 月末{len(n_by)}个（{n_by.index.min():%Y-%m}至{n_by.index.max():%Y-%m}），前{N_INIT}个月只用于首次训练；"
        f"样本外{len(oos)}个月（{oos.min():%Y-%m}至{oos.max():%Y-%m}）。",
        f"- 主口径共同有效样本{len(sample)}个股票月份，每月{n_by.min()}至{n_by.max()}只。",
        f"- 传统因子{len(FACTORS)}个：{'、'.join(NAMES.get(f, f) for f in FACTORS)}。",
        f"- 模型：{'、'.join(MODELS)}。",
        "",
        "## Ridge下的比较和安慰剂对照",
        "",
        f"Ridge下分歧信息集减评分信息集的样本外秩IC差：均值{main['IC差均值']:.4f}，"
        f"Newey-West t值{main['NW_t值']:.2f}（滞后{int(main['NW滞后阶数'])}阶，{int(main['期数'])}期），"
        f"双侧p值{fmt_p(main['p值_正态'])}（正态近似），{fmt_p(main['p值_t分布'])}（自由度{int(main['期数']) - 1}的t分布），"
        f"在5%水平{'显著' if sig else '不显著'}（正态近似），按t分布{'显著' if sig_t else '不显著'}。",
        "",
        f"安慰剂{pos['安慰剂次数']}次（随机种子{PLACEBO_SEED}，每个月末把评级分歧原值在股票之间打乱，交互项随之重算，"
        f"每次重新调参和训练）：IC差均值的安慰剂分布均值{plc['IC差均值'].mean():.4f}、95%分位{pos['安慰剂95%分位']:.4f}，"
        f"真实值位于第{100 * pos['安慰剂分位']:.1f}百分位，{'超过' if pos['超过95%分位'] else '没有超过'}95%分位；"
        f"按t值比较，安慰剂95%分位{pos_t['安慰剂95%分位']:.2f}，真实t值位于第{100 * pos_t['安慰剂分位']:.1f}百分位。"
        f"安慰剂选中的alpha：{alpha_note}。",
        "",
        f"Ridge主口径扣费后信息比率：分歧信息集{p_main.loc['分歧信息集', '信息比率']:.2f}，"
        f"评分信息集{p_main.loc['评分信息集', '信息比率']:.2f}，前者{'更高' if ir_higher else '不更高'}。",
        "",
        "## 秩IC差：全部比较",
        "",
        f"每月一个值，Newey-West滞后{NW_LAGS_M}阶。",
        "",
        to_markdown(dv, 4),
        "",
        "各模型、各信息集的样本外月度秩IC均值：",
        "",
        to_markdown(ic_mean, 4),
        "",
        "## 组合表现",
        "",
        f"剔除月末涨停后买入得分前{TOP_FRAC:.0%}等权，持有一个月，卖出按月末收盘价，扣费后与中证800全收益指数比较；"
        f"年化按每年{PERIODS}期，信息比率和夏普比率乘√{PERIODS}。多空为前{TOP_FRAC:.0%}减后{TOP_FRAC:.0%}的月度收益，不扣费，"
        f"只作诊断，Newey-West滞后{NW_LAGS_M}阶。成本加倍为佣金和冲击成本单边{2 * COMMISSION:.2%}，"
        f"印花税{2 * STAMP_BEFORE:.2%}和{2 * STAMP_AFTER:.2%}。",
        "",
        to_markdown(pv, 2),
        "",
        "### 每月调仓与季度建仓并排",
        "",
        f"季度建仓取`results/infoset/performance.csv`的主口径，建仓日{q_dates.min():%Y-%m}至{q_dates.max():%Y-%m}、"
        f"持有一个季度；每月调仓的建仓月{oos.min():%Y-%m}至{oos.max():%Y-%m}、持有一个月。每期换手率口径不同（一个月和一个季度），"
        "另列年化单边换手率，即每期换手率乘每年期数。",
        "",
        to_markdown(sv, 2),
        "",
        "Ridge主口径月末应卖出但停牌或跌停的持仓（回测仍按收盘价卖出，表现可能被高估）：",
        "",
        to_markdown(stuck, 2),
        "",
        "## 选中的超参数",
        "",
        f"前{N_INIT}个月内滚动验证，依次用前{MIN_TRAIN}至{N_INIT - 1}个月训练、预测下一个月，"
        f"取{N_INIT - MIN_TRAIN}次验证秩IC平均最高的一组，之后每月重训沿用。三类信息集各自选出自己的一组。",
        "",
        *picked_tables,
        "## ADR没有写到、由本次运行拍板的细节",
        "",
        f"- 共同有效样本沿用实验四的定义，要求{len(FACTORS)}个传统因子都不缺失，因此比实验二的共同有效样本（只要求in_common）"
        f"少{dropped}个股票月份；这样三类信息集和实验四一样用同一批股票。",
        "- 预测得分只用于排序；标签是下月收益在共同有效样本中的排名百分位，秩IC和组合都用原始的下月收益。",
        "- 每月重训时，训练集是预测当月之前的全部月份：上一个月的下月收益到当月月末收盘已经实现，"
        "预测当月本身的下月收益尚未实现，不放进训练。",
        f"- 调参的{N_INIT - MIN_TRAIN}次验证与实验四一样，各次验证用各自的扩展窗口重新训练，而不是固定一个训练段。",
        "- 组合表现另报成本加倍：ADR列出实验六不做的稳健性检验是时点变体、分歧度量和子样本，没有列成本加倍；"
        "成本加倍只是对同一组持仓重新计费，不重新训练，而每月调仓的换手率更高，成本的影响值得看。",
        f"- 首个样本外月（{oos.min():%Y-%m}）从空仓建仓，换手率按100%计，与实验四相同。",
        "- 等权打分的方向按训练期各月秩IC（下月收益）平均值的正负决定，每月重训时重新判断。",
        "- 安慰剂与实验四同样只打乱分歧、和真实的Ridge评分信息集比较，打乱顺序按月末先后、同一个随机数生成器连续抽取，"
        "因此与实验四的具体打乱结果不同，但打乱方式和随机种子相同。",
        "- 卖不出的持仓按每个月末统计，“卖不出权重月均”是各月卖不出权重的平均。",
        "- p值同时给正态近似和自由度为期数减1的t分布，与实验四一致。",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
