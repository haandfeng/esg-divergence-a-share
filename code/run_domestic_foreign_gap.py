"""看过结果后加做：国内机构与国外机构的评级差，规则见docs/adr/0018-domestic-foreign-gap.md。

1. agency_pct.agency_percentiles：主口径时点评级（ratings_pit.parquet的main）在共同有效样本内的各家百分位；
   核对各家均值等于esg_measures的esg_level；
2. agency_pct.domestic_foreign_gap：国内四家均值减国外两家均值，两组都至少一家；
3. 主检验：1、4、7、10月末评级差中性值与ret_3m的截面秩IC，NW滞后按ADR 0007的公式；
4. 辅助：月度秩IC和五分组高减低（signal_checks.ic_checks）；
5. 季度单信号组合（signal_checks.portfolio_checks）：默认买评级差最高的20%，平均秩IC为负时翻转，等权和按市值加权一族。

输出：results/domestic_foreign_gap/下的CSV和summary.md
运行：uv run python code/run_domestic_foreign_gap.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd
from scipy.stats import norm, t as t_dist

import run_single_signal as ss
from agency_pct import agency_percentiles, domestic_foreign_gap
from common import PROCESSED, ROOT
from esg_signals import quarterly_nw_lags, rebalance_months
from factor_tests import monthly_ic, nw_mean_t
from run_factor_tests import to_markdown
from signal_checks import WEIGHTINGS, ic_checks, portfolio_checks, prepare
from single_signal import TOP_FRAC

OUT_DIR = ROOT / "results" / "domestic_foreign_gap"
START, EVAL_FROM = "2019-01", "2021-01"
PORT = "评级差最高组"
ALPHA = 0.05   # 主检验双侧显著水平（ADR 0018）


def build() -> tuple[pd.DataFrame, float]:
    pit = pd.read_parquet(PROCESSED / "ratings_pit.parquet")
    pit = pit[pit["variant"] == "main"]
    m = pd.read_parquet(PROCESSED / "esg_measures.parquet", columns=["month_end", "code", "in_common", "esg_level"])
    common = m[m["in_common"]]
    pct = agency_percentiles(pit, common)
    lvl = pct.groupby(["month_end", "code"])["pct"].mean().rename("lv").reset_index().merge(common)
    gap_check = float((lvl["lv"] - lvl["esg_level"]).abs().max())
    if gap_check > 1e-12:
        raise ValueError(f"各家百分位均值与esg_level不一致，最大差{gap_check}")
    return domestic_foreign_gap(pct), gap_check


def main_test(df: pd.DataFrame) -> dict:
    q = df[rebalance_months(df["month_end"])]
    p = q["month_end"].dt.to_period("M")
    q = q[p <= pd.Period("2025-10", "M")]
    ic = monthly_ic(q, "gap_neu", "ret_3m").dropna()
    lags = quarterly_nw_lags(len(ic))
    mean, t = nw_mean_t(ic, lags)
    return {"建仓次数": len(ic), "首次": f"{ic.index.min():%Y-%m}", "末次": f"{ic.index.max():%Y-%m}", "NW滞后阶数": lags,
            "秩IC均值": mean, "NW_t值": t, "p值_正态": float(2 * norm.sf(abs(t))),
            "p值_t分布": float(2 * t_dist.sf(abs(t), len(ic) - 1)), "秩IC为正次数": int((ic > 0).sum())}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gap, check = build()
    df = prepare(gap, ["gap", "n_domestic", "n_foreign"], start=START)
    df = df.drop(columns=["n_domestic_neu", "n_foreign_neu"])
    sizes = df.groupby("month_end").agg(只数=("code", "size"), 国外平均家数=("n_foreign", "mean"))
    q_sizes = sizes[rebalance_months(pd.Series(sizes.index, index=sizes.index))]
    corr = pd.DataFrame([{"变量": n, "与评级差的截面秩相关": float(pd.Series(
        [g["gap"].corr(g[c], method="spearman") for _, g in df.groupby("month_end")]).mean())}
        for c, n in [("div_sd", "主口径评级分歧"), ("esg_level", "ESG评分水平")]])
    main_row = pd.DataFrame([main_test(df)])
    ic, quint = ic_checks(df, {"gap_neu": "国内外评级差"}, family=[])

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    monthly, calendar = ss.stock_monthly_returns(df["code"].unique())
    specs = {PORT: ("gap_neu", "highest", "negative", "国内外评级差")}
    perf, diffs, dirs = portfolio_checks(df, specs, [], monthly, calendar, bench_m, start=START, eval_from=EVAL_FROM)
    # 两种加权方式的同一组合一族做Romano–Wolf校正（ADR 0018）
    diffs = family_across_weightings(df, specs, monthly, calendar, bench_m, diffs)
    q_sizes = q_sizes.rename_axis("建仓日").reset_index().assign(建仓日=lambda d: d["建仓日"].dt.strftime("%Y-%m"))
    for tab, f in [(main_row, "main_test.csv"), (ic, "ic_monthly.csv"), (quint, "quintiles.csv"), (corr, "correlations.csv"),
                   (q_sizes, "sample_sizes.csv"), (perf, "portfolio_performance.csv"), (diffs, "portfolio_vs_pool.csv"),
                   (dirs, "directions.csv")]:
        tab.to_csv(OUT_DIR / f, index=False)
    write_summary(df, check, main_row, ic, quint, corr, q_sizes, perf, diffs, dirs)
    print(f"结果写到{OUT_DIR}")


def family_across_weightings(df, specs, monthly, calendar, bench_m, diffs):
    """把等权和按市值加权的同一组合放在一族里重新做Romano–Wolf校正。"""
    from esg_signals import romano_wolf
    from single_signal import pool_weights, signal_weights
    sig, rule, flip_if, _ = specs[PORT]
    k, _, evals, dates, lags, bench, flips, _ = ss.freq_setup(df, "季度", monthly, calendar, bench_m,
                                                              signals={sig: flip_if}, start=START, eval_from=EVAL_FROM)
    series = {}
    for w, wname in WEIGHTINGS.items():
        pool = ss.run_weights(pool_weights(evals, weighting=w), evals)["port"].set_index("month_end")["net"]
        port = ss.run_weights(signal_weights(evals, sig, rule, flips[sig], weighting=w), evals)["port"]
        series[wname] = port.set_index("month_end")["net"] - pool
    rw = romano_wolf(pd.DataFrame(series), lags=lags, reps=ss.RW_REPS, seed=ss.RW_SEED).set_index("序列")
    return diffs.assign(RW_p值=diffs["族"].map(rw["RW_p值"]))


def write_summary(df, check, main_row, ic, quint, corr, q_sizes, perf, diffs, dirs):
    months = df["month_end"].dt.to_period("M")
    r = main_row.iloc[0]
    dv = diffs.copy()
    dv["每期收益差均值(%)"] = dv.pop("每期收益差均值") * 100
    dv = dv[["族", "组合", "期数", "每期收益差均值(%)", "为正期数", "NW滞后阶数", "NW_t值", "单独p值", "RW_p值"]].rename(
        columns={"族": "加权方式"})
    pct = ["年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"]
    pv = perf[["加权方式", "组合", "期数", *pct]].copy()
    for c in pct:
        pv[c] = pv[c] * 100
    pv = pv.rename(columns={c: f"{c}(%)" for c in pct})
    if r["p值_t分布"] <= ALPHA:
        verdict = f"补充分析显示，评级差与之后三个月收益显著{'正' if r['秩IC均值'] > 0 else '负'}相关"
    else:
        verdict = "补充分析没有发现评级差与之后收益显著相关"
    lines = [
        "# 国内机构与国外机构的评级差",
        "",
        "由`code/run_domestic_foreign_gap.py`生成，做法见`docs/adr/0018-domestic-foreign-gap.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”。",
        "",
        f"评级差样本：{months.min()}至{months.max()}共{months.nunique()}个月末，{len(df)}个股票月份。"
        f"各家百分位的均值与主口径ESG评分水平的最大差{check:.1e}。",
        "",
        "## 主检验",
        "",
        f"建仓日评级差中性值与之后三个月收益的截面秩IC，NW滞后阶数按ADR 0007的公式，双侧{ALPHA:.0%}，按自由度为期数减1的t分布的p值判断。",
        "",
        to_markdown(main_row, 4),
        "",
        f"按ADR 0018的规则：{verdict}。",
        "",
        "## 辅助：月度秩IC和五分组",
        "",
        to_markdown(ic.drop(columns="RW_p值"), 4),
        "",
        to_markdown(quint, 3),
        "",
        "## 描述",
        "",
        to_markdown(corr, 3),
        "",
        "每个建仓日评级差样本的只数和国外机构平均家数：",
        "",
        to_markdown(q_sizes, 2),
        "",
        "## 季度单信号组合",
        "",
        f"默认买评级差中性值最高的{TOP_FRAC:.0%}，平均秩IC为负时翻转；扣费后每期收益减同样加权的股票池，两种加权方式为一族做Romano–Wolf校正。",
        "",
        to_markdown(dv, 4),
        "",
        to_markdown(pv, 2),
        "",
        to_markdown(dirs, 4),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
