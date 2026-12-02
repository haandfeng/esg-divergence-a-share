"""看过结果后加做：评级分歧和ESG评分水平的变化，规则见docs/adr/0019-rating-changes.md。

1. agency_pct.agency_percentiles：主口径时点评级在共同有效样本内的各家百分位；
2. agency_pct.rating_changes：月末t与t−12比较，只用两个时点都有评级的机构，至少3家；
3. 单因子检验（signal_checks.ic_checks）：分歧变化和评分变化中性值的月度秩IC，两者一族做Romano–Wolf校正；五分组；
4. 季度单信号组合（signal_checks.portfolio_checks）：分歧缩小最多组、评分提高最多组，每种加权方式两者一族。

输出：results/rating_changes/下的CSV和summary.md
运行：uv run python code/run_rating_changes.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd

import run_single_signal as ss
from agency_pct import agency_percentiles, rating_changes
from common import PROCESSED, ROOT
from run_factor_tests import to_markdown
from signal_checks import ic_checks, portfolio_checks, prepare

OUT_DIR = ROOT / "results" / "rating_changes"
START, EVAL_FROM = "2020-01", "2021-01"
LAG = 12
NAMES = {"d_div_neu": "评级分歧的变化", "d_level_neu": "ESG评分水平的变化"}
SPECS = {"分歧缩小最多组": ("d_div_neu", "lowest", "positive", "评级分歧的变化"),
         "评分提高最多组": ("d_level_neu", "highest", "negative", "ESG评分水平的变化")}


def build() -> pd.DataFrame:
    pit = pd.read_parquet(PROCESSED / "ratings_pit.parquet")
    pit = pit[pit["variant"] == "main"]
    m = pd.read_parquet(PROCESSED / "esg_measures.parquet", columns=["month_end", "code", "in_common"])
    pct = agency_percentiles(pit, m[m["in_common"]])
    return rating_changes(pct, lag_months=LAG)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = prepare(build(), ["d_div", "d_level", "n_both"], start=START).drop(columns="n_both_neu")
    sizes = df.groupby(df["month_end"].dt.year).agg(股票月份=("code", "size"), 平均机构数=("n_both", "mean"))
    per = df.groupby("month_end").size()
    sizes["每月最少"] = per.groupby(per.index.year).min()
    sizes["每月最多"] = per.groupby(per.index.year).max()
    sizes = sizes.rename_axis("年份").reset_index()
    corr = pd.DataFrame([{"比较": n, "截面秩相关月度平均": float(pd.Series(
        [g[a].corr(g[b], method="spearman") for _, g in df.groupby("month_end")]).mean())}
        for a, b, n in [("d_div", "div_sd", "分歧变化与当期评级分歧"), ("d_level", "esg_level", "评分变化与当期ESG评分水平"),
                        ("d_div", "d_level", "分歧变化与评分变化")]])
    ic, quint = ic_checks(df, NAMES, list(NAMES))

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    monthly, calendar = ss.stock_monthly_returns(df["code"].unique())
    perf, diffs, dirs = portfolio_checks(df, SPECS, [list(SPECS)], monthly, calendar, bench_m, start=START,
                                         eval_from=EVAL_FROM)
    for t, f in [(ic, "ic.csv"), (quint, "quintiles.csv"), (corr, "correlations.csv"), (sizes, "sample_sizes.csv"),
                 (perf, "portfolio_performance.csv"), (diffs, "portfolio_vs_pool.csv"), (dirs, "directions.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(df, ic, quint, corr, sizes, perf, diffs, dirs)
    print(f"结果写到{OUT_DIR}")


def verdicts(ic: pd.DataFrame) -> list[str]:
    out = []
    for r in ic.itertuples():
        if r.RW_p值 <= 0.05:
            out.append(f"补充分析显示，{r.信号}与之后收益显著{'正' if r.IC均值 > 0 else '负'}相关（校正后p值{r.RW_p值:.3f}）。")
        else:
            out.append(f"补充分析没有发现{r.信号}与之后收益显著相关（校正后p值{r.RW_p值:.3f}）。")
    return out


def write_summary(df, ic, quint, corr, sizes, perf, diffs, dirs):
    months = df["month_end"].dt.to_period("M")
    dv = diffs.copy()
    dv["每期收益差均值(%)"] = dv.pop("每期收益差均值") * 100
    dv = dv[["族", "组合", "期数", "每期收益差均值(%)", "为正期数", "NW滞后阶数", "NW_t值", "单独p值", "RW_p值"]].rename(
        columns={"族": "加权方式"})
    pct = ["年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"]
    pv = perf[["加权方式", "组合", "期数", *pct]].copy()
    for c in pct:
        pv[c] = pv[c] * 100
    pv = pv.rename(columns={c: f"{c}(%)" for c in pct})
    lines = [
        "# 评级分歧和ESG评分水平的变化",
        "",
        "由`code/run_rating_changes.py`生成，做法见`docs/adr/0019-rating-changes.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”。",
        "",
        f"变化与{LAG}个月前比较，只用两个时点都有评级的机构。变化样本：{months.min()}至{months.max()}共"
        f"{months.nunique()}个月末，{len(df)}个股票月份。",
        "",
        to_markdown(sizes, 2),
        "",
        to_markdown(corr, 3),
        "",
        "## 单因子检验：行业规模中性值与下月收益的月度秩IC",
        "",
        "NW滞后3阶，两个信号一族做Romano–Wolf校正。",
        "",
        to_markdown(ic, 4),
        "",
        to_markdown(quint, 3),
        "",
        "按ADR 0019的判断：",
        "",
        *[f"- {v}" for v in verdicts(ic)],
        "",
        "## 季度单信号组合",
        "",
        "扣费后每期收益减同样加权的股票池（变化样本中剔除月末涨停的股票），每种加权方式下两个组合为一族做Romano–Wolf校正。",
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
