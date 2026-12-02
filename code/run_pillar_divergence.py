"""看过结果后加做：华证、Wind、彭博三家的E、S、G分项分歧，规则见docs/adr/0016-pillar-divergence.md。

1. pillar.load_pillar_ratings读三家的分项和综合得分，按build_ratings主口径的可得日每月取最新一期，只留当月研究样本；
2. pillar.pillar_measures在分项样本（主口径共同有效样本中三家四个得分都有的股票）内算E、S、G和三家综合分歧；
3. 单因子检验（signal_checks.ic_checks）：中性值的月度秩IC，E、S、G一族做Romano–Wolf校正，五分组高减低；
   三家综合分歧和六家主口径（div_sd在分项样本内中性化）单独报告；
4. 季度单信号组合（signal_checks.portfolio_checks）：每个分歧的最低组，等权和按市值加权，与同样加权的股票池比较。

输出：results/pillar_divergence/下的CSV和summary.md
运行：uv run python code/run_pillar_divergence.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd

import run_hz_ifind as hzi
import run_single_signal as ss
from build_ratings import latest_available
from common import PROCESSED, ROOT
from factor_tests import neutralize
from pillar import PILLAR_NAMES, PILLARS, load_pillar_ratings, pillar_measures
from run_factor_tests import to_markdown
from signal_checks import ic_checks, portfolio_checks, prepare

OUT_DIR = ROOT / "results" / "pillar_divergence"
START = "2022-01"   # Wind从2022年1月末起用
DIVS = [f"div_{p}" for p in PILLARS]
NAMES = {f"div_{p}_neu": f"{PILLAR_NAMES[p]}分项分歧" for p in "ESG"} | {
    "div_C_neu": "三家综合分歧", "div_sd_p_neu": "六家主口径评级分歧"}
FAMILY = ["div_E_neu", "div_S_neu", "div_G_neu"]


def build() -> pd.DataFrame:
    panel = hzi.load_panel()
    months = sorted(panel["month"].unique())
    pits = {}
    for p, r in load_pillar_ratings().items():
        pit = latest_available(r, months, "main").merge(panel[["month", "code", "sample"]], on=["month", "code"])
        pits[p] = pit[pit["sample"]]
    m = pd.read_parquet(PROCESSED / "esg_measures.parquet", columns=["month_end", "code", "in_common"])
    m = m[m["in_common"]].copy()
    m["month"] = m["month_end"].dt.to_period("M")
    out = pillar_measures(pits, m[["month", "code"]])
    out = out.merge(m[["month", "code", "month_end"]], on=["month", "code"])
    out = out[out["in_pillar"] & (out["month"] >= pd.Period(START, "M"))]
    return out[["month_end", "code", *DIVS]].reset_index(drop=True)


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    cols = [*DIVS, "div_sd"]
    monthly = [g[cols].corr(method="spearman") for _, g in df.groupby("month_end")]
    avg = sum(monthly) / len(monthly)
    labels = [NAMES[f"{c}_neu"] for c in DIVS] + ["六家主口径评级分歧"]
    avg.index = avg.columns = labels
    return avg.rename_axis("").reset_index()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = prepare(build(), DIVS, start=START)
    df["div_sd_p_neu"] = neutralize(df, "div_sd")
    sizes = df.groupby("month_end").size()
    size_tab = sizes.groupby(sizes.index.year).agg(["min", "max", "mean"]).rename(
        columns={"min": "每月最少", "max": "每月最多", "mean": "平均"}).rename_axis("年份").reset_index()
    corr = correlations(df)
    ic, quint = ic_checks(df, NAMES, FAMILY)

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    monthly, calendar = ss.stock_monthly_returns(df["code"].unique())
    specs = {f"{PILLAR_NAMES[p]}分歧最低组": (f"div_{p}_neu", "lowest", "positive", NAMES[f"div_{p}_neu"])
             for p in PILLARS}
    family = [f"{PILLAR_NAMES[p]}分歧最低组" for p in "ESG"]
    perf, diffs, dirs = portfolio_checks(df, specs, [family], monthly, calendar, bench_m, start=START,
                                         eval_from=START)
    for t, f in [(ic, "ic.csv"), (quint, "quintiles.csv"), (corr, "correlations.csv"), (size_tab, "sample_sizes.csv"),
                 (perf, "portfolio_performance.csv"), (diffs, "portfolio_vs_pool.csv"), (dirs, "directions.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(df, ic, quint, corr, size_tab, perf, diffs, dirs)
    print(f"结果写到{OUT_DIR}")


def write_summary(df, ic, quint, corr, size_tab, perf, diffs, dirs):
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
    fam = "、".join(NAMES[c] for c in FAMILY)
    lines = [
        "# 华证、Wind、彭博三家的E、S、G分项分歧",
        "",
        "由`code/run_pillar_divergence.py`生成，做法见`docs/adr/0016-pillar-divergence.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”。",
        "",
        f"分项样本：{months.min()}至{months.max()}共{months.nunique()}个月末，{len(df)}个股票月份。",
        "",
        to_markdown(size_tab, 1),
        "",
        "## 分歧之间的截面秩相关（原始值，月度平均）",
        "",
        to_markdown(corr, 3),
        "",
        "## 单因子检验：行业规模中性值与下月收益的月度秩IC",
        "",
        f"NW滞后3阶；RW_p值为{fam}一族的Romano–Wolf校正，其余单独报告。",
        "",
        to_markdown(ic, 4),
        "",
        "五分组（相对当月样本平均的下月收益）：",
        "",
        to_markdown(quint, 3),
        "",
        "## 季度单信号组合",
        "",
        "每个分歧的最低组，扣费后每期收益减同样加权的股票池（分项样本中剔除月末涨停的股票），"
        f"每种加权方式下{'、'.join(c.removesuffix('_neu').replace('div_', '') for c in FAMILY)}三个分项的组合为一族做Romano–Wolf校正。",
        "",
        to_markdown(dv, 4),
        "",
        to_markdown(pv, 2),
        "",
        "方向规则（平均秩IC为正时翻转为买分歧最高的一端）：",
        "",
        to_markdown(dirs, 4),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
