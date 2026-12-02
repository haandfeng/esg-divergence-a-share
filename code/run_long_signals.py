"""补充样本（任务35）：在2015年起的样本上重算实验一至三和第二轮季度单信号组合，规则见
docs/adr/0014-supplementary-sample-from-2015.md。这是看过结果后加做的，结论写成“补充分析显示”。

数据：build_daily.py、build_panel.py、build_ratings.py加--long生成的一组文件（文件名加_long）。
1. 实验一至三：run_esg_signals.analyze的全部内容（主口径，三种分歧度量和它们的Romano–Wolf校正），
   分“2015至2020年”和“2021年起”两段分别计算，不合起来报告。
2. 核对：2019年起各信号（原始值和行业规模中性值）的月度秩IC与主样本（esg_measures.parquet、
   monthly_panel.parquet）逐月比较，报告最大绝对差。
3. 第二轮季度组合：等权和按市值加权两种加权方式下三个单信号组合相对同样加权的股票池，每种加权方式一族做
   Romano–Wolf校正（与run_hz_ifind.py相同的流程）。方向规则的平均秩IC从2015年1月起累计；评估分两段：
   2016年1月至2020年10月建仓，2021年1月至2025年10月建仓。

输出：results/long_signals/下的CSV和summary.md，各段实验一至三的完整表在子目录里
运行：uv run python code/run_long_signals.py（先运行三个加工脚本的--long）
"""
import pandas as pd

import run_esg_signals as exp2
import run_single_signal as ss
from build_ratings import AGENCY_NAMES
from common import PROCESSED, ROOT
from factor_tests import monthly_ic
from long_sample import LONG_FIRST, MAIN_FIRST
from run_factor_tests import to_markdown
from single_signal import pool_weights, signal_weights

OUT_DIR = ROOT / "results" / "long_signals"
PANEL = "monthly_panel_long.parquet"
SEGMENTS = {"2015至2020年": ("2015-01", "2020-12", "2015_2020"), "2021年起": ("2021-01", "2025-12", "from2021")}
PORT_SEGMENTS = {"2016年1月至2020年10月": ("2016-01", "2020-10"), "2021年1月至2025年10月": ("2021-01", None)}
WEIGHTINGS = {"equal": "等权", "mcap": "按市值加权"}
FREQ = "季度"


def agency_starts(pit: pd.DataFrame, before: pd.Period = MAIN_FIRST) -> str:
    """主口径时点评级里，before以前就有评级的机构和各自第一次有评级的月份，写成一句话。"""
    first = pit[pit["variant"] == "main"].groupby("agency")["month_end"].min().dt.to_period("M")
    first = first[first < before].sort_values(kind="stable")
    parts = [f"{AGENCY_NAMES[a]}从{p.year}年{p.month}月末起" for a, p in first.items()]
    return f"{before.year}年以前有评级的机构：" + "，".join(parts) + "。"


def between(df: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    p = df["month_end"].dt.to_period("M")
    return df[(p >= pd.Period(first, "M")) & (p <= pd.Period(last, "M"))].reset_index(drop=True)


def ic_check(long_df: pd.DataFrame) -> pd.DataFrame:
    """2019年起各信号的月度秩IC，补充样本与主样本逐月比较。"""
    main = exp2.load()
    long19 = long_df[long_df["month_end"].dt.to_period("M") >= MAIN_FIRST]
    rows = []
    for s in exp2.SIGNALS:
        for v in exp2.VERSIONS:
            a, b = monthly_ic(long19, s + v), monthly_ic(main, s + v)
            gap = (a - b.reindex(a.index)).abs()
            rows.append({"信号": exp2.label(s + v), "月数_补充样本": len(a), "月数_主样本": len(b),
                         "最大绝对差": float(gap.max()), "缺月": int(gap.isna().sum())})
    return pd.DataFrame(rows)


def coverage(measures: pd.DataFrame) -> pd.DataFrame:
    """每年研究样本和共同有效样本每月的只数，以及共同有效样本里每只股票平均有几家机构。"""
    rows = []
    for y, g in measures.groupby(measures["month_end"].dt.year):
        pool = g.groupby("month_end").size()
        common = g[g["in_common"]]
        n = common.groupby("month_end").size()
        rows.append({"年份": y, "研究样本每月最少": int(pool.min()), "研究样本每月最多": int(pool.max()),
                     "共同有效样本每月最少": int(n.min()), "共同有效样本每月最多": int(n.max()),
                     "平均机构数": float(common["n_agencies"].mean())})
    return pd.DataFrame(rows)


def seg_rows(t: dict, name: str, df: pd.DataFrame) -> tuple[list[dict], dict]:
    """一段的实验二中性值秩IC（含校正）、实验一的衰减和实验三的要点。"""
    ic = t["exp2_ic_monthly"].set_index("信号")
    rw = t["exp2_romano_wolf"]
    rw = rw[(rw["统计量"] == "秩IC") & (rw["版本"] == "行业规模中性")].set_index("序列")
    rows = []
    for s in exp2.SIGNALS:
        lab = exp2.label(f"{s}_neu")
        rows.append({"时段": name, "信号": exp2.NAMES[s], "月数": int(ic.loc[lab, "月数"]) if "月数" in ic else None,
                     "IC均值": ic.loc[lab, "IC均值"], "NW_t值": ic.loc[lab, "NW_t值"],
                     "RW_p值": rw.loc[exp2.NAMES[s], "RW_p值"] if s in exp2.DIVS else float("nan")})
    return rows, exp2.robustness_row(name, df, t)


def portfolio_rows(df, monthly, calendar, bench_m, seg, first, last):
    k, _, evals, dates, lags, bench, flips, dir_tab = ss.freq_setup(
        df, FREQ, monthly, calendar, bench_m, start=str(LONG_FIRST), eval_from=first, eval_to=last)
    perf, diffs = [], []
    for w, wname in WEIGHTINGS.items():
        runs = {"股票池": ss.run_weights(pool_weights(evals, weighting=w), evals)}
        for pname, (sig, rule, _) in ss.PORTFOLIOS.items():
            runs[pname] = ss.run_weights(signal_weights(evals, sig, rule, flips[sig], weighting=w), evals)
        nets = {n: r["port"].set_index("month_end")["net"] for n, r in runs.items()}
        for n, r in runs.items():
            if not r["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
                raise ValueError(f"{seg}{wname}{n}的建仓日与评估期不一致")
            perf.append({"时段": seg, "加权方式": wname, "组合": n, **ss.perf_row(r["port"], nets["股票池"], bench, k)})
        fam = ss.diff_rows({n: nets[n] for n in ss.PORTFOLIOS}, nets["股票池"], FREQ, lags, wname)
        diffs.append(fam.assign(时段=seg))
    return perf, diffs, dir_tab.assign(时段=seg)


def main_portfolios() -> pd.DataFrame:
    """已提交的主样本第二轮季度结果（results/single_signal/weighting/vs_pool.csv），等权和按市值加权。"""
    old = pd.read_csv(ss.WEIGHT_DIR / "vs_pool.csv")
    old = old[(old["频率"] == FREQ) & (old["成本"] == "主口径") & old["族"].isin(WEIGHTINGS.values())]
    return old.assign(时段="主样本（方向从2019年起）")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    measures = pd.read_parquet(PROCESSED / "esg_measures_long.parquet")
    cov = coverage(measures)

    df = exp2.load(measures=measures, panel_file=PANEL)
    print("核对2019年起的秩IC", flush=True)
    check = ic_check(df)
    if check["最大绝对差"].max() > 1e-9 or check["缺月"].sum():
        raise ValueError(f"2019年起的秩IC与主样本不一致：\n{check}")

    ic_rows, summary_rows = [], []
    for name, (first, last, key) in SEGMENTS.items():
        print(f"实验一至三：{name}", flush=True)
        d = between(df, first, last)
        t = exp2.analyze(d)
        (OUT_DIR / key).mkdir(exist_ok=True)
        for tname, table in t.items():
            table.to_csv(OUT_DIR / key / f"{tname}.csv", index=False)
        a, b = seg_rows(t, name, d)
        ic_rows += a
        summary_rows.append(b)
    ic_tab, seg_tab = pd.DataFrame(ic_rows), pd.DataFrame(summary_rows)
    main_row = pd.read_csv(exp2.OUT_DIR / "robustness.csv")
    main_row = main_row[main_row["口径"] == exp2.VARIANTS["main"][2]].assign(口径="主样本2019至2025年")
    seg_tab = pd.concat([seg_tab, main_row[seg_tab.columns]], ignore_index=True)

    print("第二轮季度组合", flush=True)
    dfc = ss.load_common(measures, panel_file=PANEL, start=str(LONG_FIRST))
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly_long.parquet").set_index("month_end")["bench_ret_next"]
    monthly, calendar = ss.stock_monthly_returns(dfc["code"].unique(), suffix="_long")
    perf, diffs, dirs = [], [], []
    for seg, (first, last) in PORT_SEGMENTS.items():
        p, d, dt = portfolio_rows(dfc, monthly, calendar, bench_m, seg, first, last)
        perf += p
        diffs += d
        dirs.append(dt)
    perf, diffs, dirs = pd.DataFrame(perf), pd.concat(diffs, ignore_index=True), pd.concat(dirs, ignore_index=True)

    for t, f in [(cov, "coverage.csv"), (check, "ic_check_2019.csv"), (ic_tab, "exp2_ic_neutral.csv"),
                 (seg_tab, "segments.csv"), (perf, "portfolio_performance.csv"), (diffs, "portfolio_vs_pool.csv"),
                 (dirs, "directions.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    pit = pd.read_parquet(PROCESSED / "ratings_pit_long.parquet", columns=["variant", "agency", "month_end"])
    write_summary(cov, check, ic_tab, seg_tab, perf, diffs, dirs, agency_starts(pit))
    print(f"结果写到{OUT_DIR}")


def write_summary(cov, check, ic_tab, seg_tab, perf, diffs, dirs, agencies):
    old = main_portfolios()
    cols = ["时段", "族", "组合", "期数", "每期收益差均值", "为正期数", "NW_t值", "单独p值", "RW_p值"]
    dv = pd.concat([diffs[cols], old[cols]], ignore_index=True).rename(columns={"族": "加权方式"})
    dv["每期收益差均值(%)"] = dv.pop("每期收益差均值") * 100
    pct = ["年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"]
    pv = perf[["时段", "加权方式", "组合", "期数", *pct]].copy()
    for c in pct:
        pv[c] = pv[c] * 100
    pv = pv.rename(columns={c: f"{c}(%)" for c in pct})
    flips = dirs.groupby("时段").agg(
        建仓次数=("建仓日", "size"),
        分歧买高的次数=("评级分歧方向", lambda s: int((s == "买高").sum())),
        评分买低的次数=("ESG评分水平方向", lambda s: int((s == "买低").sum())))
    lines = [
        "# 补充样本：实验一至三和季度单信号组合",
        "",
        "由`code/run_long_signals.py`生成，做法见`docs/adr/0014-supplementary-sample-from-2015.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”。2015至2020年的评级很可能是回算的，两段分开报告，不合起来作证据。",
        "",
        "## 样本",
        "",
        f"{agencies}平均机构数为共同有效样本里每只股票有评级的机构数。",
        "",
        to_markdown(cov, 2),
        "",
        "## 核对",
        "",
        f"2019年起各信号的月度秩IC与主样本逐月比较，最大绝对差{check['最大绝对差'].max():.2e}，缺月{int(check['缺月'].sum())}个。",
        "",
        "## 实验二：行业规模中性值的月度秩IC",
        "",
        "下月收益的月度秩IC，NW滞后3阶；RW_p值为同一段内三种分歧度量的Romano–Wolf校正，ESG评分水平不参与校正。",
        "",
        to_markdown(ic_tab, 4),
        "",
        "## 各段要点和主样本对照",
        "",
        "评分、分歧中性IC和t值同上表；实验三之差为低分歧一半与高分歧一半ESG评分高减低之差（月均，%），"
        "交互项t为Fama-MacBeth里评分乘分歧的t值；衰减比为第2、3个月秩IC平均绝对值与第1个月之比。"
        "最后一行取自`results/esg_signals/robustness.csv`的主口径。",
        "",
        to_markdown(seg_tab, 4),
        "",
        "各段实验一至三的完整表在`2015_2020/`和`from2021/`子目录，表名同`results/esg_signals/main/`。",
        "",
        "## 第二轮季度组合",
        "",
        "三个单信号组合扣费后每季收益减同样加权的股票池，NW t值，每种加权方式、每个时段的三个组合为一族做Romano–Wolf校正。"
        "方向规则的平均秩IC从2015年1月起累计，2015年的4次建仓只用来积累方向。"
        "“主样本”几行取自`results/single_signal/weighting/vs_pool.csv`，方向从2019年起累计，评估期与第二段相同。",
        "",
        to_markdown(dv, 4),
        "",
        "方向规则在各段选出的方向（季度、主口径评级分歧和ESG评分水平）：",
        "",
        to_markdown(flips.reset_index(), 0),
        "",
        "扣费后绩效：",
        "",
        to_markdown(pv, 2),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
