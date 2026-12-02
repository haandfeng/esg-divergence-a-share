"""看过结果后加做：机构组合加入中诚信、秩鼎、同花顺的九家变体，规则见docs/adr/0013-nine-agency-variant.md。

- 六家：ADR 0006主口径，用同一段代码重算核对；九家：六家加ifind.load_extra_agency读的三家，
  三家按ifind.extra_available起用、ifind.latest_by_available取每月最新可得的一期，其余规则不变。
- 重算的内容与run_hz_ifind.py相同：实验二、实验四主检验（不做安慰剂）、第二轮季度等权和按市值加权两族组合；
  实验二另报从第一家新机构起用的月份起的子样本，那之前九家与六家的度量完全相同。

输出：results/extra_agencies/下的CSV和summary.md
运行：uv run python code/run_extra_agencies.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd

import run_esg_signals as exp2
import run_single_signal as ss
from build_ratings import AGENCY_NAMES, compute_measures, latest_available, load_ratings
from common import PROCESSED, ROOT
from ifind import EXTRA_FIRST, EXTRA_NAMES, latest_by_available, load_extra_agency
from run_factor_tests import to_markdown
from run_hz_ifind import exp2_rows, exp4_row, load_panel, main_check, portfolio_rows
from run_infoset import fmt_p

OUT_DIR = ROOT / "results" / "extra_agencies"
CONFIGS = {"six": "六家（主口径）", "nine": "九家"}


def build(extra: pd.DataFrame | None, panel: pd.DataFrame, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """六家按build_ratings主口径取每月可得评级，extra给出时再并入三家，之后只留当月成分股，在共同有效样本内算度量。"""
    months = sorted(panel["month"].unique())
    pit = latest_available(base, months, "main")
    if extra is not None:
        pit = pd.concat([pit, latest_by_available(extra, months)], ignore_index=True)
    pit = pit.merge(panel[["month", "code", "sample"]], on=["month", "code"])
    pool = panel[panel["sample"]].reset_index(drop=True)
    m = compute_measures(pit.drop(columns="sample"), pool)
    month_end = panel.drop_duplicates("month").set_index("month")["month_end"]
    m.insert(0, "month_end", m["month"].map(month_end))
    return m.drop(columns="month"), pit


def agency_coverage(pit: pd.DataFrame, measures: pd.DataFrame) -> pd.DataFrame:
    """九家口径下每年1月和7月末，各机构在共同有效样本里有评级的只数，以及共同有效样本的只数。"""
    common = measures[measures["in_common"]][["month_end", "code"]]
    common["month"] = common["month_end"].dt.to_period("M")
    p = pit.merge(common, on=["month", "code"])
    p = p[p["month"].dt.month.isin([1, 7])]
    tab = p.groupby(["month", "agency"]).size().unstack(fill_value=0)
    names = AGENCY_NAMES | EXTRA_NAMES
    tab = tab.reindex(columns=[a for a in names if a in tab.columns]).rename(columns=names)
    tab.insert(0, "共同有效样本", common[common["month"].dt.month.isin([1, 7])].groupby("month").size())
    tab["平均机构数"] = measures[measures["in_common"]].assign(month=lambda d: d["month_end"].dt.to_period("M")) \
        .groupby("month")["n_agencies"].mean().reindex(tab.index)
    return tab.rename_axis("月末").reset_index().assign(月末=lambda d: d["月末"].astype(str))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base, _ = load_ratings()
    extra = pd.concat([load_extra_agency(a) for a in EXTRA_FIRST], ignore_index=True)
    panel = load_panel()
    measures, pits = {}, {}
    measures["six"], pits["six"] = build(None, panel, base)
    measures["nine"], pits["nine"] = build(extra, panel, base)
    gap = main_check(measures["six"])
    if gap > 1e-9:
        raise ValueError(f"六家重算的度量与esg_measures.parquet不一致，最大差{gap}")
    first = min(extra["available_month"])
    split = pd.Period(first, "M")
    pre = [m[m["month_end"].dt.to_period("M") < split].reset_index(drop=True) for m in measures.values()]
    same_before = pre[0].equals(pre[1])

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    codes = set().union(*[m.loc[m["in_common"], "code"] for m in measures.values()])
    monthly, calendar = ss.stock_monthly_returns(codes)

    ic2, other2, ic4, n4, perf, diffs = [], [], [], {}, [], []
    for key, name in CONFIGS.items():
        for label, start in [("全样本", None), (f"{split}起", split)]:
            print(f"{name}：实验二{label}", flush=True)
            df = exp2.load(measures=measures[key], start=start)
            a, b = exp2_rows(exp2.analyze(df), name)
            ic2 += [{**r, "时期": label} for r in a]
            other2 += [{**b[0], "时期": label, "月数": df["month_end"].nunique(), "股票月份": len(df)}]
        print(f"{name}：实验四主检验", flush=True)
        row, n = exp4_row(measures[key], name)
        ic4.append({"口径": name, **row})
        n4[name] = n
        print(f"{name}：第二轮季度组合", flush=True)
        p, d = portfolio_rows(measures[key], name, monthly, calendar, bench_m)
        perf += p
        diffs += d

    ic2, other2, ic4 = pd.DataFrame(ic2), pd.DataFrame(other2), pd.DataFrame(ic4)
    perf, diffs = pd.DataFrame(perf), pd.concat(diffs, ignore_index=True)
    cov = agency_coverage(pits["nine"], measures["nine"])
    for t, f in [(ic2, "exp2_ic.csv"), (other2, "exp2_quintile_fm.csv"), (ic4, "exp4_main_test.csv"),
                 (perf, "portfolio_performance.csv"), (diffs, "portfolio_vs_pool.csv"), (cov, "coverage.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(ic2, other2, ic4, n4, perf, diffs, cov, split, same_before, gap)
    print(f"结果写到{OUT_DIR}")


def write_summary(ic2, other2, ic4, n4, perf, diffs, cov, split, same_before, gap):
    ic4v = ic4[["口径", "期数", "IC差均值", "NW_t值", "NW滞后阶数", "p值_正态", "p值_t分布"]].copy()
    for c in ["p值_正态", "p值_t分布"]:
        ic4v[c] = ic4v[c].map(fmt_p)
    dv = diffs.copy()
    dv["每期收益差均值(%)"] = dv.pop("每期收益差均值") * 100
    dv = dv[["口径", "族", "组合", "期数", "每期收益差均值(%)", "为正期数", "NW_t值", "单独p值", "RW_p值"]].rename(
        columns={"族": "加权方式"})
    pct = ["年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"]
    pv = perf[["口径", "加权方式", "组合", "期数", *pct]].copy()
    for c in pct:
        pv[c] = pv[c] * 100
    pv = pv.rename(columns={c: f"{c}(%)" for c in pct})
    lines = [
        "# 机构组合加入中诚信、秩鼎、同花顺的九家变体",
        "",
        "由`code/run_extra_agencies.py`生成，做法见`docs/adr/0013-nine-agency-variant.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”。",
        "",
        f"- 六家重算的度量与`data/processed/esg_measures.parquet`的最大差{gap:.2e}（数值列取绝对差，in_common和n_agencies取不一致的股票月份数）。",
        f"- 三家最早{split}起用，此前九家与六家的度量{'完全相同' if same_before else '不完全相同，需检查'}。",
        f"- 三家第一条可用评级的期末月份：{'，'.join(f'{EXTRA_NAMES[a]}{p}' for a, p in EXTRA_FIRST.items())}。",
        "",
        "## 九家口径下各机构的覆盖",
        "",
        "每年1月和7月末，共同有效样本里各机构有评级的只数，以及共同有效样本内每只股票平均有几家评级。",
        "",
        to_markdown(cov, 1),
        "",
        "## 实验二：行业规模中性值的月度秩IC",
        "",
        f"下月收益的月度秩IC，NW滞后3阶；RW_p值为三种分歧度量的Romano–Wolf校正。“{split}起”只用九家与六家不同的月份。",
        "",
        to_markdown(ic2, 4),
        "",
        "主口径评级分歧中性值的五分组高减低（月均）和Fama-MacBeth系数：",
        "",
        to_markdown(other2, 4),
        "",
        "## 实验四的主检验",
        "",
        "Ridge下分歧信息集减评分信息集的样本外秩IC差，不做安慰剂。共同有效样本："
        + "；".join(f"{k}每次{v.min()}至{v.max()}只" for k, v in n4.items()) + "。",
        "",
        to_markdown(ic4v, 4),
        "",
        "## 第二轮季度组合",
        "",
        "等权和按市值加权两种加权方式，三个单信号组合扣费后每期收益减同样加权的股票池，每种加权方式一族做Romano–Wolf校正。",
        "",
        to_markdown(dv, 4),
        "",
        to_markdown(pv, 2),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
