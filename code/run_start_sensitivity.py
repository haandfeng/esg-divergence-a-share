"""看过结果后加做：可得日没有核实的四家机构，华证推迟一期和逐家去掉，规则见docs/adr/0015-start-point-sensitivity.md。

口径见start_sensitivity.CONFIGS：主口径（重算核对）、华证推迟一期、华证、商道融绿、盟浪、彭博各去掉一家。
其余规则同build_ratings主口径。每个口径重算的内容与run_hz_ifind.py相同：实验二、实验四主检验（不做安慰剂）、
第二轮季度等权和按市值加权两族单信号组合。另报华证按期末后若干天起用折成月末的结果，说明65天与主口径相同。

输出：results/start_sensitivity/下的CSV和summary.md
运行：uv run python code/run_start_sensitivity.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd

import run_esg_signals as exp2
import run_hz_ifind as hzi
import run_single_signal as ss
from build_ratings import LAG_MONTHS, compute_measures, latest_available, load_ratings
from common import PROCESSED, ROOT
from run_factor_tests import to_markdown
from run_infoset import fmt_p
from start_sensitivity import CONFIGS, config_inputs, month_end_lag

OUT_DIR = ROOT / "results" / "start_sensitivity"
LAG_DAYS = [32, 61, 62, 65, 89, 90]


def build(ratings: pd.DataFrame, rules, panel: pd.DataFrame) -> pd.DataFrame:
    """与build_ratings主口径相同的流程，只换评级和起用规则。"""
    months = sorted(panel["month"].unique())
    pit = latest_available(ratings, months, rules)
    pit = pit.merge(panel[["month", "code", "sample"]], on=["month", "code"])
    pool = panel[panel["sample"]].reset_index(drop=True)
    m = compute_measures(pit.drop(columns="sample"), pool)
    month_end = panel.drop_duplicates("month").set_index("month")["month_end"]
    m.insert(0, "month_end", m["month"].map(month_end))
    return m.drop(columns="month")


def hz_day_lags(ratings: pd.DataFrame) -> pd.DataFrame:
    """XC1全部华证期次按期末后若干天起用，折成第几个月末；每个天数列出出现的月数。"""
    periods = sorted(ratings.loc[ratings["agency"] == "hz", "period_end"].unique())
    rows = []
    for d in LAG_DAYS:
        lags = sorted({month_end_lag(p, d) for p in periods})
        rows.append({"期末后天数": d, "折成第几个月末": "、".join(map(str, lags)), "华证期次数": len(periods)})
    return pd.DataFrame(rows)


def sample_sizes(measures: dict) -> pd.DataFrame:
    rows = []
    for key, m in measures.items():
        c = m[m["in_common"]]
        for y, g in c.groupby(c["month_end"].dt.year):
            per = g.groupby("month_end").size()
            rows.append({"口径": CONFIGS[key], "年份": y, "股票月份": len(g), "每月最少": int(per.min()),
                         "每月最多": int(per.max()), "平均机构数": g["n_agencies"].mean()})
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base, _ = load_ratings()
    panel = hzi.load_panel()
    measures = {}
    for key in CONFIGS:
        r, rules = config_inputs(base, key)
        measures[key] = build(r, rules, panel)
        print(f"{CONFIGS[key]}：度量完成", flush=True)
    gap = hzi.main_check(measures["main"])
    if gap > 1e-9:
        raise ValueError(f"主口径重算的度量与esg_measures.parquet不一致，最大差{gap}")

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    codes = set().union(*[m.loc[m["in_common"], "code"] for m in measures.values()])
    monthly, calendar = ss.stock_monthly_returns(codes)

    ic2, other2, ic4, n4, perf, diffs = [], [], [], {}, [], []
    for key, name in CONFIGS.items():
        print(f"{name}：实验二", flush=True)
        df = exp2.load(measures=measures[key])
        a, b = hzi.exp2_rows(exp2.analyze(df), name)
        ic2 += a
        other2 += [{**b[0], "月数": df["month_end"].nunique(), "股票月份": len(df)}]
        print(f"{name}：实验四主检验", flush=True)
        row, n = hzi.exp4_row(measures[key], name)
        ic4.append({"口径": name, **row})
        n4[name] = n
        print(f"{name}：第二轮季度组合", flush=True)
        p, d = hzi.portfolio_rows(measures[key], name, monthly, calendar, bench_m)
        perf += p
        diffs += d

    ic2, other2, ic4 = pd.DataFrame(ic2), pd.DataFrame(other2), pd.DataFrame(ic4)
    perf, diffs = pd.DataFrame(perf), pd.concat(diffs, ignore_index=True)
    # run_hz_ifind.reproduction按它自己的主口径名称取行
    rename = {"口径": {CONFIGS["main"]: hzi.CONFIGS["main"]}}
    repro = hzi.reproduction(ic4.replace(rename), diffs.replace(rename))
    sizes, days = sample_sizes(measures), hz_day_lags(base)
    for t, f in [(ic2, "exp2_ic.csv"), (other2, "exp2_quintile_fm.csv"), (ic4, "exp4_main_test.csv"),
                 (perf, "portfolio_performance.csv"), (diffs, "portfolio_vs_pool.csv"), (repro, "reproduction.csv"),
                 (sizes, "sample_sizes.csv"), (days, "hz_day_lags.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(ic2, other2, ic4, n4, perf, diffs, repro, sizes, days, gap)
    print(f"结果写到{OUT_DIR}")


def write_summary(ic2, other2, ic4, n4, perf, diffs, repro, sizes, days, gap):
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
    hz_main = days.loc[days["期末后天数"] == 65, "折成第几个月末"].iloc[0]
    lines = [
        "# 可得日没有核实的四家机构：华证推迟一期和逐家去掉",
        "",
        "由`code/run_start_sensitivity.py`生成，做法见`docs/adr/0015-start-point-sensitivity.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”。口径：" + "、".join(CONFIGS.values()) + "；其余规则同ADR 0006的主口径。",
        "",
        "## 核对",
        "",
        f"主口径用同一段代码重算，度量与`data/processed/esg_measures.parquet`的最大差{gap:.2e}（数值列取绝对差，in_common和n_agencies取不一致的股票月份数）；实验四主检验和第二轮季度组合与"
        f"已提交结果比较，最大绝对差{repro['差的绝对值'].max():.2e}。",
        "",
        to_markdown(repro, 6),
        "",
        f"华证按期末后若干天起用，折成月末建仓时第一次能用的是第几个月末（主口径为第{LAG_MONTHS['hz']}个月末，"
        f"期末后65天折成第{hz_main}个月末）：",
        "",
        to_markdown(days, 0),
        "",
        "## 各口径的共同有效样本",
        "",
        to_markdown(sizes, 2),
        "",
        "## 实验二：行业规模中性值的月度秩IC",
        "",
        "下月收益的月度秩IC，NW滞后3阶；RW_p值为三种分歧度量的Romano–Wolf校正，ESG评分水平不参与校正。",
        "",
        to_markdown(ic2, 4),
        "",
        "主口径评级分歧中性值的五分组高减低（月均）和控制11个传统因子与行业的Fama-MacBeth系数：",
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
        "等权和按市值加权两种加权方式，三个单信号组合扣费后每期收益减同样加权的股票池，NW t值，"
        "每种加权方式的三个组合为一族做Romano–Wolf校正。方向规则用各口径自己的历史秩IC。",
        "",
        to_markdown(dv, 4),
        "",
        "扣费后绩效：",
        "",
        to_markdown(pv, 2),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
