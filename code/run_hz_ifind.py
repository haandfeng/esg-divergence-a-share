"""看过结果后加做：华证换成同花顺iFinD等级的数据稳健性变体，规则见docs/adr/0010-huazheng-ifind-grade-variant.md。

三个口径只改华证一家的输入，其余五家、可得日规则（build_ratings的主口径）、共同有效样本和度量算法都不变：
- 主口径：华证用XC1综合得分，用来核对与已提交结果一致；
- 华证用XC1等级：XC1同一期的综合评级换成1至9的序数（ifind.hz_grade_ordinal）；
- 华证用iFinD等级：ifind.load_hz_ifind，iFinD季末期次减两个月对齐XC1期次，之后同样起用。
每个口径重算：
1. 实验二：四个信号行业规模中性值的月度秩IC、三种分歧度量的Romano–Wolf校正、主口径评级分歧中性值的
   五分组高减低和Fama-MacBeth系数（run_esg_signals.analyze）；
2. 实验四的主检验：Ridge下分歧信息集减评分信息集的样本外秩IC差（run_infoset.run_config、diff_rows），不做安慰剂；
3. 第二轮季度组合：等权和按市值加权下三个单信号组合相对同样加权的股票池，每种加权方式一族做Romano–Wolf校正
   （run_single_signal的freq_setup、signal_weights、pool_weights、diff_rows）。

输出：results/hz_ifind/下的CSV和summary.md
运行：uv run python code/run_hz_ifind.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd

import run_esg_signals as exp2
import run_infoset as exp4
import run_single_signal as ss
from build_ratings import (FIRST_MONTH, LAST_MONTH, MEASURES, XC1, compute_measures, dedupe_ratings,
                           latest_available, load_ratings, stock_code)
from common import PROCESSED, ROOT
from ifind import hz_grade_ordinal, load_hz_ifind
from run_factor_tests import to_markdown
from run_infoset import fmt_p
from single_signal import pool_weights, signal_weights

OUT_DIR = ROOT / "results" / "hz_ifind"
CONFIGS = {"main": "主口径（华证用XC1得分）", "xc1grade": "华证用XC1等级", "ifind": "华证用iFinD等级"}
WEIGHTINGS = {"equal": "等权", "mcap": "按市值加权"}
FREQ = "季度"


def replace_agency(ratings: pd.DataFrame, agency: str, new: pd.DataFrame) -> pd.DataFrame:
    """把ratings里一家机构的评级整体换成new（同为agency、code、period_end、score四列），其余机构不动。"""
    if (new["agency"] != agency).any():
        raise ValueError("new里有别的机构")
    keep = ratings[ratings["agency"] != agency]
    return pd.concat([keep, new[keep.columns]], ignore_index=True)


def xc1_hz_grades() -> pd.DataFrame:
    """XC1华证季度表的综合评级换成序数，格式同build_ratings.load_ratings。"""
    hz = pd.read_stata(XC1 / "华证ESG" / "华证ESG季度.dta")
    r = pd.DataFrame({"agency": "hz", "code": stock_code(hz["stkcd"]),
                      "period_end": pd.PeriodIndex(hz["评级日期"], freq="M"),
                      "score": hz_grade_ordinal(hz["综合评级"]).to_numpy()})
    r, _ = dedupe_ratings(r.dropna(subset=["code", "score"]))
    return r


def build_measures(ratings: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """与build_ratings.main的主口径相同的流程：每月最新可得评级、只留当月成分股、在共同有效样本内算度量。"""
    months = sorted(panel["month"].unique())
    pool = panel[panel["sample"]].reset_index(drop=True)
    pit = latest_available(ratings, months, "main")
    pit = pit.merge(panel[["month", "code", "sample"]], on=["month", "code"])
    m = compute_measures(pit.drop(columns="sample"), pool)
    month_end = panel.drop_duplicates("month").set_index("month")["month_end"]
    m.insert(0, "month_end", m["month"].map(month_end))
    return m.drop(columns="month"), pit


def load_panel() -> pd.DataFrame:
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet",
                            columns=["month_end", "code", "sample", "industry", "ln_mcap"])
    panel["month"] = panel["month_end"].dt.to_period("M")
    return panel[(panel["month"] >= FIRST_MONTH) & (panel["month"] <= LAST_MONTH)].reset_index(drop=True)


def main_check(measures: pd.DataFrame) -> float:
    """主口径重算的度量与esg_measures.parquet主口径列的最大绝对差。"""
    old = pd.read_parquet(PROCESSED / "esg_measures.parquet", columns=["month_end", "code", *MEASURES])
    m = old.merge(measures, on=["month_end", "code"], suffixes=("_old", ""), validate="1:1")
    if len(m) != len(old) or len(m) != len(measures):
        raise ValueError("主口径重算的股票月份与esg_measures.parquet不同")
    gaps = [(m[c] - m[f"{c}_old"]).abs().max() for c in MEASURES if c not in ("in_common", "n_agencies")]
    gaps += [float((m[c] != m[f"{c}_old"]).sum()) for c in ("in_common", "n_agencies")]
    return float(max(gaps))


# ---------- 三项重算 ----------

def exp2_rows(t: dict, name: str) -> tuple[list[dict], list[dict]]:
    ic = t["exp2_ic_monthly"].set_index("信号")
    rw = t["exp2_romano_wolf"]
    rw = rw[(rw["统计量"] == "秩IC") & (rw["版本"] == "行业规模中性")].set_index("序列")
    ics = []
    for s in exp2.SIGNALS:
        lab = exp2.label(f"{s}_neu")
        row = {"口径": name, "信号": exp2.NAMES[s], "IC均值": ic.loc[lab, "IC均值"], "NW_t值": ic.loc[lab, "NW_t值"]}
        row["RW_p值"] = rw.loc[exp2.NAMES[s], "RW_p值"] if s in exp2.DIVS else float("nan")
        ics.append(row)
    dv = exp2.label("div_sd_neu")
    q = t["exp2_quintiles"].set_index("信号").loc[dv]
    fm = t["exp2_fama_macbeth"].set_index("信号").loc[dv]
    other = [{"口径": name, "五分组高减低(%)": q["高减低(%)"], "高减低NW_t值": q["高减低NW_t值"],
              "FM系数": fm["系数均值"], "FM_t值": fm["NW_t值"]}]
    return ics, other


def exp4_row(measures: pd.DataFrame, name: str) -> tuple[dict, pd.Series]:
    sample = exp4.common_sample(exp4.load(measures))
    res = exp4.run_config(sample, ["Ridge"])
    row = [r for r in exp4.diff_rows(res, "Ridge", name) if r["比较"] == "分歧信息集减评分信息集"][0]
    return row, sample.groupby("month_end").size()


def portfolio_rows(measures: pd.DataFrame, name: str, monthly, calendar, bench_m) -> tuple[list, list]:
    df = ss.load_common(measures)
    k, _, evals, dates, lags, bench, flips, _ = ss.freq_setup(df, FREQ, monthly, calendar, bench_m)
    perf, diffs = [], []
    for w, wname in WEIGHTINGS.items():
        runs = {"股票池": ss.run_weights(pool_weights(evals, weighting=w), evals)}
        for pname, (sig, rule, _) in ss.PORTFOLIOS.items():
            runs[pname] = ss.run_weights(signal_weights(evals, sig, rule, flips[sig], weighting=w), evals)
        nets = {n: r["port"].set_index("month_end")["net"] for n, r in runs.items()}
        for n, r in runs.items():
            if not r["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
                raise ValueError(f"{name}{wname}{n}的建仓日与评估期不一致")
            perf.append({"口径": name, "加权方式": wname, "组合": n, **ss.perf_row(r["port"], nets["股票池"], bench, k)})
        fam = ss.diff_rows({n: nets[n] for n in ss.PORTFOLIOS}, nets["股票池"], FREQ, lags, wname)
        diffs.append(fam.assign(口径=name))
    return perf, diffs


def reproduction(ic4: pd.DataFrame, diffs: pd.DataFrame) -> pd.DataFrame:
    """主口径重算与已提交结果比较：实验四主检验的IC差和t值，第二轮季度两种加权的逐期收益差均值和t值。"""
    rows = []
    old4 = pd.read_csv(exp4.OUT_DIR / "ic_diff.csv")
    old4 = old4[(old4["检验"] == "主检验设定") & (old4["比较"] == "分歧信息集减评分信息集")].iloc[0]
    new4 = ic4[ic4["口径"] == CONFIGS["main"]].iloc[0]
    for c in ["IC差均值", "NW_t值"]:
        rows.append({"结果": f"实验四主检验{c}", "已提交": old4[c], "本次重算": new4[c]})
    oldw = pd.read_csv(ss.WEIGHT_DIR / "vs_pool.csv")
    oldw = oldw[(oldw["频率"] == FREQ) & (oldw["成本"] == "主口径")]
    neww = diffs[diffs["口径"] == CONFIGS["main"]]
    for r in neww.itertuples():
        o = oldw[(oldw["族"] == r.族) & (oldw["组合"] == r.组合)].iloc[0]
        rows.append({"结果": f"{r.族}{r.组合}收益差均值", "已提交": o["每期收益差均值"], "本次重算": r.每期收益差均值})
        rows.append({"结果": f"{r.族}{r.组合}NW_t值", "已提交": o["NW_t值"], "本次重算": r.NW_t值})
    out = pd.DataFrame(rows)
    out["差的绝对值"] = (out["本次重算"] - out["已提交"]).abs()
    return out


def coverage(pits: dict, measures: dict) -> pd.DataFrame:
    """每年各口径：华证有可得评级的成分股月份数、共同有效样本的股票月份数和每月最少、最多只数。"""
    rows = []
    for key, name in CONFIGS.items():
        p, m = pits[key], measures[key]
        hz = p[(p["agency"] == "hz") & p["sample"]]
        common = m[m["in_common"]]
        for y, g in common.groupby(common["month_end"].dt.year):
            per = g.groupby("month_end").size()
            rows.append({"口径": name, "年份": y, "华证有评级的研究样本股票月份": int((hz["month"].dt.year == y).sum()),
                         "共同有效样本股票月份": len(g), "每月最少": int(per.min()), "每月最多": int(per.max())})
    return pd.DataFrame(rows)


def hz_agreement(pits: dict) -> pd.DataFrame:
    """每年研究样本里，iFinD与XC1华证等级（序数）相同的股票月份占比，只看两边都有评级的。"""
    a = pits["xc1grade"]
    b = pits["ifind"]
    key = ["month", "code"]
    a = a[(a["agency"] == "hz") & a["sample"]][key + ["score"]]
    b = b[(b["agency"] == "hz") & b["sample"]][key + ["score"]]
    m = a.merge(b, on=key, suffixes=("_xc1", "_ifind"))
    m["相同"] = m["score_xc1"] == m["score_ifind"]
    out = m.groupby(m["month"].dt.year).agg(两边都有=("相同", "size"), 等级相同占比=("相同", "mean"),
                                             iFinD减XC1平均档数=("score_ifind", "mean"))
    out["iFinD减XC1平均档数"] = m.groupby(m["month"].dt.year).apply(
        lambda g: (g["score_ifind"] - g["score_xc1"]).mean())
    return out.rename_axis("年份").reset_index()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base, stats = load_ratings()
    ratings = {"main": base, "xc1grade": replace_agency(base, "hz", xc1_hz_grades()),
               "ifind": replace_agency(base, "hz", load_hz_ifind())}
    panel = load_panel()
    measures, pits = {}, {}
    for key, r in ratings.items():
        measures[key], pits[key] = build_measures(r, panel)
        print(f"{CONFIGS[key]}：度量完成", flush=True)
    gap = main_check(measures["main"])
    if gap > 1e-9:
        raise ValueError(f"主口径重算的度量与esg_measures.parquet不一致，最大差{gap}")

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    codes = set().union(*[m.loc[m["in_common"], "code"] for m in measures.values()])
    monthly, calendar = ss.stock_monthly_returns(codes)

    ic2, other2, ic4, n4, perf, diffs = [], [], [], {}, [], []
    for key, name in CONFIGS.items():
        print(f"{name}：实验二", flush=True)
        df = exp2.load(measures=measures[key])
        a, b = exp2_rows(exp2.analyze(df), name)
        ic2 += a
        other2 += [{**b[0], "月数": df["month_end"].nunique(), "股票月份": len(df)}]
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
    repro = reproduction(ic4, diffs)
    cov, agree = coverage(pits, measures), hz_agreement(pits)
    for t, f in [(ic2, "exp2_ic.csv"), (other2, "exp2_quintile_fm.csv"), (ic4, "exp4_main_test.csv"),
                 (perf, "portfolio_performance.csv"), (diffs, "portfolio_vs_pool.csv"), (repro, "reproduction.csv"),
                 (cov, "coverage.csv"), (agree, "hz_agreement.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(ic2, other2, ic4, n4, perf, diffs, repro, cov, agree, gap)
    print(f"结果写到{OUT_DIR}")


def write_summary(ic2, other2, ic4, n4, perf, diffs, repro, cov, agree, gap):
    ic4v = ic4[["口径", "期数", "IC差均值", "NW_t值", "NW滞后阶数", "p值_正态", "p值_t分布"]].copy()
    for c in ["p值_正态", "p值_t分布"]:
        ic4v[c] = ic4v[c].map(fmt_p)
    sizes = "；".join(f"{k}每次{v.min()}至{v.max()}只" for k, v in n4.items())
    dv = diffs.copy()
    dv["每期收益差均值(%)"] = dv.pop("每期收益差均值") * 100
    dv = dv[["口径", "族", "组合", "期数", "每期收益差均值(%)", "为正期数", "NW_t值", "单独p值", "RW_p值"]].rename(
        columns={"族": "加权方式"})
    pv = perf[["口径", "加权方式", "组合", "期数", "年化收益", "相对股票池年化超额", "相对中证800年化超额",
               "最大回撤", "年化单边换手率"]].copy()
    for c in ["年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"]:
        pv[c] = pv[c] * 100
    pv = pv.rename(columns={c: f"{c}(%)" for c in ["年化收益", "相对股票池年化超额", "相对中证800年化超额",
                                                    "最大回撤", "年化单边换手率"]})
    max_gap = repro["差的绝对值"].max()
    lines = [
        "# 华证换成同花顺iFinD等级的数据稳健性变体",
        "",
        "由`code/run_hz_ifind.py`生成，做法见`docs/adr/0010-huazheng-ifind-grade-variant.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”。三个口径只改华证一家的输入，其余五家、可得日规则、共同有效样本和度量的算法都不变。",
        "",
        "## 核对",
        "",
        f"主口径用同一段代码重算，度量与`data/processed/esg_measures.parquet`的最大差{gap:.2e}（数值列取绝对差，in_common和n_agencies取不一致的股票月份数）；实验四主检验和第二轮季度组合与已提交结果比较如下，"
        f"最大绝对差{max_gap:.2e}。",
        "",
        to_markdown(repro, 6),
        "",
        "## 两份华证等级的差别和样本",
        "",
        "研究样本中两边都有华证等级的股票月份里，iFinD与XC1等级相同的占比，以及iFinD减XC1的平均档数（1至9档，C为1）。"
        "这里按月末当时用到的那一期比较。",
        "",
        to_markdown(agree, 3),
        "",
        "各口径每年的华证覆盖和共同有效样本：",
        "",
        to_markdown(cov, 0),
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
        f"Ridge下分歧信息集减评分信息集的样本外秩IC差，做法同ADR 0007，不做安慰剂。共同有效样本：{sizes}。",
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
