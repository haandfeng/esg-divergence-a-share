"""看过结果后加做：实验四的Ridge预测得分做行业规模中性化后再选股，规则见docs/adr/0017-neutralized-model-scores.md。

1. 重跑实验四主口径Ridge三类信息集（run_infoset.run_config），得到样本外得分；
2. model_neutral.neutralize_scores在每个建仓日的实验四共同有效样本内把得分对行业哑变量和对数流通市值回归取残差，即行业规模中性化；
3. 原得分和中性化得分各按实验四的规则选股（infoset.quarterly_portfolio），与第二轮季度等权股票池比较：
   中性化的三个组合一族做Romano–Wolf校正，原组合单独报告；同一信息集中性化减原组合的收益差只作描述；
4. 中性化得分的样本外秩IC差（分歧减评分、评分减基准），做法同实验四主检验；两组组合的收益差；
5. 风格押注的描述：相对等权股票池的行业偏离度和持仓市值百分位。

输出：results/neutral_scores/下的CSV和summary.md
运行：uv run python code/run_neutral_scores.py（先运行build_panel.py和build_ratings.py）
"""
import numpy as np
import pandas as pd

import run_infoset as exp4
import run_single_signal as ss
from common import PROCESSED, ROOT
from factor_tests import nw_mean_t
from infoset import date_ic, ic_difference, nw_lags, quarterly_performance, quarterly_portfolio
from model_neutral import neutralize_scores, style_summary
from run_factor_tests import to_markdown
from run_infoset import fmt_p
from single_signal import pool_weights

OUT_DIR = ROOT / "results" / "neutral_scores"
VERSIONS = {"原得分": False, "中性化得分": True}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full = exp4.load()
    res = exp4.run_config(exp4.common_sample(full), ["Ridge"])
    cov = full[["month_end", "code", "industry", "ln_mcap"]]
    scores = {}
    for name in exp4.INFO_SETS:
        s = res["Ridge", name]["scores"].merge(cov, on=["month_end", "code"], how="left", validate="1:1")
        scores["原得分", name] = s
        scores["中性化得分", name] = neutralize_scores(s)

    df = ss.load_common()
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    monthly, calendar = ss.stock_monthly_returns(df["code"].unique())
    k, _, evals, dates, lags, bench, _, _ = ss.freq_setup(df, "季度", monthly, calendar, bench_m)
    pool_w = pool_weights(evals)
    pool = ss.run_weights(pool_w, evals)["port"]
    pool_net = pool.set_index("month_end")["net"]
    universe = evals[["month_end", "code", "ln_mcap", "industry"]]

    nets, perf, style = {}, [], []
    for (ver, name), s in scores.items():
        p = quarterly_portfolio(s)
        if not p["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
            raise ValueError(f"{ver}{name}的建仓日与股票池不一致")
        net = p["port"].set_index("month_end")["net"]
        nets[ver, name] = net
        perf.append({"得分": ver, "信息集": name, **ss.perf_row(p["port"], pool_net, bench, k)})
        # 实验四的共同有效样本要求评级和因子齐全，选股剔除月末涨停，所以持仓都应在等权股票池内；不在时style_summary报错
        style.append({"得分": ver, "信息集": name, **style_summary(p["weights"], pool_w, universe)})
    style.append({"得分": "等权股票池", "信息集": "", **style_summary(pool_w, pool_w, universe)})

    diffs = []
    for ver, neutral in VERSIONS.items():
        d = ss.diff_rows({name: nets[ver, name] for name in exp4.INFO_SETS}, pool_net, "季度", lags, ver)
        if not neutral:
            d["RW_p值"] = np.nan   # 原组合不进族
        diffs.append(d)
    diffs = pd.concat(diffs, ignore_index=True)

    gaps = []
    for name in exp4.INFO_SETS:
        g = nets["中性化得分", name] - nets["原得分", name]
        mean, t = nw_mean_t(g, lags=lags)
        gaps.append({"信息集": name, "每期收益差均值": float(g.mean()), "NW_t值": t, "为正期数": int((g > 0).sum())})
    gaps = pd.DataFrame(gaps)

    comps = []
    for ver in VERSIONS:
        for a, b in exp4.COMPARISONS:
            ia, ib = date_ic(scores[ver, a]), date_ic(scores[ver, b])
            row = {"得分": ver, "比较": f"{a}减{b}", **ic_difference(ia, ib, lags=nw_lags(len(ia)))}
            g = nets[ver, a] - nets[ver, b]
            mean, t = nw_mean_t(g, lags=lags)
            row.update({"组合每期收益差均值": float(g.mean()), "组合收益差NW_t值": t})
            comps.append(row)
    comps = pd.DataFrame(comps)

    old = pd.read_csv(ss.OUT_DIR / "vs_pool.csv")
    old = old[(old["频率"] == "季度") & (old["成本"] == "主口径") & (old["族"] == "Ridge信息集")].set_index("组合")
    orig = diffs[diffs["族"] == "原得分"].set_index("组合")
    repro = pd.DataFrame({"已提交": old.loc[[f"Ridge{n}" for n in exp4.INFO_SETS], "每期收益差均值"].to_numpy(),
                          "本次重算": orig.loc[list(exp4.INFO_SETS), "每期收益差均值"].to_numpy()},
                         index=list(exp4.INFO_SETS)).rename_axis("信息集").reset_index()
    repro["差的绝对值"] = (repro["本次重算"] - repro["已提交"]).abs()
    if repro["差的绝对值"].max() > 1e-12:
        raise ValueError("原得分组合与第二轮已提交的Ridge组合不一致")

    perf, style = pd.DataFrame(perf), pd.DataFrame(style)
    for t, f in [(perf, "performance.csv"), (diffs, "vs_pool.csv"), (gaps, "neutral_minus_original.csv"),
                 (comps, "infoset_comparisons.csv"), (style, "style.csv"), (repro, "reproduction.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(perf, diffs, gaps, comps, style, repro, len(dates), verdicts(diffs, comps))
    print(f"结果写到{OUT_DIR}")


def verdicts(diffs: pd.DataFrame, comps: pd.DataFrame) -> list[str]:
    """按ADR 0017“判断”一节的规则写出结论句。"""
    out = []
    for r in diffs[diffs["族"] == "中性化得分"].itertuples():
        if r.RW_p值 <= 0.05:
            out.append(f"补充分析显示，{r.组合}的中性化组合扣费后{'跑赢' if r.每期收益差均值 > 0 else '跑输'}等权股票池"
                       f"（校正后p值{r.RW_p值:.3f}）。")
        else:
            out.append(f"补充分析没有发现{r.组合}的中性化组合与等权股票池有显著差别（校正后p值{r.RW_p值:.3f}）。")
    c = comps[(comps["得分"] == "中性化得分") & (comps["比较"] == "分歧信息集减评分信息集")].iloc[0]
    if c["p值_正态"] <= 0.05:
        out.append(f"补充分析显示，中性化后分歧信息集的秩IC显著{'高于' if c['IC差均值'] > 0 else '低于'}评分信息集"
                   f"（p值{c['p值_正态']:.3f}）。")
    else:
        out.append(f"补充分析没有发现中性化后分歧信息集与评分信息集的秩IC有显著差别（p值{c['p值_正态']:.3f}）。")
    return out


def write_summary(perf, diffs, gaps, comps, style, repro, n, verdict_lines):
    dv = diffs.copy()
    dv["每期收益差均值(%)"] = dv.pop("每期收益差均值") * 100
    dv = dv[["族", "组合", "期数", "每期收益差均值(%)", "为正期数", "NW滞后阶数", "NW_t值", "单独p值", "RW_p值"]].rename(
        columns={"族": "得分", "组合": "信息集"})
    g = gaps.copy()
    g["每期收益差均值(%)"] = g.pop("每期收益差均值") * 100
    c = comps[["得分", "比较", "期数", "IC差均值", "NW_t值", "p值_正态", "p值_t分布", "组合每期收益差均值", "组合收益差NW_t值"]].copy()
    for col in ["p值_正态", "p值_t分布"]:
        c[col] = c[col].map(fmt_p)
    c["组合每期收益差均值"] *= 100
    c = c.rename(columns={"组合每期收益差均值": "组合每期收益差均值(%)"})
    pct = ["年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"]
    pv = perf[["得分", "信息集", "期数", *pct, "相对股票池信息比率", "相对中证800信息比率"]].copy()
    for col in pct:
        pv[col] = pv[col] * 100
    pv = pv.rename(columns={col: f"{col}(%)" for col in pct})
    lines = [
        "# Ridge预测得分做行业规模中性化后再选股",
        "",
        "由`code/run_neutral_scores.py`生成，做法见`docs/adr/0017-neutralized-model-scores.md`。这是看过结果后加做的，"
        f"结论写成“补充分析显示”。季度建仓{n}次，比较基准为第二轮的等权股票池。",
        "",
        "## 核对",
        "",
        f"原得分的组合与第二轮已提交的Ridge组合相对股票池的每期收益差，最大绝对差{repro['差的绝对值'].max():.2e}。",
        "",
        "## 按ADR 0017的判断",
        "",
        *[f"- {v}" for v in verdict_lines],
        "",
        "## 相对等权股票池",
        "",
        "扣费后每期收益减等权股票池，NW t值；中性化得分的三个信息集一族做Romano–Wolf校正，原得分不进族。",
        "",
        to_markdown(dv, 4),
        "",
        "同一信息集中性化减原组合的每期收益差（只作描述）：",
        "",
        to_markdown(g, 4),
        "",
        "## 信息集之间的比较",
        "",
        "样本外秩IC差，做法同实验四主检验；另报两组组合扣费后每期收益差。",
        "",
        to_markdown(c, 4),
        "",
        "## 扣费后绩效",
        "",
        to_markdown(pv, 2),
        "",
        "## 风格押注（各建仓日平均，只作描述）",
        "",
        "行业偏离度和持仓市值百分位都相对等权股票池计算。",
        "",
        to_markdown(style, 3),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
