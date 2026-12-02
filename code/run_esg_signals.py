"""实验一至三：ESG评分水平和三种评级分歧度量的信息衰减、单因子检验和分歧调节，按ADR 0007事先写定的做法。

样本：每个月末的共同有效样本（ADR 0006），即研究样本中当时至少3家机构有可得评级的股票，
月度评估从2019年1月末到2025年12月末。单因子检验不要求传统因子齐全，Fama-MacBeth回归剔除传统因子缺失的观测。
信号：ESG评分水平和三种评级分歧度量（主口径标准差、去口径偏差、单因子模型），各有原始值和行业规模中性两套；
中性化为每月在共同有效样本内对行业哑变量和对数流通市值回归取残差。
1. 实验一，信息衰减：各信号与建仓后第1至6个月单月收益的月度秩IC，只用六个月都有收益的月份。
2. 实验二，单因子检验：下月收益的月度秩IC；1、4、7、10月末建仓、用三个月持有期收益的秩IC；
   五分组的高减低收益；控制11个传统因子和行业的Fama-MacBeth回归。三种分歧度量的IC、高减低和回归系数
   各用Romano–Wolf逐步法校正。
3. 实验三，分歧调节：每月按主口径分歧的中位数分成两半，各自按ESG评分水平五分组，比较高减低及其差；
   Fama-MacBeth回归加入评分乘分歧的交互项。
4. 事先写定的稳健性检验：三个时点变体（华证期末后第二个月末起用、年度评级推迟一个季度、含回算年份）
   和2022年1月起的子样本，各自重算以上全部内容。
月度序列的t值用Newey-West标准误、滞后3阶；季度序列的滞后阶数为floor(4×(T/100)^(2/9))。
时点：评级按可得日对齐，已在build_ratings.py里完成；收益都是月末之后的。

输出：results/esg_signals/下各口径的CSV表和summary.md
运行：uv run python code/run_esg_signals.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd

from build_panel import FACTORS
from common import PROCESSED, ROOT
from esg_signals import (decay_check, horizon_ic, interaction, quarterly_nw_lags, rebalance_months,
                         romano_wolf, split_quintile_spread)
from factor_tests import fama_macbeth, fama_macbeth_coefs, ic_summary, monthly_ic, neutralize, nw_mean_t, \
    quintile_returns

OUT_DIR = ROOT / "results" / "esg_signals"
SIGNALS = ["esg_level", "div_sd", "div_resid", "div_fm"]
DIVS = ["div_sd", "div_resid", "div_fm"]
HORIZONS = [f"ret_m{j}" for j in range(1, 7)]
NAMES = {"esg_level": "ESG评分水平", "div_sd": "评级分歧（主口径）", "div_resid": "评级分歧（辅助一，去口径偏差）",
         "div_fm": "评级分歧（辅助二，单因子模型）"}
VERSIONS = {"": "原始值", "_neu": "行业规模中性"}
VARIANTS = {"main": ("", None, "主口径"), "hz2m": ("_hz2m", None, "华证期末后第二个月末起用"),
            "lag1q": ("_lag1q", None, "年度评级推迟一个季度起用"),
            "backfill": ("_backfill", None, "Wind和富时含回算年份"),
            "from2022": ("", pd.Period("2022-01", "M"), "主口径，2022年1月起")}
RW_REPS = 10000
ALPHA = 0.05


def label(col: str) -> str:
    base = col.removesuffix("_neu")
    return f"{NAMES[base]}，{VERSIONS['_neu' if col.endswith('_neu') else '']}"


def load(suffix: str = "", start: pd.Period | None = None, measures: pd.DataFrame | None = None,
         panel_file: str = "monthly_panel.parquet") -> pd.DataFrame:
    """共同有效样本，合并收益和传统因子，加上四个信号的行业规模中性版本。

    measures默认读esg_measures.parquet；数据稳健性变体（run_hz_ifind.py）传入自己算的同格式度量。
    补充样本（run_long_signals.py）传入esg_measures_long.parquet的内容，panel_file为monthly_panel_long.parquet。
    """
    m = pd.read_parquet(PROCESSED / "esg_measures.parquet") if measures is None else measures
    m = m[["month_end", "code", f"in_common{suffix}", *[s + suffix for s in SIGNALS]]]
    m = m.rename(columns={c + suffix: c for c in ["in_common", *SIGNALS]})
    p = pd.read_parquet(PROCESSED / panel_file,
                        columns=["month_end", "code", "sample", "ret_next", *HORIZONS, "ret_3m", *FACTORS, "industry"])
    df = m[m["in_common"]].merge(p, on=["month_end", "code"], how="left", validate="1:1")
    bad = int((df["sample"] != True).sum())  # noqa: E712，合并不上的为缺失
    if bad:
        raise ValueError(f"共同有效样本里有{bad}个股票月份不在研究样本中")
    if start is not None:
        df = df[df["month_end"].dt.to_period("M") >= start]
    df = df.reset_index(drop=True)
    for s in SIGNALS:
        df[f"{s}_neu"] = neutralize(df, s)
    return df


def nw_row(series: pd.Series, lags: int = 3) -> dict:
    mean, t = nw_mean_t(series, lags)
    return {"均值": mean, "NW_t值": t, "期数": int(series.notna().sum())}


def analyze(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cols = [s + v for s in SIGNALS for v in VERSIONS]
    out = {}

    # 实验一
    rows, decay_rows = [], []
    for c in cols:
        ic = horizon_ic(df, c, HORIZONS)
        row = {"信号": label(c), "月数": len(ic)}
        means = {}
        for j, h in enumerate(HORIZONS, 1):
            mean, t = nw_mean_t(ic[h])
            means[j] = mean
            row[f"第{j}月IC"] = mean
            row[f"第{j}月t"] = t
        rows.append(row)
        if c.removesuffix("_neu") in ("esg_level", "div_sd"):
            decay_rows.append({"信号": label(c), **decay_check(pd.Series(means))})
    out["exp1_decay_ic"] = pd.DataFrame(rows)
    out["exp1_decay_rule"] = pd.DataFrame(decay_rows)

    # 实验二：月度IC、季度IC、五分组、Fama-MacBeth
    q = df[rebalance_months(df["month_end"])]
    ic_rows, q_rows, quint_rows = [], [], []
    ic_series, hl_series, fm_series = {}, {}, {}
    for c in cols:
        ic = monthly_ic(df, c)
        ic_series[c] = ic
        ic_rows.append({"信号": label(c), **ic_summary(ic)})
        qic = monthly_ic(q, c, "ret_3m").dropna()
        lags = quarterly_nw_lags(len(qic))
        mean, t = nw_mean_t(qic, lags)
        q_rows.append({"信号": label(c), "建仓次数": len(qic), "NW滞后阶数": lags, "IC均值": mean,
                       "NW_t值": t, "IC为正占比": (qic > 0).mean()})
        groups = quintile_returns(df, c)
        hl_series[c] = groups["高减低"]
        mean, t = nw_mean_t(groups["高减低"])
        group_means = {f"第{i}组(%)": groups[i].mean() * 100 for i in range(1, 6)}
        quint_rows.append({"信号": label(c), **group_means, "高减低(%)": mean * 100, "高减低NW_t值": t,
                        "月数": len(groups)})
    out["exp2_ic_monthly"] = pd.DataFrame(ic_rows)
    out["exp2_ic_quarterly"] = pd.DataFrame(q_rows)
    out["exp2_quintiles"] = pd.DataFrame(quint_rows)

    reg_rows = []
    for c in cols:
        coefs = fama_macbeth_coefs(df, [c, *FACTORS], industry="industry")
        fm_series[c] = coefs[c]
        reg_rows.append({"信号": label(c), **nw_row(coefs[c])})
    out["exp2_fama_macbeth"] = pd.DataFrame(reg_rows).rename(columns={"均值": "系数均值", "期数": "月数"})

    rw = []
    for stat, series in [("秩IC", ic_series), ("高减低", hl_series), ("FM系数", fm_series)]:
        for v, vname in VERSIONS.items():
            frame = pd.DataFrame({NAMES[d]: series[d + v] for d in DIVS})
            res = romano_wolf(frame, reps=RW_REPS, seed=0)
            rw.append(res.assign(统计量=stat, 版本=vname))
    out["exp2_romano_wolf"] = pd.concat(rw, ignore_index=True)[
        ["统计量", "版本", "序列", "期数", "均值", "NW_t值", "单独p值", "RW_p值"]]

    # 实验三
    split = split_quintile_spread(df, "esg_level", "div_sd")
    out["exp3_split"] = pd.DataFrame([{"组合": c, **nw_row(split[c])} for c in split.columns]).rename(
        columns={"均值": "月均收益"})
    out["exp3_split"]["月均收益"] *= 100
    out["exp3_split"] = out["exp3_split"].rename(columns={"月均收益": "月均收益(%)", "期数": "月数"})
    df = df.assign(esg_x_div=interaction(df, "esg_level", "div_sd"))
    fm = fama_macbeth(df, ["esg_level", "div_sd", "esg_x_div", *FACTORS], industry="industry")
    out["exp3_fama_macbeth"] = fm[fm["变量"].isin(["esg_level", "div_sd", "esg_x_div"])].replace(
        {"变量": {"esg_level": "ESG评分水平", "div_sd": "评级分歧（主口径）", "esg_x_div": "评分乘分歧"}})
    return out


def exp5_conclusion(tables: dict) -> tuple[str, pd.Series]:
    rw = tables["exp2_romano_wolf"]
    row = rw[(rw["统计量"] == "秩IC") & (rw["版本"] == "行业规模中性") & (rw["序列"] == NAMES["div_sd"])].iloc[0]
    if row["RW_p值"] < ALPHA:
        verdict = "显著为正" if row["均值"] > 0 else "显著为负"
    else:
        verdict = "不显著"
    return verdict, row


def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.astype(object).iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def robustness_row(name: str, df: pd.DataFrame, t: dict) -> dict:
    ic = t["exp2_ic_monthly"].set_index("信号")
    rw = t["exp2_romano_wolf"]
    rw = rw[(rw["统计量"] == "秩IC") & (rw["版本"] == "行业规模中性")].set_index("序列")
    split = t["exp3_split"].set_index("组合")
    fm3 = t["exp3_fama_macbeth"].set_index("变量")
    decay = t["exp1_decay_rule"].set_index("信号")
    lv, dv = label("esg_level_neu"), label("div_sd_neu")
    return {"口径": name, "月数": df["month_end"].nunique(), "股票月份": len(df),
            "评分中性IC": ic.loc[lv, "IC均值"], "评分中性t": ic.loc[lv, "NW_t值"],
            "分歧中性IC": ic.loc[dv, "IC均值"], "分歧中性t": ic.loc[dv, "NW_t值"],
            "分歧中性RW_p": rw.loc[NAMES["div_sd"], "RW_p值"],
            "实验三之差(%)": split.loc["高减低之差", "月均收益(%)"], "之差t": split.loc["高减低之差", "NW_t值"],
            "交互项t": fm3.loc["评分乘分歧", "NW_t值"],
            "评分衰减比(原始)": decay.loc[label("esg_level"), "比值"],
            "分歧衰减比(原始)": decay.loc[label("div_sd"), "比值"],
            "分歧衰减比(中性)": decay.loc[dv, "比值"]}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results, samples = {}, {}
    for key, (suffix, start, name) in VARIANTS.items():
        df = load(suffix, start)
        samples[key] = df
        results[key] = analyze(df)
        (OUT_DIR / key).mkdir(exist_ok=True)
        for tname, table in results[key].items():
            table.to_csv(OUT_DIR / key / f"{tname}.csv", index=False)
        print(f"{name}完成：{df['month_end'].nunique()}个月，{len(df)}个股票月份")

    main_df, t = samples["main"], results["main"]
    verdict, row5 = exp5_conclusion(t)
    decay = t["exp1_decay_rule"]
    triggered = decay[decay["明显衰减"]]["信号"].tolist()
    robust = pd.DataFrame([robustness_row(VARIANTS[k][2], samples[k], results[k]) for k in VARIANTS])
    robust.to_csv(OUT_DIR / "robustness.csv", index=False)
    months = main_df["month_end"]
    q = t["exp2_ic_quarterly"]

    lines = [
        "# 实验一至三：ESG评分水平和评级分歧的单因子检验",
        "",
        "由`code/run_esg_signals.py`生成，做法见ADR 0007和脚本开头的说明。",
        f"主口径样本为共同有效样本，{months.min():%Y-%m}至{months.max():%Y-%m}共{months.nunique()}个月末、"
        f"{len(main_df)}个股票月份，每月{main_df.groupby('month_end').size().min()}至"
        f"{main_df.groupby('month_end').size().max()}只股票。",
        f"季度建仓为1、4、7、10月末，共{int(q['建仓次数'].max())}次，用三个月持有期收益；"
        f"月度序列Newey-West滞后3阶，季度序列滞后{int(q['NW滞后阶数'].max())}阶。"
        f"Romano–Wolf校正对三种分歧度量逐统计量、逐版本分别做，平稳块自助法平均块长4个月，抽样{RW_REPS}次，种子0。",
        "IC和收益都是预测关联，不代表因果。",
        "",
        "## 两条决定规则的结论",
        "",
        f"- **实验五**：主口径评级分歧行业规模中性后的月度秩IC均值为{row5['均值']:.4f}，NW t值{row5['NW_t值']:.2f}，"
        f"单独检验p值{row5['单独p值']:.3f}，Romano–Wolf校正后p值{row5['RW_p值']:.3f}，按{ALPHA:.0%}的水平判断为**{verdict}**。",
        f"- **实验六的衰减条件**：第2、3个月秩IC均值的平均绝对值不到第1个月一半的，"
        + (f"有{'、'.join(triggered)}，**满足**明显衰减的条件。" if triggered else "原始值和中性两套都没有，**不满足**明显衰减的条件。")
        + "ADR没写用原始值还是中性值，下表两套都列；实验六做不做还要看实验四的主检验。",
        "",
        to_markdown(decay, 4),
        "",
        "## 实验一：信息衰减",
        "",
        "各信号与建仓后第j个月单月收益的月度秩IC均值和NW t值，只用六个月都有收益的月份。",
        "",
        to_markdown(t["exp1_decay_ic"], 4),
        "",
        "## 实验二：单因子检验",
        "",
        "### 下月收益的月度秩IC",
        "",
        to_markdown(t["exp2_ic_monthly"], 4),
        "",
        "### 季度建仓、三个月持有期收益的秩IC",
        "",
        to_markdown(q, 4),
        "",
        "### 五分组的下月超额收益",
        "",
        "各组为等权组合的下月收益减去当月样本平均收益，第1组信号最低。",
        "",
        to_markdown(t["exp2_quintiles"], 3),
        "",
        "### Fama-MacBeth回归",
        "",
        "每月把下月收益对信号、11个传统因子和行业哑变量回归，表中为信号的系数，自变量每月缩尾、标准化。",
        "",
        to_markdown(t["exp2_fama_macbeth"], 4),
        "",
        "### 三种分歧度量的Romano–Wolf校正",
        "",
        to_markdown(t["exp2_romano_wolf"], 4),
        "",
        "## 实验三：分歧调节",
        "",
        "每月按主口径评级分歧的中位数把共同有效样本分成两半，严格高于中位数的为高分歧一半，"
        "各自按ESG评分水平（原始值）五分组，下表为高减低的月均收益。",
        "",
        to_markdown(t["exp3_split"], 3),
        "",
        "Fama-MacBeth回归加入评分乘分歧的交互项，交互项为两者每月缩尾标准化后的乘积，同时控制11个传统因子和行业：",
        "",
        to_markdown(t["exp3_fama_macbeth"], 4),
        "",
        "## 事先写定的稳健性检验",
        "",
        "各口径重算了以上全部内容，完整的表在同名子目录里。下表摘出主要数字：IC为月度秩IC均值，"
        "RW_p为三种分歧度量校正后的p值，实验三之差为高分歧一半减低分歧一半的高减低月均收益，"
        "衰减比为第2、3个月IC平均绝对值除以第1个月。",
        "",
        to_markdown(robust, 3),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"已写出{OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
