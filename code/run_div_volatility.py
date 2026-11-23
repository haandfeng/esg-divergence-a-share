"""事后加做：评级分歧高的股票之后波动是否更大，按ADR 0009运行前写定的做法。

样本、月份和信号与实验二相同：共同有效样本（ADR 0006），2019年1月至2025年12月的月末；三种评级分歧度量
div_sd、div_resid、div_fm，原始值和行业规模中性两套，中性化沿用run_esg_signals.load。
之后的波动：月度面板里之后第1个月末的vol_20d（20日日收益标准差）为主，另报第2、3个月末。按股票代码和日历月末对齐，
月末日历取整个月度面板；股票在那个月末不在面板里（如调出中证800），或面板没有那个月末的，为缺失。
单位为百分点，即日收益标准差乘100。
检验，各信号、各期分别做：
1. 每月信号与之后波动的截面秩相关，均值的t值用Newey-West标准误、滞后3阶；
2. 按信号五分组，各组之后波动的等权平均和第5组减第1组；
3. Fama-MacBeth回归：之后的波动对信号回归，控制当月vol_20d、ln_mcap和行业哑变量，自变量每月缩尾标准化，主要结果；
4. 三种分歧度量逐统计量、逐版本、逐期用Romano–Wolf逐步法校正，做法同实验二。
判断：之后第1个月、主口径评级分歧行业规模中性值的Fama-MacBeth系数，校正后在5%水平显著为正，才写
“评级分歧高的股票之后波动更大”；否则写没有证据表明评级分歧预示更大的波动。
时点：评级按可得日对齐，已在build_ratings.py里完成；控制变量是月末当天的；之后的波动都在月末之后。

输出：results/div_volatility/下的CSV表和summary.md
运行：uv run python code/run_div_volatility.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd

from common import PROCESSED, ROOT
from div_volatility import CONTROLS, future_vol, vol_fm_coefs, vol_quintiles
from esg_signals import romano_wolf
from factor_tests import NW_LAGS, monthly_ic, nw_mean_t
from run_esg_signals import DIVS, NAMES, VERSIONS, label, load, to_markdown

OUT_DIR = ROOT / "results" / "div_volatility"
HORIZONS = [1, 2, 3]
RW_REPS = 10000
ALPHA = 0.05
MAIN = "div_sd_neu"


def add_future_vol(df: pd.DataFrame) -> pd.DataFrame:
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet", columns=["month_end", "code", "vol_20d"])
    for k in HORIZONS:
        fv = future_vol(panel, k)
        fv[f"vol_f{k}"] *= 100
        df = df.merge(fv, on=["month_end", "code"], how="left", validate="1:1")
    return df


def analyze(df: pd.DataFrame, k: int) -> dict[str, pd.DataFrame]:
    y = f"vol_f{k}"
    cols = [d + v for d in DIVS for v in VERSIONS]
    ic_rows, q_rows, fm_rows = [], [], []
    series = {"秩相关": {}, "高减低": {}, "FM系数": {}}
    for c in cols:
        ic = monthly_ic(df, c, y)
        series["秩相关"][c] = ic
        mean, t = nw_mean_t(ic)
        ic_rows.append({"信号": label(c), "月数": int(ic.notna().sum()), "秩相关均值": mean, "NW_t值": t,
                        "为正占比": (ic.dropna() > 0).mean()})
        groups = vol_quintiles(df, c, y)
        series["高减低"][c] = groups["高减低"]
        mean, t = nw_mean_t(groups["高减低"])
        q_rows.append({"信号": label(c), **{f"第{i}组": groups[i].mean() for i in range(1, 6)},
                       "高减低": mean, "高减低NW_t值": t, "月数": len(groups)})
        coefs = vol_fm_coefs(df, c, y)
        series["FM系数"][c] = coefs[c]
        row = {"信号": label(c), "月数": len(coefs)}
        for x, name in [(c, "信号"), *[(v, v) for v in CONTROLS]]:
            mean, t = nw_mean_t(coefs[x])
            row[f"{name}系数"], row[f"{name}_t"] = mean, t
        fm_rows.append(row)
    rw = []
    for stat, ser in series.items():
        for v, vname in VERSIONS.items():
            frame = pd.DataFrame({NAMES[d]: ser[d + v] for d in DIVS})
            rw.append(romano_wolf(frame, reps=RW_REPS, seed=0).assign(统计量=stat, 版本=vname))
    rw = pd.concat(rw, ignore_index=True)[["统计量", "版本", "序列", "期数", "均值", "NW_t值", "单独p值", "RW_p值"]]
    return {"rank_corr": pd.DataFrame(ic_rows), "quintiles": pd.DataFrame(q_rows),
            "fama_macbeth": pd.DataFrame(fm_rows), "romano_wolf": rw}


def rw_row(t: dict, stat: str, col: str) -> pd.Series:
    rw = t["romano_wolf"]
    version = VERSIONS["_neu" if col.endswith("_neu") else ""]
    return rw[(rw["统计量"] == stat) & (rw["版本"] == version)
              & (rw["序列"] == NAMES[col.removesuffix("_neu")])].iloc[0]


def conclusion(t: dict) -> tuple[str, pd.Series]:
    row = rw_row(t, "FM系数", MAIN)
    if row["RW_p值"] < ALPHA and row["均值"] > 0:
        return "评级分歧高的股票之后波动更大", row
    return "没有证据表明评级分歧预示更大的波动", row


def fm_with_p(t: dict) -> pd.DataFrame:
    """Fama-MacBeth表加上信号系数的单独p值和Romano–Wolf校正后p值。"""
    fm = t["fama_macbeth"].copy()
    rw = t["romano_wolf"]
    rw = rw[rw["统计量"] == "FM系数"]
    key = rw["序列"] + "，" + rw["版本"]
    fm["单独p值"] = fm["信号"].map(dict(zip(key, rw["单独p值"])))
    fm["RW_p值"] = fm["信号"].map(dict(zip(key, rw["RW_p值"])))
    return fm


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_future_vol(load())
    results = {}
    for k in HORIZONS:
        results[k] = analyze(df, k)
        for name, table in results[k].items():
            table.to_csv(OUT_DIR / f"m{k}_{name}.csv", index=False)
        print(f"第{k}个月完成")

    t1 = results[1]
    verdict, row = conclusion(t1)
    months = df["month_end"]
    per_month = df.groupby("month_end").size()
    missing = pd.DataFrame([{"之后第k个月末": k, "缺失的股票月份": int(df[f"vol_f{k}"].isna().sum()),
                             "占比": df[f"vol_f{k}"].isna().mean(),
                             "整月缺失的月末": ", ".join(f"{m:%Y-%m}" for m, s in
                                                  df.groupby("month_end")[f"vol_f{k}"] if s.isna().all()) or "无"}
                            for k in HORIZONS])
    missing.to_csv(OUT_DIR / "missing.csv", index=False)
    fm1 = fm_with_p(t1)
    main_fm = fm1.set_index("信号").loc[label(MAIN)]
    later = []
    for k in HORIZONS[1:]:
        r = rw_row(results[k], "FM系数", MAIN)
        ic = results[k]["rank_corr"].set_index("信号").loc[label(MAIN)]
        later.append(f"- 第{k}个月末：主口径行业规模中性值的秩相关均值{ic['秩相关均值']:.4f}（t值{ic['NW_t值']:.2f}），"
                     f"Fama-MacBeth系数{r['均值']:.4f}，NW t值{r['NW_t值']:.2f}，校正后p值{r['RW_p值']:.3f}，"
                     f"{int(r['期数'])}个月。")
    direction_note = ""
    if row["RW_p值"] < ALPHA and row["均值"] < 0:
        direction_note = "系数经校正显著为负，即控制当前波动后分歧高的股票之后波动反而更低，规则只对显著为正下结论，这里如实列出。"

    sections = []
    for k in HORIZONS:
        t = results[k]
        sections += [
            f"## 之后第{k}个月末的20日波动率",
            "",
            "### 每月截面秩相关",
            "",
            to_markdown(t["rank_corr"], 4),
            "",
            "### 五分组的之后波动",
            "",
            "各组为等权平均的之后20日波动率，单位为百分点，第1组信号最低；高减低为第5组减第1组的月度均值。",
            "",
            to_markdown(t["quintiles"], 3),
            "",
            "### Fama-MacBeth回归",
            "",
            "之后的波动对信号、当月20日波动率、对数流通市值和行业哑变量回归，自变量每月缩尾标准化，"
            "系数为变动一个标准差对应的之后波动的差异，单位为百分点。p值为信号系数的。",
            "",
            to_markdown(fm_with_p(t), 4),
            "",
            "### 三种分歧度量的Romano–Wolf校正",
            "",
            to_markdown(t["romano_wolf"], 4),
            "",
        ]

    lines = [
        "# 补充分析：评级分歧高的股票之后波动是否更大",
        "",
        "由`code/run_div_volatility.py`生成，做法见ADR 0009和脚本开头的说明。这是看过结果后加做的，结论写成“补充分析显示”。",
        f"样本为共同有效样本，{months.min():%Y-%m}至{months.max():%Y-%m}共{months.nunique()}个月末、"
        f"{len(df)}个股票月份，每月{per_month.min()}至{per_month.max()}只股票。",
        "之后的波动为之后第k个月末的20日波动率，即那个月末前20个交易日日收益的标准差，单位为百分点。"
        f"月度序列Newey-West滞后{NW_LAGS}阶；Romano–Wolf校正对三种分歧度量逐统计量、逐版本、逐期分别做，"
        f"平稳块自助法平均块长{NW_LAGS + 1}个月，抽样{RW_REPS}次，种子0。",
        "结果是预测关联，不代表因果。",
        "",
        "## 按判断规则的结论",
        "",
        f"规则：控制当月波动后，之后第1个月末、主口径评级分歧行业规模中性值的Fama-MacBeth系数，"
        f"经Romano–Wolf校正在{ALPHA:.0%}水平显著为正，才写“评级分歧高的股票之后波动更大”。",
        "",
        f"- 该系数为{row['均值']:.4f}，即信号每变动一个标准差，之后波动相差这么多个百分点；NW t值{row['NW_t值']:.2f}，单独检验p值{row['单独p值']:.3f}，"
        f"校正后p值{row['RW_p值']:.3f}，{int(row['期数'])}个月。补充分析显示，**{verdict}**。{direction_note}",
        f"- 同一回归里当月20日波动率的系数为{main_fm['vol_20d系数']:.4f}（t值{main_fm['vol_20d_t']:.2f}），"
        f"对数流通市值为{main_fm['ln_mcap系数']:.4f}（t值{main_fm['ln_mcap_t']:.2f}）。"
        f"之后第1个月末20日波动率的样本平均为{df['vol_f1'].mean():.3f}个百分点，一个标准差的分歧对应的差异约为它的"
        f"{abs(row['均值']) / df['vol_f1'].mean():.2%}。",
        "",
        "第2、3个月末：",
        "",
        *later,
        "",
        *sections,
        "## 之后波动的缺失",
        "",
        "股票在之后那个月末不在月度面板里（月度面板只含当月中证800成分股），或面板最后一个月末为"
        f"{pd.read_parquet(PROCESSED / 'monthly_panel.parquet', columns=['month_end'])['month_end'].max():%Y-%m}、"
        "没有那个月末的，之后的波动为缺失，不参加当月的计算。",
        "",
        to_markdown(missing, 4),
        "",
        "## ADR没写到、由本次运行拍板的细节",
        "",
        "- **之后波动的来源。**用月度面板全部行的`vol_20d`，不只限研究样本：股票之后被标为ST或其他原因移出研究样本、"
        "但仍是中证800成分股时，仍有之后的波动。调出中证800的股票之后不在面板里，为缺失。"
        "这与收益不同，收益在调出后仍可得；波动只按任务要求取月度面板里的值，调出指数的股票因此不参加计算。",
        "- **月末日历。**第k个月末按整个月度面板的月末日历往后数，不按该股票的下一行，股票中间缺一个月时不会错位。",
        "- **单位。**之后的波动乘100，按百分点报告；当月波动在回归里每月缩尾标准化，不受单位影响。",
        "- **五分组用原始水平。**各组报告之后波动的原始平均，不像收益那样减当月平均；高减低两种口径相同。"
        "每月至少50只才分组，沿用`factor_tests.py`。",
        "- **回归门槛和缺失。**沿用`factor_tests.fama_macbeth_coefs`：每月剔除之后波动、信号、当月波动、市值或行业缺失的观测，"
        "不足100只的月份不回归；行业哑变量去掉一个基准行业。",
        "- **秩相关门槛。**每月至少30只，沿用`factor_tests.monthly_ic`。",
        "- **第2、3个月的校正。**第2、3个月也各自做Romano–Wolf校正，只作描述；结论只看第1个月。"
        "各期的月数见各表，整月缺失的月末见“之后波动的缺失”一节。",
        "- **系数显著为负时。**ADR只规定显著为正时的结论句；其余情形一律写没有证据表明评级分歧预示更大的波动，"
        "显著为负时另在结论处如实列出方向。",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(lines[lines.index("## 按判断规则的结论") + 4])
    print(f"已写出{OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
