"""实验五：评级分歧的负相关是否集中在小市值、流动性差的股票，按ADR 0007"选定的实验五"事先写定的做法。

样本、月份和收益与实验二相同：共同有效样本（ADR 0006），2019年1月至2025年12月的月末，下月收益。
信号为主口径评级分歧div_sd，原始值和行业规模中性两套；中性化沿用run_esg_signals.load，在整个共同有效样本内做，
分两半后不重新中性化。
分组变量：对数流通市值ln_mcap，和Amihud非流动性（月末前20个交易日里|日收益|/成交额的平均，不足15天为缺失，
只用正常交易日，由data/processed/daily.parquet现算，不写回processed）。每月按分组变量的中位数分两半，
严格高于中位数的为大市值一半或流动性差的一半；分组变量缺失的股票不参与这个分组变量下的比较。
每一半内算评级分歧与下月收益的秩IC和五分组高减低（等权），比较小市值一半减大市值一半、
流动性差一半减流动性好一半的差。月度序列的t值用Newey-West标准误、滞后3阶。
判断：秩IC之差在5%水平显著为负，才说负相关集中在该类股票；高减低之差作辅助。不做时点变体和子样本。
时点：评级按可得日对齐，已在build_ratings.py里完成；市值和Amihud只用到月末当天的收盘数据；收益都在月末之后。

输出：results/div_risk/下的CSV表和summary.md
运行：uv run python code/run_div_risk.py（先运行build_daily.py、build_panel.py和build_ratings.py）
"""
import pandas as pd
from scipy.stats import norm

from common import PROCESSED, ROOT
from div_risk import AMIHUD_MIN_DAYS, AMIHUD_WINDOW, amihud, half_comparison
from factor_tests import NW_LAGS, nw_mean_t
from run_esg_signals import label, load, to_markdown

OUT_DIR = ROOT / "results" / "div_risk"
SIGNALS = ["div_sd", "div_sd_neu"]
# 分组变量：(列名, 名称, 关注一半是否为上半, 关注一半名称, 另一半名称)
SPLITS = {"ln_mcap": ("对数流通市值", False, "小市值一半", "大市值一半"),
          "amihud": ("Amihud非流动性", True, "流动性差一半", "流动性好一半")}
ALPHA = 0.05
# 秩IC每月至少的股票数和五分组的组数，与factor_tests.py的默认值相同；五分组每组至少10只
MIN_OBS = 30
N_GROUPS = 5


def add_amihud(df: pd.DataFrame) -> pd.DataFrame:
    daily = pd.read_parquet(PROCESSED / "daily.parquet", columns=["date", "code", "ret", "amount", "tradestatus"])
    month_ends = pd.DatetimeIndex(sorted(df["month_end"].unique()))
    illiq = amihud(daily[daily["code"].isin(df["code"].unique())], month_ends)
    return df.merge(illiq, on=["month_end", "code"], how="left", validate="1:1")


def nw(series: pd.Series) -> tuple[float, float, float, int]:
    mean, t = nw_mean_t(series, NW_LAGS)
    return mean, t, float(2 * norm.sf(abs(t))), int(series.notna().sum())


def verdict(mean: float, p: float, focus: str) -> str:
    kind = {"小市值一半": "小市值的", "流动性差一半": "流动性差的"}[focus]
    if p < ALPHA and mean < 0:
        return f"负相关集中在{kind}股票"
    return f"没有证据表明负相关集中在{kind}股票"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_amihud(load())
    months = df["month_end"]

    rows, counts, concl = [], [], []
    for split, (sname, focus_upper, focus, other) in SPLITS.items():
        for sig in SIGNALS:
            comp = half_comparison(df, sig, split, focus_upper, n=N_GROUPS, min_obs=MIN_OBS)
            comp.to_csv(OUT_DIR / f"monthly_{split}_{sig}.csv", index_label="month_end")
            row = {"分组变量": sname, "信号": label(sig)}
            for col, name in [("关注一半IC", f"{focus}IC"), ("另一半IC", f"{other}IC"), ("IC之差", "IC之差"),
                              ("关注一半高减低", f"{focus}高减低(%)"), ("另一半高减低", f"{other}高减低(%)"),
                              ("高减低之差", "高减低之差(%)")]:
                mean, t, p, n = nw(comp[col])
                scale = 100 if "高减低" in col else 1
                row[name.replace(focus, "关注一半").replace(other, "另一半")] = mean * scale
                row[f"{name.replace(focus, '关注一半').replace(other, '另一半')}_t"] = t
                if col == "IC之差":
                    row["IC之差_p"], row["月数"] = p, n
                    concl.append({"分组变量": sname, "信号": label(sig), "差的方向": f"{focus}减{other}",
                                  "IC之差": mean, "NW_t值": t, "p值": p, "月数": n,
                                  "结论": verdict(mean, p, focus),
                                  "两半": f"{focus}的秩IC为{row['关注一半IC']:.4f}（t值{row['关注一半IC_t']:.2f}），"
                                          f"{other}为{row['另一半IC']:.4f}（t值{row['另一半IC_t']:.2f}）"})
            rows.append(row)
            for name, col in [(focus, "关注一半股票数"), (other, "另一半股票数")]:
                c = comp[col]
                counts.append({"分组变量": sname, "信号": label(sig), "一半": name, "月数": int(c.notna().sum()),
                               "每月最少": int(c.min()), "每月最多": int(c.max()), "每月平均": float(c.mean())})

    table, counts, concl = pd.DataFrame(rows), pd.DataFrame(counts), pd.DataFrame(concl)
    table.to_csv(OUT_DIR / "half_comparison.csv", index=False)
    counts.to_csv(OUT_DIR / "half_counts.csv", index=False)
    concl.to_csv(OUT_DIR / "conclusions.csv", index=False)

    n_missing = int(df["amihud"].isna().sum())
    per_month = df.groupby("month_end").size()
    sentences = [f"- 按{r['分组变量']}分，{r['信号']}：{r['差的方向']}的秩IC之差为{r['IC之差']:.4f}，"
                 f"NW t值{r['NW_t值']:.2f}，p值{r['p值']:.3f}，{r['月数']}个月；{r['两半']}。{r['结论']}。"
                 for _, r in concl.iterrows()]
    hl_cols = ["分组变量", "信号", "关注一半高减低(%)", "关注一半高减低(%)_t", "另一半高减低(%)",
               "另一半高减低(%)_t", "高减低之差(%)", "高减低之差(%)_t"]
    ic_cols = ["分组变量", "信号", "关注一半IC", "关注一半IC_t", "另一半IC", "另一半IC_t", "IC之差", "IC之差_t",
               "IC之差_p", "月数"]
    focus_note = "；".join(f"按{v[0]}分时，关注一半为{v[2]}，另一半为{v[3]}" for v in SPLITS.values())

    lines = [
        "# 实验五：评级分歧的负相关是否集中在小市值、流动性差的股票",
        "",
        "由`code/run_div_risk.py`生成，做法见ADR 0007“选定的实验五”和脚本开头的说明。",
        f"样本为共同有效样本，{months.min():%Y-%m}至{months.max():%Y-%m}共{months.nunique()}个月末、"
        f"{len(df)}个股票月份，每月{per_month.min()}至{per_month.max()}只股票；收益为下月收益。",
        f"信号为主口径评级分歧，原始值和行业规模中性两套。{focus_note}。"
        f"差一律为关注一半减另一半，月度序列Newey-West滞后{NW_LAGS}阶，p值为双侧正态近似。",
        "IC和收益都是预测关联，不代表因果。",
        "",
        "## 按判断规则的结论",
        "",
        f"规则：秩IC之差在{ALPHA:.0%}水平显著为负，才说负相关集中在该类股票；不显著就写没有证据表明集中在该类股票。"
        "高减低之差只作辅助。",
        "",
        *sentences,
        "",
        "## 两半内的秩IC",
        "",
        to_markdown(table[ic_cols], 4),
        "",
        "## 两半内的五分组高减低",
        "",
        "每一半内按评级分歧从低到高分五组等权组合，表中为第5组减第1组的下月收益月均值。",
        "",
        to_markdown(table[hl_cols], 3),
        "",
        "## 每月两半的股票数",
        "",
        "股票数为该半内信号和下月收益都不缺失的只数。",
        "",
        to_markdown(counts, 1),
        "",
        "## ADR没写到、由本次运行拍板的细节",
        "",
        "- **中位数的样本。**每月在共同有效样本里、分组变量不缺失的股票上取中位数，不看信号和下月收益是否缺失，"
        "所以两套信号用同一个划分，划分也不依赖月末之后的信息。",
        f"- **Amihud缺失的股票。**有效交易日不足{AMIHUD_MIN_DAYS}天的，Amihud为缺失，不参与按Amihud的比较，"
        f"共{n_missing}个股票月份；按市值的比较不受影响。",
        f"- **Amihud的窗口。**只用正常交易日，最近{AMIHUD_WINDOW}个交易日，月末停牌时沿用此前最近交易日的值，"
        "与`vol_20d`一致；成交额单位为元，按中位数分组不受单位影响。",
        "- **中性化。**行业规模中性值在整个共同有效样本内中性化后再分两半，与实验二用的是同一列；"
        "两半内不重新中性化。中性值对市值做过回归，但每一半内部的市值差异仍在。",
        f"- **五分组和秩IC的门槛。**沿用`factor_tests.py`：秩IC每月至少{MIN_OBS}只，五分组每月至少{N_GROUPS * 10}只，"
        "不足的月份为缺失；高减低用当月该半样本的超额收益，与原始收益的高减低相同。",
        "- **显著性。**ADR只写5%水平，这里用Newey-West t值的双侧正态p值；不做多重检验校正，"
        "因为实验五是辅助检验，ADR没有要求校正。",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(sentences))
    print(f"已写出{OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
