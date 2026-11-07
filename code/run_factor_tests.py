"""单因子检验：评级分歧、ESG评分水平和传统因子与下月收益的关系。

样本：主口径的共同有效样本，调仓月为2020年1月至2025年11月（2025年12月暂时没有下月收益）。
检验内容：
1. 各因子的月度秩IC：均值、ICIR、Newey-West t值、为正的月份占比。评级分歧和ESG评分水平
   另报告行业和规模中性化后的IC。
2. 评级分歧的逐年IC，看关系是否稳定。
3. 五分组等权组合的下月超额收益和高减低收益。
4. Fama-MacBeth回归：评级分歧单独、加ESG评分水平、再加传统因子和行业哑变量。
5. 稳健性：四家口径和5月起用口径下评级分歧的IC。
缺失率超过30%的传统因子暂不纳入，运行时会列出；季度财务数据下载完之前，成长和杠杆因子会被跳过。

这些是全样本的描述性证据，建模时不能据此决定因子方向或做筛选。
输出：results/factor_tests/下的CSV表和summary.md
运行：uv run python code/run_factor_tests.py（先运行build_panel.py和build_esg.py）
"""
import pandas as pd

from build_panel import FACTORS
from common import PROCESSED, ROOT
from factor_tests import fama_macbeth, ic_summary, monthly_ic, neutralize, nw_mean_t, quintile_returns

OUT_DIR = ROOT / "results" / "factor_tests"
START = pd.Timestamp("2020-01-01")
MAX_MISSING = 0.30
NAMES = {
    "ep": "盈利收益率EP", "bp": "账面市值比BP", "roe": "ROE", "rev_growth": "营收增长",
    "np_growth": "净利润增长", "debt_ratio": "资产负债率", "ln_mcap": "对数流通市值",
    "mom_12_1": "12-1月动量", "rev_1m": "近1月收益", "vol_20d": "20日波动率", "turn_20d": "20日换手率",
    "esg_level": "ESG评分水平", "esg_div": "评级分歧",
    "esg_level_neutral": "ESG评分水平（行业规模中性）", "esg_div_neutral": "评级分歧（行业规模中性）",
    "esg_div_4": "评级分歧（四家）", "esg_div_may": "评级分歧（5月起用）",
}


def load() -> pd.DataFrame:
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    esg = pd.read_parquet(PROCESSED / "esg_monthly.parquet")
    df = panel.merge(esg, on=["month_end", "code"], how="inner")
    return df[df["has_label"] & (df["month_end"] >= START)]


def to_markdown(df: pd.DataFrame, digits: int = 3) -> str:
    """把表格转成Markdown，数值保留指定位数。"""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    # 先转成object，逐行取值时整数列才不会被统一成浮点数
    for _, row in df.astype(object).iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    df = load()
    main_sample = df[df["ok"]].copy()
    available = [f for f in FACTORS if main_sample[f].isna().mean() <= MAX_MISSING]
    skipped = [f for f in FACTORS if f not in available]
    if skipped:
        print(f"缺失率超过{MAX_MISSING:.0%}，暂不纳入：{[NAMES[f] for f in skipped]}")
    for f in ["esg_div", "esg_level"]:
        main_sample[f"{f}_neutral"] = neutralize(main_sample, f)

    tested = ["esg_div", "esg_div_neutral", "esg_level", "esg_level_neutral", *available]
    ic = {f: monthly_ic(main_sample, f) for f in tested}
    ic_table = pd.DataFrame([{"因子": NAMES[f], **ic_summary(ic[f])} for f in tested])

    yearly = ic["esg_div"].groupby(ic["esg_div"].index.year)
    by_year = pd.DataFrame({
        "月数": yearly.count(), "IC均值": yearly.mean(), "IC为正占比": yearly.apply(lambda s: (s > 0).mean()),
        "t值": yearly.apply(lambda s: s.mean() / s.std() * len(s) ** 0.5),
    }).rename_axis("年份").reset_index()

    q_rows = []
    for f in tested:
        q = quintile_returns(main_sample, f)
        mean, t = nw_mean_t(q["高减低"])
        q_rows.append({"因子": NAMES[f], **{f"第{i}组": q[i].mean() * 100 for i in range(1, 6)},
                       "高减低(%)": mean * 100, "高减低NW_t值": t})
    quintiles = pd.DataFrame(q_rows)

    specs = {"(1) 分歧": (["esg_div"], None),
             "(2) 分歧+水平": (["esg_div", "esg_level"], None),
             "(3) 分歧+水平+传统因子+行业": (["esg_div", "esg_level", *available], "industry")}
    fm = pd.concat([fama_macbeth(main_sample, xs, industry=ind).assign(模型=name)
                    for name, (xs, ind) in specs.items()], ignore_index=True)
    fm["变量"] = fm["变量"].map(NAMES)
    fm["系数均值(%)"] = fm.pop("系数均值") * 100
    fm = fm[["模型", "变量", "系数均值(%)", "NW_t值", "月数"]]

    robust = []
    for suffix, label in [("", "主口径"), ("_4", "四家口径"), ("_may", "5月起用")]:
        sample = df[df[f"ok{suffix}"]]
        robust.append({"口径": label, **ic_summary(monthly_ic(sample, f"esg_div{suffix}"))})
    robust = pd.DataFrame(robust)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in [("ic_summary", ic_table), ("ic_by_year", by_year), ("quintiles", quintiles),
                        ("fama_macbeth", fm), ("robustness", robust)]:
        table.to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    months = main_sample["month_end"]
    summary = "\n\n".join([
        "# 单因子检验结果",
        f"样本：主口径共同有效样本，调仓月{months.min():%Y-%m}至{months.max():%Y-%m}，"
        f"{months.nunique()}个月，{len(main_sample)}个股票月份。"
        + (f"暂未纳入（缺失过多）：{'、'.join(NAMES[f] for f in skipped)}。" if skipped else ""),
        "全样本描述性证据，建模时的因子方向和筛选只能依据训练期。",
        "## 月度秩IC", to_markdown(ic_table),
        "## 评级分歧的逐年IC", to_markdown(by_year),
        "## 五分组下月超额收益（%，相对当月样本平均）", to_markdown(quintiles),
        "## Fama-MacBeth回归（自变量每月缩尾标准化，系数为一个标准差对应的月收益差异）", to_markdown(fm),
        "## 稳健性：不同口径下评级分歧的IC", to_markdown(robust),
    ])
    (OUT_DIR / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
