"""第3章3.5节需要、但单因子检验结果文件里没有的描述性统计。

数据含义：data/processed/下由build_panel.py和build_esg.py生成的月度面板和ESG指标，评级原始数据取自
data/raw/mendeley_krnfm86389/。时点处理沿用主流程：调仓日为月末，第t年评级从t+1年1月末起使用，
百分位在评级齐全的研究样本里按月计算。本脚本只读数据，不改动code/下的任何文件。

输出到本目录：
- sample_by_year.csv       研究样本和各口径共同有效样本每年的股票数（表3-1、表3-6）
- agency_coverage.csv      各机构每年覆盖的研究样本股票数
- esg_distribution.csv     评级分歧和ESG评分水平的整体分布
- esg_by_year.csv          分歧和水平的逐年均值、标准差、两者的截面相关
- agency_corr.csv          三家机构评级的两两秩相关（每年1月末截面）
- div_persistence.csv      评级分歧相邻月份的截面秩相关
- key_numbers.csv          正文引用的样本量和参照值
- single_factor_tables.md  单因子检验结果表，全部由results/factor_tests/下的CSV转成，不改动数字
- chapter_tables.md        第3章各表，列名和行名改成正文用词，数字不变，每张表前有表号标记
- summary.md               上述统计的汇总，供写作引用
运行：PYTHONPATH=code uv run python results/chapter3_stats/make_chapter3_stats.py
稿件里的数字是否与这些结果一致：uv run python results/chapter3_stats/check_chapter3_numbers.py
"""
import numpy as np
import pandas as pd

from build_esg import DATA_DIR
from build_panel import FACTORS
from common import ROOT
from dataset import available_factors, load_months
from esg import AGENCY_NAMES, MAIN_AGENCIES, ROBUST_AGENCIES, load_ratings, rating_year

OUT = ROOT / "results" / "chapter3_stats"
FT = ROOT / "results" / "factor_tests"
SEED = 20260113
N_PERM = 20


def md(df: pd.DataFrame, digits: int = 3) -> str:
    """转成Markdown表格；整数和字符串原样输出，浮点数保留指定位数。"""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.astype(object).iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sample_by_year(df: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    """各口径每年的月均股票数。共同有效样本要求评级齐全且十一个传统因子都不缺失。

    晚用口径有的月份没有共同有效样本，月均只对有样本的月份计算。
    """
    d = df.assign(year=df["month_end"].dt.year)
    full = d[factors].notna().all(axis=1)
    d["common"] = d["ok"] & full
    d["common_4"] = d["ok_4"] & full
    d["common_may"] = d["ok_may"] & full

    rows = []
    for year, g in d.groupby("year"):
        monthly = g.groupby("month_end").agg(
            sample=("code", "size"), rated=("ok", "sum"), common=("common", "sum"),
            common_4=("common_4", "sum"), common_may=("common_may", "sum"))
        rows.append({
            "年份": year, "调仓月数": len(monthly),
            "研究样本": monthly["sample"].mean(),
            "研究样本月最少": int(monthly["sample"].min()), "研究样本月最多": int(monthly["sample"].max()),
            "研究样本年内不同股票数": g["code"].nunique(),
            "评级齐全": monthly["rated"].mean(),
            "共同有效样本": monthly["common"].mean(),
            "共同有效样本月最少": int(monthly["common"].min()),
            "共同有效样本月最多": int(monthly["common"].max()),
            "四家口径": monthly["common_4"].mean(), "晚用口径": monthly["common_may"].where(lambda x: x > 0).mean(),
            "年内不同股票数": g.loc[g["common"], "code"].nunique(),
        })
    total = d.groupby("month_end").agg(
        sample=("code", "size"), rated=("ok", "sum"), common=("common", "sum"),
        common_4=("common_4", "sum"), common_may=("common_may", "sum"))
    rows.append({
        "年份": "全期", "调仓月数": len(total), "研究样本": total["sample"].mean(),
        "研究样本月最少": int(total["sample"].min()), "研究样本月最多": int(total["sample"].max()),
        "研究样本年内不同股票数": d["code"].nunique(),
        "评级齐全": total["rated"].mean(), "共同有效样本": total["common"].mean(),
        "共同有效样本月最少": int(total["common"].min()), "共同有效样本月最多": int(total["common"].max()),
        "四家口径": total["common_4"].mean(), "晚用口径": total["common_may"].where(lambda x: x > 0).mean(),
        "年内不同股票数": d.loc[d["common"], "code"].nunique(),
    })
    out = pd.DataFrame(rows)
    out.insert(out.columns.get_loc("共同有效样本") + 1, "共同有效样本占研究样本(%)",
               out["共同有效样本"] / out["研究样本"] * 100)
    return out


def agency_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """每年研究样本中各机构有评级的月均股票数（评级年度按主口径的起用规则确定）。"""
    ratings = load_ratings(DATA_DIR)
    wide = ratings.pivot_table(index=["code", "rating_year"], columns="agency", values="score")
    wide = wide.reindex(columns=ROBUST_AGENCIES).reset_index()
    k = df[["month_end", "code"]].copy()
    k["rating_year"] = rating_year(k["month_end"], 1)
    m = k.merge(wide, on=["code", "rating_year"], how="left")
    # 与esg_monthly里的共同有效样本标记核对：三家齐全的股票月份应一致
    both = df[["month_end", "code", "ok"]].merge(m, on=["month_end", "code"])
    assert (both[MAIN_AGENCIES].notna().all(axis=1) == both["ok"]).all(), "覆盖统计与esg_monthly不一致"
    m["year"] = m["month_end"].dt.year
    per_month = m.groupby(["year", "month_end"]).agg(
        研究样本=("code", "size"), **{AGENCY_NAMES[a]: (a, "count") for a in ROBUST_AGENCIES})
    out = per_month.groupby("year").mean()
    out.insert(0, "使用的评级年度", m.groupby("year")["rating_year"].first())
    out.insert(0, "年份", out.index)
    out = out.reset_index(drop=True)
    for a in ROBUST_AGENCIES:
        out[f"{AGENCY_NAMES[a]}覆盖率(%)"] = out[AGENCY_NAMES[a]] / out["研究样本"] * 100
    return out


def percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """在评级齐全的研究样本里按月重算排名百分位，并核对与esg_monthly的分歧、水平一致。"""
    ok = df[df["ok"]].copy()
    scores = [f"score_{a}" for a in MAIN_AGENCIES]
    pct = ok.groupby("month_end")[scores].rank(pct=True, method="average")
    pct.columns = [f"p_{a}" for a in MAIN_AGENCIES]
    ok = ok.join(pct)
    p = ok[list(pct.columns)]
    assert np.allclose(p.mean(axis=1), ok["esg_level"]) and np.allclose(p.std(axis=1), ok["esg_div"]), \
        "重算的百分位与esg_monthly不一致"
    return ok


def references(ok: pd.DataFrame) -> dict:
    """参照值，用来判断评级分歧和ESG评分水平的实际数值处在什么位置。

    把三家机构的百分位在每个月内相互独立地随机打乱（每月N_PERM次），得到相互独立时评级分歧的平均值
    和ESG评分水平的标准差。单家机构百分位的标准差，是三家机构的百分位完全一致时评分水平的标准差；
    并列取平均名次，所以略低于均匀分布的0.289。
    """
    rng = np.random.default_rng(SEED)
    pcols = [f"p_{a}" for a in MAIN_AGENCIES]
    div_vals = []
    level_by_rep = [[] for _ in range(N_PERM)]
    for _, g in ok.groupby("month_end"):
        p = g[pcols].to_numpy()
        for rep in range(N_PERM):
            q = np.column_stack([p[:, 0], rng.permutation(p[:, 1]), rng.permutation(p[:, 2])])
            div_vals.append(q.std(axis=1, ddof=1).mean())
            level_by_rep[rep].append(q.mean(axis=1))
    return {"div_mean": float(np.mean(div_vals)),
            "level_sd": float(np.mean([np.concatenate(r).std(ddof=1) for r in level_by_rep])),
            "single_sd": ok[pcols].std(ddof=1).tolist()}


def fmt_months(months) -> str:
    """把月份列表写成“2020年1月至2020年4月”这样的文字；没有月份时返回“无”。"""
    months = sorted(pd.Timestamp(m) for m in months)
    if not months:
        return "无"
    first, last = months[0], months[-1]
    return f"{first.year}年{first.month}月" + (f"至{last.year}年{last.month}月" if len(months) > 1 else "")


def distribution(common: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """共同有效样本中评级分歧和ESG评分水平的整体分布和逐年情况。"""
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    rows = []
    for col, name in [("esg_div", "评级分歧"), ("esg_level", "ESG评分水平")]:
        s = common[col]
        rows.append({"变量": name, "股票月份数": len(s), "均值": s.mean(), "标准差": s.std(), "最小值": s.min(),
                     **{f"{int(q * 100)}%分位": s.quantile(q) for q in qs}, "最大值": s.max()})
    overall = pd.DataFrame(rows)

    by_year = []
    monthly_corr = common.groupby("month_end")[["esg_div", "esg_level"]].apply(lambda g: g.corr().iloc[0, 1])
    for year, g in common.groupby(common["month_end"].dt.year):
        c = monthly_corr[monthly_corr.index.year == year]
        by_year.append({"年份": year, "分歧均值": g["esg_div"].mean(), "分歧标准差": g["esg_div"].std(),
                        "分歧25%分位": g["esg_div"].quantile(0.25), "分歧中位数": g["esg_div"].median(),
                        "分歧75%分位": g["esg_div"].quantile(0.75),
                        "水平均值": g["esg_level"].mean(), "水平标准差": g["esg_level"].std(),
                        "分歧与水平的相关系数": c.mean()})
    by_year.append({"年份": "全期", "分歧均值": common["esg_div"].mean(), "分歧标准差": common["esg_div"].std(),
                    "分歧25%分位": common["esg_div"].quantile(0.25), "分歧中位数": common["esg_div"].median(),
                    "分歧75%分位": common["esg_div"].quantile(0.75),
                    "水平均值": common["esg_level"].mean(), "水平标准差": common["esg_level"].std(),
                    "分歧与水平的相关系数": monthly_corr.mean()})
    by_year = pd.DataFrame(by_year)
    return overall, by_year, monthly_corr


def agency_corr(ok: pd.DataFrame) -> pd.DataFrame:
    """主口径三家机构评级序数的两两Spearman相关，取每年1月末的截面，对应的评级年度为上一年。"""
    names = [AGENCY_NAMES[a] for a in MAIN_AGENCIES]
    jan = ok[ok["month_end"].dt.month == 1]
    rows = []
    for year, g in jan.groupby(jan["month_end"].dt.year):
        corr = g[[f"score_{a}" for a in MAIN_AGENCIES]].corr(method="spearman")
        row = {"调仓月": f"{year}年1月", "评级年度": int(g["rating_year"].iloc[0]), "股票数": len(g)}
        for i, a in enumerate(names):
            for j in range(i + 1, len(names)):
                row[f"{a}-{names[j]}"] = corr.iloc[i, j]
        rows.append(row)
    return pd.DataFrame(rows)


def persistence(ok: pd.DataFrame) -> pd.DataFrame:
    """评级分歧相邻月份的截面秩相关：1月（评级年度更换）与其余月份分开。"""
    months = sorted(ok["month_end"].unique())
    wide = ok.pivot(index="code", columns="month_end", values="esg_div")
    rows = []
    for prev, cur in zip(months[:-1], months[1:]):
        pair = wide[[prev, cur]].dropna()
        rows.append({"month_end": cur, "jan": pd.Timestamp(cur).month == 1, "n": len(pair),
                     "rho": pair[prev].rank().corr(pair[cur].rank())})
    r = pd.DataFrame(rows)
    out = r.groupby("jan").agg(月数=("rho", "size"), 平均秩相关=("rho", "mean"), 最小=("rho", "min"),
                              最大=("rho", "max")).reset_index()
    out["相邻月份"] = out["jan"].map({True: "上月为12月、当月为1月（评级年度更换）", False: "其余相邻月份"})
    return out[["相邻月份", "月数", "平均秩相关", "最小", "最大"]]


def single_factor_tables() -> str:
    """把results/factor_tests/下的CSV转成Markdown表，不改动数字。"""
    ic = pd.read_csv(FT / "ic_summary.csv")
    by_year = pd.read_csv(FT / "ic_by_year.csv")
    quint = pd.read_csv(FT / "quintiles.csv")
    fm = pd.read_csv(FT / "fama_macbeth.csv")
    rob = pd.read_csv(FT / "robustness.csv")
    parts = ["## 月度秩IC（ic_summary.csv）", md(ic), "## 评级分歧的逐年IC（ic_by_year.csv）", md(by_year),
             "## 五分组下月超额收益（quintiles.csv，只取评级分歧和ESG评分水平）",
             md(quint[quint["因子"].isin(["评级分歧", "评级分歧（行业规模中性）", "ESG评分水平",
                                          "ESG评分水平（行业规模中性）"])]),
             "## Fama-MacBeth回归（fama_macbeth.csv，只取评级分歧和ESG评分水平）",
             md(fm[fm["变量"].isin(["评级分歧", "ESG评分水平"])]),
             "## 不同口径下评级分歧的IC（robustness.csv）", md(rob)]
    return "\n\n".join(parts)


def chapter_tables(t: dict) -> str:
    """第3章用的表，列名和行名改成正文用词，数字不变。每张表前有<!-- 表号 -->标记，供拼稿使用。"""
    ic = pd.read_csv(FT / "ic_summary.csv")
    by_year = pd.read_csv(FT / "ic_by_year.csv")
    quint = pd.read_csv(FT / "quintiles.csv")
    fm = pd.read_csv(FT / "fama_macbeth.csv")
    rob = pd.read_csv(FT / "robustness.csv")
    rename_rows = {"评级分歧（行业规模中性）": "中性化后的评级分歧", "ESG评分水平（行业规模中性）": "中性化后的ESG评分水平"}
    models = {"(1) 分歧": "模型1", "(2) 分歧+水平": "模型2", "(3) 分歧+水平+传统因子+行业": "模型3"}
    keep = ["评级分歧", "中性化后的评级分歧", "ESG评分水平", "中性化后的ESG评分水平"]

    n = t["sample_by_year"]
    t1 = n[["年份", "调仓月数", "研究样本", "研究样本月最少", "研究样本月最多", "研究样本年内不同股票数"]]
    t1.columns = ["年份", "调仓月数", "月均股票数", "月最少", "月最多", "年内不同股票数"]
    t6 = n[["年份", "共同有效样本", "共同有效样本占研究样本(%)", "共同有效样本月最少", "共同有效样本月最多",
            "年内不同股票数", "四家口径", "晚用口径"]]
    t6.columns = ["年份", "主口径月均股票数", "占研究样本的比例（%）", "月最少", "月最多", "年内不同股票数",
                  "四家口径月均股票数", "晚用口径月均股票数"]
    t7 = t["agency_coverage"][["年份", "使用的评级年度", "研究样本", "华证", "Wind", "商道融绿", "盟浪"]]
    t7.columns = ["调仓年份", "使用的评级年度", "研究样本", "华证", "Wind", "商道融绿", "盟浪"]
    t8 = t["esg_by_year"].rename(columns={
        "分歧均值": "评级分歧均值", "分歧标准差": "评级分歧标准差", "分歧25%分位": "评级分歧25%分位",
        "分歧中位数": "评级分歧中位数", "分歧75%分位": "评级分歧75%分位", "水平均值": "ESG评分水平均值",
        "水平标准差": "ESG评分水平标准差", "分歧与水平的相关系数": "两者的相关系数"})
    t9 = t["agency_corr"].rename(columns={"华证-Wind": "华证与Wind", "华证-商道融绿": "华证与商道融绿",
                                          "Wind-商道融绿": "Wind与商道融绿"})
    t10 = ic.assign(因子=ic["因子"].replace(rename_rows)).rename(columns={"NW_t值": "Newey-West t值"})
    t11 = by_year.rename(columns={"t值": "普通t值"})
    t12 = quint.assign(因子=quint["因子"].replace(rename_rows))
    t12 = t12[t12["因子"].isin(keep)].rename(columns={"高减低(%)": "第5组减第1组", "高减低NW_t值": "第5组减第1组的Newey-West t值"})
    t13 = fm[fm["变量"].isin(["评级分歧", "ESG评分水平"])].assign(模型=lambda x: x["模型"].map(models))
    t13 = t13.rename(columns={"NW_t值": "Newey-West t值", "系数均值(%)": "系数均值（%）"})
    t14 = rob.rename(columns={"NW_t值": "Newey-West t值"})
    tables = {"表3-1": (t1, 1), "表3-6": (t6, 1), "表3-7": (t7, 1), "表3-8": (t8, 3), "表3-9": (t9, 3),
              "表3-10": (t10, 3), "表3-11": (t11, 3), "表3-12": (t12, 3), "表3-13": (t13, 3), "表3-14": (t14, 3)}
    return "\n\n".join(f"<!-- {name} -->\n{md(tab, digits)}" for name, (tab, digits) in tables.items())


def main():
    df = load_months()
    labeled = df[df["has_label"] & df["ok"]]
    factors = available_factors(labeled)
    assert factors == FACTORS, f"可用的传统因子与预期不同：{factors}"

    by_year_n = sample_by_year(df, factors)
    coverage = agency_coverage(df)
    ok = percentiles(df)
    common = ok[ok[factors].notna().all(axis=1)]
    overall, by_year_esg, monthly_corr = distribution(common)
    corr = agency_corr(ok)
    persist = persistence(ok)
    ref = references(ok)

    n_tests = int((labeled[factors].notna().all(axis=1)).sum())
    n_fm12 = len(labeled.dropna(subset=["ret_next", "esg_div", "esg_level"]))
    n_fm3 = len(labeled.dropna(subset=["ret_next", "esg_div", "esg_level", *factors, "industry"]))
    n_4 = int((df["has_label"] & df["ok_4"]).sum())
    n_may = int((df["has_label"] & df["ok_may"]).sum())
    no_may = fmt_months(df.loc[~df.groupby("month_end")["ok_may"].transform("any"), "month_end"].unique())
    n_months_all, n_months_label = df["month_end"].nunique(), labeled["month_end"].nunique()

    # 正文引用、结果文件里没有现成表格的数字，供check_chapter3_numbers.py核对稿件
    key_numbers = pd.DataFrame([
        ("调仓日数", f"{n_months_all}"), ("有下月收益的调仓日数", f"{n_months_label}"),
        ("共同有效样本股票月份", f"{len(common)}"), ("有下月收益的共同有效样本股票月份", f"{n_tests}"),
        ("单因子检验样本股票月份", f"{len(labeled)}"), ("Fama-MacBeth模型1和模型2的样本", f"{n_fm12}"),
        ("Fama-MacBeth模型3的样本", f"{n_fm3}"), ("四家口径检验样本", f"{n_4}"), ("晚用口径检验样本", f"{n_may}"),
        ("相互独立时评级分歧的均值", f"{ref['div_mean']:.3f}"),
        ("相互独立时ESG评分水平的标准差", f"{ref['level_sd']:.3f}"),
        ("单家机构百分位的标准差", f"{np.mean(ref['single_sd']):.3f}"),
    ], columns=["名称", "数值"])
    tables = {"sample_by_year": by_year_n, "agency_coverage": coverage, "esg_distribution": overall,
              "esg_by_year": by_year_esg, "agency_corr": corr, "div_persistence": persist,
              "key_numbers": key_numbers}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    (OUT / "single_factor_tables.md").write_text(single_factor_tables() + "\n", encoding="utf-8")
    (OUT / "chapter_tables.md").write_text(chapter_tables(tables) + "\n", encoding="utf-8")

    pair_cols = [c for c in corr.columns if "-" in c]
    summary = "\n\n".join([
        "# 第3章3.5节的补充统计",
        "由make_chapter3_stats.py生成，只读data/processed/和data/raw/mendeley_krnfm86389/。",
        f"- 调仓日{n_months_all}个（{df['month_end'].min():%Y-%m}至{df['month_end'].max():%Y-%m}），其中有下月收益的{n_months_label}个。"
        f"共同有效样本指研究样本中机构组合各家都有评级、{len(factors)}个传统因子都不缺失的股票月份。",
        f"- 主口径共同有效样本：{int(by_year_n.iloc[-1]['调仓月数'])}个调仓日共{len(common)}个股票月份；"
        f"有下月收益的{n_months_label}个月共{n_tests}个股票月份。",
        f"- 单因子检验使用评级齐全且有下月收益的{len(labeled)}个股票月份，"
        f"传统因子缺失的{len(labeled) - n_tests}个股票月份只在涉及该因子的检验中剔除。",
        f"- Fama-MacBeth回归的样本：模型1和模型2为{n_fm12}个股票月份，模型3要求{len(factors)}个传统因子和行业都不缺失，"
        f"为{n_fm3}个。稳健性检验里四家口径为{n_4}个、晚用口径为{n_may}个股票月份（各自评级齐全且有下月收益）。",
        f"- 评级分歧的参照值：三家机构的百分位在每个月内相互独立打乱，评级分歧的平均值为{ref['div_mean']:.3f}，"
        f"ESG评分水平的标准差为{ref['level_sd']:.3f}（每月{N_PERM}次打乱，随机种子{SEED}）。"
        f"三家机构各自百分位的标准差为{'、'.join(f'{x:.3f}' for x in ref['single_sd'])}，"
        "百分位完全一致时ESG评分水平的标准差就等于这个数。",
        f"## 表3-1、表3-6 研究样本和各口径共同有效样本每年的月均股票数（晚用口径在{no_may}无共同有效样本，月均按有样本的月份计算）", md(by_year_n, 1),
        "## 各机构每年覆盖的研究样本月均股票数", md(coverage, 1),
        "## 评级分歧和ESG评分水平的整体分布（共同有效样本）", md(overall),
        "## 逐年分布与相关（共同有效样本，相关系数为月度截面Pearson相关的年内均值）", md(by_year_esg),
        f"月度截面相关系数的范围：{monthly_corr.min():.3f}至{monthly_corr.max():.3f}。",
        "## 三家机构评级序数的两两Spearman相关（评级齐全的研究样本，每年1月末截面）", md(corr),
        f"两两相关的范围：{corr[pair_cols].min().min():.3f}至{corr[pair_cols].max().max():.3f}。",
        "## 评级分歧相邻月份的截面秩相关（评级齐全的研究样本）", md(persist),
    ])
    (OUT / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
