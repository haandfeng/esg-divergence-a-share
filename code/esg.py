"""整理ESG评级，计算评级分歧和ESG评分水平。

数据来自Mendeley Data公开的论文复制数据 ESG Rating Disagreement and Bank Loans
（DOI 10.17632/krnfm86389.1，CC BY 4.0），按机构分文件给出2017—2024年各公司的年度评级。
文件与机构的对应：ssi为华证，wind为Wind，syntao为商道融绿，susallwave为盟浪。

计算步骤为旧数据阶段ADR 0002的设定（旧数据阶段，该ADR已删除，原文见git提交91dfe1a），新设计见docs/adr/0006-multi-agency-ratings-and-availability.md：
1. 各机构的等级按从低到高换成序数，例如华证的C为1、AAA为9。
2. 第t年的评级从t+1年1月末的调仓日起使用，用满12个月；稳健性检验改为从t+1年5月末起使用。
3. 每个月末，在研究样本里机构组合内各家都有评级的股票中，把每家的序数换成排名百分位，并列取平均名次。
4. 同一股票各家百分位的标准差为评级分歧，平均值为ESG评分水平。缺任何一家的股票不进入共同有效样本。
"""
import pandas as pd

from factors import to_bs_code

# 各机构的等级从低到高排列，序数为位置加1
GRADE_SCALES = {
    "hz": ["C", "CC", "CCC", "B", "BB", "BBB", "A", "AA", "AAA"],
    "wind": ["CCC", "B", "BB", "BBB", "A", "AA", "AAA"],
    "sd": ["D", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"],
    "ml": ["D", "C", "CC", "CCC", "B-", "B", "B+", "BB-", "BB", "BB+",
           "BBB-", "BBB", "BBB+", "A-", "A", "A+", "AA-", "AA", "AA+", "AAA"],
}
AGENCY_NAMES = {"hz": "华证", "wind": "Wind", "sd": "商道融绿", "ml": "盟浪"}
FILES = {"hz": ("ssi.dta", "ssi"), "wind": ("wind.dta", "wind"),
         "sd": ("syntao.dta", "syntao"), "ml": ("susallwave.dta", "susallwave")}
MAIN_AGENCIES = ["hz", "wind", "sd"]
ROBUST_AGENCIES = ["hz", "wind", "sd", "ml"]


def grade_to_score(grades: pd.Series, agency: str) -> pd.Series:
    """把等级换成序数；空值和不在等级表里的取值为缺失。"""
    order = {g: i + 1 for i, g in enumerate(GRADE_SCALES[agency])}
    return grades.astype(str).str.strip().map(order)


def ratings_from_frame(df: pd.DataFrame, agency: str, grade_col: str) -> pd.DataFrame:
    """把一家机构的原始表（含id、year和等级列）整理成code、rating_year、agency、score。

    id是去掉前导零的数字代码。同一公司同一年度有多条记录时（华证有约400组），
    数据没有给出发布先后，取序数的平均值。
    """
    df = df.dropna(subset=["id", "year"])
    out = pd.DataFrame({
        "code": to_bs_code(df["id"].astype("int64").astype(str)),
        "rating_year": df["year"].astype("int64"),
        "agency": agency,
        "score": grade_to_score(df[grade_col], agency),
    }).dropna(subset=["code", "score"])
    return out.groupby(["code", "rating_year", "agency"], as_index=False)["score"].mean()


def load_ratings(data_dir) -> pd.DataFrame:
    """读取四家机构的年度评级。"""
    frames = []
    for agency, (fname, col) in FILES.items():
        raw = pd.read_stata(data_dir / fname, convert_categoricals=False)
        frames.append(ratings_from_frame(raw, agency, col))
    return pd.concat(frames, ignore_index=True)


def rating_year(month_end: pd.Series, first_month: int) -> pd.Series:
    """调仓月末对应的评级年度：第t年的评级从t+1年first_month月末起使用，用满12个月。"""
    year = month_end.dt.year
    return (year - 1).where(month_end.dt.month >= first_month, year - 2)


def divergence(keys: pd.DataFrame, ratings: pd.DataFrame, agencies: list[str],
               first_month: int = 1) -> pd.DataFrame:
    """计算每个（月末，股票）的评级分歧和ESG评分水平。

    keys：研究样本中的month_end、code。只保留机构组合内各家都有评级的行，即共同有效样本；
    每个月末在这些行里把各家的序数换成排名百分位，再取标准差和平均值。
    返回month_end、code、rating_year、各家序数score_<机构>、esg_level、esg_div。
    """
    k = keys[["month_end", "code"]].copy()
    k["rating_year"] = rating_year(k["month_end"], first_month)
    wide = (ratings[ratings["agency"].isin(agencies)]
            .pivot_table(index=["code", "rating_year"], columns="agency", values="score")
            .reindex(columns=agencies).reset_index())
    m = k.merge(wide, on=["code", "rating_year"], how="inner").dropna(subset=agencies)
    pct = m.groupby("month_end")[agencies].rank(pct=True, method="average")
    m["esg_level"] = pct.mean(axis=1)
    m["esg_div"] = pct.std(axis=1)
    return m.rename(columns={a: f"score_{a}" for a in agencies}).reset_index(drop=True)
