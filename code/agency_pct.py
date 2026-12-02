"""各机构在共同有效样本内的排名百分位，以及由它算出的国内外评级差（ADR 0018）和评分、分歧的变化（ADR 0019）。

- agency_percentiles：每个月末、每家机构的得分在主口径共同有效样本内换成排名百分位，同build_ratings.month_measures；
  一只股票各家百分位的均值就是主口径的ESG评分水平，标准差就是主口径评级分歧。
- domestic_foreign_gap：国内机构（华证、Wind、商道融绿、盟浪）百分位均值减国外机构（彭博、富时）百分位均值，
  两组都至少一家才计算。
- rating_changes：月末t与t−lag_months比较，只用这只股票两个时点都有评级的机构，至少MIN_AGENCIES家；
  分歧变化为两个时点同一批机构百分位样本标准差之差，评分变化为均值之差。
"""
import pandas as pd

from build_ratings import MIN_AGENCIES, percentile_rank

DOMESTIC = ["hz", "wind", "sd", "ml"]
FOREIGN = ["bbg", "ftse"]


def agency_percentiles(pit: pd.DataFrame, common: pd.DataFrame) -> pd.DataFrame:
    """pit：month_end、code、agency、score；common：共同有效样本的month_end、code。返回month_end、code、agency、pct。"""
    p = pit.merge(common[["month_end", "code"]], on=["month_end", "code"])
    p = p.assign(pct=p.groupby(["month_end", "agency"])["score"].transform(percentile_rank))
    return p[["month_end", "code", "agency", "pct"]].reset_index(drop=True)


def domestic_foreign_gap(pct: pd.DataFrame) -> pd.DataFrame:
    """返回month_end、code、gap、n_domestic、n_foreign，只含两组都至少一家的股票。"""
    grp = pct["agency"].map(lambda a: "dom" if a in DOMESTIC else ("for" if a in FOREIGN else None))
    if grp.isna().any():
        raise ValueError("有不认识的机构")
    g = pct.assign(grp=grp).groupby(["month_end", "code", "grp"])["pct"].agg(["mean", "size"]).unstack("grp")
    g = g.dropna(subset=[("mean", "dom"), ("mean", "for")])
    out = pd.DataFrame({"gap": g[("mean", "dom")] - g[("mean", "for")],
                        "n_domestic": g[("size", "dom")].astype(int), "n_foreign": g[("size", "for")].astype(int)})
    return out.reset_index()


def rating_changes(pct: pd.DataFrame, lag_months: int = 12, min_agencies: int = MIN_AGENCIES) -> pd.DataFrame:
    """返回month_end、code、n_both、d_div、d_level，month_end为较晚的时点t。月份按年月比较。"""
    cur = pct.assign(month=pct["month_end"].dt.to_period("M"))
    prev = cur.assign(month=cur["month"] + lag_months)[["month", "code", "agency", "pct"]]
    m = cur.merge(prev, on=["month", "code", "agency"], suffixes=("_t", "_prev"))
    g = m.groupby(["month_end", "code"])
    out = pd.DataFrame({"n_both": g.size(),
                        "d_div": g["pct_t"].std(ddof=1) - g["pct_prev"].std(ddof=1),
                        "d_level": g["pct_t"].mean() - g["pct_prev"].mean()})
    out = out[out["n_both"] >= min_agencies]
    return out.reset_index()
