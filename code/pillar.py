"""华证、Wind、彭博三家的E、S、G分项分歧，规则见docs/adr/0016-pillar-divergence.md。

- load_pillar_ratings：三家的E、S、G得分和综合得分，格式同build_ratings.load_ratings（agency、code、period_end、score），
  每个分项一份。华证用季度表，Wind和彭博为年度，第t年记为t年12月。
- pillar_measures：每个月末，主口径共同有效样本中三家四个得分都有可得值的股票构成分项样本；
  在分项样本内把每家的同一得分换成排名百分位，取三家的样本标准差。C为三家综合得分的分歧。
评级可得日和实时发布起点用build_ratings的主口径（latest_available），由调用方处理。
"""
import pandas as pd

from build_ratings import XC1, annual, dedupe_ratings, percentile_rank, stock_code

AGENCIES = ["hz", "wind", "bbg"]
PILLARS = ["E", "S", "G", "C"]   # C为综合得分
PILLAR_NAMES = {"E": "环境", "S": "社会", "G": "公司治理", "C": "三家综合"}
COLUMNS = {
    "hz": {"E": "E得分", "S": "S得分", "G": "G得分", "C": "综合得分"},
    "wind": {"E": "环境得分", "S": "社会得分", "G": "治理得分", "C": "WindESG综合得分"},
    "bbg": {"E": "E得分", "S": "S得分", "G": "G得分", "C": "ESG得分"},
}


def load_pillar_ratings() -> dict[str, pd.DataFrame]:
    """{分项: agency、code、period_end、score}，缺值和非沪深A股代码删掉，同期重复按build_ratings.dedupe_ratings处理。"""
    hz = pd.read_stata(XC1 / "华证ESG" / "华证ESG季度.dta")
    wind = pd.read_stata(XC1 / "Wind ESG" / "WindESG评级2018-2025年.dta")
    bbg = pd.read_stata(XC1 / "彭博ESG" / "彭博ESG数据.dta")
    out = {}
    for p in PILLARS:
        frames = [
            pd.DataFrame({"agency": "hz", "code": stock_code(hz["stkcd"]),
                          "period_end": pd.PeriodIndex(hz["评级日期"], freq="M"),
                          "score": hz[COLUMNS["hz"][p]].astype(float)}),
            annual(wind, "wind", "stkcd", "year", wind[COLUMNS["wind"][p]]),
            annual(bbg, "bbg", "stkcd", "year", bbg[COLUMNS["bbg"][p]]),
        ]
        r = pd.concat(frames, ignore_index=True).dropna(subset=["code", "score"])
        out[p], _ = dedupe_ratings(r)
    return out


def pillar_measures(pits: dict[str, pd.DataFrame], common: pd.DataFrame) -> pd.DataFrame:
    """pits：{分项: month、agency、code、score}，即每月最新可得的一期；common：主口径共同有效样本的month、code。

    返回common的每一行，加in_pillar和div_E、div_S、div_G、div_C；不在分项样本的股票分歧为缺失。
    """
    wide = []
    for p in PILLARS:
        w = pits[p].pivot_table(index=["month", "code"], columns="agency", values="score")
        w = w.reindex(columns=AGENCIES)
        w.columns = [f"{p}_{a}" for a in AGENCIES]
        wide.append(w)
    w = common[["month", "code"]].merge(pd.concat(wide, axis=1).reset_index(), on=["month", "code"], how="left")
    score_cols = [f"{p}_{a}" for p in PILLARS for a in AGENCIES]
    w["in_pillar"] = w[score_cols].notna().all(axis=1)
    for p in PILLARS:
        w[f"div_{p}"] = float("nan")
    inside = w[w["in_pillar"]]
    for _, g in inside.groupby("month"):
        for p in PILLARS:
            pct = g[[f"{p}_{a}" for a in AGENCIES]].apply(percentile_rank)
            w.loc[g.index, f"div_{p}"] = pct.std(axis=1, ddof=1)
    return w[["month", "code", "in_pillar", *[f"div_{p}" for p in PILLARS]]]
