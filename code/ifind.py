"""读同花顺iFinD导出的表：华证ESG等级（ADR 0010）和中证800月末成分权重（ADR 0011）。

原始文件在data/raw/ifind_20261130/，取数和核对见data/数据来源记录.md 2026-11-30的各条。
- 有的文件前几行是标题和“数据来源”说明，表尾还有一行说明：以“证券代码”所在行为表头，
  只保留代码形如600000.SH的行。
- 日期有20251231和2025-12-31两种写法。
- 代码转成BaoStock格式sh.600000；中航电测在iFinD里是新代码302132，BaoStock是300114。
- 华证等级九档C至AAA，从低到高换成1至9的序数。iFinD按季末标注期次，对应XC1早两个月的一期，
  所以期末月份记为季末月份减2，之后按build_ratings的华证规则起用。
"""
import re
from pathlib import Path

import pandas as pd

from common import RAW, to_ns

IFIND = RAW / "ifind_20261130"
HZ_GRADES = ["C", "CC", "CCC", "B", "BB", "BBB", "A", "AA", "AAA"]
RENAMED = {"302132": "300114"}   # iFinD新代码 -> BaoStock代码
CODE_RE = re.compile(r"^\d{6}\.(SH|SZ|BJ)$")


def read_ifind_table(path: Path) -> pd.DataFrame:
    """读一个iFinD导出表的第一个工作表，以“证券代码”所在行为表头，只留代码合规的行，全部按字符串读。"""
    raw = pd.read_excel(path, header=None, dtype=str)
    hits = raw.index[raw.apply(lambda r: (r == "证券代码").any(), axis=1)]
    if len(hits) == 0:
        raise ValueError(f"{path}里找不到“证券代码”表头")
    head = hits[0]
    out = raw.iloc[head + 1:].copy()
    out.columns = [str(c).strip() for c in raw.iloc[head]]
    out = out[out["证券代码"].fillna("").str.strip().str.match(CODE_RE)]
    out["证券代码"] = out["证券代码"].str.strip()
    return out.reset_index(drop=True)


def ifind_to_bs(codes: pd.Series) -> pd.Series:
    """600000.SH转sh.600000，000001.SZ转sz.000001；北交所等其他交易所为缺失。"""
    num = codes.str[:6].replace(RENAMED)
    exch = codes.str[-2:]
    out = pd.Series(pd.NA, index=codes.index, dtype=object)
    out[exch == "SH"] = "sh." + num[exch == "SH"]
    out[exch == "SZ"] = "sz." + num[exch == "SZ"]
    return out


def parse_ifind_date(s: pd.Series) -> pd.Series:
    """20251231和2025-12-31两种写法都转成Timestamp。"""
    t = s.astype(str).str.strip().str.replace("-", "", regex=False).str[:8]
    return pd.to_datetime(t, format="%Y%m%d")


def drop_renamed_duplicates(t: pd.DataFrame) -> pd.DataFrame:
    """同一日期新旧代码都有记录时（如华证表里302132.SZ和300114.SZ并存），删掉新代码那一行，保留BaoStock用的代码。

    日期先按parse_ifind_date统一，20251231和2025-12-31算同一天。
    """
    num = t["证券代码"].str[:6]
    dates = parse_ifind_date(t["日期"])
    old = set(zip(num, dates))
    renamed = num.isin(list(RENAMED)) & pd.Series([(RENAMED.get(n), d) in old for n, d in zip(num, dates)],
                                                 index=t.index)
    return t[~renamed].reset_index(drop=True)


def hz_grade_ordinal(grades: pd.Series) -> pd.Series:
    """华证等级从低到高换成1至9；空值和不认识的等级为缺失。"""
    order = {g: i + 1 for i, g in enumerate(HZ_GRADES)}
    return grades.astype("string").str.strip().map(order).astype(float)


def hz_period_end(dates: pd.Series) -> pd.Series:
    """iFinD季末日期对应的XC1期末月份：季末月份减2。"""
    return dates.dt.to_period("M") - 2


def load_hz_ifind() -> pd.DataFrame:
    """iFinD华证等级，2014Q4至2025Q4，返回agency、code、period_end、score（序数），与build_ratings.load_ratings同格式。"""
    files = sorted((IFIND / "华证ESG").glob("*.xlsx"))
    t = drop_renamed_duplicates(pd.concat([read_ifind_table(f) for f in files], ignore_index=True))
    out = pd.DataFrame({"agency": "hz", "code": ifind_to_bs(t["证券代码"]),
                        "period_end": hz_period_end(parse_ifind_date(t["日期"])),
                        "score": hz_grade_ordinal(t["华证ESG评级"])})
    out = out.dropna(subset=["code", "score"]).drop_duplicates(["code", "period_end", "score"])
    if out.duplicated(["code", "period_end"]).any():
        raise ValueError("iFinD华证同一股票同一期有不同等级")
    return out.reset_index(drop=True)


def load_index_weights() -> pd.DataFrame:
    """iFinD F9的中证800月末成分权重，返回month_end（Timestamp）、code、weight（小数，每月合计约为1）。"""
    files = sorted((IFIND / "中证800成分权重").glob("*.xlsx"))
    t = pd.concat([read_ifind_table(f) for f in files], ignore_index=True)
    out = pd.DataFrame({"month_end": to_ns(parse_ifind_date(t["日期"])), "code": ifind_to_bs(t["证券代码"]),
                        "weight": t["权重(%)"].astype(float) / 100})
    if out["code"].isna().any() or out.duplicated(["month_end", "code"]).any():
        raise ValueError("中证800权重有无法转换的代码或重复行")
    return out


# ---------- ADR 0013：中诚信、秩鼎、同花顺 ----------

ZCX_GRADES = ["C", "CC", "CCC", "B-", "B", "B+", "BB-", "BB", "BB+", "BBB-", "BBB", "BBB+",
              "A-", "A", "A+", "AA-", "AA", "AA+", "AAA"]
# 第一条可用评级的期末月份，依据见docs/data-notes.md“iFinD另取的三家评级”
EXTRA_FIRST = {"ths": pd.Period("2022-09", "M"), "zcx": pd.Period("2021-12", "M"), "zd": pd.Period("2022-06", "M")}
EXTRA_NAMES = {"ths": "同花顺", "zcx": "中诚信", "zd": "秩鼎"}
THS_LAG = {3: 2, 6: 3, 9: 2, 12: 5}   # 报告期月份到起用月份：一季报5月末、中报9月末、三季报11月末、年报次年5月末


def extra_available(agency: str, period_end: pd.Series) -> pd.Series:
    """三家评级的起用月份（ADR 0013）。同花顺按报告期月份查THS_LAG，中诚信第t年加7个月，秩鼎季末期次加1个月。"""
    if agency == "ths":
        lag = period_end.dt.month.map(THS_LAG)
        if lag.isna().any():
            raise ValueError("同花顺报告期不是季末")
        return pd.Series([p + int(k) for p, k in zip(period_end, lag)], index=period_end.index)
    if agency == "zcx":
        return period_end + 7
    if agency == "zd":
        return period_end + 1
    raise ValueError(f"未知机构{agency}")


def load_extra_agency(agency: str) -> pd.DataFrame:
    """读一家iFinD评级，返回agency、code、period_end、available_month、score，只留EXTRA_FIRST及以后的期次。"""
    folder, col, scale = {"ths": ("同花顺ESG", "同花顺ESG总评分", None),
                          "zcx": ("中诚信ESG", "中诚信ESG评级", ZCX_GRADES),
                          "zd": ("秩鼎ESG", "秩鼎ESG评级", HZ_GRADES)}[agency]
    files = sorted((IFIND / folder).glob("*.xlsx"))
    t = drop_renamed_duplicates(pd.concat([read_ifind_table(f) for f in files], ignore_index=True))
    if scale is None:
        score = pd.to_numeric(t[col], errors="coerce")
    else:
        order = {g: i + 1 for i, g in enumerate(scale)}
        score = t[col].astype("string").str.strip().map(order).astype(float)
    out = pd.DataFrame({"agency": agency, "code": ifind_to_bs(t["证券代码"]),
                        "period_end": parse_ifind_date(t["日期"]).dt.to_period("M"), "score": score})
    out = out.dropna(subset=["code", "score"])
    out = out[out["period_end"] >= EXTRA_FIRST[agency]].reset_index(drop=True)
    if out.duplicated(["code", "period_end"]).any():
        raise ValueError(f"{agency}同一股票同一期有多条")
    out["available_month"] = extra_available(agency, out["period_end"])
    return out


def latest_by_available(r: pd.DataFrame, months) -> pd.DataFrame:
    """每个月末、每家机构起用月份不晚于该月的最新一期，股票在这一期没有评级就视为没有，与build_ratings.latest_available
    的规则相同，只是起用月份已逐行给出。r：agency、code、period_end、available_month、score。返回month加r的各列。"""
    out = []
    for agency, g in r.groupby("agency"):
        periods = g.drop_duplicates("period_end").set_index("period_end")["available_month"].sort_index()
        for m in months:
            usable = periods[periods <= m]
            if len(usable):
                out.append(g[g["period_end"] == usable.index[-1]].assign(month=m))
    cols = ["month", "agency", "code", "period_end", "available_month", "score"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
