"""补充样本（ADR 0014）共用的常量和核对函数。

补充样本从2015年1月末起，加工结果是文件名加_long的一组文件（build_daily.py、build_panel.py、
build_ratings.py加--long生成）。2019年起这些文件要与主样本的文件一致，用compare_overlap核对。
"""
import numpy as np
import pandas as pd

LONG_FIRST = pd.Period("2015-01", "M")
MAIN_FIRST = pd.Period("2019-01", "M")


def compare_overlap(new: pd.DataFrame, old: pd.DataFrame, keys: list[str], start: str,
                    month_col: str = "month_end") -> pd.DataFrame:
    """new和old在start所在月份及以后的逐列比较。

    按keys对齐，两边都缺失算相同。数值列报最大绝对差和不同的行数，其余列只报不同的行数。
    返回每列一行；只在一边出现的行数放在attrs["只在一边的行数"]。
    """
    first = pd.Period(start, "M")
    new = new[new[month_col].dt.to_period("M") >= first]
    old = old[old[month_col].dt.to_period("M") >= first]
    m = new.merge(old, on=keys, how="outer", suffixes=("_new", "_old"), indicator=True)
    one_side = int((m["_merge"] != "both").sum())
    m = m[m["_merge"] == "both"]
    rows = []
    for col in [c for c in old.columns if c not in keys and c in new.columns]:
        a, b = m[f"{col}_new"], m[f"{col}_old"]
        both_na = a.isna() & b.isna()
        row = {"列": col}
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) \
                and not pd.api.types.is_bool_dtype(a):
            gap = (a.astype(float) - b.astype(float)).abs()
            differ = ~both_na & (gap.isna() | (gap > 0))
            row["最大绝对差"] = float(gap[~both_na].max()) if (~both_na).any() else 0.0
        else:
            differ = ~both_na & (a.astype(object) != b.astype(object))
            row["最大绝对差"] = np.nan
        row["不同的行数"] = int(differ.sum())
        row["一边缺失的行数"] = int((a.isna() != b.isna()).sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["只在一边的行数"] = one_side
    out.attrs["共同行数"] = len(m)
    return out


def overlap_failures(table: pd.DataFrame, tol: float, ignore: list[str] = ()) -> list[str]:
    """compare_overlap结果里不合格的列名。

    数值列最大绝对差超过tol、其他列有不同的行、任何列有一边缺失的行，都算不合格；ignore里的列不看。
    有只在一边出现的行时，结果里加“只在一边的行”。
    """
    bad = []
    for _, r in table[~table["列"].isin(ignore)].iterrows():
        numeric = pd.notna(r["最大绝对差"])
        if r["一边缺失的行数"] > 0 or (numeric and r["最大绝对差"] > tol) or (not numeric and r["不同的行数"] > 0):
            bad.append(r["列"])
    if table.attrs.get("只在一边的行数", 0):
        bad.append("只在一边的行")
    return bad
