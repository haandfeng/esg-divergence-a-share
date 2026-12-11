"""已核实的同一上市主体改代码关系，用于数据核对和修正版输入。

中航电测300114在2025-02-17改为中航成飞302132，持股数量不变。
公告：https://disc.static.szse.cn/disc/disk03/finalpage/2025-02-15/cedb693a-f5ee-4463-9682-ea33d406b569.PDF
内部身份采用旧代码；这不是把未来公司的信息加入历史样本，而是连接同一主体的记录。
本模块不包含换股比例不同的吸收合并，也不把它们当作简单改代码。
"""
import pandas as pd

CODE_CHANGES = {"sz.302132": ("sz.300114", pd.Timestamp("2025-02-17"))}


def identity_code(codes):
    return codes.replace({new: old for new, (old, _) in CODE_CHANGES.items()})


def connected_daily(daily):
    """连接改代码前后日线。两套历史重叠时，按当日实际使用的代码选择原记录。

    只消除已知新旧代码之间的重复；同一原始代码日期重复会报错。
    非价格字段、停牌时的有效收益均原样保留。
    """
    if daily.duplicated(["code", "date"]).any():
        raise ValueError("原始日线同一代码日期重复")
    d = daily.copy()
    d["security_code"] = d["code"]
    d["_priority"] = 0
    for new, (old, day) in CODE_CHANGES.items():
        aliases = d["security_code"].isin([new, old])
        expected = d["security_code"].eq(old).where(d["date"] < day, d["security_code"].eq(new))
        d.loc[aliases, "_priority"] = expected[aliases].astype(int)
    d["code"] = identity_code(d["code"])
    d = d.sort_values(["code", "date", "_priority"], kind="stable")
    return d.drop_duplicates(["code", "date"], keep="last").drop(columns="_priority").reset_index(drop=True)
