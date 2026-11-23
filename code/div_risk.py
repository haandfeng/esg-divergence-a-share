"""实验五用到的函数，供run_div_risk.py调用：Amihud非流动性，以及按分组变量的中位数把样本分成两半后，
两半各自的评级分歧秩IC、五分组高减低和两半之差。对应ADR 0007"选定的实验五"。

秩IC、五分组沿用factor_tests.py里的monthly_ic和quintile_returns。
"""
import pandas as pd

from factor_tests import monthly_ic, quintile_returns

# Amihud非流动性的窗口规则与factors.py里的vol_20d相同：只用正常交易的日子，最近20天，至少15天
AMIHUD_WINDOW = 20
AMIHUD_MIN_DAYS = 15


def amihud(daily: pd.DataFrame, month_ends: pd.DatetimeIndex) -> pd.DataFrame:
    """每只股票每个月末的Amihud非流动性：最近20个交易日里日收益绝对值除以成交额的平均，不足15天为缺失。

    daily含date、code、ret、amount、tradestatus列；只用tradestatus为1的日子。
    月末那天停牌的，沿用此前最近一个交易日的值，与vol_20d的做法相同。成交额单位为元。
    返回month_end、code、amihud三列，只含该股票第一个交易日之后的月末。
    """
    trading = daily[daily["tradestatus"] == 1].sort_values(["code", "date"])
    ratio = (trading["ret"].abs() / trading["amount"]).rename("ratio")
    parts = []
    for code, g in pd.concat([trading[["code", "date"]], ratio], axis=1).groupby("code", sort=False):
        s = g.set_index("date")["ratio"].rolling(AMIHUD_WINDOW, min_periods=AMIHUD_MIN_DAYS).mean()
        s = s.reindex(month_ends, method="ffill")
        s = s[month_ends >= g["date"].iloc[0]]
        parts.append(pd.DataFrame({"month_end": s.index, "code": code, "amihud": s.to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def upper_half(df: pd.DataFrame, var: str) -> pd.Series:
    """每个月按var的中位数分两半，严格高于中位数的为True，其余为False。

    var缺失的行不参与中位数，也不在返回的Series里。中位数只用月末已知的var，不依赖之后的收益。
    """
    g = df.dropna(subset=[var])
    return g[var] > g.groupby("month_end")[var].transform("median")


def half_comparison(df: pd.DataFrame, signal: str, split: str, focus_upper: bool, label: str = "ret_next",
                    n: int = 5, min_obs: int = 30) -> pd.DataFrame:
    """按split的中位数分两半，两半各自算signal的月度秩IC和n组高减低，返回关注一半减另一半的差。

    关注一半是假设负相关集中的那一半：按对数流通市值分时为下半（小市值，focus_upper=False），
    按Amihud非流动性分时为上半（流动性差，focus_upper=True）。两半按split划分，与signal和收益是否缺失无关；
    秩IC和五分组在每一半内部重新计算，股票数为该半内signal和收益都不缺失的只数。
    行为月末；某一半某月股票不够时，该月的IC或高减低为缺失，差也为缺失。
    """
    upper = upper_half(df, split)
    halves = {"关注一半": df.loc[upper.index[upper == focus_upper]],
              "另一半": df.loc[upper.index[upper != focus_upper]]}
    out = {}
    for name, h in halves.items():
        out[f"{name}IC"] = monthly_ic(h, signal, label, min_obs)
        out[f"{name}高减低"] = quintile_returns(h, signal, label, n)["高减低"]
        out[f"{name}股票数"] = h.dropna(subset=[signal, label]).groupby("month_end").size()
    out = pd.DataFrame(out)
    out["IC之差"] = out["关注一半IC"] - out["另一半IC"]
    out["高减低之差"] = out["关注一半高减低"] - out["另一半高减低"]
    return out
