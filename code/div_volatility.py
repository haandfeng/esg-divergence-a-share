"""ADR 0009用到的函数，供run_div_volatility.py调用：之后第k个月末的20日波动率，控制当月波动和市值的
Fama-MacBeth回归，以及按信号五分组的之后波动的平均值。

秩相关、五分组、Fama-MacBeth回归沿用factor_tests.py里的monthly_ic、quintile_returns和fama_macbeth_coefs。
"""
import pandas as pd

from factor_tests import fama_macbeth_coefs, quintile_returns

# Fama-MacBeth回归的控制变量：当月20日波动率和对数流通市值，行业哑变量另加
CONTROLS = ["vol_20d", "ln_mcap"]


def future_vol(panel: pd.DataFrame, k: int, col: str = "vol_20d") -> pd.DataFrame:
    """每个股票月份之后第k个月末的col，返回month_end、code和vol_f{k}三列，行与panel一一对应。

    月末日历取panel里出现过的全部月末，第k个月末指日历上往后数第k个，按股票代码和月末合并取值。
    股票在那个月末不在panel里，或日历上没有那么多月末的，为缺失；不按该股票的下一行取值。
    """
    if k < 1:
        raise ValueError("k至少为1")
    calendar = pd.DatetimeIndex(sorted(panel["month_end"].unique()))
    shifted = pd.Series(calendar[k:], index=calendar[:-k])
    out = panel[["month_end", "code"]].copy()
    out["target"] = out["month_end"].map(shifted)
    later = panel[["month_end", "code", col]].rename(columns={"month_end": "target", col: f"vol_f{k}"})
    out = out.merge(later, on=["target", "code"], how="left", validate="m:1")
    return out.drop(columns="target")


def vol_fm_coefs(df: pd.DataFrame, signal: str, label: str, industry: str = "industry") -> pd.DataFrame:
    """之后的波动对信号回归，控制当月波动、对数流通市值和行业，返回各月信号和两个控制变量的系数。

    自变量每月缩尾、标准化，系数为信号变动一个标准差对应的之后波动的差异，单位同label。
    """
    return fama_macbeth_coefs(df, [signal, *CONTROLS], label=label, industry=industry)


def vol_quintiles(df: pd.DataFrame, signal: str, label: str, n: int = 5) -> pd.DataFrame:
    """每月按信号分n组，各组之后波动的等权平均和高减低；用波动的原始水平，不减当月平均。"""
    return quintile_returns(df, signal, label, n, excess=False)
