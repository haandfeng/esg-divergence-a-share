"""单因子检验和Fama-MacBeth回归的函数，供run_factor_tests.py调用。

这些检验在全样本上描述因子和下月收益的关系，属于描述性证据。后面建模时，因子的方向、筛选和参数
只能依据训练期的数据决定，不能直接套用这里的全样本结果。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

# Newey-West调整的滞后阶数：月度序列可能有轻度自相关，取3个月
NW_LAGS = 3


def winsorize_zscore(x: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """截面缩尾到1%和99%分位数，再标准化为均值0、标准差1。"""
    clipped = x.clip(x.quantile(lower), x.quantile(upper))
    return (clipped - clipped.mean()) / clipped.std()


def nw_mean_t(series: pd.Series, lags: int = NW_LAGS) -> tuple[float, float]:
    """时间序列的均值和Newey-West调整后的t值。"""
    s = series.dropna().to_numpy(dtype=float)
    res = sm.OLS(s, np.ones(len(s))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.params[0]), float(res.tvalues[0])


def monthly_ic(df: pd.DataFrame, factor: str, label: str = "ret_next", min_obs: int = 30) -> pd.Series:
    """每个月末因子和下月收益的截面秩相关系数（Spearman），即秩IC。"""
    def one_month(g):
        g = g[[factor, label]].dropna()
        if len(g) < min_obs:
            return np.nan
        return g[factor].rank().corr(g[label].rank())
    return df.groupby("month_end")[[factor, label]].apply(one_month)


def ic_summary(ic: pd.Series) -> dict:
    """IC序列的均值、标准差、ICIR、Newey-West t值和为正的月份占比。"""
    ic = ic.dropna()
    mean, t = nw_mean_t(ic)
    return {"月数": len(ic), "IC均值": mean, "IC标准差": ic.std(), "ICIR": mean / ic.std(),
            "NW_t值": t, "IC为正占比": (ic > 0).mean()}


def neutralize(df: pd.DataFrame, factor: str, numeric=("ln_mcap",), industry: str = "industry",
               min_obs: int = 50) -> pd.Series:
    """每个月把因子对行业哑变量和对数市值做回归，取残差，作为行业和规模中性化后的因子。"""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("month_end"):
        g = g.dropna(subset=[factor, *numeric, industry])
        if len(g) < min_obs:
            continue
        X = pd.get_dummies(g[industry], drop_first=True, dtype=float)
        for col in numeric:
            X[col] = g[col]
        res = sm.OLS(g[factor].astype(float), sm.add_constant(X)).fit()
        out.loc[g.index] = res.resid
    return out


def quintile_returns(df: pd.DataFrame, factor: str, label: str = "ret_next", n: int = 5,
                     excess: bool = True) -> pd.DataFrame:
    """每个月按因子从低到高分成n组等权组合，返回各组下月收益的月度序列和高减低。

    excess为真时用超额收益，即个股下月收益减去当月样本的平均收益，用来去掉市场整体涨跌的影响；
    为假时用原始收益。两种口径的高减低相同。
    """
    rows = {}
    for month_end, g in df.groupby("month_end"):
        g = g.dropna(subset=[factor, label])
        if len(g) < n * 10:
            continue
        groups = pd.qcut(g[factor].rank(method="first"), n, labels=range(1, n + 1))
        r = g[label] - g[label].mean() if excess else g[label]
        rows[month_end] = r.groupby(groups, observed=True).mean()
    out = pd.DataFrame(rows).T
    out["高减低"] = out[n] - out[1]
    return out


def fama_macbeth_coefs(df: pd.DataFrame, xs: list[str], label: str = "ret_next", industry: str | None = None,
                       min_obs: int = 100) -> pd.DataFrame:
    """Fama-MacBeth回归的第一步：每月一次截面回归，返回各月的斜率，行为月末，列为自变量。

    自变量每月先缩尾、标准化；industry不为空时加入行业哑变量，不返回它们的系数。
    """
    coefs = {}
    for month_end, g in df.groupby("month_end"):
        g = g.dropna(subset=[label, *xs] + ([industry] if industry else []))
        if len(g) < min_obs:
            continue
        X = pd.DataFrame({x: winsorize_zscore(g[x]) for x in xs}, index=g.index)
        if industry:
            X = X.join(pd.get_dummies(g[industry], drop_first=True, dtype=float))
        res = sm.OLS(g[label].astype(float), sm.add_constant(X)).fit()
        coefs[month_end] = res.params[xs]
    return pd.DataFrame(coefs).T


def fama_macbeth(df: pd.DataFrame, xs: list[str], label: str = "ret_next", industry: str | None = None,
                 min_obs: int = 100) -> pd.DataFrame:
    """Fama-MacBeth回归：每月做一次截面回归，系数取时间序列均值，t值经Newey-West调整。

    自变量每月先缩尾、标准化，所以系数可以理解为因子变动一个标准差对应的下月收益差异。
    industry不为空时加入行业哑变量，但不报告它们的系数。
    """
    coefs = fama_macbeth_coefs(df, xs, label, industry, min_obs)
    rows = []
    for x in xs:
        mean, t = nw_mean_t(coefs[x])
        rows.append({"变量": x, "系数均值": mean, "NW_t值": t, "月数": int(coefs[x].notna().sum())})
    return pd.DataFrame(rows)
