"""ADR 0023的组合构建与对齐。模型预测得分越高越优，不使用单信号的历史翻转规则。"""
import numpy as np
import pandas as pd
from scipy.stats import norm, t as t_dist

from backtest import select_portfolio
from factor_tests import nw_mean_t
from single_signal import within_industry_weights

METHODS = {"original": "全股票池等权", "industry": "行业内市值加权"}
KEYS = ["month_end", "code"]


def prediction_weights(scores: pd.DataFrame, method: str) -> pd.DataFrame:
    """原构建方式，或行业内取最高20%、匹配市值加权股票池行业权重。"""
    if method not in METHODS:
        raise ValueError(f"未知组合构建方式：{method}")
    if scores.duplicated(KEYS).any():
        raise ValueError("预测得分有重复股票月份")
    if not np.isfinite(scores["score"]).all():
        raise ValueError("有预测得分缺失或非有限")
    if method == "original":
        return select_portfolio(scores)
    # within_industry_weights默认买低；True明确选择模型预测最高的一端。
    high = pd.Series(True, index=pd.DatetimeIndex(sorted(scores["month_end"].unique())))
    return within_industry_weights(scores, "score", high, weighting="mcap")


def matched_pair(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按相同日期和股票取交集，保留两边各自的特征值；后续分别重新排名和训练。"""
    for df in (a, b):
        if df.duplicated(KEYS).any():
            raise ValueError("共同样本有重复股票月份")
    keys = a[KEYS].merge(b[KEYS], on=KEYS, how="inner", validate="1:1").sort_values(KEYS)
    if keys.empty:
        raise ValueError("两个口径没有共同股票月份")
    return tuple(keys.merge(df, on=KEYS, how="left", validate="1:1") for df in (a, b))


def difference_stats(a: pd.Series, b: pd.Series, lags: int) -> dict:
    """严格对齐后的逐期收益差；区间对应季度均值差，不是两条CAGR之差。"""
    if not a.index.is_unique or not b.index.is_unique or not a.index.sort_values().equals(b.index.sort_values()):
        raise ValueError("配对收益的建仓日不一致或重复")
    d = (a - b.reindex(a.index)).sort_index()
    if not np.isfinite(d).all():
        raise ValueError("配对收益有缺失或非有限值")
    if len(d) < 2:
        raise ValueError("配对收益至少需要两期")
    if (d == 0).all():
        return {"期数": len(d), "季度收益差均值": 0., "NW_t值": 0., "p值_正态": 1.,
                "p值_t分布": 1., "均值差95CI下限": 0., "均值差95CI上限": 0., "为正期数": 0}
    mean, t_value = nw_mean_t(d, lags=lags)
    # 均值为0时不能由mean/t还原标准误，直接按与nw_mean_t相同的HAC估计。
    import statsmodels.api as sm
    fit = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    se = float(fit.bse[0])
    radius = float(t_dist.ppf(0.975, len(d) - 1)) * se
    return {"期数": len(d), "季度收益差均值": mean, "NW_t值": t_value,
            "p值_正态": float(2 * norm.sf(abs(t_value))),
            "p值_t分布": float(2 * t_dist.sf(abs(t_value), len(d) - 1)),
            "均值差95CI下限": mean - radius, "均值差95CI上限": mean + radius,
            "为正期数": int((d > 0).sum())}
