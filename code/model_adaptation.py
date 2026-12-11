"""ADR 0024：固定近期窗口、时间衰减及IC加权；参数不按样本外表现搜索。"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from infoset import LABEL

WINDOW_QUARTERS = 8
HALF_LIFE_QUARTERS = 8


def recent_training(train: pd.DataFrame, window: int = WINDOW_QUARTERS) -> pd.DataFrame:
    """取最近window个季度截面；不足window时使用全部已传入历史。"""
    if window < 1:
        raise ValueError("训练窗口必须为正整数")
    if train.empty:
        raise ValueError("训练样本为空")
    dates = sorted(train["month_end"].unique())
    return train[train["month_end"].isin(dates[-window:])].copy()


def recency_weights(dates, half_life: float = HALF_LIFE_QUARTERS) -> np.ndarray:
    """按季度年龄指数衰减，观测权重均值归一为1以保持正则化尺度。"""
    if half_life <= 0:
        raise ValueError("半衰期必须为正")
    periods = pd.DatetimeIndex(dates).to_period("Q")
    if periods.empty or periods.isna().any():
        raise ValueError("训练日期为空或缺失")
    age = periods.asi8.max() - periods.asi8
    weights = np.exp2(-age / half_life)
    return weights / weights.mean()


def fit_rolling_ridge(train: pd.DataFrame, features: list[str], alpha: float) -> dict:
    used = recent_training(train)
    m = Ridge(alpha=alpha).fit(used[features].to_numpy(), used[LABEL].to_numpy())
    return {"features": list(features), "models": [m]}


def fit_decay_ridge(train: pd.DataFrame, features: list[str], alpha: float) -> dict:
    weights = recency_weights(train["month_end"])
    m = Ridge(alpha=alpha).fit(train[features].to_numpy(), train[LABEL].to_numpy(), sample_weight=weights)
    return {"features": list(features), "models": [m]}


def fit_recent_ic(train: pd.DataFrame, features: list[str]) -> pd.Series:
    """按近期逐季度IC的均值赋权，不能将所有股票混合计算一次相关系数。"""
    used = recent_training(train)
    values = {}
    for feature in features:
        by_date = []
        for _, g in used.groupby("month_end"):
            valid = g[[feature, LABEL]].dropna()
            if len(valid) >= 2 and valid[feature].nunique() > 1 and valid[LABEL].nunique() > 1:
                by_date.append(valid[feature].rank().corr(valid[LABEL].rank()))
        values[feature] = float(np.mean(by_date)) if by_date else 0.0
    return pd.Series(values, dtype=float)


def predict_recent_ic(weights: pd.Series, test: pd.DataFrame) -> pd.Series:
    denominator = weights.abs().sum()
    if denominator == 0:
        return pd.Series(0.5, index=test.index)
    return 0.5 + (test[weights.index] - 0.5).mul(weights).sum(axis=1) / denominator
