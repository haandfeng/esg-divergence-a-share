"""ADR 0025：标签成熟约束下的逐期验证、密集月度训练及固定排名集成。"""
import numpy as np
import pandas as pd

from infoset import LABEL
from models import RIDGE_GRID, fit_ridge, predict

KEY = ["month_end", "code"]


def eligible_training(data, forecast_date, dense=False):
    """信号月+3不晚于预测月；季度取8个截面，月度取24个成熟截面。"""
    now = pd.Period(forecast_date, "M")
    months = data["month_end"].dt.to_period("M")
    keep = (months + 3 <= now) & data[LABEL].notna()
    used = data.loc[keep]
    dates = sorted(used["month_end"].unique())[-(24 if dense else 8):]
    used = used[used["month_end"].isin(dates)].copy()
    if used.empty:
        raise ValueError("没有成熟的训练标签")
    return used


def validation_quarters(quarter_dates, forecast_date):
    dates = pd.DatetimeIndex(quarter_dates).sort_values().unique()
    months = dates.to_period("M")
    now = pd.Period(forecast_date, "M")
    valid = [d for d, m in zip(dates, months)
             if m + 3 <= now and int((months + 3 <= m).sum()) >= 4]
    if len(valid) < 4:
        raise ValueError("少于四个可用历史验证季度")
    return valid[-4:]


def fit_predict_temporal(data, forecast_date, features, quarter_dates, dense=False, cache=None, grid=None):
    """每次预测仅从当时已成熟的四个验证季度选alpha；内层亦重建当时训练。"""
    grid = RIDGE_GRID if grid is None else grid
    cache = {} if cache is None else cache
    validations = validation_quarters(quarter_dates, forecast_date)
    trace, means = [], []
    for params in grid:
        values = []
        for valid_date in validations:
            key = (dense, tuple(features), valid_date, params["alpha"])
            if key not in cache:
                train = eligible_training(data, valid_date, dense)
                test = data[data["month_end"] == valid_date]
                if test.empty:
                    raise ValueError("验证季度没有截面")
                scores = predict(fit_ridge(train, features, **params), test)
                ic = float(scores.rank().corr(test[LABEL].rank()))
                if not np.isfinite(ic):
                    raise ValueError("验证IC非有限")
                cache[key] = {"验证日": valid_date, "训练首日": train["month_end"].min(),
                              "训练末日": train["month_end"].max(), "训练截面数": train["month_end"].nunique(),
                              "训练行数": len(train), "alpha": params["alpha"], "验证IC": ic}
            row = cache[key]
            assert pd.Period(row["训练末日"], "M") + 3 <= pd.Period(valid_date, "M")
            trace.append({"预测日": forecast_date, **row})
            values.append(row["验证IC"])
        means.append(float(np.mean(values)))
    best = grid[int(np.argmax(means))]
    train = eligible_training(data, forecast_date, dense)
    test = data[data["month_end"] == forecast_date]
    model = fit_ridge(train, features, **best)
    result = test[KEY].assign(score=predict(model, test))
    metadata = {"预测日": forecast_date, "训练首日": train["month_end"].min(),
                "训练末日": train["month_end"].max(), "训练截面数": train["month_end"].nunique(),
                "训练行数": len(train), "alpha": best["alpha"], "验证平均IC": max(means)}
    coefficients = pd.Series(model["models"][0].coef_, index=features)
    return result, metadata, trace, coefficients


def rank_ensemble(a, b):
    """同一股票截面的两个预测分别排名，固定等权，不允许隐式缩小股票范围。"""
    for x in (a, b):
        if x.duplicated(KEY).any() or not np.isfinite(x["score"]).all():
            raise ValueError("预测键重复或得分非有限")
    both = a[KEY + ["score"]].merge(b[KEY + ["score"]], on=KEY, how="outer", validate="1:1",
                                    suffixes=("_a", "_b"), indicator=True)
    if not (both["_merge"] == "both").all():
        raise ValueError("两个预测的股票月份不完全相同")
    by = both.groupby("month_end")
    both["score"] = (by["score_a"].rank(pct=True) + by["score_b"].rank(pct=True)) / 2
    return both[KEY + ["score"]].sort_values(KEY).reset_index(drop=True)
