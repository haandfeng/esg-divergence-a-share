"""Ridge和XGBoost的训练与预测，以及只调一次的超参数选择。

规则为旧数据阶段ADR 0003的设定（旧数据阶段，该ADR已删除，原文见git提交91dfe1a），新设计见docs/adr/0007-quarterly-rebalancing-and-experiments.md：
- 输入因子已在共同有效样本内换成每月的排名百分位；预测目标LABEL是下月收益在共同有效样本中的
  截面排名百分位，由run_backtest.py生成。
- 超参数只调一次：2020年1月至2021年6月训练，2021年7月至12月验证，选验证期平均秩IC最高的一组，
  之后每年重训都沿用。三类信息集用同一个候选网格，各自选出自己的一组。
- XGBoost每次训练用5个固定种子各训练一个模型，预测得分取平均。验证时也用5个种子的平均得分算IC，
  和样本外实际使用的得分一致。
fit_ridge、fit_xgb固定超参数后（functools.partial）返回的模型交给predict，可以直接用于backtest.walk_forward。
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from factor_tests import monthly_ic

LABEL = "ret_rank"           # 下月收益的截面排名百分位
SEEDS = [0, 1, 2, 3, 4]
TUNE_TRAIN = ("2020-01", "2021-06")
TUNE_VALID = ("2021-07", "2021-12")

# 候选网格于2026-11-07定下，跑样本外之前写进代码，之后不再改动。
# Ridge的正则化强度跨5个数量级。XGBoost网格共8组：树深2或4，树的棵数100或300（学习率固定0.05），
# 叶子最少样本50或200。月度截面收益噪声大，网格偏向浅树和较大的叶子。
RIDGE_GRID = [{"alpha": a} for a in [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]]
XGB_GRID = [{"max_depth": d, "n_estimators": n, "min_child_weight": w}
            for d in [2, 4] for n in [100, 300] for w in [50, 200]]
XGB_FIXED = {"learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
             "objective": "reg:squarederror", "tree_method": "hist", "n_jobs": 4}


def fit_ridge(train: pd.DataFrame, features: list[str], alpha: float) -> dict:
    """带截距的Ridge回归，目标为LABEL。"""
    model = Ridge(alpha=alpha).fit(train[features].to_numpy(), train[LABEL].to_numpy())
    return {"features": list(features), "models": [model]}


def fit_xgb(train: pd.DataFrame, features: list[str], seeds=SEEDS, **params) -> dict:
    """每个种子训练一个XGBoost回归模型，目标为LABEL；params为网格里的一组超参数。"""
    X, y = train[features].to_numpy(), train[LABEL].to_numpy()
    models = [XGBRegressor(**XGB_FIXED, **params, random_state=s).fit(X, y) for s in seeds]
    return {"features": list(features), "models": models}


def predict(model: dict, test: pd.DataFrame) -> pd.Series:
    """预测得分：各个模型预测值的平均，与test同索引。"""
    X = test[model["features"]].to_numpy()
    return pd.Series(np.mean([m.predict(X) for m in model["models"]], axis=0), index=test.index)


def tune(df: pd.DataFrame, features: list[str], fit, score, grid: list[dict], train=TUNE_TRAIN,
         valid=TUNE_VALID, label: str = "ret_next") -> tuple[dict, pd.DataFrame]:
    """只调一次超参数：对网格里每一组，在训练段训练，在验证段算每月秩IC，取平均。

    训练段只取标签已实现的月份。训练段最后一个月的标签是下一个月的收益，到验证段第一个调仓日已经实现；
    验证段各月都用同一个模型，不再加入新的训练数据。月份按月比较，不受月末交易日早于自然月末的影响。
    fit(train, features, **params)返回模型，score(model, test)返回预测得分。
    返回验证期平均秩IC最高的一组参数（并列时取网格中靠前的）和每组的验证结果。
    """
    month = df["month_end"].dt.to_period("M")

    def between(first, last):
        return (month >= pd.Period(first, "M")) & (month <= pd.Period(last, "M"))

    train_df = df[between(*train) & df[label].notna()]
    valid_df = df[between(*valid)]
    rows = []
    for params in grid:
        scored = valid_df.assign(score=score(fit(train_df, features, **params), valid_df))
        ic = monthly_ic(scored, "score", label=label)
        rows.append({**params, "验证期平均秩IC": ic.mean(), "验证月数": int(ic.notna().sum())})
    table = pd.DataFrame(rows)
    return grid[int(np.nanargmax(table["验证期平均秩IC"].to_numpy()))], table
