"""ADR 0021用到的两个计算：按时间前若干个月固定训练一次、之后各月都用这个模型预测；用全部月份的秩IC挑因子。

规则见docs/adr/0021-fixed-split-and-full-sample-screening.md，由run_fixed_split.py调用。
时点约定同实验六：每个月末建仓，标签是下月收益；训练期最后一个月的标签到样本外期第一个月末已经实现。
"""
import numpy as np
import pandas as pd

from factor_tests import monthly_ic


def screen_factors(df: pd.DataFrame, factors: list[str], label: str = "ret_next", t_min: float = 2.0,
                   min_keep: int = 3) -> tuple[list[str], pd.DataFrame]:
    """用df里全部月份的秩IC挑因子。

    每个因子的t值为月度秩IC的均值除以标准差再乘月数的平方根，不做Newey-West调整；绝对值不小于t_min的保留。
    保留的不到min_keep个时，按t值绝对值从大到小取前min_keep个，并列时取factors里靠前的。
    返回按factors原顺序排列的保留因子，以及每个因子的IC表。用到哪些月份由df决定，调用方负责说明是否含样本外期。
    """
    rows = []
    for f in factors:
        ic = monthly_ic(df, f, label=label, min_obs=1).dropna()
        n, mean, sd = len(ic), float(ic.mean()), float(ic.std())
        rows.append({"因子": f, "月数": n, "IC均值": mean, "IC标准差": sd, "t值": mean / sd * np.sqrt(n)})
    table = pd.DataFrame(rows)
    abs_t = table["t值"].abs()
    kept = set(table.loc[abs_t >= t_min, "因子"])
    if len(kept) < min_keep:
        order = abs_t.sort_values(ascending=False, kind="stable").index[:min_keep]
        kept = set(table.loc[order, "因子"])
    table["保留"] = table["因子"].isin(kept)
    return [f for f in factors if f in kept], table


def fixed_split(df: pd.DataFrame, features: list[str], fit, predict, n_train: int) -> tuple[pd.DataFrame, dict]:
    """前n_train个月末只用于训练，模型只训练一次；之后各月末都用这一个模型预测，不再重训。

    fit(train, features)返回模型，predict(model, test)返回与test同索引的得分。
    返回样本外期的得分（month_end、code、score）和训练窗口的说明（含模型）。
    """
    dates = sorted(df["month_end"].unique())
    if not 0 < n_train < len(dates):
        raise ValueError(f"训练月数{n_train}必须在1和总月数{len(dates)}之间")
    train = df[df["month_end"] < dates[n_train]]
    test = df[df["month_end"] >= dates[n_train]]
    model = fit(train, features)
    scores = test[["month_end", "code"]].assign(score=predict(model, test))
    info = {"train_first": dates[0], "train_last": dates[n_train - 1], "test_first": dates[n_train],
            "test_last": dates[-1], "train_months": n_train, "train_rows": len(train), "model": model}
    return scores, info
