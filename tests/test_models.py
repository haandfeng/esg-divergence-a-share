"""models.py的单元测试：Ridge的手算例子、XGBoost的可复现性，以及只调一次的超参数选择。"""
import numpy as np
import pandas as pd
import pytest

from models import LABEL, fit_ridge, fit_xgb, predict, tune


def test_ridge_matches_the_closed_form_on_a_worked_example():
    # 单因子：中心化后Sxx=2、Sxy=4，alpha=2时系数为4/(2+2)=1，截距为3−1×1=2
    train = pd.DataFrame({"a": [0.0, 1.0, 2.0], LABEL: [1.0, 3.0, 5.0]})
    model = fit_ridge(train, ["a"], alpha=2.0)
    assert predict(model, train).tolist() == pytest.approx([2.0, 3.0, 4.0])


def test_xgb_averages_five_seeds_and_is_reproducible():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.random(300), "b": rng.random(300)})
    df[LABEL] = df["a"] + rng.normal(scale=0.1, size=300)
    params = {"max_depth": 2, "n_estimators": 20, "min_child_weight": 5}
    model = fit_xgb(df, ["a", "b"], **params)
    single = [m.predict(df[["a", "b"]].to_numpy()) for m in model["models"]]
    assert len(single) == 5 and not np.array_equal(single[0], single[1])   # 种子不同，抽样不同
    assert predict(model, df).to_numpy() == pytest.approx(np.mean(single, axis=0))
    again = predict(fit_xgb(df, ["a", "b"], **params), df)
    assert (again == predict(model, df)).all()


def test_tune_trains_only_on_months_with_realized_labels_and_picks_highest_ic():
    # 2020-01至2021-12，每月30只股票；sign=1时得分与下月收益同序，sign=−1时反序
    months = pd.date_range("2020-01-31", periods=24, freq="ME")
    df = pd.DataFrame([{"month_end": m, "code": f"s{i}", "ret_next": i / 100, "a": float(i)}
                       for m in months for i in range(30)])
    df.loc[df["month_end"] == "2020-03-31", "ret_next"] = None                  # 缺标签的月份不进训练
    df.loc[df["month_end"] == "2021-07-31", "month_end"] = pd.Timestamp("2021-07-30")  # 月末交易日早于自然月末
    seen = []

    def fit(train, features, sign):
        seen.append(sorted(train["month_end"].unique()))
        assert train["ret_next"].notna().all()
        return sign

    def score(model, test):
        return model * test["a"]

    best, table = tune(df, ["a"], fit, score, [{"sign": -1}, {"sign": 1}])
    assert best == {"sign": 1}
    assert table["验证期平均秩IC"].tolist() == pytest.approx([-1.0, 1.0])
    assert table["验证月数"].tolist() == [6, 6]                                # 2021-07至2021-12
    # 训练段为2020-01至2021-06，去掉缺标签的2020-03；6月的标签在7月末验证时已经实现
    assert seen[0][0] == pd.Timestamp("2020-01-31") and seen[0][-1] == pd.Timestamp("2021-06-30")
    assert len(seen[0]) == 17 and seen[0] == seen[1]


def test_tune_fits_on_the_rank_target_but_scores_against_next_month_return():
    # 因子a与ret_next同序，但训练目标ret_rank与它反序：Ridge按目标训练，得分与a反向，
    # 对ret_next的验证期秩IC为−1；若误用ret_next训练，或误用目标打分，结果都会是+1
    months = pd.date_range("2020-01-31", periods=24, freq="ME")
    df = pd.DataFrame([{"month_end": m, "code": f"s{i}", "ret_next": i / 100, LABEL: 1 - i / 30, "a": i / 30}
                       for m in months for i in range(30)])
    _, table = tune(df, ["a"], fit_ridge, predict, [{"alpha": 0.1}])
    assert table["验证期平均秩IC"].tolist() == pytest.approx([-1.0])
