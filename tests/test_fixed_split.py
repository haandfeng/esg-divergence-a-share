import numpy as np
import pandas as pd
import pytest

from fixed_split import fixed_split, screen_factors

# 每月3只股票，标签的名次是1、2、3。因子名次与标签名次的秩相关：
# [1,2,3]为1，[2,1,3]为0.5（名次差平方和2，1−6×2/24），[3,1,2]为−0.5（平方和6），[3,2,1]为−1。
RANKS = {1.0: [1, 2, 3], 0.5: [2, 1, 3], -0.5: [3, 1, 2], -1.0: [3, 2, 1]}


def panel(ics_by_factor: dict) -> pd.DataFrame:
    months = pd.date_range("2020-01-31", periods=4, freq="ME")
    rows = []
    for k, m in enumerate(months):
        for i, code in enumerate(["x", "y", "z"]):
            row = {"month_end": m, "code": code, "ret_next": float(i + 1)}
            for f, ics in ics_by_factor.items():
                row[f] = float(RANKS[ics[k]][i])
            rows.append(row)
    return pd.DataFrame(rows)


def test_screen_factors_hand_computed_t():
    # a：IC为1、1、0.5、1，均值0.875，样本标准差0.25，t=0.875÷0.25×√4=7
    # b：IC为1、−1、0.5、−0.5，均值0，t=0
    # c：IC为0.5、−0.5、0.5、0.5，均值0.25，样本标准差0.5，t=0.25÷0.5×2=1
    df = panel({"a": [1.0, 1.0, 0.5, 1.0], "b": [1.0, -1.0, 0.5, -0.5], "c": [0.5, -0.5, 0.5, 0.5]})
    kept, table = screen_factors(df, ["a", "b", "c"], t_min=2.0, min_keep=1)
    t = table.set_index("因子")["t值"]
    assert t["a"] == pytest.approx(7.0)
    assert t["b"] == pytest.approx(0.0)
    assert t["c"] == pytest.approx(1.0)
    assert kept == ["a"]
    assert table.set_index("因子")["保留"].to_dict() == {"a": True, "b": False, "c": False}


def test_screen_factors_fills_up_to_min_keep_by_abs_t():
    # 只有a过线，min_keep=2时补上|t|次大的c，结果按原顺序排列
    df = panel({"c": [0.5, -0.5, 0.5, 0.5], "b": [1.0, -1.0, 0.5, -0.5], "a": [1.0, 1.0, 0.5, 1.0]})
    kept, _ = screen_factors(df, ["c", "b", "a"], t_min=2.0, min_keep=2)
    assert kept == ["c", "a"]


def test_screen_factors_negative_t_counts_by_absolute_value():
    df = panel({"a": [-1.0, -1.0, -0.5, -1.0], "b": [1.0, -1.0, 0.5, -0.5]})
    kept, table = screen_factors(df, ["a", "b"], t_min=2.0, min_keep=1)
    assert table.set_index("因子").loc["a", "t值"] == pytest.approx(-7.0)
    assert kept == ["a"]


def test_fixed_split_trains_once_on_first_months_only():
    df = panel({"a": [1.0, 1.0, 0.5, 1.0]})
    months = sorted(df["month_end"].unique())
    calls = []

    def fit(train, features):
        calls.append(sorted(train["month_end"].unique()))
        return {"mean": train["ret_next"].mean()}

    def predict(model, test):
        return pd.Series(model["mean"] + test["a"].to_numpy(), index=test.index)

    scores, info = fixed_split(df, ["a"], fit, predict, n_train=2)
    assert calls == [months[:2]]
    assert sorted(scores["month_end"].unique()) == months[2:]
    assert info["train_last"] == months[1] and info["test_first"] == months[2]
    # 两个样本外月份都用同一个模型：训练期标签均值为2
    expected = 2.0 + df.loc[df["month_end"] >= months[2], "a"].to_numpy()
    assert np.allclose(scores["score"].to_numpy(), expected)


@pytest.mark.parametrize("n_train", [0, 4])
def test_fixed_split_rejects_bad_n_train(n_train):
    df = panel({"a": [1.0, 1.0, 0.5, 1.0]})
    with pytest.raises(ValueError):
        fixed_split(df, ["a"], lambda tr, f: None, lambda m, te: te["a"], n_train=n_train)
