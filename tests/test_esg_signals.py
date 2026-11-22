"""esg_signals.py和factor_tests.fama_macbeth_coefs的单元测试，预期值都在注释里手算。"""
import numpy as np
import pandas as pd
import pytest

from esg_signals import (decay_check, horizon_ic, interaction, quarterly_nw_lags, rebalance_months,
                         romano_wolf, romano_wolf_stepdown, split_quintile_spread)
from factor_tests import fama_macbeth_coefs


def test_romano_wolf_stepdown_removes_rejected_hypotheses_step_by_step():
    # 按|t|从大到小：第0个(3.0)、第1个(2.0)、第2个(0.5)。
    # 第一步取三列|t*|的最大值：2.5、3.5、1.0、2.0，不小于3.0的只有一行，p=1/4。
    # 第二步只看第1、2列：2.5、0.5、1.0、1.5，不小于2.0的一行，p=1/4，与上一步取大仍为0.25。
    # 第三步只看第2列：0.2、0.1、1.0、0.6，不小于0.5的两行，p=2/4。
    # 若错写成一步法（都和三列最大值比），第1个的p会是3/4。
    t_obs = np.array([3.0, -2.0, 0.5])
    t_boot = np.array([[1.0, 2.5, 0.2],
                       [-3.5, 0.5, 0.1],
                       [0.2, -0.3, 1.0],
                       [2.0, 1.5, -0.6]])
    assert romano_wolf_stepdown(t_obs, t_boot) == pytest.approx([0.25, 0.25, 0.5])


def test_romano_wolf_stepdown_p_values_are_monotone():
    # 第一步：最大值2.5和0，不小于2.0的一行，p=1/2；第二步只看第1列：0和0，不小于1.9的没有，
    # 原始p为0，但不能小于上一步的0.5
    t_obs = np.array([2.0, 1.9])
    t_boot = np.array([[2.5, 0.0], [0.0, 0.0]])
    assert romano_wolf_stepdown(t_obs, t_boot) == pytest.approx([0.5, 0.5])


def test_romano_wolf_rejects_a_real_signal_and_keeps_a_null():
    rng = np.random.default_rng(0)
    series = pd.DataFrame({"real": 0.05 + rng.normal(scale=0.05, size=84),
                           "null": rng.normal(scale=0.05, size=84)})
    out = romano_wolf(series, reps=2000, seed=0).set_index("序列")
    assert out.loc["real", "RW_p值"] < 0.01
    assert out.loc["null", "RW_p值"] > 0.05
    # 校正后的p值不小于各自的单独检验
    assert (out["RW_p值"] >= out["单独p值"] - 1e-12).all()


def test_quarterly_nw_lags_follow_the_adr_rule():
    # floor(4×(20/100)^(2/9)) = floor(4×0.6994) = 2，ADR 0007写明主检验T=20取2阶
    # floor(4×(28/100)^(2/9)) = floor(4×0.7536) = 3；floor(4×(16/100)^(2/9)) = floor(2.66) = 2
    assert quarterly_nw_lags(20) == 2
    assert quarterly_nw_lags(28) == 3
    assert quarterly_nw_lags(16) == 2


def test_rebalance_months_are_january_april_july_october():
    months = pd.Series(pd.to_datetime(["2019-01-31", "2019-02-28", "2019-04-30", "2019-07-31",
                                       "2019-10-31", "2019-12-31"]))
    assert rebalance_months(months).tolist() == [True, False, True, True, True, False]


def test_decay_check_uses_the_mean_of_absolute_values():
    # 第2、3个月IC的平均绝对值 = (0.03 + 0.02)/2 = 0.025，第1个月的一半是0.02，不算明显衰减。
    # 若错写成先平均再取绝对值，|(-0.03 + 0.02)/2| = 0.005，会误判为衰减
    out = decay_check(pd.Series({1: 0.04, 2: -0.03, 3: 0.02}))
    assert out["第2、3个月平均绝对值"] == pytest.approx(0.025)
    assert out["比值"] == pytest.approx(0.625)
    assert out["明显衰减"] is False
    # (0.01 + 0.005)/2 = 0.0075，比值0.1875，不到一半
    assert decay_check(pd.Series({1: -0.04, 2: 0.01, 3: -0.005}))["明显衰减"] is True


def test_horizon_ic_uses_only_months_where_every_horizon_is_observed():
    # 第一个月：第1个月收益等于信号，秩IC为1；第2个月收益等于负信号，秩IC为−1。
    # 第二个月第2个月收益缺失，整月剔除；若不剔除，第1个月的IC均值会是(1 + (−1))/2 = 0
    s = np.arange(40.0)
    m1 = pd.DataFrame({"month_end": pd.Timestamp("2025-06-30"), "sig": s, "ret_m1": s, "ret_m2": -s})
    m2 = pd.DataFrame({"month_end": pd.Timestamp("2025-07-31"), "sig": s, "ret_m1": -s, "ret_m2": np.nan})
    ic = horizon_ic(pd.concat([m1, m2], ignore_index=True), "sig", ["ret_m1", "ret_m2"])
    assert list(ic.index) == [pd.Timestamp("2025-06-30")]
    assert ic.loc[pd.Timestamp("2025-06-30"), "ret_m1"] == pytest.approx(1.0)
    assert ic.loc[pd.Timestamp("2025-06-30"), "ret_m2"] == pytest.approx(-1.0)


def test_split_quintile_spread_sorts_within_each_half():
    # 低分歧的50只得分0至49，收益为得分/1000，每组10只，高减低 = (44.5 − 4.5)/1000 = 0.04；
    # 高分歧的50只得分100至149，收益为−2×(得分−100)/1000，高减低 = −0.08；两半之差 = −0.08 − 0.04 = −0.12。
    # 若错用全样本的分组断点，高分歧的股票都落在最高两组，低分歧一半里没有第5组，结果不同
    low = pd.DataFrame({"score": np.arange(50.0), "div": 0.0, "ret_next": np.arange(50) / 1000})
    high = pd.DataFrame({"score": np.arange(100.0, 150.0), "div": 1.0, "ret_next": -2 * np.arange(50) / 1000})
    df = pd.concat([low, high], ignore_index=True).assign(month_end=pd.Timestamp("2022-01-28"))
    out = split_quintile_spread(df, "score", "div").iloc[0]
    assert out["低分歧高减低"] == pytest.approx(0.04)
    assert out["高分歧高减低"] == pytest.approx(-0.08)
    assert out["高减低之差"] == pytest.approx(-0.12)


def test_interaction_is_the_product_of_monthly_standardized_variables():
    # a取±1各50只，均值0，样本标准差√(100/99)，标准化后为±√0.99；b同理。乘积为±0.99。
    # 第二个月a放大一倍，逐月标准化后乘积不变；若不逐月标准化，第二个月的乘积会是±2
    a = np.r_[np.ones(50), -np.ones(50)]
    b = np.r_[np.ones(25), -np.ones(25), np.ones(25), -np.ones(25)]
    df = pd.concat([pd.DataFrame({"month_end": pd.Timestamp("2022-01-28"), "a": a, "b": b}),
                    pd.DataFrame({"month_end": pd.Timestamp("2022-02-28"), "a": 2 * a, "b": b})],
                   ignore_index=True)
    x = interaction(df, "a", "b")
    assert x.iloc[0] == pytest.approx(0.99) and x.iloc[25] == pytest.approx(-0.99)
    assert x.iloc[100] == pytest.approx(0.99) and x.iloc[125] == pytest.approx(-0.99)


def test_fama_macbeth_coefs_returns_each_monthly_slope():
    # f取±1各50只，标准化后为±√0.99。第一个月收益 = 0.01×f，对标准化f的斜率 = 0.01/√0.99；
    # 第二个月收益 = 0.03×f，斜率 = 0.03/√0.99
    f = np.r_[np.ones(50), -np.ones(50)]
    df = pd.concat([pd.DataFrame({"month_end": pd.Timestamp("2022-01-28"), "f": f, "ret_next": 0.01 * f}),
                    pd.DataFrame({"month_end": pd.Timestamp("2022-02-28"), "f": f, "ret_next": 0.03 * f})],
                   ignore_index=True)
    coefs = fama_macbeth_coefs(df, ["f"])
    assert coefs["f"].tolist() == pytest.approx([0.01 / 0.99 ** 0.5, 0.03 / 0.99 ** 0.5])
