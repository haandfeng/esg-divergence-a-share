import numpy as np
import pandas as pd
import pytest

from run_exposure import benchmark_weights, industry_attribution, long_short, style_exposure, style_regression

# 三只股票：A、B属行业X，C属行业Y。组合A、C各半；基准A 0.2、B 0.4、C 0.4。
PORT = pd.Series({"A": 0.5, "C": 0.5})
BENCH = pd.Series({"A": 0.2, "B": 0.4, "C": 0.4})
IND = pd.Series({"A": "X", "B": "X", "C": "Y"})
RET = pd.Series({"A": 0.10, "B": 0.00, "C": -0.05})


def test_industry_attribution_matches_hand_calculation():
    # 组合行业权重X 0.5、Y 0.5；基准X 0.6、Y 0.4
    # 组合行业收益X 0.10、Y -0.05；基准行业收益X (0.2×0.10 + 0.4×0)/0.6 = 1/30，Y -0.05
    # 行业配置 = (0.5-0.6)×(1/30) + (0.5-0.4)×(-0.05) = -1/300 - 1/200 = -1/120
    # 行业内选股 = 0.5×(0.10 - 1/30) + 0.5×0 = 1/30
    # 组合毛收益 = 0.5×0.10 + 0.5×(-0.05) = 0.025；近似基准 = 0.02 + 0 - 0.02 = 0
    out = industry_attribution(PORT, BENCH, IND, RET)
    assert out["allocation"] == pytest.approx(-1 / 120)
    assert out["selection"] == pytest.approx(1 / 30)
    assert out["gross"] == pytest.approx(0.025)
    assert out["approx"] == pytest.approx(0.0, abs=1e-15)
    assert out["deviation"] == pytest.approx(0.1)               # (|−0.1| + |0.1|)/2
    assert out["active"].to_dict() == pytest.approx({"X": -0.1, "Y": 0.1})


def test_industry_attribution_holds_with_missing_return_and_empty_benchmark_industry():
    # D属行业Z，只在组合里，基准没有这个行业；B的下月收益缺失，按0计
    port = pd.Series({"A": 0.4, "C": 0.4, "D": 0.2})
    ind = pd.Series({"A": "X", "B": "X", "C": "Y", "D": "Z"})
    ret = pd.Series({"A": 0.10, "B": np.nan, "C": -0.05, "D": 0.20})
    out = industry_attribution(port, BENCH, ind, ret)
    # 毛收益 = 0.04 - 0.02 + 0.04 = 0.06，近似基准 = 0.02 + 0 - 0.02 = 0
    assert out["gross"] == pytest.approx(0.06)
    assert out["allocation"] + out["selection"] == pytest.approx(0.06)
    # 行业配置 = (0.4-0.6)×(1/30) + (0.4-0.4)×(-0.05) + (0.2-0)×0.20 = -1/150 + 0.04
    assert out["allocation"] == pytest.approx(-1 / 150 + 0.04)


def test_industry_attribution_rejects_missing_industry():
    with pytest.raises(ValueError):
        industry_attribution(PORT, BENCH, IND.drop("B"), RET)


def test_style_exposure_weights_and_renormalizes_over_missing_values():
    pct = pd.DataFrame({"size": {"A": 1.0, "B": 0.5, "C": 0.25}, "bp": {"A": 0.0, "B": np.nan, "C": 1.0}})
    out = style_exposure(PORT, BENCH, pct)
    # size：组合0.5×1 + 0.5×0.25 = 0.625；基准0.2×1 + 0.4×0.5 + 0.4×0.25 = 0.5
    assert out.loc["size", "组合"] == pytest.approx(0.625)
    assert out.loc["size", "基准"] == pytest.approx(0.5)
    assert out.loc["size", "差"] == pytest.approx(0.125)
    # bp：B缺失，基准权重A 0.2、C 0.4重新归一为1/3、2/3，基准 = 2/3；组合 = 0.5
    assert out.loc["bp", "基准"] == pytest.approx(2 / 3)
    assert out.loc["bp", "差"] == pytest.approx(0.5 - 2 / 3)


def test_long_short_takes_floor_of_leg_on_each_side():
    # 11只股票，0.3×11 = 3.3，两端各取3只；若误取4只，高减低会变成0.07
    month = pd.DataFrame({"x": np.arange(1, 12, dtype=float), "ret_next": np.arange(1, 12) / 100})
    assert long_short(month, "x") == pytest.approx((0.10 - 0.02))   # (9,10,11)均值0.10，(1,2,3)均值0.02
    assert long_short(month, "x", high_minus_low=False) == pytest.approx(-0.08)


def test_long_short_skips_missing_values():
    month = pd.DataFrame({"x": [1.0, 2.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
                          "ret_next": [0.01, 0.02, 0.50, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]})
    # 缺x的那只不参与：剩10只，两端各3只，高(8,9,10)均值0.09，低(1,2,3)均值0.02
    assert long_short(month, "x") == pytest.approx(0.07)


def test_benchmark_weights_are_proportional_to_float_cap():
    month = pd.DataFrame({"code": ["A", "B", "C"], "ln_mcap": [np.log(1.0), np.log(3.0), np.nan]})
    assert benchmark_weights(month).to_dict() == pytest.approx({"A": 0.25, "B": 0.75})


def test_style_regression_recovers_coefficients_by_name():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"基准收益": rng.normal(size=40), "规模因子": rng.normal(size=40), "价值因子": rng.normal(size=40)})
    y = 0.01 + 0.5 * x["基准收益"] - 0.2 * x["规模因子"] + 0.3 * x["价值因子"]
    out = style_regression(y, x)
    assert out["截距"] == pytest.approx(0.01)
    assert out["基准收益"] == pytest.approx(0.5)
    assert out["规模因子"] == pytest.approx(-0.2)
    assert out["价值因子"] == pytest.approx(0.3)
    assert out["R2"] == pytest.approx(1.0)


def test_style_regression_newey_west_t_matches_hand_calculation():
    # x = 1、1、−1、−1，残差e = −0.01、0.01、−0.03、0.03，y = 0.02 + 0.5x + e。
    # x与常数、与e都正交，所以OLS给出截距0.02、斜率0.5，残差正好是e，X'X = diag(4, 4)。
    # 截距：自协方差γ0=5e-4、γ1=−3.25e-4、γ2=1.5e-4、γ3=−7.5e-5，Bartlett权重0.75、0.5、0.25，
    #   长期方差 = 5e-4 + 2(0.75γ1 + 0.5γ2 + 0.25γ3) = 1.25e-4，Var(截距) = 4×1.25e-4/4² = 3.125e-5，
    #   t = 0.02/√3.125e-5 = 8/√5（同tests/test_backtest.py的月度收益差）。
    # 斜率：u = x·e = −0.01、0.01、0.03、−0.03，γ0=5e-4、γ1=−1.75e-4、γ2=−1.5e-4、γ3=7.5e-5，
    #   长期方差 = 5e-4 + 2(−1.3125e-4 − 0.75e-4 + 0.1875e-4) = 1.25e-4，Var(斜率) = 4×1.25e-4/4² = 3.125e-5，
    #   t = 0.5/√3.125e-5 = 40√5。不做Newey-West调整或滞后阶数取0时，两个t值都会不同。
    x = pd.DataFrame({"基准收益": [1.0, 1.0, -1.0, -1.0]})
    e = np.array([-0.01, 0.01, -0.03, 0.03])
    y = pd.Series(0.02 + 0.5 * x["基准收益"].to_numpy() + e)
    out = style_regression(y, x, lags=3)
    assert out["截距"] == pytest.approx(0.02)
    assert out["基准收益"] == pytest.approx(0.5)
    assert out["截距_t"] == pytest.approx(8 / 5 ** 0.5)
    assert out["基准收益_t"] == pytest.approx(40 * 5 ** 0.5)
