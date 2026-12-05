"""cui.py的单元测试：截面和时序分歧因子、股息率、财报同比、贪心筛选、合成和选股，用手算的小例子核对。"""
import numpy as np
import pandas as pd
import pytest

from cui import (composite, cross_sectional_factors, dividend_yield, greedy_select, report_yoy, time_series_factors,
                 top_n, winsorize_mad, yoy_asof)

M1, M2, M3 = pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28"), pd.Timestamp("2020-03-31")


def test_cross_sectional_factors_by_hand():
    pct = pd.DataFrame({"month_end": M1, "code": "a", "agency": ["hz", "wind", "sd", "ml"],
                        "score": [10.0, 20.0, 30.0, 60.0]})
    out = cross_sectional_factors(pct).iloc[0]
    x = np.array([10.0, 20.0, 30.0, 60.0])
    mean, sd, n = x.mean(), x.std(ddof=1), 4
    assert out["esg_mean"] == pytest.approx(30.0)
    assert out["esg_max_min"] == pytest.approx(50.0)
    assert out["esg_std"] == pytest.approx(sd)
    assert out["esg_skew"] == pytest.approx(n / ((n - 1) * (n - 2)) * (((x - mean) / sd) ** 3).sum())
    assert out["esg_max_min_mult_mean"] == pytest.approx(1500.0)
    assert out["esg_std_mult_mean"] == pytest.approx(sd * 30.0)


def test_skew_missing_with_two_agencies_or_zero_spread():
    pct = pd.DataFrame({"month_end": M1, "code": ["a", "a", "b", "b", "b"], "agency": ["hz", "wind", "hz", "wind", "sd"],
                        "score": [10.0, 20.0, 5.0, 5.0, 5.0]})
    out = cross_sectional_factors(pct).set_index("code")
    assert np.isnan(out.loc["a", "esg_skew"])
    assert np.isnan(out.loc["b", "esg_skew"])
    assert out.loc["b", "esg_std"] == 0


def test_time_series_factors_by_hand():
    M4 = pd.Timestamp("2020-04-30")
    months = pd.DatetimeIndex([M1, M2, M3, M4])
    pct = pd.DataFrame({"month_end": months, "code": "a", "agency": "hz", "score": [10.0, 20.0, 40.0, 100.0]})
    out = time_series_factors(pct, months).set_index("month_end")
    assert out.loc[M2, "hz_pct"] == pytest.approx(np.log(2))
    # 加速度为本月涨跌幅减上月涨跌幅：ln(100/40) − ln(40/20)，符号或先后写反都会失败
    assert out.loc[M4, "hz_acc"] == pytest.approx(np.log(2.5) - np.log(2))
    assert np.isnan(out.loc[M2, "hz_std"])           # 不到3个值
    sd = np.std([10, 20, 40], ddof=1)
    assert out.loc[M3, "hz_std"] == pytest.approx(sd)
    assert out.loc[M3, "hz_stable"] == pytest.approx(np.mean([10, 20, 40]) / (1 + sd))
    assert np.isnan(out.loc[M3, "hz_z"])             # 上月为止只有2个值，标准差缺失


def test_time_series_only_where_rated():
    months = pd.DatetimeIndex([M1, M2, M3])
    pct = pd.DataFrame({"month_end": [M1, M2, M3, M1, M2, M3], "code": "a",
                        "agency": ["hz", "hz", "hz", "wind", "wind", "sd"], "score": [10.0, 20.0, 40.0, 5, 5, 7]})
    out = time_series_factors(pct, months).set_index("month_end")
    assert np.isnan(out.loc[M3, "wind_stable"])      # 3月没有Wind评级
    assert out.loc[M3, "hz_std"] > 0


def test_winsorize_mad():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    w = winsorize_mad(x)
    med, mad = 3.0, 1.4826 * 1.0
    assert w.iloc[-1] == pytest.approx(med + 3 * mad)
    assert w.iloc[:4].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_dividend_yield_window():
    divs = pd.DataFrame({"code": "a", "dividOperateDate": ["2019-01-31", "2019-06-10", "2020-01-31", "2020-02-03"],
                         "dividCashPsBeforeTax": ["0.5", "0.2", "0.3", "9"]})
    closes = pd.DataFrame({"month_end": [M1, M1], "code": ["a", "b"], "close": [10.0, 5.0]})
    out = dividend_yield(divs, closes).set_index("code")
    # 2019-01-31在12个月以前的那个月，不计；2019-06-10和2020-01-31计入；2020-02-03还没除息
    assert out.loc["a", "dp_ttm"] == pytest.approx(0.5 / 10)
    assert out.loc["b", "dp_ttm"] == 0


def test_dividend_window_by_month_when_month_end_is_early():
    # 2022-04-29是4月最后一个交易日；窗口为2021年5月至2022年4月，2021-04-30不计，按日期大小比较会误计
    divs = pd.DataFrame({"code": "a", "dividOperateDate": ["2021-04-30", "2021-05-06"],
                         "dividCashPsBeforeTax": ["1.0", "0.2"]})
    closes = pd.DataFrame({"month_end": [pd.Timestamp("2022-04-29")], "code": ["a"], "close": [10.0]})
    assert dividend_yield(divs, closes)["dp_ttm"].iloc[0] == pytest.approx(0.02)


def test_report_yoy_and_asof():
    profit = pd.DataFrame({"code": "a", "statDate": ["2018-09-30", "2019-09-30"],
                           "pubDate": ["2018-10-25", "2019-10-31"], "npMargin": ["0.10", "0.12"],
                           "roeAvg": ["-0.05", "0.05"]})
    rep = report_yoy(profit)
    row = rep[rep["period_end"] == pd.Timestamp("2019-09-30")].iloc[0]
    assert row["npr_yoy_mrq"] == pytest.approx(0.2)
    assert row["roe_yoy_mrq"] == pytest.approx(2.0)
    keys = pd.DataFrame({"month_end": [pd.Timestamp("2019-10-31"), pd.Timestamp("2019-11-29")], "code": "a"})
    got = yoy_asof(keys, rep).set_index("month_end")
    # 10月31日当天公告的财报，当月末还不能用
    assert np.isnan(got.loc[pd.Timestamp("2019-10-31"), "npr_yoy_mrq"])
    assert got.loc[pd.Timestamp("2019-11-29"), "npr_yoy_mrq"] == pytest.approx(0.2)


def test_greedy_select_skips_correlated():
    ir = pd.Series({"a": 0.5, "b": -0.45, "c": 0.3, "d": np.nan})
    corr = pd.DataFrame(np.eye(4), index=list("abcd"), columns=list("abcd"))
    corr.loc["a", "b"] = corr.loc["b", "a"] = -0.9
    assert greedy_select(ir, corr, 2, 0.8) == ["a", "c"]
    assert greedy_select(ir, corr, 5, 0.95) == ["a", "b", "c"]


def test_composite_and_top_n():
    df = pd.DataFrame({"month_end": M1, "code": ["a", "b", "c"], "can_buy": [True, True, False],
                       "x": [1.0, np.nan, 3.0], "y": [1.0, 2.0, np.nan]})
    s = composite(df, ["x", "y"], pd.Series({"x": 1, "y": -1}))
    assert s.tolist() == [0.0, -2.0, 3.0]
    s2 = composite(df, ["x", "y"], pd.Series({"x": 1, "y": -1}), min_count=2)
    assert s2.isna().tolist() == [False, True, True]
    w = top_n(df.assign(s=s), "s", n=1)
    assert w["code"].tolist() == ["a"] and w["weight"].tolist() == [1.0]   # c不可买
