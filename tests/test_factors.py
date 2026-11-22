"""factors.py的单元测试，重点检查时点约定：不能用到调仓日收盘时还没公开的信息。"""
import numpy as np
import pandas as pd
import pytest

from factors import (latest_available, limit_ratio, month_end_calendar, parse_industry,
                     report_asof, report_metrics, round_price, stock_monthly, to_bs_code)


def make_daily(days, code="sh.600000", ret=0.0, **cols):
    """构造一只股票的日线：默认每天正常交易、收益为0、收盘价10元。"""
    n = len(days)
    df = pd.DataFrame({
        "date": pd.DatetimeIndex(days), "code": code,
        "close": 10.0, "preclose": 10.0, "volume": 1e6, "turn": 1.0,
        "tradestatus": np.int8(1), "ret": ret, "pe_ttm": 10.0, "pb_mrq": 2.0, "is_st": np.int8(0),
    })
    for k, v in cols.items():
        df[k] = v
    assert len(df) == n
    return df


DAYS = pd.bdate_range("2019-01-01", "2021-12-31")
MONTH_ENDS = month_end_calendar(DAYS)


def test_month_end_calendar_picks_last_trading_day():
    assert MONTH_ENDS[0] == pd.Timestamp("2019-01-31")
    assert MONTH_ENDS[1] == pd.Timestamp("2019-02-28")
    assert len(MONTH_ENDS) == 36


def test_returns_compound_over_the_right_windows():
    df = make_daily(DAYS)
    # 只在每个月最后一个交易日有收益，第k个月末的收益为0.01*(k+1)
    month_ret = {me: 0.01 * (k + 1) for k, me in enumerate(MONTH_ENDS)}
    df["ret"] = df["date"].map(month_ret).fillna(0.0)
    out = stock_monthly(df, MONTH_ENDS)
    k = 20
    t = MONTH_ENDS[k]
    assert out.loc[t, "rev_1m"] == pytest.approx(month_ret[t])
    assert out.loc[t, "ret_next"] == pytest.approx(month_ret[MONTH_ENDS[k + 1]])
    expected_mom = np.prod([1 + month_ret[MONTH_ENDS[j]] for j in range(k - 11, k)]) - 1
    assert out.loc[t, "mom_12_1"] == pytest.approx(expected_mom)
    # 回看不足12个月时动量缺失；最后一个月没有下月收益
    assert np.isnan(out.loc[MONTH_ENDS[10], "mom_12_1"])
    assert np.isnan(out.loc[MONTH_ENDS[-1], "ret_next"])


def test_suspension_days_contribute_zero_return_and_are_excluded_from_volatility():
    df = make_daily(DAYS, ret=0.0)
    rng = np.random.default_rng(0)
    df["ret"] = rng.normal(0, 0.02, len(df))
    t = MONTH_ENDS[12]
    suspended = (df["date"] > MONTH_ENDS[11]) & (df["date"] < t)
    df.loc[suspended, ["ret", "tradestatus", "turn", "volume"]] = [0.0, 0, np.nan, 0.0]
    out = stock_monthly(df, MONTH_ENDS)
    # 当月除月末外全部停牌，月收益就是月末那一天的收益
    assert out.loc[t, "rev_1m"] == pytest.approx(df.loc[df["date"] == t, "ret"].iloc[0])
    trading = df[(df["tradestatus"] == 1) & (df["date"] <= t)].tail(20)
    assert out.loc[t, "vol_20d"] == pytest.approx(trading["ret"].std())
    assert bool(out.loc[t, "traded"])


def test_valuation_uses_previous_trading_day():
    df = make_daily(DAYS)
    t = MONTH_ENDS[5]
    # 财报在t当天收盘后公布，数据商当天就更新了市盈率
    df.loc[df["date"] >= t, "pe_ttm"] = 20.0
    out = stock_monthly(df, MONTH_ENDS)
    assert out.loc[t, "ep"] == pytest.approx(1 / 10)
    assert out.loc[MONTH_ENDS[6], "ep"] == pytest.approx(1 / 20)
    assert out.loc[t, "bp"] == pytest.approx(1 / 2)
    assert out.loc[t, "roe"] == pytest.approx(2 / 10)


def test_negative_book_value_gives_missing_bp_and_roe_but_loss_gives_negative_ep():
    df = make_daily(DAYS, pe_ttm=-8.0, pb_mrq=-1.0)
    out = stock_monthly(df, MONTH_ENDS)
    t = MONTH_ENDS[3]
    assert out.loc[t, "ep"] == pytest.approx(-1 / 8)
    assert np.isnan(out.loc[t, "bp"]) and np.isnan(out.loc[t, "roe"])


def test_float_market_cap_from_volume_and_turnover():
    df = make_daily(DAYS, volume=2e6, turn=0.5, close=12.0)
    out = stock_monthly(df, MONTH_ENDS)
    # 流通股数 = 2e6 / 0.005 = 4e8 股，流通市值 = 12 × 4e8
    assert out.loc[MONTH_ENDS[2], "ln_mcap"] == pytest.approx(np.log(12 * 4e8))


def test_new_listing_has_no_returns_before_listing():
    listing = pd.Timestamp("2020-03-16")
    df = make_daily(DAYS[DAYS >= listing], ret=0.01)
    out = stock_monthly(df, MONTH_ENDS)
    assert out.index[0] == pd.Timestamp("2020-03-31")
    assert np.isnan(out.iloc[0]["rev_1m"])
    assert not np.isnan(out.iloc[0]["ret_next"])
    assert out.iloc[0]["listed_days"] == 15


def test_delisted_stock_return_runs_to_last_trading_day():
    last = pd.Timestamp("2020-06-15")
    df = make_daily(DAYS[DAYS <= last], ret=0.0)
    df.loc[(df["date"] > pd.Timestamp("2020-05-29")) & (df["date"] <= last), "ret"] = 0.01
    out = stock_monthly(df, MONTH_ENDS)
    t = pd.Timestamp("2020-05-29")
    n = ((DAYS > t) & (DAYS <= last)).sum()
    assert out.loc[t, "ret_next"] == pytest.approx(1.01 ** n - 1)
    assert out.index[-1] == t


def test_monthly_returns_after_entry_and_three_month_cumulative():
    df = make_daily(DAYS)
    # 只在每个月最后一个交易日有收益，第k个月末的收益为0.01*(k+1)
    month_ret = {me: 0.01 * (k + 1) for k, me in enumerate(MONTH_ENDS)}
    df["ret"] = df["date"].map(month_ret).fillna(0.0)
    out = stock_monthly(df, MONTH_ENDS)
    k = 10
    t = MONTH_ENDS[k]
    # 建仓后第j个月的单月收益是第k+j个月末那天的收益：0.01*(k+j+1)
    for j in range(1, 7):
        assert out.loc[t, f"ret_m{j}"] == pytest.approx(0.01 * (k + j + 1))
    assert out.loc[t, "ret_m1"] == pytest.approx(out.loc[t, "ret_next"])
    # 三个月累计：1.12 × 1.13 × 1.14 − 1
    assert out.loc[t, "ret_3m"] == pytest.approx(1.12 * 1.13 * 1.14 - 1)
    # 数据末尾：倒数第三个月末还有第3个月，没有第4个月
    assert not np.isnan(out.loc[MONTH_ENDS[-4], "ret_m3"])
    assert np.isnan(out.loc[MONTH_ENDS[-3], "ret_m3"]) and np.isnan(out.loc[MONTH_ENDS[-3], "ret_3m"])
    assert np.isnan(out.loc[MONTH_ENDS[-4], "ret_m4"])


def test_returns_after_entry_when_stock_delists_during_holding():
    last = pd.Timestamp("2020-06-15")
    df = make_daily(DAYS[DAYS <= last], ret=0.0)
    df.loc[(df["date"] > pd.Timestamp("2020-05-29")) & (df["date"] <= last), "ret"] = 0.01
    out = stock_monthly(df, MONTH_ENDS)
    t = pd.Timestamp("2020-04-30")
    n = ((DAYS > pd.Timestamp("2020-05-29")) & (DAYS <= last)).sum()
    # 与ret_next相同：退市当月的收益算到最后一个交易日
    assert out.loc[t, "ret_m1"] == pytest.approx(0.0)
    assert out.loc[t, "ret_m2"] == pytest.approx(1.01 ** n - 1)
    # 退市以后的月份已不持有这只股票，单月收益缺失；累计收益到退市为止
    assert np.isnan(out.loc[t, "ret_m3"])
    assert out.loc[t, "ret_3m"] == pytest.approx(1.01 ** n - 1)


def test_limit_ratio_by_board_and_date():
    codes = pd.Series(["sh.600000", "sh.600000", "sz.300750", "sz.300750", "sh.688981", "sz.301000"])
    dates = pd.Series(pd.to_datetime(["2019-05-31", "2019-05-31", "2020-08-21", "2020-08-24",
                                      "2019-12-31", "2021-01-29"]))
    st = pd.Series([False, True, False, False, False, False])
    assert limit_ratio(codes, dates, st).tolist() == [0.10, 0.05, 0.10, 0.20, 0.20, 0.20]


def test_limit_ratio_star_cdr_and_newer_chinext_prefixes():
    codes = pd.Series(["sh.689009", "sz.302132", "sz.302132"])
    dates = pd.Series(pd.to_datetime(["2024-09-30", "2025-05-08", "2020-08-21"]))
    st = pd.Series([False, False, False])
    assert limit_ratio(codes, dates, st).tolist() == [0.20, 0.20, 0.10]


def test_round_price_rounds_half_up():
    assert round_price(pd.Series([7.865, 11.0000001, 3.3549]))\
        .tolist() == pytest.approx([7.87, 11.0, 3.35])


def test_limit_up_flag_on_month_end():
    df = make_daily(DAYS)
    t = MONTH_ENDS[4]
    df.loc[df["date"] == t, ["close", "preclose"]] = [round(9.83 * 1.1, 2), 9.83]
    out = stock_monthly(df, MONTH_ENDS)
    assert bool(out.loc[t, "limit_up"]) and not bool(out.loc[t, "limit_down"])
    assert not bool(out.loc[MONTH_ENDS[3], "limit_up"])


def reports_frame(rows):
    return pd.DataFrame(rows, columns=["code", "period_end", "avail_date",
                                       "rev_growth", "np_growth", "debt_ratio"]).astype(
        {"period_end": "datetime64[ns]", "avail_date": "datetime64[ns]"})


def test_report_announced_on_month_end_is_not_used_that_month():
    reports = reports_frame([
        ("sh.600000", "2020-03-31", "2020-04-28", 1.0, 1.0, 50.0),
        ("sh.600000", "2020-06-30", "2020-08-31", 2.0, 2.0, 51.0),
    ])
    keys = pd.DataFrame({"month_end": pd.to_datetime(["2020-08-31", "2020-09-30"]),
                         "code": "sh.600000"})
    out = report_asof(keys, reports).set_index("month_end")
    assert out.loc["2020-08-31", "rev_growth"] == 1.0
    assert out.loc["2020-09-30", "rev_growth"] == 2.0


def test_late_publication_of_an_older_period_does_not_override_newer_period():
    reports = reports_frame([
        ("sh.600000", "2020-06-30", "2020-08-20", 2.0, 2.0, 51.0),
        ("sh.600000", "2019-09-30", "2020-09-10", 9.0, 9.0, 59.0),
    ])
    keys = pd.DataFrame({"month_end": pd.to_datetime(["2020-09-30"]), "code": "sh.600000"})
    out = report_asof(keys, reports)
    assert out["rev_growth"].iloc[0] == 2.0
    assert out["report_period"].iloc[0] == pd.Timestamp("2020-06-30")


def test_stale_report_is_dropped():
    reports = reports_frame([("sh.600000", "2020-06-30", "2020-08-20", 2.0, 2.0, 51.0)])
    keys = pd.DataFrame({"month_end": pd.to_datetime(["2021-03-31", "2021-08-31"]),
                         "code": "sh.600000"})
    out = report_asof(keys, reports).set_index("month_end")
    assert out.loc["2021-03-31", "rev_growth"] == 2.0
    assert np.isnan(out.loc["2021-08-31", "rev_growth"])


def test_same_day_publication_picks_the_newest_period():
    reports = reports_frame([
        ("sz.002353", "2018-03-31", "2018-10-26", 1.0, 1.0, 50.0),
        ("sz.002353", "2018-06-30", "2018-10-26", 2.0, 2.0, 51.0),
        ("sz.002353", "2018-09-30", "2018-10-26", 3.0, 3.0, 52.0),
        ("sh.600000", "2018-09-30", "2018-10-26", 9.0, 9.0, 90.0),
        ("sh.600000", "2018-06-30", "2018-10-26", 8.0, 8.0, 89.0),
    ])
    keys = pd.DataFrame({"month_end": pd.to_datetime(["2018-10-31", "2019-03-29"] * 2),
                         "code": ["sz.002353"] * 2 + ["sh.600000"] * 2})
    out = report_asof(keys, reports)
    assert out.set_index("code").loc["sz.002353", "rev_growth"].tolist() == [3.0, 3.0]
    assert out.set_index("code").loc["sh.600000", "rev_growth"].tolist() == [9.0, 9.0]


def test_report_metrics_growth_uses_absolute_base_and_later_date():
    profit = pd.DataFrame({
        "code": ["sh.600000"] * 3,
        "statDate": ["2019-06-30", "2020-06-30", "2020-09-30"],
        "pubDate": ["2019-08-20", "2020-08-25", "2020-10-28"],
        "netProfit": ["-100", "50", "80"],
        "npMargin": ["-0.1", "0.05", "0.04"],
    })
    balance = pd.DataFrame({
        "code": ["sh.600000"] * 2,
        "statDate": ["2020-06-30", "2020-09-30"],
        "pubDate": ["2020-08-26", "2020-10-28"],
        "liabilityToAsset": ["0.6", "0.62"],
    })
    out = report_metrics(profit, balance).set_index("period_end")
    h1 = out.loc[pd.Timestamp("2020-06-30")]
    # 净利润由-100变为50：(50-(-100))/|-100| = 1.5；营业收入 = 净利润/销售净利率，两年都是1000
    assert h1["np_growth"] == pytest.approx(1.5)
    assert h1["rev_growth"] == pytest.approx(0.0)
    assert h1["debt_ratio"] == pytest.approx(0.6)
    assert h1["avail_date"] == pd.Timestamp("2020-08-26")
    assert np.isnan(out.loc[pd.Timestamp("2020-09-30"), "np_growth"])


def test_report_metrics_zero_base_gives_missing_growth():
    profit = pd.DataFrame({
        "code": ["sh.600000"] * 2, "statDate": ["2019-03-31", "2020-03-31"],
        "pubDate": ["2019-04-20", "2020-04-25"], "netProfit": ["0", "10"], "npMargin": ["0", "0.1"],
    })
    balance = pd.DataFrame(columns=["code", "statDate", "pubDate", "liabilityToAsset"])
    out = report_metrics(profit, balance).set_index("period_end")
    q1 = out.loc[pd.Timestamp("2020-03-31")]
    assert np.isnan(q1["np_growth"]) and np.isnan(q1["rev_growth"])


def test_latest_available_is_cumulative_per_stock():
    reports = reports_frame([
        ("sh.600000", "2020-06-30", "2020-08-20", 2.0, 2.0, 51.0),
        ("sz.000001", "2020-03-31", "2020-04-20", 5.0, 5.0, 90.0),
        ("sh.600000", "2020-03-31", "2020-09-01", 1.0, 1.0, 50.0),
    ])
    table = latest_available(reports)
    a = table[table["code"] == "sh.600000"]
    assert (a["period_end"] == pd.Timestamp("2020-06-30")).all()


def test_parse_industry_splits_manufacturing_only():
    out = parse_industry(pd.Series(["C39计算机、通信和其他电子设备制造业", "K70房地产业",
                                    "J66货币金融服务", "", None]))
    assert out["industry"].tolist()[:3] == ["C39", "K", "J"]
    assert out["ind_letter"].tolist()[:3] == ["C", "K", "J"]
    assert out["industry"].isna().tolist()[3:] == [True, True]


def test_to_bs_code():
    out = to_bs_code(pd.Series(["600000", "000001", "300750", "1", "900901", "830799"]))
    assert out.tolist()[:4] == ["sh.600000", "sz.000001", "sz.300750", "sz.000001"]
    assert out.isna().tolist()[4:] == [True, True]
