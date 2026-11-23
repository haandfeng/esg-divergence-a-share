"""div_risk.py的单元测试，对应ADR 0007选定的实验五，预期值都在注释里手算。"""
import numpy as np
import pandas as pd
import pytest

from div_risk import amihud, half_comparison, upper_half


def one_stock_daily():
    """一只股票23行日线，第6行（下标5）停牌，其余22个交易日依次记为k=1至22。

    第k个交易日收益的绝对值为k/100，正负交替，成交额都是100元，所以|收益|/成交额=k×1e-4。
    停牌日成交额为0、收益为0，若被算进去会得到0或除以0。
    """
    dates = pd.bdate_range("2024-01-01", periods=23)
    status = np.ones(23, dtype="int8")
    status[5] = 0
    k = np.cumsum(status)
    ret = np.where(status == 1, k / 100 * np.where(k % 2 == 0, -1, 1), 0.0)
    amount = np.where(status == 1, 100.0, 0.0)
    return pd.DataFrame({"date": dates, "code": "sh.600000", "ret": ret, "amount": amount,
                         "tradestatus": status}), dates


def test_amihud_uses_last_20_trading_days_and_needs_15():
    daily, dates = one_stock_daily()
    # 下标14：到这天只有14个交易日（下标5停牌），不足15天，缺失。
    # 下标15：15个交易日k=1至15，平均(1+15)/2=8，乘1e-4。
    # 下标22：22个交易日，取最近20个即k=3至22，平均(3+22)/2=12.5。
    #   若按日历行数取20行（含停牌日），会是k=4至22加一个停牌日，结果不同。
    # 月末取在下标22之后的一个非交易日，应沿用下标22的值。
    month_ends = pd.DatetimeIndex([dates[14], dates[15], dates[22] + pd.Timedelta(days=1)])
    out = amihud(daily, month_ends).set_index("month_end")["amihud"]
    assert np.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(8e-4)
    assert out.iloc[2] == pytest.approx(12.5e-4)


def test_upper_half_is_strictly_above_the_monthly_median():
    # 1月四只1、2、3、100，中位数2.5，上半为3和100；若错用均值26.5，上半只有100。
    # 2月三只10、20、30，中位数就是20，等于中位数的归入下半，上半只有30；若错写成>=，20也会进上半。
    # 若漏了按月分组，七只合起来的中位数为10，1月上半只有100，2月20和30都进上半。
    # 缺失的那只不参与中位数，也不归入任何一半。
    df = pd.DataFrame({"month_end": pd.to_datetime(["2024-01-31"] * 4 + ["2024-02-29"] * 4),
                       "x": [1.0, 2.0, 3.0, 100.0, 10.0, 20.0, 30.0, np.nan]})
    out = upper_half(df, "x")
    assert out.index.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert out.tolist() == [False, False, True, True, False, False, True]


def two_halves_month():
    """一个月40只股票，分组变量g为1至40，中位数20.5，上半为g=21至40。

    两半内收益都是i/100，i=0至19。下半信号为−i，秩IC为−1；上半信号为+i，秩IC为+1。
    按信号分2组、每组10只：下半信号最高的是i=0至9，收益均值0.045，最低的是i=10至19，均值0.145，
    高减低为−0.10；上半反过来为+0.10。
    """
    i = np.tile(np.arange(20), 2)
    upper = np.repeat([False, True], 20)
    return pd.DataFrame({"month_end": pd.Timestamp("2024-01-31"), "g": np.arange(1, 41, dtype=float),
                         "ret_next": i / 100, "sig": np.where(upper, i, -i).astype(float)})


def test_half_comparison_lower_focus_is_lower_minus_upper():
    # 按市值分时关注下半（小市值）：秩IC之差=−1−(+1)=−2，高减低之差=−0.10−0.10=−0.20。
    # 若差的方向写反，会得到+2和+0.20。
    out = half_comparison(two_halves_month(), "sig", "g", focus_upper=False, n=2, min_obs=10).iloc[0]
    assert out["关注一半IC"] == pytest.approx(-1)
    assert out["另一半IC"] == pytest.approx(1)
    assert out["IC之差"] == pytest.approx(-2)
    assert out["关注一半高减低"] == pytest.approx(-0.10)
    assert out["另一半高减低"] == pytest.approx(0.10)
    assert out["高减低之差"] == pytest.approx(-0.20)
    assert out["关注一半股票数"] == 20 and out["另一半股票数"] == 20


def test_half_comparison_upper_focus_is_upper_minus_lower():
    # 按Amihud分时关注上半（流动性差）：同样的数据，秩IC之差=+1−(−1)=+2，高减低之差=+0.20
    out = half_comparison(two_halves_month(), "sig", "g", focus_upper=True, n=2, min_obs=10).iloc[0]
    assert out["IC之差"] == pytest.approx(2)
    assert out["高减低之差"] == pytest.approx(0.20)
