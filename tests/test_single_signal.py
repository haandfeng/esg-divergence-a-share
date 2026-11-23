"""single_signal.py的单元测试：第二轮单信号组合的方向规则、选股成员、年度持有期收益和等权股票池，见ADR 0008。"""
import numpy as np
import pandas as pd
import pytest

from single_signal import choose_directions, compound_returns, pool_weights, signal_weights


def test_directions_use_only_holding_periods_that_have_ended():
    # 年度建仓，持有12个月。2021-01建仓时，2019-01和2020-01两期已经结束（2020-01的持有期到2021-01收盘结束），
    # 平均秩IC=(0.02+0.04)/2=0.03；2021-01本身的IC（−0.5）还没实现，不能用。
    # 2022-01建仓时可用2019-01至2021-01三期：(0.02+0.04−0.5)/3=−0.1467。
    # 分歧：平均IC为正才翻转，所以2021-01翻转、2022-01不翻转。把当期IC也算进去时，2021-01的均值为−0.1467，不会翻转
    ic = pd.Series([0.02, 0.04, -0.5, 0.9], index=pd.to_datetime(["2019-01-31", "2020-01-23", "2021-01-29",
                                                                    "2022-01-28"]))
    out = choose_directions(ic, pd.to_datetime(["2021-01-29", "2022-01-28"]), horizon=12, flip_if="positive")
    assert out["已结束期数"].tolist() == [2, 3]
    assert out["平均秩IC"].tolist() == pytest.approx([0.03, (0.02 + 0.04 - 0.5) / 3])
    assert out["翻转"].tolist() == [True, False]


def test_directions_ignore_periods_still_running_and_before_2019():
    # 季度建仓（3个月）：2021-01建仓时，2020-10的持有期到2021-01结束，可以用；2020-12不是建仓日，但
    # 即使出现在序列里，它的持有期到2021-03才结束，也不能用。2018-10早于2019年1月的起点，不计。
    # 可用的只有2020-07的−0.2和2020-10的−0.1，均值−0.15。评分：均值为负才翻转，所以翻转。
    # 未来值（2021-04）改成很大也不影响结果
    ic = pd.Series([5.0, -0.2, -0.1, 3.0, 7.0],
                   index=pd.to_datetime(["2018-10-31", "2020-07-31", "2020-10-30", "2020-12-31", "2021-04-30"]))
    out = choose_directions(ic, pd.to_datetime(["2021-01-29"]), horizon=3, flip_if="negative")
    assert out["已结束期数"].iloc[0] == 2
    assert out["平均秩IC"].iloc[0] == pytest.approx(-0.15)
    assert bool(out["翻转"].iloc[0]) is True


def _one_date():
    # 一个建仓日11只股票，信号从a到k为1至11；a涨停（can_buy为假），可买入的是b至k共10只。
    # 前20%为round(0.2×10)=2只
    return pd.DataFrame({"month_end": pd.Timestamp("2021-01-29"), "code": list("abcdefghijk"),
                         "can_buy": [False] + [True] * 10, "sig": np.arange(1.0, 12.0)})


def _members(w):
    return sorted(w["code"]), sorted(set(np.round(w["weight"], 12)))


def test_lowest_group_buys_lowest_fifth_of_buyable_stocks():
    # a的信号最低但涨停，不能买；最低的两只是b、c，各1/2。翻转后买最高的j、k
    d = _one_date()
    no = pd.Series({pd.Timestamp("2021-01-29"): False})
    assert _members(signal_weights(d, "sig", "lowest", no)) == (["b", "c"], [0.5])
    assert _members(signal_weights(d, "sig", "lowest", ~no)) == (["j", "k"], [0.5])


def test_drop_highest_group_keeps_the_other_eight():
    # 剔除最高的j、k，其余b至i共8只各1/8；翻转后剔除最低的b、c，留d至k。
    # 若误写成按全部11只（含涨停的a）算20%，round(2.2)=2只不变，但a会被留下，测试也会失败
    d = _one_date()
    no = pd.Series({pd.Timestamp("2021-01-29"): False})
    assert _members(signal_weights(d, "sig", "drop_highest", no)) == (list("bcdefghi"), [0.125])
    assert _members(signal_weights(d, "sig", "drop_highest", ~no)) == (list("defghijk"), [0.125])


def test_highest_group_and_ties_broken_by_code():
    # 评分最高组买最高的两只：k为11最高；i改成10，与j并列第二，同分取代码靠前的i。翻转后买最低的b、c
    d = _one_date()
    d.loc[d["code"] == "i", "sig"] = 10.0
    no = pd.Series({pd.Timestamp("2021-01-29"): False})
    assert _members(signal_weights(d, "sig", "highest", no)) == (["i", "k"], [0.5])
    assert _members(signal_weights(d, "sig", "highest", ~no)) == (["b", "c"], [0.5])


def test_compound_returns_multiply_monthly_returns_and_treat_delisting_as_cash():
    # 持有3个月：x各月10%、−10%、20%，连乘(1.1×0.9×1.2)−1=0.188；简单相加会得到0.20。
    # y第1个月5%后退市，之后的月份没有记录，视为持有现金：0.05。
    # 第二个建仓日（2月末）往后只有2个月的日历，不够3个月，报错而不是少乘一个月
    cal = pd.to_datetime(["2021-01-29", "2021-02-26", "2021-03-31", "2021-04-30"])
    monthly = pd.DataFrame({"month_end": cal[[0, 1, 2, 0]], "code": ["x", "x", "x", "y"],
                            "ret_next": [0.1, -0.1, 0.2, 0.05]})
    keys = pd.DataFrame({"month_end": cal[[0, 0]], "code": ["x", "y"]})
    out = compound_returns(monthly, keys, horizon=3, calendar=cal).set_index("code")["ret_h"]
    assert out["x"] == pytest.approx(0.188)
    assert out["y"] == pytest.approx(0.05)
    with pytest.raises(ValueError):
        compound_returns(monthly, pd.DataFrame({"month_end": cal[[1]], "code": ["x"]}), horizon=3, calendar=cal)


def test_pool_buys_every_buyable_stock_equally_and_skips_limit_up():
    # 11只中a涨停，等权股票池买其余10只，各1/10；把涨停股算进去会是11只各1/11
    w = pool_weights(_one_date())
    assert _members(w) == (list("bcdefghijk"), [0.1])
