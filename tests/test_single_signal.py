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


# ---- 加权方式对照（ADR 0008“加权方式对照”一节） ----

NO = pd.Series({pd.Timestamp("2021-01-29"): False})


def _weighted():
    # 在_one_date上加流通市值和20日波动率：b至k的流通市值为1至10（ln_mcap取对数），波动率都是0.02
    d = _one_date()
    d["ln_mcap"] = np.log(np.r_[100.0, np.arange(1.0, 11.0)])
    d["vol_20d"] = 0.02
    return d


def _w(out):
    return out.set_index("code")["weight"].to_dict()


def test_signal_weighting_is_linear_in_rank_from_the_good_end():
    # 分歧最低组选b、c，好的一端是低信号：b排第一权重2，c为1，归一化后2/3、1/3。
    # 方向翻转后买最高的j、k，好的一端变成高信号：k为2/3、j为1/3
    d = _weighted()
    assert _w(signal_weights(d, "sig", "lowest", NO, weighting="signal")) == pytest.approx({"b": 2 / 3, "c": 1 / 3})
    assert _w(signal_weights(d, "sig", "lowest", ~NO, weighting="signal")) == pytest.approx({"k": 2 / 3, "j": 1 / 3})
    # 评分最高组好的一端是高信号：k为2/3、j为1/3；翻转后买最低的b、c，b为2/3
    assert _w(signal_weights(d, "sig", "highest", NO, weighting="signal")) == pytest.approx({"k": 2 / 3, "j": 1 / 3})
    assert _w(signal_weights(d, "sig", "highest", ~NO, weighting="signal")) == pytest.approx({"b": 2 / 3, "c": 1 / 3})


def test_signal_weighting_of_drop_highest_group():
    # 剔除j、k后留b至i共8只，分歧低为好：b权重8、c为7……i为1，合计36。
    # 翻转后剔除b、c，留d至k，好的一端是高分歧：k为8/36、d为1/36
    d = _weighted()
    w = _w(signal_weights(d, "sig", "drop_highest", NO, weighting="signal"))
    assert w == pytest.approx({c: (8 - i) / 36 for i, c in enumerate("bcdefghi")})
    w = _w(signal_weights(d, "sig", "drop_highest", ~NO, weighting="signal"))
    assert w == pytest.approx({c: (i + 1) / 36 for i, c in enumerate("defghijk")})


def test_mcap_weighting_is_proportional_to_float_market_cap():
    # 分歧最低组b、c的流通市值为1、2：权重1/3、2/3。股票池b至k市值1至10，合计55：b为1/55、k为10/55；
    # 涨停的a市值100最大，但不能买，不参与
    d = _weighted()
    assert _w(signal_weights(d, "sig", "lowest", NO, weighting="mcap")) == pytest.approx({"b": 1 / 3, "c": 2 / 3})
    w = _w(pool_weights(d, weighting="mcap"))
    assert w == pytest.approx({c: (i + 1) / 55 for i, c in enumerate("bcdefghijk")})


def test_risk_weighting_is_inverse_volatility_and_skips_missing_volatility():
    # b、c的波动率为0.01、0.03，倒数100和33.3，权重3/4、1/4。
    # c的波动率缺失时不买入c，b独占：选股规则不变，组内只剩b
    d = _weighted()
    d.loc[d["code"] == "b", "vol_20d"] = 0.01
    d.loc[d["code"] == "c", "vol_20d"] = 0.03
    assert _w(signal_weights(d, "sig", "lowest", NO, weighting="risk")) == pytest.approx({"b": 0.75, "c": 0.25})
    d.loc[d["code"] == "c", "vol_20d"] = np.nan
    assert _w(signal_weights(d, "sig", "lowest", NO, weighting="risk")) == pytest.approx({"b": 1.0})
    assert "c" not in _w(pool_weights(d, weighting="risk"))


def test_weights_sum_to_one_for_every_rule_and_weighting():
    d = _weighted()
    d["vol_20d"] = np.linspace(0.01, 0.05, len(d))
    for weighting in ("equal", "signal", "mcap", "risk"):
        for rule in ("lowest", "drop_highest", "highest"):
            for flipped in (NO, ~NO):
                assert signal_weights(d, "sig", rule, flipped, weighting=weighting)["weight"].sum() == pytest.approx(1)
    for weighting in ("equal", "mcap", "risk"):
        assert pool_weights(d, weighting=weighting)["weight"].sum() == pytest.approx(1)


def test_turnover_of_unequal_weights_uses_drifted_weights():
    # 第一期目标x 3/4、y 1/4；x涨20%、y不变，漂移后x为0.9/1.15、y为0.25/1.15=0.2174。
    # 第二期目标各1/2，买入y 0.5−0.2174=0.2826，单边换手率0.2826；若按上期目标权重算会是0.25
    from run_single_signal import run_weights
    m = pd.to_datetime(["2021-01-29", "2021-04-30"])
    weights = pd.DataFrame({"month_end": m[[0, 0, 1, 1]], "code": ["x", "y", "x", "y"],
                            "weight": [0.75, 0.25, 0.5, 0.5]})
    sample = pd.DataFrame({"month_end": m[[0, 0, 1, 1]], "code": ["x", "y", "x", "y"],
                           "ret_h": [0.2, 0.0, 0.0, 0.0]})
    port = run_weights(weights, sample)["port"]
    assert port["turnover"].tolist() == pytest.approx([1.0, 0.5 - 0.25 / 1.15])


# ---- 分歧度量对照和组合的风险指标（ADR 0008“分歧度量对照”“组合的风险指标”两节） ----

def test_each_measure_gets_directions_from_its_own_past_rank_ic():
    # 季度建仓三期：2020-07、2020-10、2021-01，每期三只股票x、y、z，持有期收益依次为1%、2%、3%。
    # 度量A与收益同序，秩IC为+1；度量B反序，秩IC为−1。2021-01建仓时2020-07、2020-10两期已经结束。
    # 分歧的平均秩IC为正才翻转：A的平均为+1，翻转；B为−1，不翻转。若两种度量共用A的秩IC，B也会翻转。
    # 2021-01当期收益反过来（3%、2%、1%），A的当期秩IC为−1、B为+1；若误把还没结束的当期算进去，
    # 平均会变成±1/3，平均秩IC的断言失败
    from single_signal import signal_flips
    dates = pd.to_datetime(["2020-07-31", "2020-10-30", "2021-01-29"])
    s = pd.DataFrame({"month_end": np.repeat(dates, 3), "code": list("xyz") * 3,
                      "ret_h": [0.01, 0.02, 0.03] * 2 + [0.03, 0.02, 0.01],
                      "A": [1.0, 2.0, 3.0] * 3, "B": [3.0, 2.0, 1.0] * 3})
    flips = signal_flips(s, {"A": "positive", "B": "positive"}, dates[[2]], horizon=3)
    assert bool(flips["A"]["flips"].iloc[0]) is True
    assert bool(flips["B"]["flips"].iloc[0]) is False
    assert flips["A"]["table"]["平均秩IC"].iloc[0] == pytest.approx(1.0)
    assert flips["B"]["table"]["平均秩IC"].iloc[0] == pytest.approx(-1.0)


def test_downside_volatility_and_beta_by_hand():
    # 四期收益r=[0.10, −0.02, 0.04, −0.06]，基准b=[0.05, −0.01, 0.03, −0.03]，每年4期。
    # 下行波动率：低于0的部分为[0, −0.02, 0, −0.06]，均方根√((0.0004+0.0036)/4)=√0.001=0.031623，乘√4得0.063246。
    # 若只对负收益两期求均方根，会得到√0.002×2=0.089443。
    # 贝塔：b均值0.01，离差[0.04, −0.02, 0.02, −0.04]；r均值0.015，离差[0.085, −0.035, 0.025, −0.075]。
    # 协方差分子0.0034+0.0007+0.0005+0.0030=0.0076，方差分子0.0016+0.0004+0.0004+0.0016=0.0040，贝塔1.9。
    # 跟踪误差：r−b=[0.05, −0.01, 0.01, −0.03]，样本标准差√(0.0035/3)=0.034157，乘2得0.068313。
    # 年化波动率见下。最大回撤：净值1.1、1.078、1.12112、1.0538528，从1.12112回落6%；最差一期−6%
    from single_signal import risk_metrics
    idx = pd.to_datetime(["2021-01-29", "2021-04-30", "2021-07-30", "2021-10-29"])
    r = pd.Series([0.10, -0.02, 0.04, -0.06], index=idx)
    b = pd.Series([0.05, -0.01, 0.03, -0.03], index=idx)
    out = risk_metrics(r, b, pool=b, k=4)
    assert out["下行波动率"] == pytest.approx(0.063246, abs=1e-6)
    assert out["贝塔"] == pytest.approx(1.9)
    assert out["相对中证800跟踪误差"] == pytest.approx(0.068313, abs=1e-6)
    assert out["相对对应股票池跟踪误差"] == pytest.approx(0.068313, abs=1e-6)
    assert out["最大回撤"] == pytest.approx(0.06)
    assert out["最差一期收益"] == pytest.approx(-0.06)
    # 年化波动率：r的离差平方和0.0147，除以3为0.0049，标准差0.07，乘√4得0.14
    assert out["年化波动率"] == pytest.approx(0.14)
    assert np.isnan(risk_metrics(r, b, pool=None, k=4)["相对对应股票池跟踪误差"])
    # 连续两期下跌：[0.10, −0.05, −0.05, 0.02]，净值1.1、1.045、0.99275、1.012605，最大回撤1−0.99275/1.1=0.0975，
    # 大于最差一期的5%；把最大回撤写成最差一期的相反数会得到0.05
    r2 = pd.Series([0.10, -0.05, -0.05, 0.02], index=idx)
    assert risk_metrics(r2, b, pool=None, k=4)["最大回撤"] == pytest.approx(0.0975)
    # 第一期就下跌：[−0.10, 0.05, 0.05, 0.05]，从起点1回落10%；峰值不含起点1时最大回撤会是0
    r3 = pd.Series([-0.10, 0.05, 0.05, 0.05], index=idx)
    assert risk_metrics(r3, b, pool=None, k=4)["最大回撤"] == pytest.approx(0.10)


def _industry_sample():
    # 一个建仓日：行业A有5只（信号1至5），行业B有2只（不到5只，整个持有），A3月末涨停不可买
    d = pd.Timestamp("2021-01-29")
    rows = [("a1", "A", 1.0, 1.0), ("a2", "A", 2.0, 2.0), ("a3", "A", 0.0, 1.0), ("a4", "A", 4.0, 1.0),
            ("a5", "A", 5.0, 1.0), ("a6", "A", 6.0, 1.0), ("b1", "B", 9.0, 2.0), ("b2", "B", 8.0, 2.0)]
    df = pd.DataFrame([{"month_end": d, "code": c, "industry": i, "sig": s, "ln_mcap": np.log(mc),
                        "can_buy": c != "a3", "vol_20d": 0.02} for c, i, s, mc in rows])
    return df, pd.Series([False], index=[d])


def test_within_industry_weights_equal_hand_computed():
    from single_signal import within_industry_weights
    df, flips = _industry_sample()
    out = within_industry_weights(df, "sig", flips).set_index("code")["weight"]
    # 可买入7只：A有5只（a1,a2,a4,a5,a6），B有2只。等权股票池行业权重A=5/7、B=2/7。
    # A挑信号最低的round(0.2×5)=1只即a1，权重5/7；B不到5只，b1、b2各1/7
    assert out.to_dict() == pytest.approx({"a1": 5 / 7, "b1": 1 / 7, "b2": 1 / 7})


def test_within_industry_weights_mcap_keeps_industry_mcap_share():
    from single_signal import within_industry_weights
    df, flips = _industry_sample()
    flips[:] = True   # 翻转：A挑信号最高的a6
    out = within_industry_weights(df, "sig", flips, weighting="mcap").set_index("code")["weight"]
    # 可买入股票流通市值：A为1+2+1+1+1=6，B为2+2=4，合计10；A行业权重0.6全给a6，b1、b2各0.2
    assert out.to_dict() == pytest.approx({"a6": 0.6, "b1": 0.2, "b2": 0.2})


def test_industry_deviation_half_sum():
    from single_signal import industry_deviation
    d = pd.Timestamp("2021-01-29")
    ind = pd.DataFrame({"month_end": d, "code": ["x", "y", "z"], "industry": ["A", "A", "B"]})
    port = pd.DataFrame({"month_end": d, "code": ["x"], "weight": [1.0]})
    pool = pd.DataFrame({"month_end": d, "code": ["x", "y", "z"], "weight": [0.25, 0.25, 0.5]})
    t = industry_deviation(port, pool, ind).set_index("industry")
    # A：1−0.5=0.5，B：0−0.5=−0.5，偏离度(0.5+0.5)/2=0.5
    assert t["权重差"].to_dict() == pytest.approx({"A": 0.5, "B": -0.5})
    assert t["权重差"].abs().sum() / 2 == pytest.approx(0.5)
