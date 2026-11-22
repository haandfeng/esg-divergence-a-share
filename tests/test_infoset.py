"""infoset.py的单元测试：实验四的季度建仓、特征、扩展窗口训练、调参、主检验、安慰剂和组合绩效。"""
import numpy as np
import pandas as pd
import pytest

from infoset import (LABEL, build_features, ic_difference, long_short, nw_lags, placebo_position, quarterly_bench,
                     quarterly_performance, quarterly_portfolio, rebalance_dates, shuffle_within_date, tune_q,
                     walk_forward_q)


def test_nw_lags_follow_the_floor_rule():
    # floor(4×(T/100)^(2/9))：T=100时为4；T=20时0.2^(2/9)=0.699，4×0.699=2.80，取2；
    # T=1时0.01^(2/9)=0.359，4×0.359=1.44，取1。忘了取整时T=20会得到2.80
    assert nw_lags(100) == 4
    assert nw_lags(20) == 2
    assert nw_lags(1) == 1


def test_rebalance_dates_keep_jan_apr_jul_oct_by_month():
    # 2020年1月的月末交易日是1月23日，按月份比较仍要选上；区间首末按月份含端点
    months = pd.to_datetime(["2019-12-31", "2020-01-23", "2020-02-28", "2020-03-31", "2020-04-30",
                             "2020-07-31", "2020-10-30", "2021-01-29"])
    out = rebalance_dates(months, "2020-01", "2020-10")
    assert list(out) == list(pd.to_datetime(["2020-01-23", "2020-04-30", "2020-07-31", "2020-10-30"]))


def test_build_features_ranks_within_date_and_centres_the_interaction():
    # 同一建仓日4只股票，评分和分歧同序：排名百分位都是0.25、0.5、0.75、1。
    # 交互项先算(评分−0.5)(分歧−0.5) = 0.0625、0、0.0625、0.25，再换成排名百分位：
    # 0最小得1/4，两个0.0625并列取平均名次2.5得0.625，0.25得1。不去中心直接相乘会得到0.25、0.5、0.75、1。
    # 另一建仓日只有2只股票，排名只在自己的截面里算
    df = pd.DataFrame({
        "month_end": pd.to_datetime(["2020-01-23"] * 4 + ["2020-04-30"] * 2),
        "code": list("abcdab"),
        "f1": [10.0, 30.0, 20.0, 40.0, 5.0, 1.0],
        "lv": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0],
        "dv": [1.0, 2.0, 3.0, 4.0, 9.0, 8.0],
        "ret_3m": [0.3, 0.1, 0.2, 0.0, -0.1, 0.2],
    })
    out = build_features(df, ["f1"], level="lv", div="dv")
    assert out["f1"].tolist() == pytest.approx([0.25, 0.75, 0.5, 1.0, 1.0, 0.5])
    assert out["esg_level"].tolist() == pytest.approx([0.25, 0.5, 0.75, 1.0, 0.5, 1.0])
    assert out["esg_div"].tolist() == pytest.approx([0.25, 0.5, 0.75, 1.0, 1.0, 0.5])
    assert out["esg_level_x_div"].tolist()[:4] == pytest.approx([0.625, 0.25, 0.625, 1.0])
    # 第二天：评分0.5、1，分歧1、0.5，中心化乘积都是0，并列各得0.75
    assert out["esg_level_x_div"].tolist()[4:] == pytest.approx([0.75, 0.75])
    assert out["ret_rank"].tolist() == pytest.approx([1.0, 0.5, 0.75, 0.25, 0.5, 1.0])
    assert out["ret_3m"].tolist() == df["ret_3m"].tolist()   # 原始持有期收益保留，用于组合和IC


def quarterly_frame(n_dates: int, n_stocks: int = 10) -> pd.DataFrame:
    """n_dates个建仓日、每日n_stocks只股票，特征x为1至n_stocks的排名百分位。"""
    dates = pd.date_range("2019-01-31", periods=n_dates, freq="3ME")
    rows = [{"month_end": d, "code": f"s{i}", "x": (i + 1) / n_stocks} for d in dates for i in range(n_stocks)]
    return pd.DataFrame(rows)


def test_walk_forward_trains_only_on_earlier_rebalance_dates():
    # 10个建仓日，前8个只用于首次训练：第9个用前8个训练，第10个用前9个训练。
    # 训练集误把预测当天也放进去（<=）时，训练期数会是9和10
    df = quarterly_frame(10)
    df[LABEL] = df["x"]
    dates = sorted(df["month_end"].unique())
    seen = []

    def fit(train, features):
        seen.append(sorted(train["month_end"].unique()))
        return None

    scores, windows = walk_forward_q(df, ["x"], fit, lambda model, test: test["x"], n_init=8)
    assert [len(s) for s in seen] == [8, 9]
    assert seen[1][-1] == dates[8]
    assert sorted(scores["month_end"].unique()) == dates[8:]
    assert windows["train_dates"].tolist() == [8, 9]


def test_tune_q_validates_on_dates_five_to_eight_and_picks_the_highest_mean_ic():
    # 8个建仓日。标签在第1至4日与x反序，第5至7日同序，第8日反序。
    # sign=1时4个验证日（第5至8日）的秩IC为1、1、1、−1，平均0.5；sign=−1时平均−0.5。
    # 若误从第4日开始验证，sign=1会多一个−1，平均为0.2；若只验证3次，平均为1/3
    df = quarterly_frame(8)
    dates = sorted(df["month_end"].unique())
    same = df["month_end"].isin(dates[4:7])
    df[LABEL] = np.where(same, df["x"], 1 - df["x"])
    df["ret_3m"] = df[LABEL]

    def fit(train, features, sign):
        return sign

    best, table = tune_q(df, ["x"], fit, lambda sign, test: sign * test["x"], [{"sign": 1}, {"sign": -1}])
    assert best == {"sign": 1}
    assert table["验证平均秩IC"].tolist() == pytest.approx([0.5, -0.5])
    assert table["验证期数"].tolist() == [4, 4]


def test_ic_difference_uses_newey_west_with_the_given_lag():
    # 差为1、2、3、4、5，均值3。去均值e=−2、−1、0、1、2；γ0=10/5=2，γ1=(2+0+0+2)/5=0.8；
    # 滞后1阶Bartlett权重0.5，长期方差=2+2×0.5×0.8=2.8，均值的方差2.8/5=0.56，t=3/√0.56=4.009。
    # 不做NW调整（滞后0阶）时t=3/√0.4=4.743
    idx = pd.date_range("2021-01-31", periods=5, freq="3ME")
    a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx)
    b = pd.Series(0.0, index=idx)
    out = ic_difference(a, b, lags=1)
    assert out["期数"] == 5 and out["IC差均值"] == pytest.approx(3.0)
    assert out["NW_t值"] == pytest.approx(3 / np.sqrt(0.56))
    # 双侧p值：正态近似2×(1−Φ(4.009))，t分布自由度为期数−1=4
    from scipy.stats import norm, t
    assert out["p值_正态"] == pytest.approx(2 * norm.sf(3 / np.sqrt(0.56)))
    assert out["p值_t分布"] == pytest.approx(2 * t.sf(3 / np.sqrt(0.56), df=4))


def test_ic_difference_needs_the_same_dates():
    idx = pd.date_range("2021-01-31", periods=3, freq="3ME")
    with pytest.raises(ValueError):
        ic_difference(pd.Series([1.0, 2.0, 3.0], index=idx), pd.Series([1.0, 2.0], index=idx[:2]), lags=1)


def test_shuffle_within_date_only_moves_values_inside_each_date():
    df = pd.DataFrame({"month_end": np.repeat(pd.to_datetime(["2020-01-23", "2020-04-30"]), 50),
                       "v": np.arange(100.0)})
    out = shuffle_within_date(df, "v", np.random.default_rng(1))
    for d, g in out.groupby("month_end"):
        assert sorted(g["v"]) == sorted(df.loc[df["month_end"] == d, "v"])
    assert not (out["v"].to_numpy() == df["v"].to_numpy()).all()
    again = shuffle_within_date(df, "v", np.random.default_rng(1))
    assert (again["v"].to_numpy() == out["v"].to_numpy()).all()
    assert df["v"].tolist() == list(np.arange(100.0))   # 不改动输入


def test_placebo_position_against_the_95th_percentile():
    # 安慰剂为1至20，真实值19.5：低于它的有19个，分位0.95；
    # 95%分位按线性插值在第0.95×19=18.05个位置，即19+0.05=19.05，真实值超过它
    out = placebo_position(19.5, np.arange(1.0, 21.0))
    assert out["安慰剂分位"] == pytest.approx(0.95)
    assert out["安慰剂95%分位"] == pytest.approx(19.05)
    assert out["超过95%分位"]
    assert not placebo_position(19.0, np.arange(1.0, 21.0))["超过95%分位"]


def test_quarterly_bench_compounds_three_months_from_the_rebalance_date():
    # 每月收益0.1、0.1、0.1、0.5：1月末建仓的季度收益1.1³−1=0.331，不是相加的0.3，也不从2月算起
    monthly = pd.Series([0.1, 0.1, 0.1, 0.5], index=pd.to_datetime(["2021-01-29", "2021-02-26", "2021-03-31",
                                                                     "2021-04-30"]))
    out = quarterly_bench(monthly, pd.to_datetime(["2021-01-29"]))
    assert out.tolist() == pytest.approx([0.331])


def test_quarterly_performance_on_a_worked_example():
    # 4个季度扣费后收益0.1、−0.1、0.05、0，基准都是0。
    # 年化收益：1.1×0.9×1.05×1=1.0395，4个季度正好一年，年化3.95%。
    # 超额收益均值0.0125，样本标准差√(0.021875/3)=0.085391，信息比率0.0125/0.085391×√4=0.29277。
    # 季度无风险利率1.015^(1/4)−1=0.0037291，夏普(0.0125−0.0037291)/0.0853913×2=0.20543。
    # 净值1.1、0.99、1.0395、1.0395，最大回撤1−0.99/1.1=0.1。按月度√12算信息比率会是0.507
    idx = pd.date_range("2021-01-31", periods=4, freq="3ME")
    port = pd.DataFrame({"month_end": idx, "net": [0.1, -0.1, 0.05, 0.0], "turnover": [1.0, 0.4, 0.6, 0.2]})
    out = quarterly_performance(port, pd.Series(0.0, index=idx))
    assert out["期数"] == 4
    assert out["年化收益"] == pytest.approx(0.0395)
    assert out["年化超额收益"] == pytest.approx(0.0395)
    assert out["信息比率"] == pytest.approx(0.29277, abs=1e-5)
    assert out["夏普比率"] == pytest.approx(0.20543, abs=1e-5)
    assert out["最大回撤"] == pytest.approx(0.1)
    assert out["季均单边换手率"] == pytest.approx(0.55)


def test_long_short_takes_top_minus_bottom_fifth():
    # 10只股票，得分1至10，持有期收益为得分/100：前2只均值0.095，后2只0.015，差0.08
    df = pd.DataFrame({"month_end": pd.Timestamp("2021-01-29"), "code": [f"s{i}" for i in range(10)],
                       "score": np.arange(1.0, 11.0), "ret_3m": np.arange(1.0, 11.0) / 100})
    assert long_short(df).tolist() == pytest.approx([0.08])


def test_quarterly_portfolio_doubles_costs_when_asked():
    # 5只可买入的股票取前1只，首次建仓买入100%。单边成本0.15%，加倍后0.30%；
    # 持有期收益0.1时扣费后收益为(1−0.003)×1.1−1=0.0967
    df = pd.DataFrame({"month_end": pd.Timestamp("2021-01-29"), "code": [f"s{i}" for i in range(5)],
                       "score": np.arange(5.0), "ret_3m": [0.0, 0.0, 0.0, 0.0, 0.1], "can_buy": True})
    port = quarterly_portfolio(df, cost_mult=2)["port"]
    assert port["turnover"].tolist() == pytest.approx([1.0])
    assert port["net"].tolist() == pytest.approx([0.997 * 1.1 - 1])
    assert quarterly_portfolio(df)["port"]["net"].tolist() == pytest.approx([0.9985 * 1.1 - 1])
