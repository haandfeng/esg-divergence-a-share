import pandas as pd
import pytest

from backtest import fit_equal_weight, predict_equal_weight


def months(n, start="2020-01-31"):
    return pd.date_range(start, periods=n, freq="ME")


def test_equal_weight_learns_factor_directions_from_training_ic():
    # a与下月收益同向排序，b反向排序：训练期IC分别为+1和-1
    rows = []
    for m in months(3):
        for i in range(10):
            rows.append({"month_end": m, "code": f"s{i}", "ret_next": i / 100, "a": i, "b": -i})
    directions = fit_equal_weight(pd.DataFrame(rows), ["a", "b"])
    assert directions.to_dict() == {"a": 1, "b": -1}


def test_equal_weight_score_is_mean_of_direction_adjusted_ranks():
    # 打分用的是已经换成排名百分位的因子；方向为负的取1减排名
    test = pd.DataFrame({"a": [1.0, 0.5], "b": [0.1, 0.5]})
    scores = predict_equal_weight(pd.Series({"a": 1, "b": -1}), test)
    assert scores.tolist() == pytest.approx([0.95, 0.5])


def test_walk_forward_trains_on_all_months_before_each_january():
    from backtest import walk_forward

    df = pd.DataFrame([{"month_end": m, "code": c, "ret_next": 0.01, "a": 0.5}
                       for m in months(72) for c in ["s1", "s2"]])            # 2020-01至2025-12
    df.loc[df["month_end"] == "2021-12-31", "ret_next"] = None                  # 缺标签的月份不进训练
    df.loc[df["month_end"] == "2022-01-31", "month_end"] = pd.Timestamp("2022-01-28")  # 月末交易日早于自然月末
    seen = {}

    def fit(train, features):
        model = len(seen)
        seen[model] = sorted(train["month_end"].unique())
        assert train["ret_next"].notna().all()
        return model

    def predict(model, test):
        return pd.Series(float(model), index=test.index)

    scores, windows = walk_forward(df, ["a"], fit, predict, first_test="2022-01", last_test="2025-11")

    train_2022 = seen[0]
    assert train_2022[0] == pd.Timestamp("2020-01-31") and train_2022[-1] == pd.Timestamp("2021-11-30")
    assert len(train_2022) == 23
    assert seen[3][-1] == pd.Timestamp("2024-12-31") and len(seen) == 4
    # 每个样本外月份用当年1月训练的模型，样本外期止于2025年11月
    by_month = scores.groupby("month_end")["score"].first()
    assert by_month.index[0] == pd.Timestamp("2022-01-28") and by_month.index[-1] == pd.Timestamp("2025-11-30")
    assert by_month["2022-12-31"] == 0 and by_month["2023-01-31"] == 1 and by_month["2025-11-30"] == 3
    assert windows["train_last"].tolist() == [pd.Timestamp(x) for x in
                                              ["2021-11-30", "2022-12-31", "2023-12-31", "2024-12-31"]]


def test_select_buys_top_fifth_of_buyable_stocks_equally_weighted():
    from backtest import select_portfolio

    # 10只股票，得分最高的s9、s8月末涨停买不进；剩下8只的20%四舍五入为2只
    m = pd.Timestamp("2022-01-28")
    scores = pd.DataFrame({"month_end": m, "code": [f"s{i}" for i in range(10)],
                           "score": [i / 10 for i in range(10)], "can_buy": [True] * 8 + [False] * 2})
    w = select_portfolio(scores, frac=0.2)
    assert sorted(w["code"]) == ["s6", "s7"]
    assert w["weight"].tolist() == [0.5, 0.5] and (w["month_end"] == m).all()


def two_month_case(second_month):
    # 第1个月等权买A、B；A涨10%、B跌10%后，权重漂移为0.55、0.45；第2个月全部换成A
    weights = pd.DataFrame({"month_end": pd.to_datetime(["2023-06-30", "2023-06-30", second_month]),
                            "code": ["A", "B", "A"], "weight": [0.5, 0.5, 1.0]})
    returns = pd.DataFrame({"month_end": pd.to_datetime(["2023-06-30", "2023-06-30", second_month, second_month]),
                            "code": ["A", "B", "A", "B"], "ret_next": [0.10, -0.10, 0.02, 0.0]})
    return weights, returns


def test_portfolio_turnover_costs_and_net_returns_after_stamp_duty_cut():
    from backtest import run_portfolio

    out = run_portfolio(*two_month_case("2023-08-31")).set_index("month_end")
    first, second = out.loc["2023-06-30"], out.loc["2023-08-31"]
    # 首月建仓：买入100%，只付佣金和冲击成本0.15%
    assert first["turnover"] == pytest.approx(1.0) and first["cost"] == pytest.approx(0.0015)
    assert first["gross"] == pytest.approx(0.0) and first["net"] == pytest.approx(-0.0015)
    # 第2个月：买A 0.45、卖B 0.45；8月28日后印花税为0.05%
    assert second["turnover"] == pytest.approx(0.45)
    assert second["cost"] == pytest.approx(0.45 * 0.0015 + 0.45 * 0.002)
    assert second["net"] == pytest.approx(1.02 * (1 - 0.001575) - 1)


def test_stamp_duty_before_cut_is_ten_basis_points():
    from backtest import run_portfolio

    out = run_portfolio(*two_month_case("2023-07-31")).set_index("month_end")
    assert out.loc["2023-07-31", "cost"] == pytest.approx(0.45 * 0.0015 + 0.45 * 0.0025)


def test_performance_metrics_on_a_worked_example():
    from backtest import performance

    m = months(4, "2022-01-31")
    port = pd.DataFrame({"month_end": m, "net": [0.10, -0.20, 0.05, 0.10], "turnover": [1.0, 0.5, 0.3, 0.2]})
    bench = pd.Series([0.05, -0.10, 0.0, 0.05], index=m)
    p = performance(port, bench, rf_annual=0.015)
    assert p["年化收益"] == pytest.approx(0.0500113, abs=1e-6)        # 1.0164^3 − 1
    assert p["年化波动率"] == pytest.approx(0.4974937, abs=1e-6)
    assert p["夏普比率"] == pytest.approx(0.2715655, abs=1e-6)
    assert p["最大回撤"] == pytest.approx(0.2)                          # 净值从1.1跌到0.88
    assert p["年化超额收益"] == pytest.approx(0.0730816, abs=1e-6)     # 减去基准年化−2.307%
    assert p["信息比率"] == pytest.approx(3 ** -0.5)                    # 超额均值0.0125、标准差0.075
    assert p["月均单边换手率"] == pytest.approx(0.5) and p["月数"] == 4


def test_missing_benchmark_month_or_undefined_ic_raises():
    from backtest import performance

    m = months(2, "2022-01-31")
    port = pd.DataFrame({"month_end": m, "net": [0.01, 0.02], "turnover": [1.0, 0.3]})
    with pytest.raises(ValueError, match="基准"):
        performance(port, pd.Series([0.01], index=m[:1]))
    train = pd.DataFrame({"month_end": m, "code": ["s1", "s2"], "ret_next": [0.01, 0.02], "a": [None, None]})
    with pytest.raises(ValueError, match="a"):
        fit_equal_weight(train, ["a"])
