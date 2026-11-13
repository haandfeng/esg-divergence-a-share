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


def five_stock_case():
    # 第1个月A至E各0.2，收益都是0，权重不漂移；第2个月A减到0.1，B至E清仓，F买入0.9
    m1, m2 = pd.Timestamp("2023-06-30"), pd.Timestamp("2023-07-31")
    weights = pd.DataFrame({"month_end": [m1] * 5 + [m2] * 2, "code": list("ABCDE") + ["A", "F"],
                            "weight": [0.2] * 5 + [0.1, 0.9]})
    returns = pd.DataFrame({"month_end": [m1] * 5 + [m2] * 2, "code": list("ABCDE") + ["A", "F"],
                            "ret_next": 0.0})
    return m1, m2, weights, returns


def test_rebalance_trades_records_drifted_weights_before_each_rebalance():
    from backtest import rebalance_trades

    t = rebalance_trades(*two_month_case("2023-08-31")).set_index(["month_end", "code"])
    # 首月没有旧持仓；第2个月调仓前A、B漂移为0.55、0.45，B清仓
    assert t.loc[("2023-06-30", "A"), "before"] == 0 and t.loc[("2023-06-30", "A"), "target"] == 0.5
    assert t.loc[("2023-08-31", "A"), "before"] == pytest.approx(0.55)
    assert t.loc[("2023-08-31", "B"), "before"] == pytest.approx(0.45)
    assert t.loc[("2023-08-31", "B"), "target"] == 0 and t.loc[("2023-08-31", "A"), "target"] == 1


def test_unsellable_counts_sells_blocked_by_suspension_or_limit_down():
    from backtest import rebalance_trades, unsellable

    m1, m2, weights, returns = five_stock_case()
    # 第2个月：A跌停（减仓0.1卖不出），B停牌，C跌停，D正常，E当天没有行情（视为停牌）
    status = pd.DataFrame({"month_end": m2, "code": list("ABCD"),
                           "traded": [True, False, True, True], "limit_down": [True, False, True, False]})
    out = unsellable(rebalance_trades(weights, returns), status).set_index("month_end")
    assert out.loc[m1].tolist() == [0, 0, 0, 0, 0]
    second = out.loc[m2]
    assert second[["n_sell", "n_suspended", "n_limit_down"]].tolist() == [5, 2, 2]
    assert second["stuck_weight"] == pytest.approx(0.7)       # 0.1 + 0.2 × 3
    assert second["sell_weight"] == pytest.approx(0.9)        # 0.1 + 0.2 × 4


def test_paired_difference_needs_the_same_months():
    from backtest import paired_difference

    m = months(4, "2022-01-31")
    a = pd.Series([0.03, 0.04, 0.00, 0.06], index=m)
    b = pd.Series([0.02, 0.01, 0.01, 0.01], index=m)
    out = paired_difference(a, b)
    assert out["月数"] == 4 and out["月均收益差"] == pytest.approx(0.02)   # 差为0.01、0.03、−0.01、0.05
    # 手算：去均值后e = −0.01、0.01、−0.03、0.03；自协方差γ0=5e-4、γ1=−3.25e-4、γ2=1.5e-4、γ3=−7.5e-5；
    # Bartlett权重0.75、0.5、0.25，长期方差 = γ0 + 2(0.75γ1 + 0.5γ2 + 0.25γ3) = 1.25e-4，
    # 均值的方差 = 1.25e-4 / 4，t = 0.02 / √(3.125e-5) = 8/√5
    assert out["NW_t值"] == pytest.approx(8 / 5 ** 0.5)
    with pytest.raises(ValueError, match="月份"):
        paired_difference(a, b.iloc[1:])


def test_rank_pct_ranks_within_each_month_only():
    from backtest import rank_pct

    # 两个月的数值尺度完全不同，排名百分位只在各自月份内计算：3只股票的名次除以3
    df = pd.DataFrame({"month_end": pd.to_datetime(["2022-01-28"] * 3 + ["2022-02-28"] * 3),
                       "a": [10, 30, 20, 1000, 1, 5]})
    assert rank_pct(df, ["a"])["a"].tolist() == pytest.approx([1 / 3, 1.0, 2 / 3, 1.0, 1 / 3, 2 / 3])


def range_inputs():
    # 两种模型、两个信息集的小表，范围都是手算的
    keys = pd.DataFrame({"模型": ["A", "A", "B", "B"], "信息集": ["x", "y", "x", "y"]})
    metrics = keys.assign(年化收益=[0.05, 0.07, 0.03, 0.07], 年化超额收益=[0.01, 0.02, -0.01, 0.04],
                          信息比率=[0.1, 0.3, -0.2, 0.3], 夏普比率=[0.5, 0.2, 0.4, 0.3],
                          最大回撤=[0.10, 0.15, 0.12, 0.30], 月均单边换手率=[0.40, 0.30, 0.50, 0.60])
    ic = keys.assign(IC均值=[0.04, 0.05, 0.06, 0.02], NW_t值=[2.0, 1.5, 3.0, 0.5])
    incremental = pd.DataFrame({"模型": ["A", "B"], "比较": ["y减x", "y减x"],
                                "月均收益差": [0.0010, -0.0004], "NW_t值": [1.2, -0.7]})
    quintiles = keys.assign(**{"高减低(%)": [0.3, 0.2, 0.9, 0.2], "高减低NW_t值": [0.5, 0.4, 1.1, 0.4]})
    # 年份为各年和合计两种行，合计行在后；只有“合计”行进入范围，2022年的数更大，用来确认没有取错行
    stuck = pd.concat([keys.assign(年份="2022", **{"卖不出权重月均(%)": 9.0, "卖不出权重单月最高(%)": 9.0,
                                                 "卖不出占应卖权重(%)": 9.0}),
                       keys.assign(年份="合计", **{"卖不出权重月均(%)": [0.20, 0.10, 0.05, 0.30],
                                                  "卖不出权重单月最高(%)": [2.0, 1.0, 0.5, 3.0],
                                                  "卖不出占应卖权重(%)": [0.4, 0.2, 0.1, 0.6]})], ignore_index=True)
    return metrics, ic, incremental, quintiles, stuck


def test_summary_ranges_give_min_max_and_the_combinations_that_reach_them():
    from backtest import summary_ranges

    r = summary_ranges(*range_inputs()).set_index("指标")
    # 年化收益3%至7%，7%在A、y和B、y同时取到，两个组合都要列出；乘100后以百分比表示
    assert (r.loc["年化收益(%)", "最小值"], r.loc["年化收益(%)", "最小值出自"]) == (pytest.approx(3.0), "B，x")
    assert r.loc["年化收益(%)", "最大值"] == pytest.approx(7.0)
    assert r.loc["年化收益(%)", "最大值出自"] == "A，y；B，y"
    assert (r.loc["年化超额收益(%)", "最小值"], r.loc["年化超额收益(%)", "最小值出自"]) == (pytest.approx(-1.0), "B，x")
    assert (r.loc["年化超额收益(%)", "最大值"], r.loc["年化超额收益(%)", "最大值出自"]) == (pytest.approx(4.0), "B，y")
    assert (r.loc["信息比率", "最小值"], r.loc["信息比率", "最小值出自"]) == (pytest.approx(-0.2), "B，x")
    # 夏普比率的最大值在A、x，最小值在A、y，防止最小和最大的组合写反
    assert (r.loc["夏普比率", "最大值"], r.loc["夏普比率", "最大值出自"]) == (pytest.approx(0.5), "A，x")
    assert (r.loc["夏普比率", "最小值"], r.loc["夏普比率", "最小值出自"]) == (pytest.approx(0.2), "A，y")
    assert (r.loc["最大回撤(%)", "最小值"], r.loc["最大回撤(%)", "最大值"]) == (pytest.approx(10.0), pytest.approx(30.0))
    assert r.loc["最大回撤(%)", "最大值出自"] == "B，y"


def test_summary_ranges_split_turnover_by_model_and_use_the_total_rows_of_unsellable():
    from backtest import summary_ranges

    r = summary_ranges(*range_inputs()).set_index("指标")
    # 换手率按模型分开：A为30%至40%，B为50%至60%，组合只写信息集
    a, b = r.loc["月均单边换手率(%)，A"], r.loc["月均单边换手率(%)，B"]
    assert (a["最小值"], a["最小值出自"], a["最大值"], a["最大值出自"]) == (pytest.approx(30.0), "y", pytest.approx(40.0), "x")
    assert (b["最小值"], b["最小值出自"], b["最大值"], b["最大值出自"]) == (pytest.approx(50.0), "x", pytest.approx(60.0), "y")
    # 秩IC、增量检验（收益差乘100）、五分组
    assert (r.loc["秩IC均值", "最小值"], r.loc["秩IC均值", "最小值出自"]) == (pytest.approx(0.02), "B，y")
    assert (r.loc["秩IC的NW_t值", "最大值"], r.loc["秩IC的NW_t值", "最大值出自"]) == (pytest.approx(3.0), "B，x")
    assert (r.loc["增量检验的NW_t值", "最小值"], r.loc["增量检验的NW_t值", "最小值出自"]) == (pytest.approx(-0.7), "B，y减x")
    assert r.loc["增量检验月均收益差(%)", "最小值"] == pytest.approx(-0.04)
    assert r.loc["增量检验月均收益差(%)", "最大值"] == pytest.approx(0.10)
    assert (r.loc["五分组高减低月均收益(%)", "最大值"], r.loc["五分组高减低月均收益(%)", "最大值出自"]) == (pytest.approx(0.9), "B，x")
    assert (r.loc["五分组高减低的NW_t值", "最小值"], r.loc["五分组高减低的NW_t值", "最小值出自"]) == (pytest.approx(0.4), "A，y；B，y")
    # 卖不出的持仓：只看合计行，2022年那行的9不能进入范围
    assert (r.loc["卖不出权重月均(%)", "最小值"], r.loc["卖不出权重月均(%)", "最大值"]) == (pytest.approx(0.05), pytest.approx(0.30))
    assert (r.loc["卖不出权重单月最高(%)", "最小值"], r.loc["卖不出权重单月最高(%)", "最大值"]) == (pytest.approx(0.5), pytest.approx(3.0))
    assert r.loc["卖不出权重单月最高(%)", "最大值出自"] == "B，y"
    assert (r.loc["卖不出占应卖权重(%)", "最小值"], r.loc["卖不出占应卖权重(%)", "最大值"]) == (pytest.approx(0.1), pytest.approx(0.6))
    assert r.loc["卖不出占应卖权重(%)", "最小值出自"] == "B，x"


def test_ranges_table_formats_values_with_each_items_decimals():
    from backtest import ranges_table, summary_ranges

    t = ranges_table(summary_ranges(*range_inputs())).set_index("指标")
    assert list(t.columns) == ["最小值", "最小值出自", "最大值", "最大值出自"]
    assert t.loc["年化收益(%)", "最小值"] == "3.00" and t.loc["秩IC均值", "最大值"] == "0.060"
    assert t.loc["增量检验月均收益差(%)", "最大值"] == "0.100"


def test_summary_ranges_raise_instead_of_printing_nan_when_the_total_rows_are_missing():
    from backtest import summary_ranges

    metrics, ic, incremental, quintiles, stuck = range_inputs()
    with pytest.raises(ValueError, match="卖不出权重月均"):
        summary_ranges(metrics, ic, incremental, quintiles, stuck[stuck["年份"] != "合计"])
    ic.loc[0, "NW_t值"] = float("nan")
    with pytest.raises(ValueError, match="NW_t值"):
        summary_ranges(metrics, ic, incremental, quintiles, stuck)


def test_summary_ranges_skip_items_whose_tables_are_not_given():
    from backtest import summary_ranges

    metrics, ic, incremental, quintiles, stuck = range_inputs()
    r = summary_ranges(metrics, incremental=incremental).set_index("指标")
    # 只有绩效、换手率和增量检验三类项，次序与全部给出时一致
    assert list(r.index) == ["年化收益(%)", "年化超额收益(%)", "信息比率", "夏普比率", "最大回撤(%)",
                             "月均单边换手率(%)，A", "月均单边换手率(%)，B", "增量检验的NW_t值", "增量检验月均收益差(%)"]
    full = summary_ranges(metrics, ic, incremental, quintiles, stuck).set_index("指标")
    assert r.loc["增量检验的NW_t值", "最大值"] == full.loc["增量检验的NW_t值", "最大值"] == pytest.approx(1.2)
    assert list(full.index).index("秩IC均值") == 7 and list(full.index)[-3:] == [
        "卖不出权重月均(%)", "卖不出权重单月最高(%)", "卖不出占应卖权重(%)"]
