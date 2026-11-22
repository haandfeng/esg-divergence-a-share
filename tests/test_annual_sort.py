import numpy as np
import pandas as pd
import pytest

from backtest import run_portfolio
from run_annual_sort import T_CRITICAL, assign_groups, buy_and_hold_weights, monthly_returns


def test_buy_and_hold_drifts_weights_and_trades_only_at_rebalance():
    months = pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31"])
    targets = pd.DataFrame({"month_end": months[0], "code": ["a", "b"], "weight": 0.5})
    returns = pd.DataFrame({"month_end": np.repeat(months, 2), "code": ["a", "b"] * 3,
                            "ret_next": [0.10, -0.10, 0.0, 0.0, 0.0, 0.0]})
    w = buy_and_hold_weights(targets, returns, months)
    feb = w[w["month_end"] == months[1]].set_index("code")["weight"]
    # 1月a涨10%、b跌10%：a为0.55/1.0，b为0.45/1.0。每月调回等权会得到0.5和0.5
    assert feb["a"] == pytest.approx(0.55) and feb["b"] == pytest.approx(0.45)
    port = run_portfolio(w, returns)
    assert port["turnover"].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-12)
    # 1月只有买入成本0.15%：(1−0.0015)×(1+0)−1
    assert port["net"].iloc[0] == pytest.approx(-0.0015)
    assert port["cost"].iloc[1:].abs().max() < 1e-12


def test_monthly_returns_by_hand_including_listing_and_delisting():
    month_ends = pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31"])
    daily = pd.DataFrame({"code": "a", "date": pd.to_datetime(["2020-01-31", "2020-02-10", "2020-02-28"]),
                          "ret": [0.0, 0.10, -0.50]})
    late = pd.DataFrame({"code": "b", "date": pd.to_datetime(["2020-02-20", "2020-03-31"]), "ret": [0.0, 0.20]})
    out = monthly_returns(pd.concat([daily, late]), month_ends).set_index(["code", "month_end"])["ret_next"]
    # a：1月末到2月末为1.1×0.5−1=−0.45；2月28日后退市，3月净值不变，收益为0；最后一个月没有下月
    assert out["a"].tolist()[:2] == pytest.approx([-0.45, 0.0])
    assert np.isnan(out["a"].iloc[2])
    # b：2月20日上市，1月末没有净值，收益缺失；2月末到3月末为20%
    assert np.isnan(out["b"].iloc[0]) and out["b"].iloc[1] == pytest.approx(0.20)


def test_assign_groups_lowest_value_is_group_one():
    df = pd.DataFrame({"month_end": pd.Timestamp("2020-01-31"), "value": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]})
    assert assign_groups(df, "value").tolist() == [5, 5, 4, 4, 3, 3, 2, 2, 1, 1]


def test_bonferroni_threshold_for_eight_specs():
    # 双侧5%分到8次检验，每次0.625%，单侧0.3125%，标准正态分位数约2.734
    assert T_CRITICAL == pytest.approx(2.734, abs=1e-3)
