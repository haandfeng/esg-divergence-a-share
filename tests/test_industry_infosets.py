"""用手算组合权重与配对样本验证ADR 0023，避免误买最低预测得分或混淆样本。"""
import numpy as np
import pandas as pd
import pytest

from industry_infosets import difference_stats, matched_pair, prediction_weights


def sample():
    # A可买5只市值合计6，B两只市值各2；a3涨停，即使得分100也不能买。
    rows = [("a1", "A", 1., 1.), ("a2", "A", 2., 2.), ("a3", "A", 100., 100.),
            ("a4", "A", 4., 1.), ("a5", "A", 5., 1.), ("a6", "A", 6., 1.),
            ("b1", "B", 9., 2.), ("b2", "B", 8., 2.)]
    return pd.DataFrame([{"month_end": pd.Timestamp("2021-01-29"), "code": c, "industry": i,
                          "score": s, "ln_mcap": np.log(mc), "can_buy": c != "a3"}
                         for c, i, s, mc in rows])


def test_prediction_buys_high_and_matches_industry_capital():
    # A权重6/10，全给最高a6；B不足5只，全部持有，各2/10。
    w = prediction_weights(sample(), "industry").set_index("code")["weight"]
    assert w.to_dict() == pytest.approx({"a6": .6, "b1": .2, "b2": .2})


def test_original_uses_global_highest_and_code_tie_break():
    df = sample()
    assert prediction_weights(df, "original")["code"].tolist() == ["b1"]
    df.loc[df["code"] == "b2", "score"] = 9.
    assert prediction_weights(df, "original")["code"].tolist() == ["b1"]


def test_matched_samples_use_date_and_code_but_keep_own_values():
    a = pd.DataFrame({"month_end": pd.to_datetime(["2021-01-29", "2021-01-29", "2021-04-30"]),
                      "code": ["x", "y", "x"], "signal": [1., 2., 3.]})
    b = pd.DataFrame({"month_end": pd.to_datetime(["2021-01-29", "2021-04-30", "2021-04-30"]),
                      "code": ["y", "x", "z"], "signal": [20., 30., 40.]})
    x, y = matched_pair(a, b)
    assert x["code"].tolist() == y["code"].tolist() == ["y", "x"]
    assert x["signal"].tolist() == [2., 3.]
    assert y["signal"].tolist() == [20., 30.]
    with pytest.raises(ValueError, match="重复"):
        matched_pair(pd.concat([a, a.iloc[:1]]), b)


def test_return_difference_is_paired_and_hac_is_hand_computed():
    dates = pd.date_range("2021-01-31", periods=4, freq="3ME")
    # 差值1%、2%、3%、4%，HAC(1)标准误.00625，t=4。
    a = pd.Series([.02, .03, .04, .05], index=dates)
    b = pd.Series(.01, index=dates)
    result = difference_stats(a, b.iloc[::-1], 1)
    assert result["季度收益差均值"] == pytest.approx(.025)
    assert result["NW_t值"] == pytest.approx(4.)
    assert result["为正期数"] == 4
    with pytest.raises(ValueError, match="不一致"):
        difference_stats(a, b.iloc[:-1], 1)


def test_identical_returns_mean_no_difference():
    dates = pd.date_range("2021-01-31", periods=4, freq="3ME")
    a = pd.Series([.01, -.02, .03, .01], index=dates)
    result = difference_stats(a, a.copy(), 1)
    assert result["季度收益差均值"] == 0.
    assert result["NW_t值"] == 0.
    assert result["p值_t分布"] == 1.
    assert result["为正期数"] == 0
