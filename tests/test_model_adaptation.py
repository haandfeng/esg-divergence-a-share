"""固定时序窗口、样本权重尺度和IC合成方向的手算检查。"""
import numpy as np
import pandas as pd
import pytest

from infoset import LABEL, walk_forward_q
from model_adaptation import (fit_decay_ridge, fit_recent_ic, fit_rolling_ridge,
                              predict_recent_ic, recency_weights, recent_training)
from models import predict


def test_recent_training_uses_dates_not_input_order_or_stock_row_count():
    dates = pd.date_range("2018-01-31", periods=10, freq="3ME")
    rows = [{"month_end": d, "code": str(j), "value": i}
            for i, d in enumerate(dates) for j in range(i + 1)]
    df = pd.DataFrame(rows).sample(frac=1, random_state=1)
    used = recent_training(df)
    assert set(used["month_end"]) == set(dates[2:])
    assert len(used) == sum(range(3, 11))


def test_decay_weights_match_half_life_and_normalize_penalty_scale():
    # 年龄为0、4、8季度，未归一权重1、1/sqrt(2)、1/2。
    w = recency_weights(pd.to_datetime(["2022-01-31", "2021-01-31", "2020-01-31"]))
    assert w.mean() == pytest.approx(1)
    assert w[0] / w[2] == pytest.approx(2)
    assert w[1] / w[2] == pytest.approx(np.sqrt(2))
    with pytest.raises(ValueError):
        recency_weights(pd.to_datetime(["2020-01-31"]), half_life=0)


def test_weighted_ridge_matches_manual_normal_equations():
    # 只有一个日期，归一后权重均为1；中心化Sxx=2、Sxy=4。
    t = pd.DataFrame({"month_end": pd.to_datetime(["2020-01-31"]*3),
                      "a": [0., 1., 2.], LABEL: [1., 3., 5.]})
    assert predict(fit_decay_ridge(t, ["a"], alpha=2), t).tolist() == pytest.approx([2, 3, 4])
    # 两个季度半衰期以外的日期：权重比2:1，中心化后用手算的加权Sxy/(Sxx+alpha)。
    t = pd.DataFrame({"month_end": pd.to_datetime(["2020-01-31", "2022-01-31", "2022-01-31"]),
                      "a": [0., 1., 2.], LABEL: [0., 2., 4.]})
    # 归一权重为0.6,1.2,1.2；x均值1.2，y均值2.4；Sxx=1.68，Sxy=3.36。
    beta = 3.36 / 3.68
    expected = 2.4 - beta * 1.2 + beta * t['a']
    assert predict(fit_decay_ridge(t, ["a"], alpha=2), t).tolist() == pytest.approx(expected)


def test_ic_weights_preserve_direction_and_weight_each_date_equally():
    # 两个日期的行数不同；a为+1和-1，按日期平均为0；b在两期均为-1。
    first = pd.DataFrame({"month_end": pd.Timestamp("2020-01-31"),
                          "a": [0., 1., 2.], "b": [2., 1., 0.], LABEL: [0., 1., 2.]})
    last = pd.DataFrame({"month_end": pd.Timestamp("2020-04-30"),
                         "a": [3., 2., 1., 0.], "b": [3., 2., 1., 0.], LABEL: [0., 1., 2., 3.]})
    weights = fit_recent_ic(pd.concat([first, last]), ["a", "b"])
    assert weights.to_dict() == pytest.approx({"a": 0., "b": -1.})
    test = pd.DataFrame({"a": [.1, .9], "b": [.2, .8]}, index=[12, 15])
    assert predict_recent_ic(weights, test).to_dict() == pytest.approx({12: .8, 15: .2})
    assert predict_recent_ic(weights * 0, test).tolist() == [.5, .5]


def test_temporal_walk_does_not_use_current_or_future_quarter_labels():
    dates = pd.date_range("2018-01-31", periods=12, freq="3ME")
    data = pd.DataFrame([{"month_end": d, "code": str(j), "a": j/10, LABEL: j/10}
                         for d in dates for j in range(5)])
    seen = []
    def fit(train, features):
        used = recent_training(train)
        seen.append(sorted(used['month_end'].unique()))
        return fit_rolling_ridge(train, features, alpha=1)
    scores, _ = walk_forward_q(data, ["a"], fit, predict, n_init=8)
    for current, used in zip(sorted(scores['month_end'].unique()), seen):
        assert max(used) < current
        assert (pd.Timestamp(current).to_period('M') - pd.Timestamp(max(used)).to_period('M')).n == 3
        assert len(used) == 8
    changed = data.copy()
    changed.loc[changed['month_end'] >= dates[8], LABEL] = 1000
    changed_scores, _ = walk_forward_q(changed, ["a"], fit, predict, n_init=8)
    assert changed_scores[changed_scores['month_end']==dates[8]]['score'].tolist() == pytest.approx(
        scores[scores['month_end']==dates[8]]['score'].tolist())
