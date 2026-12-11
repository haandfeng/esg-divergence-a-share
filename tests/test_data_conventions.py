"""审计需区分缺失、有效零、正常舍入、半日停牌和异常价格记录。"""
import numpy as np
import pandas as pd
import pytest

from audit_data_conventions import daily_return_anomalies, independent_measures, mismatches


def test_comparison_does_not_hide_missing_values_as_zero():
    assert mismatches([np.nan, 0, 1], [0, np.nan, 1]) == 2
    assert mismatches([np.nan, 1], [np.nan, 1 + 1e-14]) == 0
    with pytest.raises(ValueError):
        mismatches([1, 2], [1])


def test_return_audit_detects_bad_return_without_zeroing_half_day():
    daily = pd.DataFrame({"code": ["a"] * 4, "date": pd.date_range("2023-06-14", periods=4),
                          "close": [10, 10.1, 12, 12], "preclose": [10, 10, 10.1, 12],
                          "ret": [0, .01, 0, np.nan], "tradestatus": [1, 0, 1, 0]})
    out = daily_return_anomalies(daily)
    assert out["date"].tolist() == [pd.Timestamp("2023-06-16")]
    assert not out["first_observation"].iloc[0]
    assert daily.loc[1, "ret"] == .01


def test_rating_audit_keeps_zero_and_does_not_fill_missing_agencies():
    day = pd.Timestamp("2022-01-31")
    rows = [("a", "hz", 0), ("a", "sd", 1), ("a", "ml", 2),
            ("b", "hz", 10), ("b", "sd", 2), ("b", "ml", 3),
            ("c", "hz", 100), ("c", "sd", 100)]
    pit = pd.DataFrame(rows, columns=["code", "agency", "score"]).assign(month_end=day)
    pool = pd.DataFrame({"month_end": day, "code": list("abcd")})
    out = independent_measures(pit, pool).set_index("code")
    # c只有两家，d完全没有评级；两者不参与a、b的百分位分母。
    assert out["n_agencies"].to_dict() == {"a": 3, "b": 3, "c": 2, "d": 0}
    assert out.loc["a", "esg_level"] == .25
    assert out.loc["b", "esg_level"] == .75
    assert out.loc["a", "div_sd"] == 0
    assert out.loc[["c", "d"], ["esg_level", "div_sd"]].isna().all().all()
