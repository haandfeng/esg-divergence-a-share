"""各机构百分位、国内外评级差（ADR 0018）和变化（ADR 0019）的单元测试，预期值手算。"""
import numpy as np
import pandas as pd
import pytest

from agency_pct import agency_percentiles, domestic_foreign_gap, rating_changes

D1, D2 = pd.Timestamp("2021-01-29"), pd.Timestamp("2022-01-28")


def test_agency_percentiles_within_common_sample_only():
    pit = pd.DataFrame({"month_end": D1, "code": ["a", "b", "c", "x"], "agency": "hz", "score": [3.0, 1.0, 2.0, 0.0]})
    common = pd.DataFrame({"month_end": D1, "code": ["a", "b", "c"]})
    out = agency_percentiles(pit, common).set_index("code")["pct"]
    # x不在共同有效样本里，不进分母：b=1/6，c=1/2，a=5/6
    assert out.to_dict() == pytest.approx({"a": 5 / 6, "b": 1 / 6, "c": 1 / 2})


def test_domestic_foreign_gap_hand_calculated():
    pct = pd.DataFrame({"month_end": D1, "code": ["a"] * 4 + ["b"] * 3 + ["c"] * 2,
                        "agency": ["hz", "wind", "bbg", "ftse", "hz", "sd", "ml", "bbg", "ftse"],
                        "pct": [0.9, 0.7, 0.2, 0.4, 0.5, 0.6, 0.7, 0.3, 0.5]})
    out = domestic_foreign_gap(pct).set_index("code")["gap"]
    # a：国内(0.9+0.7)/2=0.8，国外(0.2+0.4)/2=0.3，差0.5；b没有国外机构，不算；c没有国内机构，不算
    assert list(out.index) == ["a"]
    assert out["a"] == pytest.approx(0.5)


def test_rating_changes_use_agencies_present_at_both_dates():
    # a：t−12有hz、sd、ml、bbg，t有hz、wind、sd、ml，共同的是hz、sd、ml三家
    rows = [(D1, "a", "hz", 0.2), (D1, "a", "sd", 0.4), (D1, "a", "ml", 0.6), (D1, "a", "bbg", 0.9),
            (D2, "a", "hz", 0.5), (D2, "a", "wind", 0.1), (D2, "a", "sd", 0.5), (D2, "a", "ml", 0.8),
            # b：共同的只有两家，不算
            (D1, "b", "hz", 0.3), (D1, "b", "sd", 0.3), (D2, "b", "hz", 0.4), (D2, "b", "sd", 0.6),
            (D2, "b", "ml", 0.7)]
    pct = pd.DataFrame(rows, columns=["month_end", "code", "agency", "pct"])
    out = rating_changes(pct, lag_months=12).set_index(["month_end", "code"])
    assert list(out.index) == [(D2, "a")]
    r = out.loc[(D2, "a")]
    assert r["n_both"] == 3
    # t：0.5、0.5、0.8，均值0.6，样本标准差√((0.01+0.01+0.04)/2)=√0.03
    # t−12：0.2、0.4、0.6，均值0.4，样本标准差0.2
    assert r["d_div"] == pytest.approx(np.sqrt(0.03) - 0.2)
    assert r["d_level"] == pytest.approx(0.2)
