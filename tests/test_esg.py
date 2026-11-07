"""esg.py的单元测试：等级换序数、评级年度的起用规则、百分位分歧的计算和共同有效样本。"""
import numpy as np
import pandas as pd
import pytest

from esg import divergence, grade_to_score, rating_year, ratings_from_frame


def test_grade_scales_run_from_low_to_high():
    hz = grade_to_score(pd.Series(["C", "AAA", "BBB", "x", ""]), "hz")
    assert hz.tolist()[:3] == [1, 9, 6]
    assert hz.iloc[3:].isna().all()
    assert grade_to_score(pd.Series(["D", "A+"]), "sd").tolist() == [1, 10]
    assert grade_to_score(pd.Series(["CCC", "AAA"]), "wind").tolist() == [1, 7]
    assert grade_to_score(pd.Series(["D", "C", "CCC", "B-", "AAA"]), "ml").tolist() == [1, 2, 4, 5, 20]


def test_ratings_from_frame_maps_codes_and_averages_duplicates():
    raw = pd.DataFrame({"id": [1.0, 600000.0, 600000.0, 830799.0, np.nan],
                        "year": [2019.0] * 5, "ssi": ["AA", "A", "BBB", "AAA", "A"]})
    out = ratings_from_frame(raw, "hz", "ssi").set_index("code")
    assert len(out) == 2
    assert out.loc["sz.000001", "score"] == 8
    assert out.loc["sh.600000", "score"] == pytest.approx((7 + 6) / 2)


def test_rating_year_rules():
    me = pd.Series(pd.to_datetime(["2020-01-31", "2020-04-30", "2020-05-29", "2020-12-31"]))
    assert rating_year(me, 1).tolist() == [2019, 2019, 2019, 2019]
    assert rating_year(me, 5).tolist() == [2018, 2018, 2019, 2019]


def ratings_frame(rows):
    return pd.DataFrame(rows, columns=["code", "rating_year", "agency", "score"])


def test_divergence_uses_within_month_percentiles_on_the_common_sample():
    ratings = ratings_frame([
        ("a", 2019, "hz", 9), ("a", 2019, "wind", 1), ("a", 2019, "sd", 5),
        ("b", 2019, "hz", 5), ("b", 2019, "wind", 5), ("b", 2019, "sd", 5),
        ("c", 2019, "hz", 1), ("c", 2019, "wind", 7), ("c", 2019, "sd", 5),
        ("d", 2019, "hz", 3), ("d", 2019, "wind", 3),
    ])
    keys = pd.DataFrame({"month_end": pd.Timestamp("2020-01-31"), "code": ["a", "b", "c", "d"]})
    out = divergence(keys, ratings, ["hz", "wind", "sd"], 1).set_index("code")
    # d缺商道融绿，不进入共同有效样本
    assert sorted(out.index) == ["a", "b", "c"]
    # 华证：a、b、c的百分位为1、2/3、1/3；Wind：1/3、2/3、1；商道融绿三家并列，都是2/3
    assert out.loc["a", "esg_level"] == pytest.approx((1 + 1 / 3 + 2 / 3) / 3)
    assert out.loc["a", "esg_div"] == pytest.approx(np.std([1, 1 / 3, 2 / 3], ddof=1))
    assert out.loc["b", "esg_div"] == pytest.approx(0.0)
    assert out.loc["a", "esg_div"] == pytest.approx(out.loc["c", "esg_div"])


def test_divergence_picks_rating_year_by_the_availability_rule():
    ratings = ratings_frame([
        ("a", 2019, "hz", 1), ("a", 2019, "wind", 1),
        ("a", 2020, "hz", 9), ("a", 2020, "wind", 7),
        ("b", 2019, "hz", 9), ("b", 2019, "wind", 7),
        ("b", 2020, "hz", 1), ("b", 2020, "wind", 1),
    ])
    keys = pd.DataFrame({"month_end": pd.Timestamp("2021-03-31"), "code": ["a", "b"]})
    jan = divergence(keys, ratings, ["hz", "wind"], 1).set_index("code")
    may = divergence(keys, ratings, ["hz", "wind"], 5).set_index("code")
    assert (jan["rating_year"] == 2020).all() and (may["rating_year"] == 2019).all()
    assert jan.loc["a", "esg_level"] > jan.loc["b", "esg_level"]
    assert may.loc["a", "esg_level"] < may.loc["b", "esg_level"]
