"""E、S、G分项分歧（ADR 0016）的单元测试，预期值手算。"""
import numpy as np
import pandas as pd
import pytest

from pillar import PILLARS, pillar_measures


def P(s):
    return pd.Period(s, "M")


def pit_frame(rows):
    """rows：(agency, code, E, S, G, C)。返回{分项: month、agency、code、score}。"""
    out = {}
    for i, p in enumerate(PILLARS):
        out[p] = pd.DataFrame([{"month": P("2022-01"), "agency": a, "code": c, "score": r[i]}
                               for a, c, *r in rows])
    return out


def test_pillars():
    assert PILLARS == ["E", "S", "G", "C"]


def test_pillar_measures_hand_calculated():
    # a、b、c三只三家四项都齐；d缺Wind的S得分，不进分项样本，也不进百分位的分母
    rows = [
        ("hz", "a", 1, 1, 1, 1), ("hz", "b", 2, 2, 2, 2), ("hz", "c", 3, 3, 3, 3), ("hz", "d", 0.5, 9, 9, 9),
        ("wind", "a", 3, 1, 1, 1), ("wind", "b", 2, 2, 2, 2), ("wind", "c", 1, 3, 3, 3), ("wind", "d", 0.5, np.nan, 9, 9),
        ("bbg", "a", 1, 1, 1, 1), ("bbg", "b", 2, 2, 2, 2), ("bbg", "c", 3, 3, 3, 3), ("bbg", "d", 0.5, 9, 9, 9),
    ]
    common = pd.DataFrame({"month": P("2022-01"), "code": ["a", "b", "c", "d", "e"]})
    out = pillar_measures(pit_frame(rows), common).set_index("code")
    assert list(out.index) == ["a", "b", "c", "d", "e"]
    assert out["in_pillar"].tolist() == [True, True, True, False, False]
    # E：三只的百分位为1/6、1/2、5/6；a在三家为1/6、5/6、1/6，样本标准差=√(24/81÷2)=√12/9
    assert out.loc["a", "div_E"] == pytest.approx(np.sqrt(12) / 9)
    assert out.loc["b", "div_E"] == pytest.approx(0.0)
    assert out.loc["c", "div_E"] == pytest.approx(np.sqrt(12) / 9)
    # S、G、综合三家排序相同，分歧为0
    for col in ["div_S", "div_G", "div_C"]:
        assert out.loc[["a", "b", "c"], col].abs().max() == pytest.approx(0.0)
    assert out.loc[["d", "e"], ["div_E", "div_S", "div_G", "div_C"]].isna().all().all()


def test_stock_outside_common_sample_excluded():
    # c不在共同有效样本里，不进分项样本，也不进百分位的分母
    rows = [("hz", "a", 1, 1, 1, 1), ("hz", "b", 2, 2, 2, 2), ("hz", "c", 0, 0, 0, 0),
            ("wind", "a", 2, 1, 1, 1), ("wind", "b", 1, 2, 2, 2), ("wind", "c", 3, 3, 3, 3),
            ("bbg", "a", 1, 1, 1, 1), ("bbg", "b", 2, 2, 2, 2), ("bbg", "c", 9, 9, 9, 9)]
    common = pd.DataFrame({"month": P("2022-01"), "code": ["a", "b"]})
    out = pillar_measures(pit_frame(rows), common).set_index("code")
    assert list(out.index) == ["a", "b"]
    assert out["in_pillar"].all()
    # 只有a、b两只，百分位为1/4、3/4。E：a在三家为1/4、3/4、1/4，均值5/12，
    # 样本标准差=√((1/36+4/36+1/36)/2)=√(1/12)；b对称，同值。
    # 若c进了分母（三只，1/6、1/2、5/6），a的E为1/2、1/2、1/6，标准差变为√(1/27)，测试失败。
    assert out.loc["a", "div_E"] == pytest.approx(np.sqrt(1 / 12))
    assert out.loc["b", "div_E"] == pytest.approx(np.sqrt(1 / 12))
    assert out[["div_S", "div_G", "div_C"]].abs().max().max() == pytest.approx(0.0)
