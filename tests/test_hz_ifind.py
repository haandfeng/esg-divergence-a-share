import pandas as pd
import pytest

from run_hz_ifind import replace_agency


def _r(agency, code, period, score):
    return {"agency": agency, "code": code, "period_end": pd.Period(period, "M"), "score": score}


def test_replace_agency_swaps_only_that_agency():
    ratings = pd.DataFrame([_r("hz", "sh.600000", "2019-04", 85.0), _r("hz", "sz.000001", "2019-04", 70.0),
                            _r("wind", "sh.600000", "2019-12", 6.5)])
    new = pd.DataFrame([_r("hz", "sh.600000", "2019-04", 4.0)])
    out = replace_agency(ratings, "hz", new).sort_values(["agency", "code"]).reset_index(drop=True)
    # 华证原来的两条都被换掉，iFinD没有的sz.000001不用XC1填补；Wind不动
    assert out[out["agency"] == "hz"]["score"].tolist() == [4.0]
    assert out[out["agency"] == "wind"]["score"].tolist() == [6.5]
    assert len(out) == 2


def test_replace_agency_rejects_other_agency_rows():
    ratings = pd.DataFrame([_r("hz", "sh.600000", "2019-04", 85.0)])
    with pytest.raises(ValueError):
        replace_agency(ratings, "hz", pd.DataFrame([_r("wind", "sh.600000", "2019-12", 6.5)]))
