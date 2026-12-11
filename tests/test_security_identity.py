import pandas as pd
import pytest

from security_identity import connected_daily, identity_code


def test_same_issuer_identity_does_not_merge_unrelated_companies():
    assert identity_code(pd.Series(["sz.302132", "sz.300114", "sh.600000"])).tolist() == [
        "sz.300114", "sz.300114", "sh.600000"]


def test_connected_prices_choose_actual_code_at_change_date():
    d = pd.DataFrame({"code": ["sz.300114", "sz.302132"] * 2,
                      "date": pd.to_datetime(["2025-02-14"] * 2 + ["2025-02-17"] * 2),
                      "close": [72.18, 999., float("nan"), 68.01], "ret": [0., 99., float("nan"), -.057772]})
    out = connected_daily(d)
    assert out["close"].tolist() == [72.18, 68.01]
    assert out["security_code"].tolist() == ["sz.300114", "sz.302132"]
    assert out["code"].nunique() == 1
    assert out["ret"].iloc[-1] == -.057772


def test_duplicate_source_dates_are_not_silently_removed():
    d = pd.DataFrame({"code": ["sh.600000"] * 2, "date": pd.to_datetime(["2025-01-01"] * 2)})
    with pytest.raises(ValueError, match="重复"):
        connected_daily(d)
