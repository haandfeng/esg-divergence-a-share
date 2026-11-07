"""universe.py的单元测试：定期调整生效日的推算和过时成分股名单的替换。"""
import pandas as pd

from universe import fix_stale_constituents, review_effective_dates


def test_review_effective_dates_skip_holidays():
    days = pd.bdate_range("2021-01-01", "2022-12-31")
    days = days[days != pd.Timestamp("2021-06-14")]  # 2021年端午节休市
    eff = review_effective_dates(days)
    for d in ["2021-06-15", "2021-12-13", "2022-06-13", "2022-12-12"]:
        assert pd.Timestamp(d) in eff


def make_lists(spec, index_name="中证500"):
    rows = [{"month_end": pd.Timestamp(m), "index_name": index_name, "updateDate": u, "code": c}
            for m, u, codes in spec for c in codes]
    return pd.DataFrame(rows)


def by_month(out):
    return {m: sorted(g["code"]) for m, g in out.groupby("month_end")}


def test_stale_list_is_replaced_by_first_list_after_the_review():
    eff = pd.DatetimeIndex(["2022-06-13", "2022-12-12", "2023-06-12"])
    cons = make_lists([
        ("2022-11-30", "2022-08-01", ["a", "b"]),
        ("2022-12-30", "2022-08-01", ["a", "b"]),
        ("2023-01-31", "2022-08-01", ["a", "b"]),
        ("2023-03-31", "2023-03-27", ["a", "c"]),
        ("2023-06-30", "2023-06-26", ["c", "d"]),
    ])
    out = fix_stale_constituents(cons, eff)
    got = by_month(out)
    assert got[pd.Timestamp("2022-11-30")] == ["a", "b"]
    assert got[pd.Timestamp("2022-12-30")] == ["a", "c"]
    assert got[pd.Timestamp("2023-01-31")] == ["a", "c"]
    assert got[pd.Timestamp("2023-06-30")] == ["c", "d"]
    used = out.loc[out["month_end"] == pd.Timestamp("2022-12-30"), "list_month_end"]
    assert (used == pd.Timestamp("2023-03-31")).all()


def test_stale_list_is_kept_when_only_lists_after_the_next_review_exist():
    eff = pd.DatetimeIndex(["2022-12-12", "2023-06-12"])
    cons = make_lists([
        ("2022-12-30", "2022-08-01", ["a"]),
        ("2023-06-30", "2023-06-26", ["z"]),
    ])
    assert by_month(fix_stale_constituents(cons, eff))[pd.Timestamp("2022-12-30")] == ["a"]


def test_each_index_is_fixed_separately():
    eff = pd.DatetimeIndex(["2022-12-12"])
    cons = pd.concat([
        make_lists([("2022-12-30", "2022-12-26", ["x"]), ("2023-01-31", "2023-01-30", ["x"])], "沪深300"),
        make_lists([("2022-12-30", "2022-08-01", ["a"]), ("2023-01-31", "2023-01-30", ["b"])], "中证500"),
    ])
    out = fix_stale_constituents(cons, eff)
    dec = out[out["month_end"] == pd.Timestamp("2022-12-30")]
    assert sorted(dec["code"]) == ["b", "x"]
