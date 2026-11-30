"""往前补到2014年的取数：每只股票要补哪段行情、哪些报告期。"""
import pandas as pd

from fetch_ext2014 import check_early_daily, extra_periods, price_range


def ts(s):
    return pd.Timestamp(s)


def test_price_range_existing_stock_only_fills_before_2016():
    # 已有第一批日线的股票只补2014至2015年
    assert price_range(has_file=True) == ("2014-01-01", "2015-12-31")
    # 没有日线文件的新股票取全部区间
    assert price_range(has_file=False) == ("2014-01-01", "2026-01-31")


def test_extra_periods_new_stock_takes_all_needed():
    # 新股票：从首次入选前24个月到最后一次入选，下限2012Q4
    got = extra_periods(first=ts("2015-06-30"), last=ts("2016-03-31"), old_span=None)
    assert got[0] == ts("2013-06-30") and got[-1] == ts("2016-03-31") and len(got) == 12


def test_extra_periods_clipped_at_2012q4():
    got = extra_periods(first=ts("2014-12-31"), last=ts("2015-03-31"), old_span=None)
    assert got[0] == ts("2012-12-31")


def test_extra_periods_existing_stock_skips_periods_already_fetched():
    # 第一批按2017-12首次入选取了2016Q1起的报告期；补取时从2012Q4起，只补2016Q1之前的
    got = extra_periods(first=ts("2014-12-31"), last=ts("2025-12-31"),
                        old_span=(ts("2017-12-29"), ts("2025-12-31")))
    assert got[0] == ts("2012-12-31") and got[-1] == ts("2015-12-31") and len(got) == 13


def test_extra_periods_existing_stock_with_no_earlier_membership_needs_nothing():
    got = extra_periods(first=ts("2017-12-29"), last=ts("2025-12-31"),
                        old_span=(ts("2017-12-29"), ts("2025-12-31")))
    assert len(got) == 0


def test_check_early_daily():
    df = pd.DataFrame({"code": ["sh.600000"] * 2, "date": ["2015-12-30", "2015-12-31"]})
    listed = {"ipoDate": "2000-01-01", "outDate": ""}
    assert check_early_daily(df, "sh.600000", listed, "2015-12-31", "2015-12-31") is None
    assert check_early_daily(df.iloc[:1], "sh.600000", listed, "2015-12-31", "2015-12-31") is not None
    # 2016年以后才上市，补取区间内没有行情是正常的
    assert check_early_daily(df.iloc[:0], "sh.600000", {"ipoDate": "2017-01-01", "outDate": ""},
                             "2015-12-31", "2015-12-31") is None
    assert check_early_daily(df.iloc[:0], "sh.600000", listed, "2015-12-31", "2015-12-31") is not None
    mixed = df.assign(code=["sh.600000", "sh.600001"])
    assert check_early_daily(mixed, "sh.600000", listed, "2015-12-31", "2015-12-31") is not None
