import pandas as pd
import pytest

from ifind import HZ_GRADES, drop_renamed_duplicates, hz_grade_ordinal, hz_period_end, ifind_to_bs, parse_ifind_date, read_ifind_table


def test_ifind_to_bs_maps_exchange_and_renamed_code():
    s = pd.Series(["600000.SH", "000001.SZ", "300750.SZ", "302132.SZ", "830799.BJ"])
    out = ifind_to_bs(s)
    assert out.tolist()[:4] == ["sh.600000", "sz.000001", "sz.300750", "sz.300114"]
    assert pd.isna(out.iloc[4])


def test_parse_ifind_date_accepts_both_formats():
    out = parse_ifind_date(pd.Series(["20251231", "2025-12-31", 20190630]))
    assert out.tolist() == [pd.Timestamp("2025-12-31")] * 2 + [pd.Timestamp("2019-06-30")]


def test_read_ifind_table_skips_title_and_footer_rows(tmp_path):
    rows = [[None, None, None], ["中证800成分", None, None], ["数据来源：说明", None, None],
            ["日期", "证券代码", "权重(%)"], ["2019-01-31", "601318.SH", "5.2"], ["2019-01-31", "000001.SZ", "1.0"],
            [None, None, None], ["数据来源：iFinD", None, None]]
    path = tmp_path / "t.xlsx"
    pd.DataFrame(rows).to_excel(path, header=False, index=False)
    out = read_ifind_table(path)
    assert out.columns.tolist() == ["日期", "证券代码", "权重(%)"]
    assert out["证券代码"].tolist() == ["601318.SH", "000001.SZ"]


def test_drop_renamed_duplicates_keeps_baostock_code_only_when_both_exist():
    t = pd.DataFrame({"证券代码": ["300114.SZ", "302132.SZ", "302132.SZ"],
                      "日期": ["20190630", "20190630", "20190930"], "华证ESG评级": ["B", "BB", "BB"]})
    out = drop_renamed_duplicates(t)
    assert list(zip(out["证券代码"], out["日期"])) == [("300114.SZ", "20190630"), ("302132.SZ", "20190930")]


def test_drop_renamed_duplicates_treats_both_date_formats_as_same_day():
    # 两个文件日期写法不同：20190630和2019-06-30是同一期，新代码那行要删掉
    t = pd.DataFrame({"证券代码": ["300114.SZ", "302132.SZ"], "日期": ["20190630", "2019-06-30"],
                      "华证ESG评级": ["B", "BB"]})
    assert drop_renamed_duplicates(t)["证券代码"].tolist() == ["300114.SZ"]


def test_hz_grade_ordinal_low_to_high():
    # C最低为1，AAA最高为9；空值和不认识的等级为缺失
    out = hz_grade_ordinal(pd.Series(["C", "CC", "CCC", "B", "BB", "BBB", "A", "AA", "AAA", None, "X"]))
    assert out.tolist()[:9] == list(range(1, 10))
    assert out.iloc[9:].isna().all()
    assert len(HZ_GRADES) == 9


@pytest.mark.parametrize("quarter_end, xc1", [("2019-06-30", "2019-04"), ("2018-12-31", "2018-10"),
                                               ("2020-03-31", "2020-01"), ("2025-09-30", "2025-07")])
def test_hz_period_end_is_two_months_before_quarter_end(quarter_end, xc1):
    # iFinD季末期次对应XC1早两个月的一期
    assert hz_period_end(pd.Series([pd.Timestamp(quarter_end)])).iloc[0] == pd.Period(xc1, "M")
