"""补充样本（ADR 0014）的数据合并：第一批BaoStock数据与往前补到2014年的数据怎样拼在一起，以及与主样本的核对。"""
import pandas as pd
import pytest

from build_daily import combine_daily, load_one
from build_panel import SOURCES, load_industry, merge_constituents, merge_index_levels
from factors import report_metrics
from build_panel import concat_report_tables
from long_sample import compare_overlap


# ---------- 日线 ----------

def raw_daily(code, dates, pct=0.0):
    n = len(dates)
    return pd.DataFrame({"date": dates, "code": code, "open": "1", "high": "1", "low": "1", "close": "1",
                         "preclose": "1", "volume": "100", "amount": "100", "turn": "1", "pctChg": str(pct),
                         "peTTM": "10", "pbMRQ": "1", "psTTM": "1", "pcfNcfTTM": "1", "tradestatus": "1",
                         "isST": "0"}, index=range(n))


def test_empty_daily_file_is_skipped(tmp_path):
    # 37只股票的补取日线为空：它们2016年以后才上市，补取区间内没有行情
    empty = raw_daily("sz.001979", []).iloc[0:0]
    empty.to_parquet(tmp_path / "e.parquet")
    assert load_one(tmp_path / "e.parquet") is None


def test_combine_daily_stitches_batches_and_rejects_duplicates():
    a = load_frame(raw_daily("sh.600000", ["2015-12-30", "2015-12-31"]))
    b = load_frame(raw_daily("sh.600000", ["2016-01-04"], pct=1.0))
    out = combine_daily([b, None, a])
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2015-12-30", "2015-12-31", "2016-01-04"]
    assert out["ret"].tolist() == [0.0, 0.0, 0.01]
    with pytest.raises(ValueError, match="重复"):
        combine_daily([a, a])


def load_frame(raw, tmp=None):
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.parquet"
        raw.to_parquet(p)
        return load_one(p)


# ---------- 成分股 ----------

def cons_rows(month_end, codes, index_name="沪深300", update="2015-12-14"):
    return pd.DataFrame({"month_end": month_end, "index_name": index_name, "updateDate": update,
                         "code": codes, "code_name": [f"名{c}" for c in codes]})


def test_merge_constituents_replaces_merged_code_only_in_that_month():
    ext = pd.concat([cons_rows("2015-11-30", ["sz.000024", "sh.600000"]),
                     cons_rows("2015-12-31", ["sz.000024", "sh.600000"])])
    main = cons_rows("2017-12-29", ["sz.001979", "sh.600000"], update="2017-12-25")
    out = merge_constituents(ext, main)
    dec = out[out["month_end"] == "2015-12-31"]
    nov = out[out["month_end"] == "2015-11-30"]
    # 2015-12末中证指数公司名单里是招商蛇口001979，11月末仍是招商地产000024
    assert sorted(dec["code"]) == ["sh.600000", "sz.001979"]
    assert dec.loc[dec["code"] == "sz.001979", "code_name"].item() == "招商蛇口"
    assert sorted(nov["code"]) == ["sh.600000", "sz.000024"]
    assert len(out) == 6


def test_merge_constituents_rejects_overlapping_months():
    ext = cons_rows("2017-12-29", ["sh.600000"])
    main = cons_rows("2017-12-29", ["sh.600000"])
    with pytest.raises(ValueError, match="同时"):
        merge_constituents(ext, main)


def test_merge_constituents_fails_if_the_code_change_row_is_missing():
    ext = cons_rows("2015-12-31", ["sh.600000"])
    main = cons_rows("2017-12-29", ["sh.600000"])
    with pytest.raises(ValueError, match="000024"):
        merge_constituents(ext, main)


# ---------- 指数 ----------

def test_merge_index_levels_drops_non_trading_days_and_checks_overlap():
    trading = pd.to_datetime(["2014-01-02", "2015-12-31", "2016-01-04"])
    # 全收益指数文件里有非交易日2014-01-01、2016-01-01，取值与下一个交易日相同
    ext = pd.Series([1.0, 1.0, 2.0], index=pd.to_datetime(["2014-01-01", "2014-01-02", "2015-12-31"]))
    main = pd.Series([3.0, 3.0], index=pd.to_datetime(["2016-01-01", "2016-01-04"]))
    out = merge_index_levels(ext, main, trading)
    assert list(out.index.strftime("%Y-%m-%d")) == ["2014-01-02", "2015-12-31", "2016-01-04"]
    assert out.tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="重叠"):
        merge_index_levels(main, main, trading)


# ---------- 财报 ----------

def profit_rows(code, periods, values):
    return pd.DataFrame({"code": code, "statDate": periods, "pubDate": [f"{p[:4]}-12-30" for p in periods],
                         "netProfit": [str(v) for v in values], "npMargin": "0.1"})


def test_concat_report_tables_lets_growth_use_the_earlier_batch():
    # 第一批从2016Q1起，补取的2015Q1让2016Q1的同比增长算得出来：(120−100)/100=0.2
    ext = profit_rows("sh.600000", ["2015-03-31"], [100])
    main = profit_rows("sh.600000", ["2016-03-31"], [120])
    profit = concat_report_tables([ext, main])
    balance = pd.DataFrame({"code": "sh.600000", "statDate": ["2015-03-31", "2016-03-31"],
                            "pubDate": ["2015-12-30", "2016-12-30"], "liabilityToAsset": "0.5"})
    m = report_metrics(profit, balance).set_index("period_end")
    assert m.loc["2016-03-31", "np_growth"] == pytest.approx(0.2)


def test_concat_report_tables_keeps_identical_rows_once_and_rejects_conflicts():
    a = profit_rows("sh.600000", ["2016-03-31"], [120])
    assert len(concat_report_tables([a, a])) == 1
    b = profit_rows("sh.600000", ["2016-03-31"], [121])
    with pytest.raises(ValueError, match="不同"):
        concat_report_tables([a, b])


def test_sources_long_reads_both_batches_and_writes_separate_files():
    assert SOURCES["main"]["suffix"] == ""
    assert len(SOURCES["long"]["dirs"]) == 2
    assert SOURCES["long"]["suffix"] == "_long"


# ---------- 与主样本核对 ----------

def test_compare_overlap_reports_gaps_from_start_month():
    old = pd.DataFrame({"month_end": pd.to_datetime(["2019-01-31", "2019-02-28"]), "code": "a",
                        "x": [1.0, 2.0], "flag": [True, False]})
    new = pd.DataFrame({"month_end": pd.to_datetime(["2018-12-28", "2019-01-31", "2019-02-28"]), "code": "a",
                        "x": [9.0, 1.0, 2.5], "flag": [True, True, False]})
    out = compare_overlap(new, old, ["month_end", "code"], start="2019-01").set_index("列")
    assert out.loc["x", "最大绝对差"] == pytest.approx(0.5)
    assert out.loc["x", "不同的行数"] == 1
    assert out.loc["flag", "不同的行数"] == 0
    assert out.attrs["只在一边的行数"] == 0


def test_compare_overlap_counts_rows_missing_on_one_side():
    old = pd.DataFrame({"month_end": pd.to_datetime(["2019-01-31"]), "code": ["a"], "x": [1.0]})
    new = pd.DataFrame({"month_end": pd.to_datetime(["2019-01-31", "2019-01-31"]), "code": ["a", "b"],
                        "x": [1.0, 2.0]})
    out = compare_overlap(new, old, ["month_end", "code"], start="2019-01")
    assert out.attrs["只在一边的行数"] == 1


def test_renamed_code_takes_the_old_code_industry_in_that_month(tmp_path):
    # 2015-12-31的行业快照里只有招商地产000024，招商蛇口001979次月才出现；换股合并后行业相同
    (tmp_path / "industry").mkdir()
    pd.DataFrame({"code": ["sz.000024", "sh.600000"], "industry": ["K70房地产业", "J66货币金融服务"]}).to_csv(
        tmp_path / "industry" / "2015-12-31.csv", index=False)
    out = load_industry([pd.Timestamp("2015-12-31")], [tmp_path])
    row = out[out["code"] == "sz.001979"]
    assert row["industry"].item() == "K"
    assert len(out) == 3


def test_compute_measures_allows_a_month_without_common_sample():
    # 补充样本的时点变体里，2015年初可能只有两家机构可得，整月没有共同有效样本
    from build_ratings import compute_measures
    pit = pd.DataFrame({"month": pd.Period("2015-01", "M"), "agency": ["hz", "ml"], "code": "a", "score": [1.0, 2.0]})
    pool = pd.DataFrame({"month": pd.Period("2015-01", "M"), "code": ["a"], "industry": ["C"], "ln_mcap": [1.0]})
    out = compute_measures(pit, pool)
    assert out["n_agencies"].tolist() == [2]
    assert not out["in_common"].any()
    assert out["div_sd"].isna().all()


def test_overlap_failures_applies_tolerance_and_ignores_columns():
    from long_sample import overlap_failures
    old = pd.DataFrame({"month_end": pd.to_datetime(["2019-01-31"] * 2), "code": ["a", "b"],
                        "x": [1.0, 2.0], "days": [10, 20], "name": ["甲", "乙"]})
    new = old.assign(x=[1.0, 2.0 + 1e-14], days=[30, 40])
    t = compare_overlap(new, old, ["month_end", "code"], start="2019-01")
    assert overlap_failures(t, 1e-10, ["days"]) == []
    assert overlap_failures(t, 0.0, ["days"]) == ["x"]
    assert overlap_failures(t, 1e-10) == ["days"]
    t2 = compare_overlap(new.assign(name=["甲", "丙"]), old, ["month_end", "code"], start="2019-01")
    assert overlap_failures(t2, 1e-10, ["days"]) == ["name"]
    t4 = compare_overlap(new.assign(x=[1.0, None]), old, ["month_end", "code"], start="2019-01")
    assert overlap_failures(t4, 1e-10, ["days"]) == ["x"]
    t3 = compare_overlap(new.iloc[:1], old, ["month_end", "code"], start="2019-01")
    assert overlap_failures(t3, 1e-10, ["days"]) == ["只在一边的行"]


def test_agency_starts_lists_agencies_rated_before_main_sample():
    from run_long_signals import agency_starts
    pit = pd.DataFrame({"variant": ["main", "main", "main", "main", "lag1q"],
                        "agency": ["hz", "sd", "sd", "wind", "ftse"],
                        "month_end": pd.to_datetime(["2015-01-30", "2016-02-29", "2016-01-29", "2022-01-28",
                                                     "2015-01-30"])})
    assert agency_starts(pit) == "2019年以前有评级的机构：华证从2015年1月末起，商道融绿从2016年1月末起。"


def test_rules_text_follows_checks():
    from check_long_overlap import rules_text
    checks = [("daily", ["date", "code"], "date", 1e-10, [], True),
              ("esg_measures", ["month_end", "code"], "month_end", 0.0, ["x"], False)]
    assert rules_text(checks) == "daily允许1e-10以内的浮点差，只比较主样本里有的股票；esg_measures要求完全相同，不比较x。"
