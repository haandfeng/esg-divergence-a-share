import pandas as pd

from check_data import (benchmark_problems, constituent_count_problems, daily_file_problems,
                        financial_problems, industry_problems)

LAST = pd.Timestamp("2025-12-31")
OUT = pd.Series({"sh.600001": "2023-06-30", "sh.600002": "2026-03-31"})


def files(rows):
    return pd.DataFrame(rows, columns=["file", "codes", "last"])


def test_daily_files_pass_when_complete():
    ok = files([("sh.600000", {"sh.600000"}, "2025-12-31"),   # 仍上市
                ("sh.600001", {"sh.600001"}, "2023-06-29"),   # 退市前一天为最后一行
                ("sh.600002", {"sh.600002"}, "2025-12-31")])  # 样本期后才退市
    assert daily_file_problems(ok, OUT, LAST) == []


def test_daily_file_with_other_stock_or_empty():
    bad = files([("sh.600000", {"sh.600000", "sh.600003"}, "2025-12-31"), ("sh.600004", set(), pd.NaT)])
    problems = daily_file_problems(bad, OUT, LAST)
    assert "sh.600000" in problems[0] and "sh.600004" in problems[0]


def test_daily_file_truncated():
    bad = files([("sh.600000", {"sh.600000"}, "2024-03-15"), ("sh.600001", {"sh.600001"}, "2022-01-04")])
    problems = daily_file_problems(bad, OUT, LAST)
    assert len(problems) == 1 and "sh.600000止于2024-03-15" in problems[0] and "sh.600001" in problems[0]


def panel(counts, industry=None):
    rows = [(pd.Timestamp(m), f"sh.{600000 + i}") for m, n in counts.items() for i in range(n)]
    p = pd.DataFrame(rows, columns=["month_end", "code"])
    p["industry"] = "制造业" if industry is None else industry
    return p


def test_constituent_count():
    assert constituent_count_problems(panel({"2020-01-31": 800, "2020-02-28": 799})) == []
    problems = constituent_count_problems(panel({"2020-01-31": 800, "2020-02-28": 798}))
    assert "2020-02-28有798只" in problems[0]


def test_industry_missing():
    p = panel({"2020-01-31": 2})
    assert industry_problems(p) == []
    p.loc[1, "industry"] = None
    assert "2020-01-31 sh.600001" in industry_problems(p)[0]


def fin_panel():
    # 退市股sh.600001两个月都有财报，仍上市的两只股票各有一个月有财报
    return pd.DataFrame({"code": ["sh.600001", "sh.600001", "sh.600000", "sh.600000", "sh.600002", "sh.600002"],
                         "report_period": ["2022-12-31", "2023-03-31", None, "2023-03-31", "2023-03-31", None]})


def test_financial_files_missing():
    got = {"利润表": {"sh.600000", "sh.600001", "sh.600002"}, "资产负债表": {"sh.600000"}}
    problems = financial_problems(fin_panel(), got, OUT, max_gap=1.0)
    assert len(problems) == 1 and "2只成分股没有资产负债表文件" in problems[0]


def test_financial_coverage_gap():
    got = {"利润表": {"sh.600000", "sh.600001", "sh.600002"}}
    assert financial_problems(fin_panel(), got, OUT, max_gap=0.6) == []
    problems = financial_problems(fin_panel(), got, OUT, max_gap=0.4)
    assert "已退市股票100.0%" in problems[0] and "仍上市股票50.0%" in problems[0]


def test_benchmark():
    raw = pd.DataFrame({"指数代码": ["H00906"], "指数中文全称": ["中证800全收益指数"]})
    bench = pd.DataFrame({"bench_ret_next": [0.012, -0.020], "bench_price_ret_next": [0.010, -0.021]})
    assert benchmark_problems(bench, raw) == []
    price_raw = pd.DataFrame({"指数代码": ["000906"], "指数中文全称": ["中证800指数"]})
    assert "不是中证800全收益指数" in benchmark_problems(bench, price_raw)[0]
    same = bench.assign(bench_ret_next=bench["bench_price_ret_next"])
    assert "没有高于价格指数" in benchmark_problems(same, raw)[0]
