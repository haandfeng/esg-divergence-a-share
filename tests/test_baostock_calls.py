"""BaoStock查询都要经过common.bs_query_retry并传入check，否则翻页失败时数据会被悄悄截断。

这条测试扫描code/下除common.py以外的脚本，提交前的钩子会运行它。
"""
import ast
from pathlib import Path

import pandas as pd

from fetch_constituents import check_calendar, check_members
from fetch_index import check_index
from fetch_industry import check_industry
from fetch_prices import check_basic, check_extension, extension_start

CODE = Path(__file__).resolve().parent.parent / "code"


def query_problems(source: str, name: str) -> list[str]:
    problems = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "bs" \
                and f.attr.startswith("query_"):
            problems.append(f"{name}:{node.lineno} 直接调用了bs.{f.attr}，要改用bs_query_retry")
        if isinstance(f, ast.Name) and f.id == "bs_query_retry" and not any(k.arg == "check" for k in node.keywords):
            problems.append(f"{name}:{node.lineno} 调用bs_query_retry时没有传入check")
    return problems


def test_scripts_query_baostock_through_retry_with_check():
    problems = []
    for path in sorted(CODE.glob("*.py")):
        if path.name != "common.py":
            problems += query_problems(path.read_text(encoding="utf-8"), path.name)
    assert not problems, "\n".join(problems)


def test_scanner_flags_direct_call_and_missing_check():
    src = "rs = bs.query_stock_basic()\ndf = bs_query_retry(bs.query_trade_dates, start_date='x')\n" \
          "ok = bs_query_retry(bs.query_trade_dates, check=f)\n"
    assert query_problems(src, "x.py") == ["x.py:1 直接调用了bs.query_stock_basic，要改用bs_query_retry",
                                           "x.py:2 调用bs_query_retry时没有传入check"]


def test_fetch_checks():
    days = pd.DataFrame({"calendar_date": ["2017-12-01", "2017-12-02", "2025-12-31"]})
    assert check_calendar(days, "2017-12-01", "2025-12-31") is None
    assert check_calendar(days.iloc[:2], "2017-12-01", "2025-12-31") is not None

    members = pd.DataFrame({"code": [f"sh.{600000 + i}" for i in range(500)]})
    assert check_members(members, 500) is None and check_members(members.iloc[:499], 500) is None
    assert check_members(members.iloc[:498], 500) is not None
    assert check_members(pd.concat([members.iloc[:499], members.iloc[:1]]), 500) is not None

    market = pd.DataFrame({"code": [f"sz.{i:06d}" for i in range(3000)]})
    assert check_industry(market) is None and check_industry(market.iloc[:2000]) is not None
    assert check_basic(pd.DataFrame({"code": [f"sz.{i:06d}" for i in range(5000)]})) is None
    assert check_basic(market) is not None

    # END_DATE为2026-01-31（星期六），最后一个交易日是2026-01-30；止于2025-12-31说明没取到1月
    index = pd.DataFrame({"code": "sh.000906", "date": ["2016-01-04", "2020-06-01", "2026-01-30"]})
    assert check_index(index) is None
    assert check_index(index.assign(date=["2016-01-04", "2020-06-01", "2025-12-31"])) is not None
    assert check_index(index.iloc[:2]) is not None
    assert check_index(index.assign(code=["sh.000906", "sh.000300", "sh.000906"])) is not None


def test_extension_fetches_only_after_first_batch():
    # 第一批取到2025-12-31；那天还有行情的股票从2026-01-01补起，没有文件的新成分股取全部历史
    assert extension_start("2025-12-31") == "2026-01-01"
    assert extension_start(None) == "2016-01-01"
    # 第一批里已经止于2025-12-31之前的是退市股，不再补
    assert extension_start("2023-05-10") is None


def test_extension_check_allows_empty_only_for_stocks_delisted_in_window():
    empty = pd.DataFrame({"code": pd.Series(dtype=str), "date": pd.Series(dtype=str)})
    assert check_extension(empty, "sh.600000", "2026-01-15", "2026-01-30") is None
    assert check_extension(empty, "sh.600000", "", "2026-01-30") is not None
    jan = pd.DataFrame({"code": "sh.600000", "date": ["2026-01-05", "2026-01-30"]})
    assert check_extension(jan, "sh.600000", "", "2026-01-30") is None
    assert check_extension(jan.iloc[:1], "sh.600000", "", "2026-01-30") is not None
