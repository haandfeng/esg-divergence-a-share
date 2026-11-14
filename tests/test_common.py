import numpy as np
import pandas as pd
import pytest

from common import to_ns


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_series_of_any_precision_becomes_ns(unit):
    s = pd.Series(pd.to_datetime(["2020-01-31", "2020-02-28"]).as_unit(unit), index=[5, 7], name="month_end")
    out = to_ns(s)
    assert out.dtype == "datetime64[ns]"
    assert list(out.index) == [5, 7] and out.name == "month_end"
    assert list(out) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")]


def test_strings_list_and_index():
    expected = pd.DatetimeIndex(["2023-08-28", "2025-12-31"]).as_unit("ns")
    for values in [["2023-08-28", "2025-12-31"], np.array(["2023-08-28", "2025-12-31"]),
                   pd.Index(["2023-08-28", "2025-12-31"]), pd.DatetimeIndex(expected).as_unit("s")]:
        out = to_ns(values)
        assert isinstance(out, pd.DatetimeIndex) and out.dtype == "datetime64[ns]"
        assert out.equals(expected)


def test_string_series():
    out = to_ns(pd.Series(["2020-01-31", None]))
    assert out.dtype == "datetime64[ns]" and out.isna().tolist() == [False, True]


def test_merge_asof_works_across_precisions():
    left = pd.DataFrame({"month_end": pd.to_datetime(["2020-05-29"]).as_unit("s")})
    right = pd.DataFrame({"avail_date": pd.to_datetime(["2020-04-30"]).as_unit("us"), "x": [1.0]})
    left["month_end"], right["avail_date"] = to_ns(left["month_end"]), to_ns(right["avail_date"])
    out = pd.merge_asof(left, right, left_on="month_end", right_on="avail_date")
    assert out["x"].tolist() == [1.0]


def test_importing_compute_modules_in_a_thread():
    import importlib
    import sys
    import threading

    errors = []

    def work():
        try:
            for name in ["common", "factors", "universe"]:
                sys.modules.pop(name, None)
                importlib.import_module(name)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert errors == []


def test_blacklist_stops_immediately_without_retrying(monkeypatch):
    import common

    class Blacklisted:
        error_code, error_msg = "10001011", "黑名单用户，请与管理员联系"

    calls = []
    monkeypatch.setattr(common.time, "sleep", lambda s: calls.append(("sleep", s)))
    monkeypatch.setattr(common.bs, "logout", lambda: calls.append("logout"))
    monkeypatch.setattr(common.bs, "login", lambda: calls.append("login"))

    def query():
        calls.append("query")
        return Blacklisted()

    with pytest.raises(common.BaoStockBlacklisted, match=r"累计\d+次查询"):     # 被拦的那一刻留下时间和累计次数
        common.bs_query_retry(query, check=lambda d: None)
    assert calls == ["query"]                                   # 没有重新登录，也没有等待重试


def test_blacklist_during_paging_is_also_fatal():
    import common

    class Paging:
        error_code, error_msg, fields = "0", "success", ["a"]

        def next(self):                      # 翻页时服务器返回黑名单，next()返回False
            self.error_code, self.error_msg = "10001011", "黑名单用户，请与管理员联系"
            return False

    with pytest.raises(common.BaoStockBlacklisted, match=r"累计\d+次查询"):
        common.bs_query(Paging())


def test_query_count_includes_retries_and_progress_tag_shows_it(monkeypatch):
    import re

    import common

    class Empty:
        error_code, error_msg, fields = "0", "success", ["a"]

        def next(self):
            return False

    class Failing:
        error_code, error_msg = "10002007", "网络接收错误。"

    monkeypatch.setattr(common.time, "sleep", lambda s: None)
    monkeypatch.setattr(common.bs, "logout", lambda: None)
    monkeypatch.setattr(common.bs, "login", lambda: None)
    start = common.QUERY_COUNT
    answers = iter([Failing(), Empty(), Empty()])                       # 第1次失败后重试成功，再来一次查询

    common.bs_query_retry(lambda: next(answers), check=lambda d: None)
    common.bs_query_retry(lambda: next(answers), check=lambda d: None)

    assert common.QUERY_COUNT - start == 3                              # 两次成功的查询加一次失败的重试
    assert re.fullmatch(rf"\[\d\d-\d\d \d\d:\d\d:\d\d 累计{common.QUERY_COUNT}次查询\]", common.progress_tag())


def test_write_parquet_replaces_file_and_leaves_no_temp(tmp_path):
    from common import write_parquet

    path = tmp_path / "x.parquet"
    write_parquet(pd.DataFrame({"a": [1, 2]}), path, index=False)
    write_parquet(pd.DataFrame({"a": [3, 4, 5]}), path, index=False)
    assert pd.read_parquet(path)["a"].tolist() == [3, 4, 5]
    assert [p.name for p in tmp_path.iterdir()] == ["x.parquet"]


def test_write_parquet_failure_keeps_old_file(tmp_path, monkeypatch):
    """写到一半出错：旧文件仍然完整可读，临时文件被删除。直接覆盖目标文件的实现会在这里留下半截文件。"""
    from common import write_parquet

    path = tmp_path / "x.parquet"
    write_parquet(pd.DataFrame({"a": [1, 2]}), path, index=False)

    def broken_to_parquet(self, target, **kwargs):
        with open(target, "wb") as f:
            f.write(b"half")
        raise OSError("磁盘写满")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken_to_parquet)
    with pytest.raises(OSError):
        write_parquet(pd.DataFrame({"a": [9]}), path, index=False)
    monkeypatch.undo()
    assert pd.read_parquet(path)["a"].tolist() == [1, 2]
    assert [p.name for p in tmp_path.iterdir()] == ["x.parquet"]


def test_write_parquet_temp_name_differs_between_processes(tmp_path, monkeypatch):
    """不同进程写同一个目标文件，临时文件名要不同。固定用“目标名.tmp”的实现会在这里失败。"""
    from pathlib import Path

    import common

    seen = []
    real = pd.DataFrame.to_parquet

    def spy(self, target, **kwargs):
        seen.append(Path(target).name)
        return real(self, target, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", spy)
    for pid in (111, 222):
        monkeypatch.setattr(common.os, "getpid", lambda pid=pid: pid)
        common.write_parquet(pd.DataFrame({"a": [1]}), tmp_path / "x.parquet", index=False)
    assert seen == ["x.parquet.111.tmp", "x.parquet.222.tmp"]
