"""各脚本共用的路径、取数区间和BaoStock工具函数。"""
import contextlib
import socket
import time
from pathlib import Path

import baostock as bs
import pandas as pd

# BaoStock的连接本身没有超时，服务器不响应时会一直卡住；设上限后卡住的查询会报错并重试
socket.setdefaulttimeout(60)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# 行情从2016年起取，比样本期多出两年，留给动量、波动率等需要回看历史的因子
START_DATE = "2016-01-01"
END_DATE = "2025-12-31"


@contextlib.contextmanager
def baostock_session():
    """登录BaoStock，离开代码块时自动登出。"""
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock登录失败：{lg.error_msg}")
    try:
        yield
    finally:
        bs.logout()


def bs_query(rs) -> pd.DataFrame:
    """把BaoStock的查询结果转成DataFrame，查询出错时抛出异常。"""
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock查询失败：{rs.error_code} {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def bs_query_retry(query, *args, tries: int = 3, **kwargs) -> pd.DataFrame:
    """网络出错或超时时重新登录并重试，连续失败才抛出异常。"""
    for attempt in range(1, tries + 1):
        try:
            rs = query(*args, **kwargs)
            if rs.error_code == "0":
                return bs_query(rs)
            reason = rs.error_msg
        except OSError as e:
            reason = f"{type(e).__name__} {e}"
        print(f"第{attempt}次查询失败：{reason}，5秒后重新登录重试", flush=True)
        bs.logout()
        time.sleep(5)
        bs.login()
    raise RuntimeError(f"连续{tries}次查询失败：{args}")
