"""各脚本共用的路径、取数区间和BaoStock工具函数。"""
import contextlib
import os
import signal
import socket
import time
from datetime import datetime
from pathlib import Path

import baostock as bs
import pandas as pd

# BaoStock的连接本身没有超时，服务器不响应时会一直卡住；设上限后卡住的查询会报错并重试
socket.setdefaulttimeout(60)
# 服务器断开连接后，BaoStock读数据的循环每次读到空内容却不退出，上面的超时管不到，
# 所以每次查询另设一个总时限，到时由闹钟信号打断。只能在主线程里使用
QUERY_TIME_LIMIT = 120


# 本进程累计发出的BaoStock查询次数，重试也算，登录不算；进程重启后从0开始。BaoStock会在请求过多时拉黑用户，
# 日志里带上时间和这个次数，被拦下时才能查出触发时的总量和速率
QUERY_COUNT = 0


def progress_tag() -> str:
    """日志行末尾的标记：当前时间和本进程累计的查询次数，例如[11-13 20:30:05 累计1234次查询]。"""
    return f"[{datetime.now():%m-%d %H:%M:%S} 累计{QUERY_COUNT}次查询]"


class QueryTimeout(BaseException):
    """单次查询超过总时限。继承BaseException，免得被BaoStock内部的except Exception吞掉。"""


def _on_alarm(signum, frame):
    raise QueryTimeout(f"单次查询超过{QUERY_TIME_LIMIT}秒")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
# 往前补到2014年的BaoStock数据（fetch_ext2014.py），供补充样本使用，见docs/adr/0014-supplementary-sample-from-2015.md
EXT2014 = RAW / "baostock_ext2014"

# 行情从2016年起取，比样本期多出两年，留给动量、波动率等需要回看历史的因子；
# 取到2026年1月末，使2025年10月末建仓的三个月持有期和2025年12月的下月收益都有数据
START_DATE = "2016-01-01"
END_DATE = "2026-01-31"


def to_ns(values):
    """把日期统一转成纳秒精度的datetime64[ns]。

    pandas 3读日期的默认精度不一定是纳秒，两边精度不同时merge_asof会报错，合并和对齐也可能出错，
    所以合并或对齐之前，日期列都先经过这个函数。values可以是Series、Index、数组或列表，
    元素可以是字符串或日期。传入Series时保留它的索引和名称，其余情况返回DatetimeIndex。
    """
    if isinstance(values, pd.Series):
        return pd.to_datetime(values).astype("datetime64[ns]")
    return pd.DatetimeIndex(pd.to_datetime(values)).astype("datetime64[ns]")


def write_parquet(df: pd.DataFrame, path, **kwargs) -> None:
    """先写临时文件，写完再改名为目标文件。

    多个会话共用data/processed/，直接覆盖时，并行的读取方可能读到写了一半的文件；先写临时文件再改名，
    读取方读到的要么是旧文件，要么是完整的新文件。写入出错时临时文件被删除，旧文件保持原样。
    临时文件名带进程号，两个进程同时写同一个目标文件时不会共用临时文件，后改名的一方生效。
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp, **kwargs)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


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


class BaoStockError(RuntimeError):
    """BaoStock查询失败，或返回的数据没通过校验。"""


class BaoStockBlacklisted(BaoStockError):
    """BaoStock因请求过多把当前用户列入黑名单（错误码10001011）。重试只会加重处罚，要立即停止。"""


BLACKLIST_CODE = "10001011"


def bs_query(rs) -> pd.DataFrame:
    """把BaoStock的查询结果转成DataFrame，查询出错时抛出异常。

    BaoStock每页最多返回2000行，遍历到页尾时自动请求下一页。翻页时如果网络没有响应，
    next()直接返回False且不记录错误，数据就被悄悄截断在2000行的整数倍；迟到的那页数据
    还可能被下一次查询读到，混进别的股票的文件。所以只检查错误代码不够，
    调用方还要用check参数校验数据本身，见bs_query_retry。
    """
    if rs.error_code == BLACKLIST_CODE:
        raise BaoStockBlacklisted(f"查询失败：{rs.error_code} {rs.error_msg} {progress_tag()}")
    if rs.error_code != "0":
        raise BaoStockError(f"查询失败：{rs.error_code} {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code == BLACKLIST_CODE:
        raise BaoStockBlacklisted(f"翻页失败：{rs.error_code} {rs.error_msg} {progress_tag()}")
    if rs.error_code != "0":
        raise BaoStockError(f"翻页失败：{rs.error_code} {rs.error_msg}")
    return pd.DataFrame(rows, columns=rs.fields)


def bs_query_retry(query, *args, check=None, tries: int = 6, **kwargs) -> pd.DataFrame:
    """查询失败、超时、会话失效或数据校验不通过时，重新登录并重试，等待时间逐次加倍。

    check：可选的校验函数，接收查询结果，有问题时返回问题描述，没问题时返回None。
    重新登录会换一个新连接，丢掉旧连接上可能迟到的数据。
    BaoStock服务器会限速，多个进程同时取数并不更快，还更容易出现"网络接收错误"和"用户未登录"。
    """
    for attempt in range(1, tries + 1):
        # 每次查询前才注册闹钟处理函数，不在导入时注册：signal.signal只能在主线程调用，
        # 导入时注册会让在子线程里导入factors等计算模块的代码直接报错
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(QUERY_TIME_LIMIT)
        global QUERY_COUNT
        QUERY_COUNT += 1
        try:
            df = bs_query(query(*args, **kwargs))
            problem = check(df) if check else None
            if problem is None:
                return df
            reason = f"数据校验未通过：{problem}"
        except BaoStockBlacklisted:
            raise
        except (OSError, BaoStockError, QueryTimeout) as e:
            reason = f"{type(e).__name__} {e}"
        finally:
            signal.alarm(0)
        wait = 5 * 2 ** (attempt - 1)
        print(f"第{attempt}次查询失败：{reason}，{wait}秒后重新登录重试 {progress_tag()}", flush=True)
        try:
            bs.logout()
        except OSError:
            pass
        time.sleep(wait)
        try:
            bs.login()
        except OSError as e:
            print(f"重新登录失败：{type(e).__name__} {e}", flush=True)
    raise RuntimeError(f"连续{tries}次查询失败：{args}")
