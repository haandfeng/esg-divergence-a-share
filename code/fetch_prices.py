"""取股票日行情，用来计算收益、动量、波动率、换手率、市值和估值类因子。

对历史上进入过中证800的每只股票，取2016年至2026年1月的不复权日线。分两批：
- 第一批（2026-11-07取得）取2016年至2025-12-31，存在daily/。
- 第二批（2026-11-22）补到END_DATE，存在daily_ext_20260131/，不改第一批的文件：第一批在2025-12-31
  还有行情的股票从2026-01-01补起，第一批没有文件的新成分股取全部历史，第一批里更早结束的退市股不补。
  全量重取每只约15秒，只补一个月不到1秒。build_daily.py把两批合起来。
主要字段：
- pctChg：当日涨跌幅（%），按除权除息参考前收盘价计算。连乘得到BaoStock的涨跌幅复权收益，
  避免把除权除息造成的价格跳变当作投资损失；不能等同于逐笔计入现金红利的实际持有收益。
  已用浦发银行2018-07-13核对价格衔接；算法说明见docs/data-notes.md。
- turn：换手率（%）；tradestatus：1为正常交易，0为停牌；isST：1为ST股。
- peTTM、pbMRQ、psTTM、pcfNcfTTM：滚动市盈率、市净率、滚动市销率、滚动市现率。
  它们在财报公告当天才更新，不会提前用到未公布的财报。已用平安银行2018年年报和一季报的公告日核对。

每次取回的数据都要通过校验才保存：代码与所查股票一致；日期严格递增；仍在上市的股票要取到
最后一个交易日。BaoStock翻页失败时会悄悄截断数据，迟到的数据还可能混进下一只股票，见common.py。
股票的上市状态和退市日期来自BaoStock证券基本资料，存为data/raw/baostock/stock_basic.csv。

每只股票存一个文件，已存在的会跳过，中断后重跑即可续取。
--recheck会先校验第二批已有的文件，把不合格的移到data/raw/baostock/daily_bad/<日期>/，再重新取数。

输出：data/raw/baostock/daily_ext_20260131/<代码>.parquet（第一批在daily/<代码>.parquet）
运行：uv run python code/fetch_prices.py [--recheck]
"""
import argparse
import datetime
import shutil

import baostock as bs
import pandas as pd

from common import END_DATE, RAW, START_DATE, baostock_session, bs_query_retry, progress_tag

FIELDS = ("date,code,open,high,low,close,preclose,volume,amount,turn,"
          "tradestatus,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM,isST")
DAILY_DIR = RAW / "baostock" / "daily"
EXT_DIR = RAW / "baostock" / "daily_ext_20260131"
# 第一批取数的截止日
FIRST_BATCH_END = "2025-12-31"


def check_basic(df: pd.DataFrame):
    """证券基本资料含全部股票和指数，2025年已超过9000条；少于5000条或代码重复说明数据不全。"""
    if len(df) < 5000 or not df["code"].is_unique:
        return f"只有{len(df)}行、{df['code'].nunique()}个不同代码"
    return None


def load_stock_basic() -> pd.DataFrame:
    """读取证券基本资料（上市日、退市日、状态）；本地没有时从BaoStock取一次。"""
    path = RAW / "baostock" / "stock_basic.csv"
    if not path.exists():
        basic = bs_query_retry(bs.query_stock_basic, check=check_basic)
        basic.to_csv(path, index=False, encoding="utf-8-sig")
    return pd.read_csv(path, dtype=str).fillna("").set_index("code")


def last_trading_day() -> str:
    """取数区间内的最后一个交易日，以中证800指数的交易日为准。"""
    dates = pd.read_parquet(RAW / "baostock" / "index_000906.parquet", columns=["date"])["date"]
    return dates[dates <= END_DATE].max()


def check_daily(df: pd.DataFrame, code: str, out_date: str, last_day: str):
    """校验一只股票的日线，有问题时返回问题描述，没有问题时返回None。"""
    if df.empty:
        return "没有数据"
    if (df["code"] != code).any():
        return f"混入了其他股票的数据：{sorted(set(df['code']) - {code})}"
    if not df["date"].is_monotonic_increasing or df["date"].duplicated().any():
        return "日期重复或乱序"
    if not out_date and df["date"].iloc[-1] != last_day:
        return f"仍在上市，但数据止于{df['date'].iloc[-1]}，应到{last_day}"
    return None


def extension_start(first_batch_last: str | None) -> str | None:
    """第二批从哪天开始取；first_batch_last是第一批文件的最后日期，没有文件为None。返回None表示不补。"""
    if first_batch_last is None:
        return START_DATE
    if first_batch_last < FIRST_BATCH_END:
        return None
    return (pd.Timestamp(first_batch_last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def check_extension(df: pd.DataFrame, code: str, out_date: str, last_day: str):
    """校验第二批的日线。补取区间内退市、没有行情的股票允许为空，其余同check_daily。"""
    if df.empty and out_date and out_date <= END_DATE:
        return None
    return check_daily(df, code, out_date, last_day)


def recheck(basic: pd.DataFrame, last_day: str) -> list[str]:
    """校验第二批已有的文件，把不合格的移到隔离目录，返回这些股票代码。"""
    bad_dir = RAW / "baostock" / "daily_bad" / datetime.date.today().isoformat()
    bad = []
    for path in sorted(EXT_DIR.glob("*.parquet")):
        code = path.stem
        df = pd.read_parquet(path, columns=["date", "code"])
        problem = check_extension(df, code, basic["outDate"].get(code, ""), last_day)
        if problem:
            bad_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(path, bad_dir / path.name)
            bad.append(code)
            print(f"{code}：{problem}，已移到{bad_dir}", flush=True)
    return bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recheck", action="store_true", help="先校验已有文件，不合格的移走后重取")
    args = parser.parse_args()

    constituents = pd.read_csv(RAW / "baostock" / "constituents.csv", usecols=["code"])
    codes = sorted(constituents["code"].unique())
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    last_day = last_trading_day()

    with baostock_session():
        basic = load_stock_basic()
        if args.recheck:
            print(f"校验已有文件：{len(recheck(basic, last_day))}个不合格", flush=True)
        for i, code in enumerate(codes, 1):
            out = EXT_DIR / f"{code}.parquet"
            first = DAILY_DIR / f"{code}.parquet"
            if out.exists():
                continue
            start = extension_start(pd.read_parquet(first, columns=["date"])["date"].max()
                                    if first.exists() else None)
            if start is None:
                continue
            out_date = basic["outDate"].get(code, "")
            df = bs_query_retry(bs.query_history_k_data_plus, code, FIELDS,
                                start_date=start, end_date=END_DATE,
                                frequency="d", adjustflag="3",
                                check=lambda d: check_extension(d, code, out_date, last_day))
            df.to_parquet(out, index=False)
            print(f"{i}/{len(codes)} {code} 自{start}起{len(df)}行 {progress_tag()}", flush=True)


if __name__ == "__main__":
    main()
