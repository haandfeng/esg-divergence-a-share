"""取中证800每个月末的历史成分股。

中证800由沪深300和中证500组成。BaoStock可以按日期查询这两个指数当时的成分股，
这里在每个月最后一个交易日各查一次，两者合起来就是当月的中证800成分。

回测时每个月只能使用当时的成分名单。如果用今天的名单回溯历史，选进来的都是后来
仍留在指数里的公司，会高估策略表现，这就是幸存者偏差。

BaoStock的名单更新日与中证指数公司的正式调整日可能相差几天，月末名单因此可能略有滞后。

输出：data/raw/baostock/constituents.csv
运行：uv run python code/fetch_constituents.py
"""
import baostock as bs
import pandas as pd

from common import END_DATE, RAW, baostock_session, bs_query_retry, progress_tag

# 从2017年12月末开始，覆盖2018年1月的第一次调仓
FIRST_DAY = "2017-12-01"
LAST_DAY = END_DATE
INDEXES = [("沪深300", bs.query_hs300_stocks, 300), ("中证500", bs.query_zz500_stocks, 500)]


def check_calendar(df, start: str, end: str):
    """交易日历逐日列出区间内每一天，第一天和最后一天应正好是区间两端。"""
    if df.empty:
        return "没有数据"
    first, last = df["calendar_date"].min(), df["calendar_date"].max()
    if first != start or last != end:
        return f"日历为{first}至{last}，应为{start}至{end}"
    return None


def check_members(df, size: int):
    """成分股名单应有size只或少1只（中证500个别月末只有499只），代码不重复。"""
    if not size - 1 <= len(df) <= size or not df["code"].is_unique:
        return f"名单有{len(df)}行、{df['code'].nunique()}只不同股票，应为{size}只"
    return None


def month_end_trading_days(start: str, end: str) -> list[str]:
    """返回区间内每个月的最后一个交易日。"""
    cal = bs_query_retry(bs.query_trade_dates, start_date=start, end_date=end,
                         check=lambda d: check_calendar(d, start, end))
    cal = cal[cal["is_trading_day"] == "1"].copy()
    cal["month"] = cal["calendar_date"].str[:7]
    return cal.groupby("month")["calendar_date"].max().tolist()


def main():
    out = RAW / "baostock" / "constituents.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    with baostock_session():
        days = month_end_trading_days(FIRST_DAY, LAST_DAY)
        for day in days:
            sizes = []
            for index_name, query, size in INDEXES:
                df = bs_query_retry(query, date=day, check=lambda d, size=size: check_members(d, size))
                df.insert(0, "month_end", day)
                df.insert(1, "index_name", index_name)
                frames.append(df)
                sizes.append(len(df))
            print(day, "沪深300", sizes[0], "中证500", sizes[1], progress_tag(), flush=True)
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"共{len(days)}个月末，{result['code'].nunique()}只不同股票，已写入{out}")


if __name__ == "__main__":
    main()
