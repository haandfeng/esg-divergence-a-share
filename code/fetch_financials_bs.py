"""取季度财务数据（BaoStock）：净利润、销售净利率、资产负债率和各期的公告日期。

用途：成长因子（营业收入和净利润的累计同比增长）和杠杆因子（资产负债率）。
不用东方财富批量报表的原因：它漏掉了后来退市的公司，季度数字也是下一年修订后的值。
BaoStock保留各期最初公布的数字和公告日期（pubDate），也包括已退市的公司。
例如中航电子2022年半年报的总股本仍是合并前的19.3亿股，康得新2018年一季报也查得到。

只取每只股票需要的报告期：从它首次进入中证800前24个月，到它最后一次在成分股中的月份，
上下限为2016年一季报和2025年三季报。每个报告期查两张表：盈利能力（profit）和偿债能力（balance）。
每次返回的代码和报告期要与所查的一致，防止迟到的数据混进来，见common.py。
逐期查询约0.5秒一次，全部取完约需10小时；每只股票取完才落盘，中断后重跑即可续取。
2026-11-07取到905/1377只时被BaoStock列入黑名单，次日解除。续取时每只股票之间停顿STOCK_PAUSE秒，
再遇到黑名单立即停止（common.BaoStockBlacklisted），不自动重试。

输出：data/raw/baostock/financials/profit/<代码>.parquet、balance/<代码>.parquet
运行：uv run python code/fetch_financials_bs.py
"""
import time

import baostock as bs
import pandas as pd

from common import RAW, baostock_session, bs_query_retry, progress_tag

TABLES = {"profit": bs.query_profit_data, "balance": bs.query_balance_data}
FIRST_PERIOD = pd.Timestamp("2016-03-31")
LAST_PERIOD = pd.Timestamp("2025-09-30")
LOOKBACK_MONTHS = 24
STOCK_PAUSE = 5   # 每只股票取完后停顿的秒数，降低请求频率
OUT_DIR = RAW / "baostock" / "financials"


def needed_periods(first_member: pd.Timestamp, last_member: pd.Timestamp) -> pd.DatetimeIndex:
    """一只股票需要的报告期：覆盖成分股月份可能用到的最近一期财报及其上年同期。"""
    start = max(FIRST_PERIOD, first_member - pd.DateOffset(months=LOOKBACK_MONTHS))
    end = min(LAST_PERIOD, last_member)
    return pd.date_range(start, end, freq="QE")


def check_period(df: pd.DataFrame, code: str, period: pd.Timestamp):
    """校验一次季度查询：没有数据可以（尚未上市或未披露），有数据时代码和报告期必须一致。"""
    if df.empty:
        return None
    if (df["code"] != code).any() or (df["statDate"] != f"{period:%Y-%m-%d}").any():
        return f"返回了其他股票或其他报告期的数据：{df[['code', 'statDate']].to_dict('records')}"
    return None


def main():
    cons = pd.read_csv(RAW / "baostock" / "constituents.csv", usecols=["month_end", "code"])
    cons["month_end"] = pd.to_datetime(cons["month_end"])
    spans = cons.groupby("code")["month_end"].agg(["min", "max"])
    for table in TABLES:
        (OUT_DIR / table).mkdir(parents=True, exist_ok=True)

    with baostock_session():
        for i, (code, span) in enumerate(spans.iterrows(), 1):
            outs = {t: OUT_DIR / t / f"{code}.parquet" for t in TABLES}
            if all(p.exists() for p in outs.values()):
                continue
            periods = needed_periods(span["min"], span["max"])
            for table, query in TABLES.items():
                frames = [bs_query_retry(query, code=code, year=p.year, quarter=p.quarter,
                                         check=lambda d, p=p: check_period(d, code, p))
                          for p in periods]
                pd.concat(frames, ignore_index=True).to_parquet(outs[table], index=False)
            print(f"{i}/{len(spans)} {code} {len(periods)}个报告期 {progress_tag()}", flush=True)
            time.sleep(STOCK_PAUSE)


if __name__ == "__main__":
    main()
