"""取股票日行情，用来计算收益、动量、波动率、换手率、市值和估值类因子。

对历史上进入过中证800的每只股票，取2016年至2025年的不复权日线。主要字段：
- pctChg：当日涨跌幅（%）。除权除息日交易所会调低前收盘价，所以涨跌幅已经包含分红和送股的影响，
  可以直接连乘成一段时间的收益。已用浦发银行2018-07-13每股派息0.1元核对。
- turn：换手率（%）；tradestatus：1为正常交易，0为停牌；isST：1为ST股。
- peTTM、pbMRQ、psTTM、pcfNcfTTM：滚动市盈率、市净率、滚动市销率、滚动市现率。
  它们在财报公告当天才更新，不会提前用到未公布的财报。已用平安银行2018年年报和一季报的公告日核对。

每只股票存一个文件，已存在的会跳过，中断后重跑即可续取。
可以分片并行，例如开两个进程，分别传 --shard 0 --shards 2 和 --shard 1 --shards 2。

输出：data/raw/baostock/daily/<代码>.parquet
运行：uv run python code/fetch_prices.py [--shard i --shards n]
"""
import argparse

import baostock as bs
import pandas as pd

from common import END_DATE, RAW, START_DATE, baostock_session, bs_query_retry

FIELDS = ("date,code,open,high,low,close,preclose,volume,amount,turn,"
          "tradestatus,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM,isST")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()

    constituents = pd.read_csv(RAW / "baostock" / "constituents.csv", usecols=["code"])
    codes = sorted(constituents["code"].unique())[args.shard::args.shards]
    out_dir = RAW / "baostock" / "daily"
    out_dir.mkdir(parents=True, exist_ok=True)

    with baostock_session():
        for i, code in enumerate(codes, 1):
            out = out_dir / f"{code}.parquet"
            if out.exists():
                continue
            df = bs_query_retry(bs.query_history_k_data_plus, code, FIELDS,
                                start_date=START_DATE, end_date=END_DATE,
                                frequency="d", adjustflag="3")
            df.to_parquet(out, index=False)
            print(f"[分片{args.shard}] {i}/{len(codes)} {code} {len(df)}行", flush=True)


if __name__ == "__main__":
    main()
