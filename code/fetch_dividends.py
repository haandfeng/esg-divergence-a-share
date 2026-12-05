"""取现金分红数据（BaoStock），供ADR 0020复现崔誉洪（2024）的股息率因子dp_ttm。

数据含义：每次分红方案的每股现金红利（税前）、预案公告日、股权登记日、除权除息日等。
时点处理：这里只存原始记录，不做时点处理。build_cui_factors.py按除权除息日计算，
除权除息日在调仓日之前的分红才计入，见那里的说明。
按除权除息日所在年份查询（yearType="operate"），2018至2025年，覆盖2019年1月起每个月末
回看12个月所需的分红。股票为data/raw/baostock/constituents.csv里出现过的全部股票。
每次返回的代码要与所查的一致，有除权除息日的记录年份也要一致，防止迟到的数据混进来，见common.py。
每只股票取完才落盘，中断后重跑即可续取；遇到黑名单立即停止，不自动重试。

输出：data/raw/baostock/dividends/<代码>.parquet
运行：nohup uv run python code/fetch_dividends.py > logs/fetch_dividends.log 2>&1 &
"""
import time

import baostock as bs
import pandas as pd

from common import RAW, baostock_session, bs_query_retry, progress_tag

YEARS = range(2018, 2026)
STOCK_PAUSE = 2   # 每只股票取完后停顿的秒数，降低请求频率
OUT_DIR = RAW / "baostock" / "dividends"


def check_dividend(df: pd.DataFrame, code: str, year: int):
    """校验一次分红查询：没有数据可以（当年没有分红），有数据时代码和除权除息年份必须一致。"""
    if df.empty:
        return None
    if (df["code"] != code).any():
        return f"返回了其他股票的数据：{df['code'].unique().tolist()}"
    ex = pd.to_datetime(df["dividOperateDate"], errors="coerce").dropna()
    if (ex.dt.year != year).any():
        return f"除权除息日不在{year}年：{ex.dt.date.tolist()}"
    return None


def main():
    codes = pd.read_csv(RAW / "baostock" / "constituents.csv", usecols=["code"])["code"].drop_duplicates()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with baostock_session():
        for i, code in enumerate(codes, 1):
            out = OUT_DIR / f"{code}.parquet"
            if out.exists():
                continue
            frames = [bs_query_retry(bs.query_dividend_data, code=code, year=str(y), yearType="operate",
                                     check=lambda d, y=y: check_dividend(d, code, y))
                      for y in YEARS]
            df = pd.concat(frames, ignore_index=True)
            df.to_parquet(out, index=False)
            print(f"{i}/{len(codes)} {code} {len(df)}条 {progress_tag()}", flush=True)
            time.sleep(STOCK_PAUSE)
    print("全部完成", flush=True)


if __name__ == "__main__":
    main()
