"""往前补数据到2014年，供2015至2018年的补充样本使用（任务34）。

现有数据从2016年起（成分股从2017年12月末起），这里把它们往前补，全部写进新目录，不改现有文件：
1. 成分股：2014-12至2017-11每个月末的沪深300和中证500，做法同fetch_constituents.py。
2. 指数：中证800价格指数（BaoStock）和全收益指数（中证指数官网，经AkShare），2014-01-01至2015-12-31。
3. 行业：2014-12至2017-11每个月末的证监会行业分类，做法同fetch_industry.py。2014年全市场只有
   约2600只股票，校验下限改为2400只。
4. 日行情：已有第一批日线（daily/）的股票补2014-01-01至2015-12-31；补出来的成分股里没有日线文件的，
   取2014-01-01至END_DATE的全部日线。从2014年1月起取，第一次建仓（2015年1月末）前有12个月可回看。
5. 季度财报：每只股票需要的报告期，规则同fetch_financials_bs.py（首次入选前24个月到最后一次入选），
   下限从2016Q1提前到2012Q4；第一批已取过的报告期不再取。只补首次入选提前了的股票和新股票。

每一步的输出已存在就跳过，中断后重跑即可续取。BaoStock查询都经过common.bs_query_retry并校验返回的数据。

输出：data/raw/baostock_ext2014/下的constituents.csv、index_000906.parquet、H00906.csv、
     industry/<月末>.csv、daily/<代码>.parquet、financials/profit|balance/<代码>.parquet
运行：uv run python -u code/fetch_ext2014.py >> logs/fetch_ext2014.log 2>&1
     全部约需8小时，大部分是财报。
"""
import time

import akshare as ak
import baostock as bs
import pandas as pd

from common import END_DATE, RAW, baostock_session, bs_query_retry, progress_tag
from fetch_constituents import INDEXES, check_members, month_end_trading_days
from fetch_financials_bs import FIRST_PERIOD, LAST_PERIOD, LOOKBACK_MONTHS, STOCK_PAUSE, TABLES, check_period
from fetch_prices import FIELDS, check_daily, load_stock_basic

OUT = RAW / "baostock_ext2014"
EXT_START = "2014-01-01"
EXT_END = "2015-12-31"          # 第一批日线和指数从2016-01-01起
FIRST_MONTH = "2014-12-01"      # 补取成分股的第一个月
LAST_MONTH = "2017-11-30"       # 现有成分股从2017-12-29起
EXT_FIRST_PERIOD = pd.Timestamp("2012-12-31")
MIN_STOCKS_2014 = 2400


def price_range(has_file: bool) -> tuple[str, str]:
    """一只股票要补的日线区间：已有第一批文件的只补2016年以前，新股票取全部。"""
    return (EXT_START, EXT_END) if has_file else (EXT_START, END_DATE)


def _periods(first: pd.Timestamp, last: pd.Timestamp, floor: pd.Timestamp) -> pd.DatetimeIndex:
    start = max(floor, first - pd.DateOffset(months=LOOKBACK_MONTHS))
    return pd.date_range(start, min(LAST_PERIOD, last), freq="QE")


def extra_periods(first, last, old_span) -> pd.DatetimeIndex:
    """补取的报告期。first、last是合并后最早和最晚的入选月末；old_span是第一批的(最早, 最晚)，新股票为None。

    第一批按自己的首次入选月份和2016Q1下限取过报告期。首次入选没有提前的股票不补；
    提前了的，补新规则需要、第一批没取过的报告期。
    """
    if old_span is None:
        return _periods(first, last, EXT_FIRST_PERIOD)
    if first >= old_span[0]:
        return pd.DatetimeIndex([])
    done = _periods(old_span[0], old_span[1], FIRST_PERIOD)
    return _periods(first, last, EXT_FIRST_PERIOD).difference(done)


def check_early_daily(df, code: str, basic_row, last_day: str, end: str):
    """校验补取的日线。区间内还没上市或已经退市的股票允许为空；否则同fetch_prices.check_daily，
    在end时仍上市的要取到区间内最后一个交易日last_day。"""
    ipo, out_date = basic_row.get("ipoDate", ""), basic_row.get("outDate", "")
    if df.empty and ((ipo and ipo > end) or (out_date and out_date < EXT_START)):
        return None
    still_listed = "" if not out_date or out_date > end else out_date
    return check_daily(df, code, still_listed, last_day)


def check_industry_2014(df):
    if len(df) < MIN_STOCKS_2014 or not df["code"].is_unique:
        return f"只有{len(df)}行、{df['code'].nunique()}只不同股票，应不少于{MIN_STOCKS_2014}只"
    return None


def check_index_ext(df):
    if df.empty or (df["code"] != "sh.000906").any() or not df["date"].is_unique \
            or df["date"].min() > "2014-01-07" or df["date"].max() != "2015-12-31":
        return "没有数据、混入其他代码、日期重复或没覆盖2014-01至2015-12-31"
    return None


def fetch_constituents() -> pd.DataFrame:
    out = OUT / "constituents.csv"
    if out.exists():
        return pd.read_csv(out)
    frames = []
    for day in month_end_trading_days(FIRST_MONTH, LAST_MONTH):
        for index_name, query, size in INDEXES:
            df = bs_query_retry(query, date=day, check=lambda d, size=size: check_members(d, size))
            df.insert(0, "month_end", day)
            df.insert(1, "index_name", index_name)
            frames.append(df)
        print(day, "成分股", progress_tag(), flush=True)
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"成分股{result['month_end'].nunique()}个月末，{result['code'].nunique()}只", flush=True)
    return result


def fetch_index():
    price = OUT / "index_000906.parquet"
    if not price.exists():
        df = bs_query_retry(bs.query_history_k_data_plus, "sh.000906", "date,code,close,preclose,pctChg",
                            start_date=EXT_START, end_date=EXT_END, frequency="d", check=check_index_ext)
        df.to_parquet(price, index=False)
        print(f"中证800价格指数{len(df)}个交易日", flush=True)
    total = OUT / "H00906.csv"
    if not total.exists():
        df = ak.stock_zh_index_hist_csindex(symbol="H00906", start_date=EXT_START.replace("-", ""),
                                            end_date=EXT_END.replace("-", ""))
        df.to_csv(total, index=False, encoding="utf-8-sig")
        print(f"中证800全收益指数{len(df)}行", flush=True)


def fetch_industry(month_ends):
    out_dir = OUT / "industry"
    out_dir.mkdir(exist_ok=True)
    for day in month_ends:
        out = out_dir / f"{day}.csv"
        if out.exists():
            continue
        df = bs_query_retry(bs.query_stock_industry, date=day, check=check_industry_2014)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(day, "行业", len(df), "只", progress_tag(), flush=True)


def fetch_daily(codes, basic):
    out_dir = OUT / "daily"
    out_dir.mkdir(exist_ok=True)
    days = pd.read_parquet(OUT / "index_000906.parquet", columns=["date"])["date"]
    old_last = pd.read_parquet(RAW / "baostock" / "index_000906.parquet", columns=["date"])["date"]
    old_last = old_last[old_last <= END_DATE].max()
    for i, code in enumerate(codes, 1):
        out = out_dir / f"{code}.parquet"
        if out.exists():
            continue
        has_file = any((RAW / "baostock" / d / f"{code}.parquet").exists()
                       for d in ("daily", "daily_ext_20260131"))
        start, end = price_range(has_file)
        last_day = days.max() if has_file else old_last
        row = basic.loc[code].to_dict() if code in basic.index else {}
        df = bs_query_retry(bs.query_history_k_data_plus, code, FIELDS, start_date=start, end_date=end,
                            frequency="d", adjustflag="3",
                            check=lambda d: check_early_daily(d, code, row, last_day, end))
        df.to_parquet(out, index=False)
        print(f"{i}/{len(codes)} {code} {start}至{end} {len(df)}行 {progress_tag()}", flush=True)


def fetch_financials(spans, old_spans):
    for table in TABLES:
        (OUT / "financials" / table).mkdir(parents=True, exist_ok=True)
    for i, (code, span) in enumerate(spans.iterrows(), 1):
        outs = {t: OUT / "financials" / t / f"{code}.parquet" for t in TABLES}
        if all(p.exists() for p in outs.values()):
            continue
        old = tuple(old_spans.loc[code]) if code in old_spans.index else None
        periods = extra_periods(span["min"], span["max"], old)
        if len(periods) == 0:
            continue
        for table, query in TABLES.items():
            frames = [bs_query_retry(query, code=code, year=p.year, quarter=p.quarter,
                                     check=lambda d, p=p: check_period(d, code, p))
                      for p in periods]
            pd.concat(frames, ignore_index=True).to_parquet(outs[table], index=False)
        print(f"{i}/{len(spans)} {code} 财报{len(periods)}个报告期 {progress_tag()}", flush=True)
        time.sleep(STOCK_PAUSE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(RAW / "baostock" / "constituents.csv", usecols=["month_end", "code"])
    with baostock_session():
        new = fetch_constituents()[["month_end", "code"]]
        fetch_index()
        fetch_industry(sorted(new["month_end"].unique()))
        both = pd.concat([new, old], ignore_index=True)
        both["month_end"] = pd.to_datetime(both["month_end"])
        old["month_end"] = pd.to_datetime(old["month_end"])
        # 只有2014-12至2017-11入选过的股票才需要补；其余股票的数据第一批已经齐全
        codes = sorted(new["code"].unique())
        print(f"要补的股票{len(codes)}只，其中第一批没有的{len(set(codes) - set(old['code']))}只", flush=True)
        fetch_daily(codes, load_stock_basic())
        spans = both[both["code"].isin(codes)].groupby("code")["month_end"].agg(["min", "max"])
        fetch_financials(spans, old.groupby("code")["month_end"].agg(["min", "max"]))
    print("全部完成", flush=True)


if __name__ == "__main__":
    main()
