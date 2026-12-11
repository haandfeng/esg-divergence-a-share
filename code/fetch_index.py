"""取中证800指数日线，作为策略的市场基准和全项目的交易日历。

- 中证800全收益指数（H00906）：成分股分红再投资，作为主要基准。来自中证指数公司官网，经AkShare接口。
  个股采用BaoStock涨跌幅复权收益；两种方法都处理权息影响，但并非严格相同的现金红利核算。
- 中证800价格指数（000906）：不含分红，每年比全收益指数少2%左右。来自BaoStock，
  它的交易日同时作为全项目的交易日历。

已存在的文件不会覆盖。
输出：data/raw/baostock/index_000906.parquet、data/raw/csindex/H00906.csv
运行：uv run python code/fetch_index.py
"""
import akshare as ak
import baostock as bs
import pandas as pd

from common import END_DATE, RAW, START_DATE, baostock_session, bs_query_retry


def check_index(df: pd.DataFrame):
    """中证800价格指数日线：只含sh.000906，日期不重复，从START_DATE后第一周覆盖到END_DATE前一周内。

    END_DATE可能是周末，最后一个交易日因此可以早于它几天。
    """
    if df.empty or (df["code"] != "sh.000906").any() or not df["date"].is_unique:
        return "没有数据、混入其他代码或日期重复"
    first, last = df["date"].min(), df["date"].max()
    week_after_start = (pd.Timestamp(START_DATE) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    week_before_end = (pd.Timestamp(END_DATE) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    if first > week_after_start or not week_before_end < last <= END_DATE:
        return f"数据为{first}至{last}，应从{START_DATE}后第一个交易日到{END_DATE}前最后一个交易日"
    return None


def main():
    price = RAW / "baostock" / "index_000906.parquet"
    if not price.exists():
        price.parent.mkdir(parents=True, exist_ok=True)
        with baostock_session():
            df = bs_query_retry(bs.query_history_k_data_plus, "sh.000906",
                                "date,code,close,preclose,pctChg",
                                start_date=START_DATE, end_date=END_DATE, frequency="d", check=check_index)
        df.to_parquet(price, index=False)
        print(f"中证800价格指数{len(df)}个交易日，已写入{price}")

    total = RAW / "csindex" / "H00906.csv"
    if not total.exists():
        total.parent.mkdir(parents=True, exist_ok=True)
        df = ak.stock_zh_index_hist_csindex(symbol="H00906", start_date=START_DATE.replace("-", ""),
                                            end_date=END_DATE.replace("-", ""))
        df.to_csv(total, index=False, encoding="utf-8-sig")
        print(f"中证800全收益指数{len(df)}行，已写入{total}")


if __name__ == "__main__":
    main()
