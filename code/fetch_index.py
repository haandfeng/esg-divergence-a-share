"""取中证800指数日线，作为策略的市场基准。

输出：data/raw/baostock/index_000906.parquet
运行：uv run python code/fetch_index.py
"""
import baostock as bs

from common import END_DATE, RAW, START_DATE, baostock_session, bs_query_retry


def main():
    out = RAW / "baostock" / "index_000906.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    with baostock_session():
        df = bs_query_retry(bs.query_history_k_data_plus, "sh.000906",
                            "date,code,close,preclose,pctChg",
                            start_date=START_DATE, end_date=END_DATE, frequency="d")
    df.to_parquet(out, index=False)
    print(f"中证800指数{len(df)}个交易日，已写入{out}")


if __name__ == "__main__":
    main()
