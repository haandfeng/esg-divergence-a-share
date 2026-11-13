"""取每个月末的证监会行业分类，用于剔除金融股、行业中性化和行业控制。

BaoStock可以按日期查询当时的行业分类，所以每个调仓日都能使用当时有效的分类，
不会把后来才变更的行业套用到过去。已退市的公司也在它退市前的名单里。

输出：data/raw/baostock/industry/<月末日期>.csv
运行：uv run python code/fetch_industry.py（全市场查询一次约1分钟，97个月末约1.5小时）
"""
import baostock as bs
import pandas as pd

from common import RAW, baostock_session, bs_query_retry, progress_tag

# 2017年末全市场约3500只股票，少于这个数说明数据不全
MIN_STOCKS = 3000


def check_industry(df):
    """全市场的行业分类：股票数不少于MIN_STOCKS只，代码不重复。"""
    if len(df) < MIN_STOCKS or not df["code"].is_unique:
        return f"只有{len(df)}行、{df['code'].nunique()}只不同股票，应不少于{MIN_STOCKS}只"
    return None


def main():
    constituents = pd.read_csv(RAW / "baostock" / "constituents.csv", usecols=["month_end"])
    month_ends = sorted(constituents["month_end"].unique())
    out_dir = RAW / "baostock" / "industry"
    out_dir.mkdir(parents=True, exist_ok=True)
    with baostock_session():
        for day in month_ends:
            out = out_dir / f"{day}.csv"
            if out.exists():
                continue
            df = bs_query_retry(bs.query_stock_industry, date=day, check=check_industry)
            df.to_csv(out, index=False, encoding="utf-8-sig")
            print(day, len(df), "只，分类更新日", df["updateDate"].iloc[0], progress_tag(), flush=True)


if __name__ == "__main__":
    main()
