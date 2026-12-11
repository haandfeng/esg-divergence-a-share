"""把逐只股票的日线文件合并成一张带类型的长表，供计算因子和收益使用。

日线分两批取得（见fetch_prices.py）：daily/到2025-12-31，daily_ext_20260131/补到2026年1月末。
两批合在一起，同一股票同一天出现两次就报错。
加--long时再读往前补到2014年的日线（fetch_ext2014.py，data/raw/baostock_ext2014/daily/），供补充样本
（ADR 0014）使用，写到daily_long.parquet，daily.parquet不变。补取的日线有37只为空文件，它们2016年以后才上市。

BaoStock返回的字段都是字符串，停牌日的换手率是空字符串。这里统一转成数值：
- ret：BaoStock涨跌幅复权日收益率，等于pctChg除以100，保留原字段的缺失。
  当前缺失均在停牌记录中，计算净值时按0处理；半日停牌仍可能有成交和非零收益，不强制归零。
- turn：换手率（%），停牌日为缺失值。
- pe_ttm、pb_mrq：滚动市盈率、市净率。亏损或净资产为负时是负数，这里保持原值。

输出：data/processed/daily.parquet；加--long时为daily_long.parquet
运行：uv run python code/build_daily.py [--long]
"""
import argparse

import pandas as pd

from common import EXT2014, PROCESSED, RAW, to_ns, write_parquet

NUMERIC = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn",
           "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "tradestatus", "isST"]
RENAME = {"peTTM": "pe_ttm", "pbMRQ": "pb_mrq", "psTTM": "ps_ttm",
          "pcfNcfTTM": "pcf_ttm", "isST": "is_st"}


def load_one(path) -> pd.DataFrame | None:
    """读一只股票的原始日线，转成数值类型；文件里没有行情时返回None。"""
    raw = pd.read_parquet(path)
    if raw.empty:
        return None
    df = pd.DataFrame({"date": to_ns(raw["date"]),
                       "code": raw["code"].astype(str)})
    for col in NUMERIC:
        df[col] = pd.to_numeric(raw[col], errors="coerce")
    df = df.rename(columns=RENAME)
    df["ret"] = df.pop("pctChg") / 100
    df["tradestatus"] = df["tradestatus"].astype("int8")
    df["is_st"] = df["is_st"].astype("int8")
    return df


def daily_dirs(long: bool) -> list:
    dirs = [RAW / "baostock" / "daily", RAW / "baostock" / "daily_ext_20260131"]
    return dirs + [EXT2014 / "daily"] if long else dirs


def combine_daily(frames) -> pd.DataFrame:
    """把各批日线拼成一张表，跳过空的；同一股票同一天出现两次就报错。"""
    daily = pd.concat([f for f in frames if f is not None], ignore_index=True)
    daily = daily.sort_values(["code", "date"], ignore_index=True)
    dup = daily.duplicated(["code", "date"]).sum()
    if dup:
        raise ValueError(f"有{dup}行代码和日期重复")
    return daily


def main():
    parser = argparse.ArgumentParser(description="合并日线")
    parser.add_argument("--long", action="store_true", help="再读往前补到2014年的日线，写daily_long.parquet")
    args = parser.parse_args()
    paths = [p for d in daily_dirs(args.long) for p in sorted(d.glob("*.parquet"))]
    frames = [load_one(p) for p in paths]
    print(f"{len(paths)}个文件，其中{sum(f is None for f in frames)}个没有行情")
    daily = combine_daily(frames)

    traded = daily["tradestatus"] == 1
    print(f"{daily['code'].nunique()}只股票，{len(daily)}行，"
          f"{daily['date'].min():%Y-%m-%d}至{daily['date'].max():%Y-%m-%d}")
    print(f"停牌行占比{1 - traded.mean():.2%}；交易日收益率绝对值超过20%的行数"
          f"{(daily.loc[traded, 'ret'].abs() > 0.2).sum()}（多为新股上市首日）")

    out = PROCESSED / ("daily_long.parquet" if args.long else "daily.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(daily, out, index=False)
    print(f"已写入{out}")


if __name__ == "__main__":
    main()
