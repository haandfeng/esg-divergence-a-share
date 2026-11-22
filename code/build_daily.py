"""把逐只股票的日线文件合并成一张带类型的长表，供计算因子和收益使用。

日线分两批取得（见fetch_prices.py）：daily/到2025-12-31，daily_ext_20260131/补到2026年1月末。
两批合在一起，同一股票同一天出现两次就报错。

BaoStock返回的字段都是字符串，停牌日的换手率是空字符串。这里统一转成数值：
- ret：日收益率，等于涨跌幅除以100。停牌日为0。
- turn：换手率（%），停牌日为缺失值。
- pe_ttm、pb_mrq：滚动市盈率、市净率。亏损或净资产为负时是负数，这里保持原值。

输出：data/processed/daily.parquet
运行：uv run python code/build_daily.py
"""
import pandas as pd

from common import PROCESSED, RAW, to_ns, write_parquet

NUMERIC = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn",
           "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "tradestatus", "isST"]
RENAME = {"peTTM": "pe_ttm", "pbMRQ": "pb_mrq", "psTTM": "ps_ttm",
          "pcfNcfTTM": "pcf_ttm", "isST": "is_st"}


def load_one(path) -> pd.DataFrame:
    """读一只股票的原始日线，转成数值类型。"""
    raw = pd.read_parquet(path)
    df = pd.DataFrame({"date": to_ns(raw["date"]),
                       "code": raw["code"].astype(str)})
    for col in NUMERIC:
        df[col] = pd.to_numeric(raw[col], errors="coerce")
    df = df.rename(columns=RENAME)
    df["ret"] = df.pop("pctChg") / 100
    df["tradestatus"] = df["tradestatus"].astype("int8")
    df["is_st"] = df["is_st"].astype("int8")
    return df


def main():
    paths = sorted((RAW / "baostock" / "daily").glob("*.parquet")) + \
        sorted((RAW / "baostock" / "daily_ext_20260131").glob("*.parquet"))
    daily = pd.concat([load_one(p) for p in paths], ignore_index=True)
    daily = daily.sort_values(["code", "date"], ignore_index=True)

    dup = daily.duplicated(["code", "date"]).sum()
    if dup:
        raise ValueError(f"有{dup}行代码和日期重复")
    traded = daily["tradestatus"] == 1
    print(f"{daily['code'].nunique()}只股票，{len(daily)}行，"
          f"{daily['date'].min():%Y-%m-%d}至{daily['date'].max():%Y-%m-%d}")
    print(f"停牌行占比{1 - traded.mean():.2%}；交易日收益率绝对值超过20%的行数"
          f"{(daily.loc[traded, 'ret'].abs() > 0.2).sum()}（多为新股上市首日）")

    out = PROCESSED / "daily.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(daily, out, index=False)
    print(f"已写入{out}")


if __name__ == "__main__":
    main()
