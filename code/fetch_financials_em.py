"""按报告期批量取全市场的业绩报表和资产负债表（东方财富数据，经AkShare接口）。

用途：
- 业绩报表：营业总收入和净利润的同比增长率，用于成长因子。
- 资产负债表：资产负债率，用于杠杆因子；"公告日期"用来判断这一期财报何时公布。

时点对齐：同一期的业绩报表和资产负债表出自同一份定期报告，所以用资产负债表的"公告日期"
作为这期财报的公布日。业绩报表自带的"最新公告日期"大多是后来更正或补充的日期，
不代表首次公布时间，不用于对齐。缺公告日期的按法定披露截止日处理，这一步放在因子构造脚本里。

每个报告期存一个文件，已存在的跳过。
输出：data/raw/eastmoney/yjbb_<报告期>.csv（业绩报表）、zcfz_<报告期>.csv（资产负债表）
运行：uv run python code/fetch_financials_em.py
"""
import akshare as ak
import pandas as pd

from common import RAW

# 多取2015年年报，供2016年的因子计算使用
FIRST_PERIOD = "2015-12-31"
LAST_PERIOD = "2025-09-30"
TABLES = [("yjbb", ak.stock_yjbb_em), ("zcfz", ak.stock_zcfz_em)]


def main():
    out_dir = RAW / "eastmoney"
    out_dir.mkdir(parents=True, exist_ok=True)
    periods = pd.date_range(FIRST_PERIOD, LAST_PERIOD, freq="QE").strftime("%Y%m%d")
    for period in periods:
        for name, fetch in TABLES:
            out = out_dir / f"{name}_{period}.csv"
            if out.exists():
                continue
            df = fetch(date=period)
            df.to_csv(out, index=False, encoding="utf-8-sig")
            print(name, period, len(df), "行", flush=True)


if __name__ == "__main__":
    main()
