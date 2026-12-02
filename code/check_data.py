"""检查原始数据和月度面板是否完整，有一项不通过就报错，并列出出问题的股票或月份。

检查五项：
1. 每个日行情文件只含文件名对应的那一只股票，并覆盖到样本最后一个交易日或退市日。
   BaoStock翻页失败时，数据会被悄悄截断，截断的文件末尾日期会早于应有的日期。
2. 每个月末的成分股在799至800只之间。
3. 每个成分股月份都有行业。
4. 季度财报：每只成分股都有利润表和资产负债表两个文件；已退市和仍上市股票的财报覆盖率相差不超过10个百分点。
   东方财富的批量财报漏掉了后来退市的公司，这一项用来防止同样的问题。
5. 基准用的是中证800全收益指数，它的收益应高于价格指数，差额来自分红。

build_panel.py最后自动调用run_checks；也可以单独对已生成的面板运行。
季度财报没下完时第4项必然不通过，可以加--skip-financials显式跳过，跳过时会打印提醒；默认不跳过。

运行：uv run python code/check_data.py [--skip-financials]
"""
import argparse

import pandas as pd
import pyarrow.parquet as pq

from common import END_DATE, PROCESSED, RAW, to_ns

DAILY_DIR = RAW / "baostock" / "daily"
EXT_DIR = RAW / "baostock" / "daily_ext_20260131"  # 第二批日线，补到2026年1月末，见fetch_prices.py
FIN_DIR = RAW / "baostock" / "financials"
# 退市股票的最后一行行情与退市日期最多差1天，留出几天余量
END_TOLERANCE_DAYS = 5
MAX_COVERAGE_GAP = 0.10
SHOW = 10


class DataCheckError(RuntimeError):
    """数据完整性检查不通过。"""


def _examples(items) -> str:
    items = list(items)
    more = f"……共{len(items)}个" if len(items) > SHOW else ""
    return "、".join(str(x) for x in items[:SHOW]) + more


def daily_file_problems(files: pd.DataFrame, out_dates: pd.Series, last_trading_day) -> list[str]:
    """files：每个日行情文件一行，含file（文件名里的代码）、codes（文件里出现的代码集合）、last（最后日期）。

    out_dates：以代码为索引的退市日期，没有退市的为缺失。退市日期晚于样本最后交易日的，按仍上市处理。
    """
    problems = []
    mixed = files[[c != {f} for f, c in zip(files["file"], files["codes"])]]
    if len(mixed):
        problems.append(f"日行情文件含有别的股票或为空：{_examples(mixed['file'])}")
    last_day = pd.Timestamp(last_trading_day)
    out = to_ns(files["file"].map(out_dates))
    expected = out.where(out.notna() & (out < last_day), last_day)
    short = files[to_ns(files["last"]) < expected - pd.Timedelta(days=END_TOLERANCE_DAYS)]
    if len(short):
        detail = [f"{r.file}止于{pd.Timestamp(r.last):%Y-%m-%d}" for r in short.itertuples()]
        problems.append(f"日行情没有覆盖到最后交易日或退市日：{_examples(detail)}")
    return problems


def constituent_count_problems(panel: pd.DataFrame, low: int = 799, high: int = 800) -> list[str]:
    counts = panel.groupby("month_end").size()
    bad = counts[(counts < low) | (counts > high)]
    if len(bad):
        return [f"成分股数量不在{low}至{high}只之间：{_examples(f'{m:%Y-%m-%d}有{n}只' for m, n in bad.items())}"]
    return []


def industry_problems(panel: pd.DataFrame) -> list[str]:
    miss = panel[panel["industry"].isna()]
    if len(miss):
        return [f"成分股月份缺行业：{_examples(f'{r.month_end:%Y-%m-%d} {r.code}' for r in miss.itertuples())}"]
    return []


def financial_problems(panel: pd.DataFrame, fin_codes: dict[str, set], out_dates: pd.Series,
                       end_date=END_DATE, max_gap: float = MAX_COVERAGE_GAP) -> list[str]:
    """fin_codes：报表名到已取得文件的代码集合。覆盖率是有已公布财报的成分股月份所占比例。"""
    problems = []
    codes = set(panel["code"])
    for table, got in fin_codes.items():
        missing = sorted(codes - got)
        if missing:
            problems.append(f"{len(missing)}只成分股没有{table}文件：{_examples(missing)}")
    out = to_ns(panel["code"].map(out_dates))
    delisted = out.notna() & (out <= pd.Timestamp(end_date))
    covered = panel["report_period"].notna()
    if delisted.any() and (~delisted).any():
        c_out, c_in = covered[delisted].mean(), covered[~delisted].mean()
        if abs(c_in - c_out) > max_gap:
            problems.append(f"财报覆盖率：已退市股票{c_out:.1%}，仍上市股票{c_in:.1%}，"
                            f"相差超过{max_gap:.0%}")
    return problems


def benchmark_problems(bench: pd.DataFrame, total_raw: pd.DataFrame) -> list[str]:
    """bench：含bench_ret_next和bench_price_ret_next；total_raw：中证指数公司的全收益指数原始文件。"""
    problems = []
    codes = set(total_raw["指数代码"].astype(str))
    names = set(total_raw["指数中文全称"].astype(str))
    if codes != {"H00906"} or not all("全收益" in n for n in names):
        problems.append(f"基准原始文件不是中证800全收益指数：指数代码{sorted(codes)}，名称{sorted(names)}")
    diff = (bench["bench_ret_next"] - bench["bench_price_ret_next"]).mean()
    if not diff > 0:
        problems.append(f"基准收益没有高于价格指数（月均差{diff:.5f}），可能用成了价格指数")
    return problems


def load_daily_summary(dirs=(DAILY_DIR, EXT_DIR)) -> pd.DataFrame:
    """每只股票一行：各批日线文件里出现的代码和最后日期，各批合起来算。"""
    rows = []
    for path in [p for d in dirs for p in sorted(d.glob("*.parquet"))]:
        t = pq.read_table(path, columns=["code", "date"]).to_pandas()
        rows.append({"file": path.stem, "codes": set(t["code"].astype(str)),
                     "last": t["date"].max() if len(t) else pd.NaT})
    rows = pd.DataFrame(rows)
    return rows.groupby("file", as_index=False).agg(codes=("codes", lambda s: set().union(*s)),
                                                     last=("last", "max"))


def run_checks(panel: pd.DataFrame, bench: pd.DataFrame, skip_financials: bool = False, extra_dirs=()):
    """依次运行五项检查；有问题时抛出DataCheckError，信息里列出全部问题。

    extra_dirs：另外的原始数据目录（补充样本为data/raw/baostock_ext2014/），其中的daily/和financials/与第一批合起来检查。
    """
    basic = pd.read_csv(RAW / "baostock" / "stock_basic.csv", dtype=str)
    out_dates = basic.set_index("code")["outDate"].replace("", pd.NA)
    index = pd.read_parquet(RAW / "baostock" / "index_000906.parquet", columns=["date"])
    last_trading_day = to_ns(index["date"]).max()
    total_raw = pd.read_csv(RAW / "csindex" / "H00906.csv", usecols=["指数代码", "指数中文全称"],
                            encoding="utf-8-sig", dtype=str)

    daily_dirs = [DAILY_DIR, EXT_DIR] + [d / "daily" for d in extra_dirs]
    problems = daily_file_problems(load_daily_summary(daily_dirs), out_dates, last_trading_day)
    problems += constituent_count_problems(panel)
    problems += industry_problems(panel)
    if skip_financials:
        print("提醒：跳过了季度财报覆盖率检查。财报下载完成后，去掉--skip-financials重新运行。")
    else:
        fin_dirs = [FIN_DIR] + [d / "financials" for d in extra_dirs]
        fin_codes = {name: {p.stem for d in fin_dirs for p in (d / table).glob("*.parquet")}
                     for table, name in [("profit", "利润表"), ("balance", "资产负债表")]}
        problems += financial_problems(panel, fin_codes, out_dates)
    problems += benchmark_problems(bench, total_raw)

    if problems:
        raise DataCheckError("数据完整性检查不通过：\n" + "\n".join(f"- {p}" for p in problems))
    print("数据完整性检查通过" + ("（未检查季度财报）" if skip_financials else ""))


def main():
    parser = argparse.ArgumentParser(description="检查原始数据和月度面板的完整性")
    parser.add_argument("--skip-financials", action="store_true", help="季度财报没下完时跳过财报覆盖率检查")
    args = parser.parse_args()
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet")
    run_checks(panel, bench, skip_financials=args.skip_financials)


if __name__ == "__main__":
    main()
