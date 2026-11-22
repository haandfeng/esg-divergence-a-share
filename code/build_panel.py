"""生成月度面板：每个月末每只中证800成分股一行，含11个传统因子、下月收益、建仓后第1至6个月的单月收益
和三个月累计收益、行业和交易状态。

步骤：
1. 由中证800指数的交易日得到月末日历，从2016年起，留出动量等因子回看所需的历史。
2. 读取月末成分股名单，把没赶上定期调整的名单换成调整后的名单（universe.fix_stale_constituents）。
3. 对每只股票计算价格类和估值类因子、下月收益、建仓后各月收益和月末交易状态（factors.stock_monthly）。
4. 取公告日早于月末的最近一期财报指标，数据来自BaoStock季度财务数据（factors.report_asof）。
5. 合并当月的证监会行业分类，标记金融业。
6. 标记研究样本：剔除金融股、ST股和月末停牌的股票。样本只用调仓日当时可知的条件；
   下月收益是否存在另记在has_label里，不能拿未来信息筛选样本。
   can_buy另外剔除月末涨停、按收盘价买不进的股票，供回测建仓时使用。
7. 基准用中证800全收益指数，和个股收益一样包含分红；价格指数的收益也一并保留。
8. 写出结果后运行数据完整性检查（check_data.run_checks），不通过就报错。季度财报没下完时，
   加--skip-financials跳过财报覆盖率一项。

输出：data/processed/monthly_panel.parquet、data/processed/benchmark_monthly.parquet
运行：uv run python code/build_panel.py [--skip-financials]（先运行build_daily.py）
"""
import argparse

import pandas as pd

from check_data import run_checks
from common import PROCESSED, RAW, to_ns, write_parquet
from factors import load_reports, month_end_calendar, parse_industry, report_asof, stock_monthly
from universe import fix_stale_constituents, review_effective_dates

FACTORS = ["ep", "bp", "roe", "rev_growth", "np_growth", "debt_ratio",
           "ln_mcap", "mom_12_1", "rev_1m", "vol_20d", "turn_20d"]


def load_constituents(trading_days) -> pd.DataFrame:
    cons = pd.read_csv(RAW / "baostock" / "constituents.csv", dtype=str)
    cons["month_end"] = to_ns(cons["month_end"])
    cons = fix_stale_constituents(cons, review_effective_dates(trading_days))
    replaced = cons.loc[cons["list_month_end"] != cons["month_end"], ["index_name", "month_end", "list_month_end"]]
    for row in replaced.drop_duplicates().itertuples(index=False):
        print(f"{row.index_name} {row.month_end:%Y-%m-%d}的名单没赶上定期调整，改用{row.list_month_end:%Y-%m-%d}的名单")
    cons = cons.rename(columns={"code_name": "name"})[["month_end", "code", "name", "index_name"]]
    dup = cons.duplicated(["month_end", "code"]).sum()
    if dup:
        raise ValueError(f"同一月末有{dup}只股票同时出现在沪深300和中证500名单中")
    return cons


def load_industry(month_ends) -> pd.DataFrame:
    frames, missing = [], []
    for day in month_ends:
        path = RAW / "baostock" / "industry" / f"{day:%Y-%m-%d}.csv"
        if not path.exists():
            missing.append(f"{day:%Y-%m-%d}")
            continue
        df = pd.read_csv(path, dtype=str, usecols=["code", "industry"])
        df["month_end"] = day
        frames.append(df)
    if missing:
        print(f"警告：{len(missing)}个月末没有行业快照，这些月份的行业为缺失：{missing[:3]}…")
    if not frames:
        return pd.DataFrame({"month_end": pd.Series(dtype="datetime64[ns]"), "code": pd.Series(dtype=str),
                             "ind_letter": pd.Series(dtype=str), "industry": pd.Series(dtype=str)})
    industry = pd.concat(frames, ignore_index=True)
    industry["month_end"] = to_ns(industry["month_end"])
    return pd.concat([industry[["month_end", "code"]], parse_industry(industry["industry"])], axis=1)


def benchmark_monthly(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """中证800全收益指数和价格指数在每个月末之后一个月的收益。"""
    total = pd.read_csv(RAW / "csindex" / "H00906.csv", usecols=["日期", "收盘"])
    total = pd.Series(total["收盘"].to_numpy(), index=to_ns(total["日期"].to_numpy()))
    price = pd.read_parquet(RAW / "baostock" / "index_000906.parquet")
    price = pd.Series(pd.to_numeric(price["close"]).to_numpy(),
                      index=to_ns(price["date"].to_numpy()))
    out = pd.DataFrame({"month_end": calendar})
    for name, series in [("bench_ret_next", total), ("bench_price_ret_next", price)]:
        level = series.sort_index().reindex(calendar, method="ffill")
        out[name] = (level.shift(-1) / level - 1).to_numpy()
    return out


def main():
    parser = argparse.ArgumentParser(description="生成月度面板")
    parser.add_argument("--skip-financials", action="store_true", help="季度财报没下完时跳过财报覆盖率检查")
    args = parser.parse_args()

    daily = pd.read_parquet(PROCESSED / "daily.parquet")
    index = pd.read_parquet(RAW / "baostock" / "index_000906.parquet")
    calendar = month_end_calendar(index["date"])
    cons = load_constituents(index["date"])
    missing = set(cons["month_end"]) - set(calendar)
    if missing:
        raise ValueError(f"成分股月末不在指数交易日历中：{sorted(missing)[:5]}")

    codes = set(cons["code"])
    parts = []
    for code, g in daily[daily["code"].isin(codes)].groupby("code", sort=False):
        monthly = stock_monthly(g, calendar)
        monthly["code"] = code
        parts.append(monthly.reset_index())
    panel = cons.merge(pd.concat(parts, ignore_index=True), on=["month_end", "code"], how="left")

    reports = load_reports(RAW / "baostock" / "financials")
    reports = reports[reports["code"].isin(codes)]
    print(f"季度财务数据覆盖{reports['code'].nunique()}/{len(codes)}只成分股")
    panel = panel.merge(report_asof(panel, reports), on=["month_end", "code"], how="left")

    panel = panel.merge(load_industry(sorted(cons["month_end"].unique())),
                        on=["month_end", "code"], how="left")
    panel["is_financial"] = panel["ind_letter"] == "J"

    for col in ["traded", "is_st", "limit_up", "limit_down"]:
        panel[col] = panel[col].astype("boolean").fillna(False).astype(bool)
    panel["sample"] = ~panel["is_financial"] & ~panel["is_st"] & panel["traded"]
    panel["has_label"] = panel["ret_next"].notna()
    panel["can_buy"] = panel["sample"] & ~panel["limit_up"]

    out = PROCESSED / "monthly_panel.parquet"
    write_parquet(panel, out, index=False)
    bench = benchmark_monthly(calendar)
    bench = bench[bench["month_end"].isin(cons["month_end"])]
    write_parquet(bench, PROCESSED / "benchmark_monthly.parquet", index=False)

    summarize(panel, bench)
    print(f"已写入{out}")
    run_checks(panel, bench, skip_financials=args.skip_financials)


def summarize(panel: pd.DataFrame, bench: pd.DataFrame):
    """按年份打印样本量、缺失率和收益，便于核对。"""
    panel = panel.assign(year=panel["month_end"].dt.year)
    s = panel[panel["sample"]]
    by_year = pd.DataFrame({
        "成分股行数": panel.groupby("year").size(),
        "金融": panel.groupby("year")["is_financial"].sum(),
        "ST": panel.groupby("year")["is_st"].sum(),
        "月末停牌": panel.groupby("year")["traded"].apply(lambda x: (~x).sum()),
        "缺行业": panel.groupby("year")["industry"].apply(lambda x: x.isna().sum()),
        "样本行数": s.groupby("year").size(),
        "月末涨停": s.groupby("year")["limit_up"].sum(),
    })
    print(by_year.to_string())
    print("\n样本内各因子缺失率：")
    print(s.groupby("year")[FACTORS].apply(lambda x: x.isna().mean()).round(3).to_string())
    ew = s.groupby("month_end")["ret_next"].mean()
    merged = bench.set_index("month_end").join(ew.rename("样本等权"))
    print("\n下月收益的年内月均值（全收益基准、价格指数、样本等权）：")
    print(merged.groupby(merged.index.year).mean().round(4).to_string())
    print("样本等权与全收益基准月收益的相关系数：", round(merged[["bench_ret_next", "样本等权"]].corr().iloc[0, 1], 3))


if __name__ == "__main__":
    main()
