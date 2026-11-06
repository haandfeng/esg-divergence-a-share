"""生成月度面板：每个月末每只中证800成分股一行，含11个传统因子、下月收益、行业和交易状态。

步骤：
1. 由中证800指数的交易日得到月末日历，从2016年起，留出动量等因子回看所需的历史。
2. 对每只股票计算价格类和估值类因子、下月收益和月末交易状态（factors.stock_monthly）。
3. 取公告日早于月末的最近一期财报指标（factors.report_asof）。
4. 合并当月的证监会行业分类，标记金融业。
5. 只保留当月的中证800历史成分，并标记研究样本：剔除金融股、ST股和月末停牌的股票。
   样本只用调仓日当时可知的条件；下月收益是否存在另记在has_label里，不能拿未来信息筛选样本。
   can_buy另外剔除月末涨停、按收盘价买不进的股票，供回测建仓时使用。

输出：data/processed/monthly_panel.parquet、data/processed/benchmark_monthly.parquet
运行：uv run python code/build_panel.py（先运行build_daily.py）
"""
import pandas as pd

from common import PROCESSED, RAW
from factors import load_reports, month_end_calendar, parse_industry, report_asof, stock_monthly

FACTORS = ["ep", "bp", "roe", "rev_growth", "np_growth", "debt_ratio",
           "ln_mcap", "mom_12_1", "rev_1m", "vol_20d", "turn_20d"]


def load_constituents() -> pd.DataFrame:
    cons = pd.read_csv(RAW / "baostock" / "constituents.csv", dtype=str)
    cons["month_end"] = pd.to_datetime(cons["month_end"]).astype("datetime64[ns]")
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
    industry["month_end"] = industry["month_end"].astype("datetime64[ns]")
    return pd.concat([industry[["month_end", "code"]], parse_industry(industry["industry"])], axis=1)


def benchmark_monthly(index: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """中证800指数在每个月末之后一个月的收益。"""
    idx = index.assign(date=pd.to_datetime(index["date"]).astype("datetime64[ns]"),
                       ret=pd.to_numeric(index["pctChg"]) / 100).set_index("date")
    wealth = (1 + idx["ret"]).cumprod().reindex(calendar, method="ffill")
    return pd.DataFrame({"month_end": calendar, "bench_ret_next": (wealth.shift(-1) / wealth - 1).to_numpy()})


def main():
    daily = pd.read_parquet(PROCESSED / "daily.parquet")
    index = pd.read_parquet(RAW / "baostock" / "index_000906.parquet")
    calendar = month_end_calendar(index["date"])
    cons = load_constituents()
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

    reports = load_reports(RAW / "eastmoney")
    reports = reports[reports["code"].isin(codes)]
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
    panel.to_parquet(out, index=False)
    bench = benchmark_monthly(index, calendar)
    bench = bench[bench["month_end"].isin(cons["month_end"])]
    bench.to_parquet(PROCESSED / "benchmark_monthly.parquet", index=False)

    summarize(panel, bench)
    print(f"已写入{out}")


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
    merged = bench.set_index("month_end").join(ew.rename("ew"))
    print("\n样本等权与中证800指数的下月收益（年均月收益）：")
    print(merged.groupby(merged.index.year).mean().round(4).to_string())
    print("等权与指数月收益的相关系数：", round(merged.corr().iloc[0, 1], 3))


if __name__ == "__main__":
    main()
