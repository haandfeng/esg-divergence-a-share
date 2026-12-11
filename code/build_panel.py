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
7. 基准用中证800全收益指数；个股采用BaoStock涨跌幅复权收益，两者的现金红利核算并不完全相同。
   价格指数的收益也一并保留。
8. 写出结果后运行数据完整性检查（check_data.run_checks），不通过就报错。季度财报没下完时，
   加--skip-financials跳过财报覆盖率一项。

补充样本（--long，ADR 0014）：成分股、行业、指数再读往前补到2014年的数据（data/raw/baostock_ext2014/），
财报两处合并，日线读daily_long.parquet，输出文件名加_long，主样本的文件不变。合并规则：
- 成分股：补取的是2014-12至2017-11，第一批从2017-12起，同一月末不能两边都有。2015-12末BaoStock名单里的
  招商地产000024换成中证指数公司名单里的招商蛇口001979（换股吸收合并，见CODE_CHANGES）。
- 行业：2015-12-31的行业快照里只有招商地产000024，招商蛇口001979沿用它的行业（add_renamed_industry）。
- 指数：两段拼接，只留交易日，去掉全收益指数文件里2014-01-01、2016-01-01这类非交易日的行；日期重叠就报错。
- 财报：两处的原始表先拼在一起再计算指标，同比增长才能用到补取的上年同期；同一股票同一报告期两边都有时，
  取值相同保留一条，不同就报错。

输出：data/processed/monthly_panel.parquet、data/processed/benchmark_monthly.parquet；--long时文件名加_long
运行：uv run python code/build_panel.py [--long] [--skip-financials]（先运行build_daily.py，--long时先运行build_daily.py --long）
"""
import argparse

import pandas as pd

from check_data import run_checks
from common import EXT2014, PROCESSED, RAW, to_ns, write_parquet
from factors import REPORT_COLUMNS, month_end_calendar, parse_industry, report_asof, report_metrics, stock_monthly
from universe import fix_stale_constituents, review_effective_dates

FACTORS = ["ep", "bp", "roe", "rev_growth", "np_growth", "debt_ratio",
           "ln_mcap", "mom_12_1", "rev_1m", "vol_20d", "turn_20d"]

BASE = RAW / "baostock"
# 主样本只读第一批；补充样本先读第一批再读往前补的一批，输出文件名加后缀
SOURCES = {"main": {"dirs": [BASE], "suffix": ""},
           "long": {"dirs": [BASE, EXT2014], "suffix": "_long"}}
# BaoStock名单与中证指数公司名单的代码变化：(月末, BaoStock代码) -> (中证指数公司代码, 名称)。
# 招商蛇口换股吸收合并招商地产，2015-12-30招商地产终止上市、招商蛇口上市，iFinD F9名单2015-12末是001979
CODE_CHANGES = {("2015-12-31", "sz.000024"): ("sz.001979", "招商蛇口")}


def merge_constituents(ext: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """拼接补取和第一批的月末成分股名单，并按CODE_CHANGES改代码。同一月末两边都有就报错。"""
    both = set(ext["month_end"]) & set(main["month_end"])
    if both:
        raise ValueError(f"这些月末两批名单同时都有：{sorted(both)[:3]}")
    cons = pd.concat([ext, main], ignore_index=True)
    for (month, old), (new, name) in CODE_CHANGES.items():
        hit = (cons["month_end"] == month) & (cons["code"] == old)
        if hit.sum() != 1:
            raise ValueError(f"{month}的名单里应有一行{old}，实际{int(hit.sum())}行")
        cons.loc[hit, ["code", "code_name"]] = [new, name]
    return cons


def merge_index_levels(ext: pd.Series, main: pd.Series, trading_days) -> pd.Series:
    """拼接两段指数点位（以日期为索引），只留交易日。两段的交易日重叠就报错。"""
    days = to_ns(pd.Index(trading_days))
    ext, main = [s[s.index.isin(days)] for s in (ext, main)]
    if ext.index.isin(main.index).any():
        raise ValueError("两段指数的交易日重叠")
    return pd.concat([ext, main]).sort_index()


def concat_report_tables(frames) -> pd.DataFrame:
    """拼接两处的同一张财报原始表。同一股票同一报告期：取值都相同保留一条，有不同就报错。"""
    t = pd.concat(frames, ignore_index=True).drop_duplicates()
    dup = t.duplicated(["code", "statDate"], keep=False)
    if dup.any():
        raise ValueError(f"有{int(dup.sum())}行同一股票同一报告期两处取值不同")
    return t.reset_index(drop=True)


def load_reports(dirs) -> pd.DataFrame:
    """读各处的季度财报原始表，拼接后计算指标，见factors.report_metrics。"""
    tables = {}
    for table in ("profit", "balance"):
        files = [f for d in dirs for f in sorted((d / "financials" / table).glob("*.parquet"))]
        if not files:
            return pd.DataFrame(columns=REPORT_COLUMNS).astype(
                {"period_end": "datetime64[ns]", "avail_date": "datetime64[ns]"})
        tables[table] = concat_report_tables([pd.read_parquet(f) for f in files])
    return report_metrics(tables["profit"], tables["balance"])


def read_constituents(dirs) -> pd.DataFrame:
    frames = []
    for d in dirs:
        c = pd.read_csv(d / "constituents.csv", dtype=str)
        c["month_end"] = to_ns(c["month_end"])
        frames.append(c)
    return frames[0] if len(frames) == 1 else merge_constituents(frames[1], frames[0])


def read_price_index(dirs) -> pd.DataFrame:
    """中证800价格指数的原始日线（date、close为字符串），补充样本时两段拼接。"""
    frames = [pd.read_parquet(d / "index_000906.parquet") for d in dirs]
    idx = pd.concat(frames, ignore_index=True)
    if idx["date"].duplicated().any():
        raise ValueError("两段价格指数的日期重叠")
    return idx.sort_values("date", ignore_index=True)


def load_constituents(trading_days, dirs=(BASE,)) -> pd.DataFrame:
    cons = read_constituents(list(dirs))
    cons = fix_stale_constituents(cons, review_effective_dates(trading_days))
    replaced = cons.loc[cons["list_month_end"] != cons["month_end"], ["index_name", "month_end", "list_month_end"]]
    for row in replaced.drop_duplicates().itertuples(index=False):
        print(f"{row.index_name} {row.month_end:%Y-%m-%d}的名单没赶上定期调整，改用{row.list_month_end:%Y-%m-%d}的名单")
    cons = cons.rename(columns={"code_name": "name"})[["month_end", "code", "name", "index_name"]]
    dup = cons.duplicated(["month_end", "code"]).sum()
    if dup:
        raise ValueError(f"同一月末有{dup}只股票同时出现在沪深300和中证500名单中")
    return cons


def add_renamed_industry(snapshot: pd.DataFrame, day) -> pd.DataFrame:
    """CODE_CHANGES里的新代码在当月行业快照中没有时，沿用旧代码的行业（换股吸收合并，行业相同）。"""
    for (month, old), (new, _) in CODE_CHANGES.items():
        if pd.Timestamp(month) == pd.Timestamp(day) and new not in set(snapshot["code"]):
            src = snapshot[snapshot["code"] == old]
            snapshot = pd.concat([snapshot, src.assign(code=new)], ignore_index=True)
    return snapshot


def load_industry(month_ends, dirs=(BASE,)) -> pd.DataFrame:
    frames, missing = [], []
    for day in month_ends:
        found = [d / "industry" / f"{day:%Y-%m-%d}.csv" for d in dirs]
        found = [p for p in found if p.exists()]
        if len(found) > 1:
            raise ValueError(f"{day:%Y-%m-%d}的行业快照两处都有")
        path = found[0] if found else None
        if path is None:
            missing.append(f"{day:%Y-%m-%d}")
            continue
        df = pd.read_csv(path, dtype=str, usecols=["code", "industry"])
        df = add_renamed_industry(df, day)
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


def read_total_return(path) -> pd.Series:
    total = pd.read_csv(path, usecols=["日期", "收盘"])
    return pd.Series(total["收盘"].to_numpy(), index=to_ns(total["日期"].to_numpy()))


def benchmark_monthly(calendar: pd.DatetimeIndex, price: pd.DataFrame, long: bool = False) -> pd.DataFrame:
    """中证800全收益指数和价格指数在每个月末之后一个月的收益。price为价格指数原始日线。"""
    total = read_total_return(RAW / "csindex" / "H00906.csv")
    if long:
        total = merge_index_levels(read_total_return(EXT2014 / "H00906.csv"), total, price["date"])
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
    parser.add_argument("--long", action="store_true", help="补充样本：再读往前补到2014年的数据，输出文件名加_long")
    args = parser.parse_args()
    src = SOURCES["long" if args.long else "main"]
    dirs, suffix = src["dirs"], src["suffix"]

    daily = pd.read_parquet(PROCESSED / f"daily{suffix}.parquet")
    index = read_price_index(dirs)
    calendar = month_end_calendar(index["date"])
    cons = load_constituents(index["date"], dirs)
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

    reports = load_reports(dirs)
    reports = reports[reports["code"].isin(codes)]
    print(f"季度财务数据覆盖{reports['code'].nunique()}/{len(codes)}只成分股")
    panel = panel.merge(report_asof(panel, reports), on=["month_end", "code"], how="left")

    panel = panel.merge(load_industry(sorted(cons["month_end"].unique()), dirs),
                        on=["month_end", "code"], how="left")
    panel["is_financial"] = panel["ind_letter"] == "J"

    for col in ["traded", "is_st", "limit_up", "limit_down"]:
        panel[col] = panel[col].astype("boolean").fillna(False).astype(bool)
    panel["sample"] = ~panel["is_financial"] & ~panel["is_st"] & panel["traded"]
    panel["has_label"] = panel["ret_next"].notna()
    panel["can_buy"] = panel["sample"] & ~panel["limit_up"]

    out = PROCESSED / f"monthly_panel{suffix}.parquet"
    write_parquet(panel, out, index=False)
    bench = benchmark_monthly(calendar, index, long=args.long)
    bench = bench[bench["month_end"].isin(cons["month_end"])]
    write_parquet(bench, PROCESSED / f"benchmark_monthly{suffix}.parquet", index=False)

    summarize(panel, bench)
    print(f"已写入{out}")
    run_checks(panel, bench, skip_financials=args.skip_financials, extra_dirs=dirs[1:])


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
