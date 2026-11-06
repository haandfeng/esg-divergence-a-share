"""计算月度因子、下月收益和交易状态的函数，供build_panel.py调用，也便于单元测试。

时点约定：调仓日t是每月最后一个交易日，在t收盘时形成信号并按收盘价调仓，持有到下一个月末。
- 价格类信息（收益、波动率、换手率、市值）可以用到t当天的收盘数据。
- 财报类信息只用t之前已经公布的：估值比率取t的前一个交易日；财报指标取公告日早于t的最近一期。
  不少公司在收盘后发布财报，而4月30日、8月31日、10月31日这些法定披露截止日本身就是月末，
  如果用t当天的估值比率或t当天公告的财报，就会用到收盘时还没公开的信息。
"""
import re

import numpy as np
import pandas as pd

# 一季报、半年报、三季报的法定披露截止日（月、日）
REPORT_DEADLINES = {3: (4, 30), 6: (8, 31), 9: (10, 31)}
# 创业板注册制改革后涨跌幅限制放宽到20%的首个交易日
CHINEXT_REFORM = pd.Timestamp("2020-08-24")


def month_end_calendar(trading_days) -> pd.DatetimeIndex:
    """由交易日序列得到每个月的最后一个交易日。"""
    days = pd.Series(pd.to_datetime(trading_days)).drop_duplicates().sort_values()
    return pd.DatetimeIndex(days.groupby(days.dt.to_period("M")).max().to_numpy()).astype("datetime64[ns]")


def limit_ratio(codes: pd.Series, dates: pd.Series, is_st: pd.Series) -> pd.Series:
    """每行对应的涨跌幅限制比例。

    主板10%，主板ST股5%；科创板20%；创业板2020-08-24起20%，之前与主板相同。
    新股上市初期不设涨跌幅的情形不在这里处理，中证800成分股很少在上市初期进入样本。
    """
    num = codes.str.split(".").str[1]
    ratio = pd.Series(np.where(is_st.astype(bool), 0.05, 0.10), index=codes.index)
    ratio[num.str.startswith("688")] = 0.20
    chinext = num.str.startswith(("300", "301")) & (pd.to_datetime(dates) >= CHINEXT_REFORM)
    ratio[chinext] = 0.20
    return ratio


def round_price(x: pd.Series) -> pd.Series:
    """按交易所规则四舍五入到0.01元。加一个极小量，避免浮点误差把x.xx5舍掉。"""
    return np.floor(x * 100 + 0.5 + 1e-9) / 100


def stock_monthly(daily: pd.DataFrame, month_ends: pd.DatetimeIndex) -> pd.DataFrame:
    """计算一只股票在每个月末的因子、下月收益和交易状态。

    daily：这只股票的日线，含date、code、close、preclose、volume、turn、tradestatus、ret、
    pe_ttm、pb_mrq、is_st列。month_ends：全市场的月末交易日，要覆盖回看所需的历史。
    返回以月末日期为索引的DataFrame，只包含这只股票已有数据且尚未退市的月份。
    """
    d = daily.sort_values("date").set_index("date")
    first_day, last_day = d.index[0], d.index[-1]

    # 累计净值：停牌日收益为0；还没上市的月末取值为缺失
    wealth = (1 + d["ret"].fillna(0)).cumprod().reindex(month_ends, method="ffill")
    wealth[month_ends < first_day] = np.nan

    out = pd.DataFrame(index=month_ends)
    out.index.name = "month_end"
    out["rev_1m"] = wealth / wealth.shift(1) - 1
    out["mom_12_1"] = wealth.shift(1) / wealth.shift(12) - 1
    out["ret_next"] = wealth.shift(-1) / wealth - 1

    # 波动率和换手率只用正常交易的日子，至少要有15天
    trading = d[d["tradestatus"] == 1]
    out["vol_20d"] = trading["ret"].rolling(20, min_periods=15).std().reindex(month_ends, method="ffill")
    out["turn_20d"] = trading["turn"].rolling(20, min_periods=15).mean().reindex(month_ends, method="ffill")

    # 流通市值 = 收盘价 × 流通股数；流通股数由成交量除以换手率倒推
    valid = trading[(trading["turn"] > 0) & (trading["volume"] > 0)]
    float_shares = (valid["volume"] / (valid["turn"] / 100)).reindex(month_ends, method="ffill")
    close = d["close"].reindex(month_ends, method="ffill")
    out["ln_mcap"] = np.log(close * float_shares)

    # 估值比率取前一个交易日：shift(1)后，日期t这一行放的是前一交易日的数值
    prev = d[["pe_ttm", "pb_mrq"]].shift(1).reindex(month_ends, method="ffill")
    pe, pb = prev["pe_ttm"], prev["pb_mrq"]
    out["ep"] = (1 / pe).where(pe != 0)
    out["bp"] = (1 / pb).where(pb > 0)
    out["roe"] = (pb / pe).where((pe != 0) & (pb > 0))

    # t当天的交易状态；当天没有行情的视为不可交易
    today = d.reindex(month_ends)
    out["traded"] = today["tradestatus"] == 1
    out["is_st"] = today["is_st"] == 1
    ratio = limit_ratio(pd.Series(d["code"].iloc[0], index=month_ends),
                        pd.Series(month_ends, index=month_ends), out["is_st"])
    up = round_price(today["preclose"] * (1 + ratio))
    down = round_price(today["preclose"] * (1 - ratio))
    out["limit_up"] = out["traded"] & (today["close"] >= up - 1e-6)
    out["limit_down"] = out["traded"] & (today["close"] <= down + 1e-6)
    out["listed_days"] = (month_ends - first_day).days

    return out[(month_ends >= first_day) & (month_ends <= last_day)]


def to_bs_code(num: pd.Series) -> pd.Series:
    """把6位数字代码转成BaoStock格式：6开头为sh.，0和3开头为sz.，其他（B股、北交所等）为缺失。"""
    num = num.astype(str).str.zfill(6)
    sz = ("sz." + num).where(num.str.startswith(("0", "3")))
    return ("sh." + num).where(num.str.startswith("6"), sz)


def load_reports(raw_dir) -> pd.DataFrame:
    """读取一季报、半年报、三季报的成长和杠杆指标，并确定每条记录的可得日。

    年报一期不用：东方财富给的是下一年年报里的重述数，公告日期比原始公布晚一年多。
    一季报和年报的法定截止日相同（4月30日），跳过年报只会让每年1至4月的成长指标晚几个月更新。
    可得日取同期资产负债表的"公告日期"；没有的按法定披露截止日。
    """
    frames = []
    for path in sorted(raw_dir.glob("yjbb_*.csv")):
        period = pd.Timestamp(path.stem.split("_")[1])
        if period.month not in REPORT_DEADLINES:
            continue
        yjbb = pd.read_csv(path, dtype={"股票代码": str},
                           usecols=["股票代码", "营业总收入-同比增长", "净利润-同比增长"])
        zcfz = pd.read_csv(raw_dir / f"zcfz_{period:%Y%m%d}.csv", dtype={"股票代码": str},
                           usecols=["股票代码", "资产负债率", "公告日期"])
        merged = yjbb.merge(zcfz, on="股票代码", how="outer")
        month, day = REPORT_DEADLINES[period.month]
        deadline = pd.Timestamp(period.year, month, day)
        announced = pd.to_datetime(merged["公告日期"], errors="coerce")
        # 公告日期不应早于报告期结束；个别异常值按报告期次日处理，缺失的留给下面按截止日补
        announced = announced.where(announced.isna() | (announced > period),
                                    period + pd.Timedelta(days=1))
        frames.append(pd.DataFrame({
            "code": to_bs_code(merged["股票代码"]),
            "period_end": period,
            "avail_date": announced.fillna(deadline),
            "rev_growth": pd.to_numeric(merged["营业总收入-同比增长"], errors="coerce"),
            "np_growth": pd.to_numeric(merged["净利润-同比增长"], errors="coerce"),
            "debt_ratio": pd.to_numeric(merged["资产负债率"], errors="coerce"),
        }))
    reports = pd.concat(frames, ignore_index=True).dropna(subset=["code"])
    return reports.drop_duplicates(["code", "period_end"], keep="last")


def latest_available(reports: pd.DataFrame) -> pd.DataFrame:
    """把财报记录整理成"截至每个公布日，已公布的报告期最新的那一期"。

    按公布日排序后逐条累积：后公布的如果是更早的报告期（例如补发的旧报告），不能覆盖已有的新报告期。
    """
    rows = []
    for _, g in reports.sort_values(["code", "avail_date", "period_end"]).groupby("code", sort=False):
        best = None
        for rec in g.itertuples(index=False):
            if best is None or rec.period_end >= best.period_end:
                best = rec
            rows.append(best._replace(avail_date=rec.avail_date))
    return pd.DataFrame(rows, columns=reports.columns)


def report_asof(keys: pd.DataFrame, reports: pd.DataFrame, max_age_days: int = 400) -> pd.DataFrame:
    """对每个（月末，股票），取公布日早于该月末的最近一期财报指标。

    keys：含month_end、code列。报告期距月末超过max_age_days天的视为过期，指标置为缺失。
    """
    # pandas 3读日期的默认精度不一定相同，merge_asof要求两边的日期类型完全一致
    table = latest_available(reports).astype(
        {"avail_date": "datetime64[ns]", "period_end": "datetime64[ns]"}).sort_values("avail_date")
    left = keys[["month_end", "code"]].astype({"month_end": "datetime64[ns]"}).sort_values("month_end")
    merged = pd.merge_asof(left, table, left_on="month_end", right_on="avail_date",
                           by="code", direction="backward", allow_exact_matches=False)
    stale = (merged["month_end"] - merged["period_end"]).dt.days > max_age_days
    for col in ["rev_growth", "np_growth", "debt_ratio"]:
        merged.loc[stale, col] = np.nan
    return merged.rename(columns={"period_end": "report_period", "avail_date": "report_avail_date"})


def parse_industry(text: pd.Series) -> pd.DataFrame:
    """解析证监会行业，例如"C39计算机……"得到门类C、行业C39；"K70房地产业"得到门类K、行业K。

    制造业门类太大，细分到两位代码，其他行业用门类，这是A股实证文献的常见做法。
    """
    parts = text.fillna("").str.extract(r"^([A-S])(\d{2})")
    letter, division = parts[0], parts[1]
    industry = letter.where(letter != "C", letter + division)
    return pd.DataFrame({"ind_letter": letter, "industry": industry})
