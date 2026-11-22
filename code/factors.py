"""计算月度因子、下月收益、建仓后各月收益和交易状态的函数，供build_panel.py调用，也便于单元测试。

时点约定：调仓日t是每月最后一个交易日，在t收盘时形成信号并按收盘价调仓，持有到下一个月末。
- 价格类信息（收益、波动率、换手率、市值）可以用到t当天的收盘数据。
- 财报类信息只用t之前已经公布的：估值比率取t的前一个交易日；财报指标取公告日早于t的最近一期。
  不少公司在收盘后发布财报，而4月30日、8月31日、10月31日这些法定披露截止日本身就是月末，
  如果用t当天的估值比率或t当天公告的财报，就会用到收盘时还没公开的信息。
"""
import numpy as np
import pandas as pd

from common import to_ns

# 创业板注册制改革后涨跌幅限制放宽到20%的首个交易日
CHINEXT_REFORM = pd.Timestamp("2020-08-24")

# 衰减分析看建仓后第1至6个月各月的单月收益
HORIZON_MONTHS = 6


def month_end_calendar(trading_days) -> pd.DatetimeIndex:
    """由交易日序列得到每个月的最后一个交易日。"""
    days = pd.Series(pd.to_datetime(trading_days)).drop_duplicates().sort_values()
    return to_ns(days.groupby(days.dt.to_period("M")).max().to_numpy())


def limit_ratio(codes: pd.Series, dates: pd.Series, is_st: pd.Series) -> pd.Series:
    """每行对应的涨跌幅限制比例。

    主板10%，主板ST股5%；科创板（688、689开头，689为存托凭证）20%；
    创业板（300、301、302开头）2020-08-24起20%，之前与主板相同。
    新股上市初期不设涨跌幅的情形不在这里处理，中证800成分股很少在上市初期进入样本。
    """
    num = codes.str.split(".").str[1]
    ratio = pd.Series(np.where(is_st.astype(bool), 0.05, 0.10), index=codes.index)
    ratio[num.str.startswith(("688", "689"))] = 0.20
    chinext = num.str.startswith(("300", "301", "302")) & (pd.to_datetime(dates) >= CHINEXT_REFORM)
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
    # 建仓后第j个月的单月收益，供衰减分析；第j个月开始时已经退市的，单月收益缺失。
    # 退市当月与ret_next一样算到最后一个交易日。ret_3m是到三个月后的累计收益，
    # 中途退市的算到退市为止，此后视为持有现金
    month_start = pd.Series(month_ends, index=month_ends)
    for j in range(1, HORIZON_MONTHS + 1):
        ret_j = wealth.shift(-j) / wealth.shift(-(j - 1)) - 1
        out[f"ret_m{j}"] = ret_j.where(month_start.shift(-(j - 1)) <= last_day)
    out["ret_3m"] = wealth.shift(-3) / wealth - 1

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


REPORT_COLUMNS = ["code", "period_end", "avail_date", "rev_growth", "np_growth", "debt_ratio"]


def report_metrics(profit: pd.DataFrame, balance: pd.DataFrame) -> pd.DataFrame:
    """由BaoStock季度数据计算成长和杠杆指标，并确定每条记录的可得日。

    profit需含code、pubDate、statDate、netProfit、npMargin列；balance需含code、pubDate、statDate、
    liabilityToAsset列；数值可以是字符串。
    - 营业收入 = 净利润 ÷ 销售净利率，因为BaoStock不直接给营业收入。
    - 累计同比增长 = (本期累计值 − 上年同期累计值) ÷ |上年同期累计值|。两期都用最初公布的数字，
      不用后来重述的上年同期数；分母取绝对值，上年同期亏损时增长率的方向仍然正确。
    - 资产负债率是比例，不是百分数。
    - 可得日取公告日期。利润表和资产负债表出自同一份定期报告，日期不一致时取较晚的一个。
      年报也保留，BaoStock给的是最初公布的年报和它的公告日期。
    """
    p = pd.DataFrame({
        "code": profit["code"],
        "period_end": to_ns(profit["statDate"]),
        "avail_p": to_ns(profit["pubDate"]),
        "net_profit": pd.to_numeric(profit["netProfit"], errors="coerce"),
        "np_margin": pd.to_numeric(profit["npMargin"], errors="coerce"),
    })
    p["revenue"] = (p["net_profit"] / p["np_margin"]).where(p["np_margin"] != 0)
    last_year = p[["code", "period_end", "net_profit", "revenue"]].assign(
        period_end=p["period_end"] + pd.DateOffset(years=1))
    p = p.merge(last_year, on=["code", "period_end"], how="left", suffixes=("", "_prev"))
    for col, out in [("net_profit", "np_growth"), ("revenue", "rev_growth")]:
        base = p[f"{col}_prev"].abs()
        p[out] = ((p[col] - p[f"{col}_prev"]) / base).where(base > 0)

    b = pd.DataFrame({
        "code": balance["code"],
        "period_end": to_ns(balance["statDate"]),
        "avail_b": to_ns(balance["pubDate"]),
        "debt_ratio": pd.to_numeric(balance["liabilityToAsset"], errors="coerce"),
    })
    m = p.merge(b, on=["code", "period_end"], how="outer")
    # 公告日期不应早于报告期结束，个别异常值按报告期次日处理
    m["avail_date"] = m[["avail_p", "avail_b"]].max(axis=1).clip(lower=m["period_end"] + pd.Timedelta(days=1))
    m = m.dropna(subset=["avail_date"]).drop_duplicates(["code", "period_end"], keep="last")
    return m[REPORT_COLUMNS].reset_index(drop=True)


def load_reports(fin_dir) -> pd.DataFrame:
    """读取fetch_financials_bs.py取回的季度数据并计算指标；还没取到的股票不出现在结果里。"""
    tables = {}
    for table in ("profit", "balance"):
        files = sorted((fin_dir / table).glob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=REPORT_COLUMNS).astype(
                {"period_end": "datetime64[ns]", "avail_date": "datetime64[ns]"})
        tables[table] = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return report_metrics(tables["profit"], tables["balance"])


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
    # merge_asof要求两边的日期精度完全一致，所以日期先统一转成纳秒。
    # 同一天公布多期时，merge_asof取排在最后的一行，所以要稳定排序并让报告期最新的排在最后
    table = latest_available(reports)
    table = table.assign(code=table["code"].astype(str), avail_date=to_ns(table["avail_date"]),
                         period_end=to_ns(table["period_end"])).sort_values(
        ["avail_date", "period_end"], kind="stable")
    left = keys[["month_end", "code"]]
    left = left.assign(code=left["code"].astype(str), month_end=to_ns(left["month_end"])).sort_values("month_end")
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
