"""整理中证800的历史成分股名单。

BaoStock有五个月末的名单没赶上指数的定期调整：2021-06-30、2021-12-31、2022-12-30、2023-01-31、
2023-02-28。这些月末的名单更新日早于最近一次定期调整的生效日，名单里仍是调整前的股票。
这里按中证指数公司的规则推算定期调整生效日，把过时的名单换成调整生效后的第一份名单。
"""
import pandas as pd


def review_effective_dates(trading_days) -> pd.DatetimeIndex:
    """沪深300和中证500定期调整的生效日：每年6月和12月第二个星期五的下一个交易日。"""
    days = pd.DatetimeIndex(sorted(set(pd.to_datetime(trading_days))))
    dates = []
    for year in range(days[0].year, days[-1].year + 1):
        for month in (6, 12):
            first = pd.Timestamp(year, month, 1)
            second_friday = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 7)
            later = days[days > second_friday]
            if len(later):
                dates.append(later[0])
    return pd.DatetimeIndex(dates).astype("datetime64[ns]")


def fix_stale_constituents(cons: pd.DataFrame, effective_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """把没赶上定期调整的月末名单换成调整生效后的第一份名单。

    cons：每行一只成分股，含month_end、index_name、updateDate、code列。对每个指数的每个月末，
    如果名单更新日早于此前最近一次定期调整的生效日，就改用之后第一份更新日不早于该生效日、
    且早于下一次定期调整生效日的名单。调整名单在生效前约两周已经公告，月末使用它不会提前用到
    未公开的信息。返回值多一列list_month_end，记录实际使用的是哪个月末的名单。
    """
    out = []
    for _, g in cons.groupby("index_name", sort=False):
        months = sorted(pd.to_datetime(g["month_end"].unique()))
        lists = {m: g[g["month_end"] == m] for m in months}
        updated = {m: pd.to_datetime(lists[m]["updateDate"]).max() for m in months}
        for m in months:
            chosen = m
            prior = effective_dates[effective_dates <= m]
            if len(prior) and updated[m] < prior[-1]:
                effective = prior[-1]
                later = effective_dates[effective_dates > effective]
                next_review = later[0] if len(later) else pd.Timestamp.max
                fresh = [c for c in months if c > m and effective <= updated[c] < next_review]
                if fresh:
                    chosen = fresh[0]
            out.append(lists[chosen].assign(month_end=m, list_month_end=chosen))
    return pd.concat(out, ignore_index=True)
