"""第二轮单信号组合用到的计算，规则见docs/adr/0008-single-signal-portfolios-against-equal-weight-pool.md。

供run_single_signal.py调用，也便于单元测试。时点约定与实验四相同：建仓日为月末交易日，按收盘价建仓，
持有到下一次建仓；持有期收益是建仓日到下一次建仓日的累计收益。
"""
import pandas as pd

DIRECTION_START = "2019-01"   # 方向规则的平均秩IC从2019年1月起累计


def choose_directions(ic: pd.Series, dates, horizon: int, flip_if: str, start: str = DIRECTION_START) -> pd.DataFrame:
    """每个建仓日按此前已经结束的持有期的平均秩IC决定是否翻转方向。

    ic：以建仓日为索引的信号与持有期收益的秩IC。建仓日d的持有期为horizon个月，d加horizon个月不晚于当前
    建仓日的才算已经结束（持有期到当前建仓日收盘结束，收益已经实现）；按月份比较，只用start及以后的建仓日。
    flip_if为"positive"时平均秩IC为正就翻转（分歧），为"negative"时为负就翻转（评分）；
    没有已结束的持有期时不翻转。返回建仓日、已结束期数、平均秩IC和翻转。
    """
    if flip_if not in ("positive", "negative"):
        raise ValueError("flip_if只能是positive或negative")
    ic = ic.dropna()
    periods = ic.index.to_period("M")
    rows = []
    for d in pd.DatetimeIndex(dates):
        now = pd.Period(d, "M")
        used = ic[(periods >= pd.Period(start, "M")) & (periods + horizon <= now)]
        mean = float(used.mean()) if len(used) else float("nan")
        flip = bool(len(used)) and (mean > 0 if flip_if == "positive" else mean < 0)
        rows.append({"建仓日": d, "已结束期数": len(used), "平均秩IC": mean, "翻转": flip})
    return pd.DataFrame(rows)


TOP_FRAC = 0.2   # 分歧最低组、评分最高组买入20%；剔除分歧最高组剔除20%
RULES = ("lowest", "drop_highest", "highest")


def signal_weights(df: pd.DataFrame, signal: str, rule: str, flipped: pd.Series, frac: float = TOP_FRAC
                   ) -> pd.DataFrame:
    """每个建仓日在可买入的股票（can_buy为真，即剔除月末涨停）中按一个信号选股，等权。

    rule："lowest"买信号最低的frac，"highest"买最高的frac，"drop_highest"剔除最高的frac、其余全买。
    flipped：以建仓日为索引，为真时该日方向反过来，即lowest改买最高、highest改买最低、drop_highest改为剔除最低。
    每边只数为可买入只数乘frac四舍五入，至少1只；信号相同时按代码排序，与backtest.select_portfolio一致。
    返回month_end、code、weight三列。
    """
    if rule not in RULES:
        raise ValueError(f"rule只能是{RULES}")
    picks = []
    for m, g in df[df["can_buy"]].groupby("month_end"):
        if g[signal].isna().any():
            raise ValueError(f"{m:%Y-%m-%d}有可买入股票缺信号{signal}")
        n = max(1, round(frac * len(g)))
        # 按“偏好”从高到低排：lowest和drop_highest偏好低信号，highest偏好高信号；翻转时反过来
        prefer_high = (rule == "highest") != bool(flipped.loc[m])
        key = g[signal] if prefer_high else -g[signal]
        order = g.assign(_key=key).sort_values(["_key", "code"], ascending=[False, True])
        chosen = order.head(len(g) - n) if rule == "drop_highest" else order.head(n)
        picks.append(pd.DataFrame({"month_end": m, "code": chosen["code"].to_numpy(), "weight": 1 / len(chosen)}))
    return pd.concat(picks, ignore_index=True)


def pool_weights(df: pd.DataFrame) -> pd.DataFrame:
    """等权股票池：每个建仓日把可买入的股票（剔除月末涨停）全部等权买入。返回month_end、code、weight。"""
    buy = df[df["can_buy"]]
    n = buy.groupby("month_end")["code"].transform("size")
    return pd.DataFrame({"month_end": buy["month_end"].to_numpy(), "code": buy["code"].to_numpy(),
                         "weight": (1 / n).to_numpy()})


def compound_returns(monthly: pd.DataFrame, keys: pd.DataFrame, horizon: int, calendar) -> pd.DataFrame:
    """持有horizon个月的累计收益，由月度收益连乘得到，年度建仓用horizon=12。

    monthly：month_end、code、ret_next，是这只股票从该月末到下一个月末的收益，不限于当时的中证800成分。
    keys：要计算的month_end、code。calendar：全部月末交易日。建仓日d的累计收益为d起horizon个月末的
    (1+ret_next)连乘减1；股票退市后没有记录，视为持有现金，按0计，与月度面板ret_3m的处理相同。
    日历上d之后不足horizon个月末时报错。返回month_end、code、ret_h。
    """
    cal = pd.DatetimeIndex(sorted(pd.DatetimeIndex(calendar)))
    ret = monthly.set_index(["month_end", "code"])["ret_next"]
    out = []
    for d, g in keys.groupby("month_end"):
        pos = cal.get_loc(d)
        if pos + horizon >= len(cal):   # 最后一个月的收益到cal[pos+horizon]为止，这个月末必须在日历上
            raise ValueError(f"{d:%Y-%m-%d}之后的月末不足{horizon}个")
        months = cal[pos:pos + horizon]
        idx = pd.MultiIndex.from_product([months, g["code"].unique()], names=["month_end", "code"])
        r = ret.reindex(idx).fillna(0.0).unstack("code")
        total = (1 + r).prod() - 1
        out.append(pd.DataFrame({"month_end": d, "code": total.index, "ret_h": total.to_numpy()}))
    return pd.concat(out, ignore_index=True)
