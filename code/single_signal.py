"""第二轮单信号组合用到的计算，规则见docs/adr/0008-single-signal-portfolios-against-equal-weight-pool.md。

供run_single_signal.py调用，也便于单元测试。时点约定与实验四相同：建仓日为月末交易日，按收盘价建仓，
持有到下一次建仓；持有期收益是建仓日到下一次建仓日的累计收益。
"""
import numpy as np
import pandas as pd

from infoset import date_ic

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


def signal_flips(sample: pd.DataFrame, signals: dict, dates, horizon: int, label: str = "ret_h",
                 start: str = DIRECTION_START) -> dict:
    """每个信号各用自己与持有期收益的历史秩IC决定方向（choose_directions），换分歧度量时方向跟着度量走。

    signals：{信号列: flip_if}。start为平均秩IC开始累计的月份，补充样本（ADR 0014）为2015-01。返回{信号列: {"flips": 以建仓日为索引的是否翻转, "table": choose_directions的表}}。
    """
    out = {}
    for sig, flip_if in signals.items():
        d = choose_directions(date_ic(sample, score=sig, label=label), dates, horizon=horizon, flip_if=flip_if,
                              start=start)
        out[sig] = {"flips": pd.Series(d["翻转"].to_numpy(), index=pd.DatetimeIndex(dates)), "table": d}
    return out


def risk_metrics(net: pd.Series, bench: pd.Series, pool: pd.Series | None, k: int) -> dict:
    """组合扣费后逐期收益的风险指标，只作描述。net、bench、pool以建仓日为索引，k为每年期数。

    年化波动率为样本标准差乘√k；下行波动率为各期收益中低于0的部分（高于0的记为0）的均方根乘√k；
    贝塔为逐期收益对中证800全收益指数收益回归的斜率；跟踪误差为逐期收益差的样本标准差乘√k，
    pool为None（组合就是对应股票池）时留空；最大回撤按建仓日净值计，起点为1；最差一期为逐期收益的最小值。
    """
    b = bench.reindex(net.index)
    if b.isna().any():
        raise ValueError("基准缺少部分建仓日的收益")
    wealth = (1 + net).cumprod().to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    down = net.clip(upper=0)
    te_pool = np.nan
    if pool is not None:
        p = pool.reindex(net.index)
        if p.isna().any():
            raise ValueError("对应股票池缺少部分建仓日的收益")
        te_pool = float((net - p).std() * np.sqrt(k))
    return {"年化波动率": float(net.std() * np.sqrt(k)),
            "下行波动率": float(np.sqrt((down ** 2).mean()) * np.sqrt(k)),
            "贝塔": float(np.cov(net, b)[0, 1] / b.var()),
            "相对中证800跟踪误差": float((net - b).std() * np.sqrt(k)),
            "相对对应股票池跟踪误差": te_pool,
            "最大回撤": float((1 - wealth / peak).max()),
            "最差一期收益": float(net.min())}


TOP_FRAC = 0.2   # 分歧最低组、评分最高组买入20%；剔除分歧最高组剔除20%
RULES = ("lowest", "drop_highest", "highest")
WEIGHTINGS = ("equal", "signal", "mcap", "risk")   # 等权、按信号、按市值、按风险加权，见ADR 0008“加权方式对照”


def _weigh(chosen: pd.DataFrame, weighting: str) -> pd.DataFrame:
    """组内权重。chosen按“偏好”从好到坏排好序（按信号加权时用这个顺序），返回code、weight，权重和为1。

    equal：等权。signal：最好的一只为k，其次k−1，到最后一只为1，k为组内只数。mcap：与流通市值exp(ln_mcap)成正比。
    risk：与20日波动率的倒数成正比，波动率缺失的不买入。
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting只能是{WEIGHTINGS}")
    if weighting == "risk":
        chosen = chosen[chosen["vol_20d"].notna()]
        if (chosen["vol_20d"] <= 0).any():
            raise ValueError("有股票20日波动率不为正")
    if chosen.empty:
        raise ValueError("组内没有可以买入的股票")
    if weighting == "equal":
        raw = np.ones(len(chosen))
    elif weighting == "signal":
        raw = np.arange(len(chosen), 0, -1, dtype=float)
    elif weighting == "mcap":
        if chosen["ln_mcap"].isna().any():
            raise ValueError("有股票缺流通市值")
        raw = np.exp(chosen["ln_mcap"].to_numpy())
    else:
        raw = 1 / chosen["vol_20d"].to_numpy()
    return pd.DataFrame({"code": chosen["code"].to_numpy(), "weight": raw / raw.sum()})


def signal_weights(df: pd.DataFrame, signal: str, rule: str, flipped: pd.Series, frac: float = TOP_FRAC,
                   weighting: str = "equal") -> pd.DataFrame:
    """每个建仓日在可买入的股票（can_buy为真，即剔除月末涨停）中按一个信号选股，按weighting加权。

    rule："lowest"买信号最低的frac，"highest"买最高的frac，"drop_highest"剔除最高的frac、其余全买。
    flipped：以建仓日为索引，为真时该日方向反过来，即lowest改买最高、highest改买最低、drop_highest改为剔除最低。
    每边只数为可买入只数乘frac四舍五入，至少1只；信号相同时按代码排序，与backtest.select_portfolio一致。
    选股与加权方式无关；按信号加权时“好的一端”就是方向规则偏好的一端，翻转时跟着翻。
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
        picks.append(_weigh(chosen, weighting).assign(month_end=m))
    return pd.concat(picks, ignore_index=True)[["month_end", "code", "weight"]]


def pool_weights(df: pd.DataFrame, weighting: str = "equal") -> pd.DataFrame:
    """股票池：每个建仓日把可买入的股票（剔除月末涨停）全部买入，等权、按市值或按风险加权。

    股票池没有可以排序的信号，不能按信号加权。返回month_end、code、weight。
    """
    if weighting == "signal":
        raise ValueError("股票池不能按信号加权")
    picks = [_weigh(g, weighting).assign(month_end=m) for m, g in df[df["can_buy"]].groupby("month_end")]
    return pd.concat(picks, ignore_index=True)[["month_end", "code", "weight"]]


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


MIN_INDUSTRY = 5   # 行业内选股：股票池内不到这么多只的行业不选股，整个行业持有（ADR 0012）


def within_industry_weights(df: pd.DataFrame, signal: str, flipped: pd.Series, frac: float = TOP_FRAC,
                            weighting: str = "equal", min_n: int = MIN_INDUSTRY) -> pd.DataFrame:
    """行业内选股，规则见docs/adr/0012-within-industry-selection.md。

    每个建仓日在可买入的股票（can_buy为真）中，按industry分组：只数不少于min_n的行业，在行业内按signal挑偏好低的一端
    frac（翻转时偏好高的一端），只数和同分排序同signal_weights；不到min_n只的行业全部持有。各行业合计权重与同样加权的
    股票池（pool_weights）相同，行业内按weighting（equal或mcap）分配。返回month_end、code、weight。
    """
    if weighting not in ("equal", "mcap"):
        raise ValueError("行业内选股只做等权和按市值加权")
    out = []
    for m, g in df[df["can_buy"]].groupby("month_end"):
        if g[signal].isna().any() or g["industry"].isna().any():
            raise ValueError(f"{m:%Y-%m-%d}有可买入股票缺信号或行业")
        pool = _weigh(g, weighting).set_index("code")["weight"]
        ind_w = pool.groupby(g.set_index("code")["industry"]).sum()
        for ind, h in g.groupby("industry"):
            if len(h) >= min_n:
                n = max(1, round(frac * len(h)))
                key = h[signal] if bool(flipped.loc[m]) else -h[signal]
                h = h.assign(_key=key).sort_values(["_key", "code"], ascending=[False, True]).head(n)
            w = _weigh(h, weighting)
            out.append(w.assign(weight=w["weight"] * ind_w[ind], month_end=m))
    return pd.concat(out, ignore_index=True)[["month_end", "code", "weight"]]


def industry_deviation(port: pd.DataFrame, pool: pd.DataFrame, industry: pd.DataFrame) -> pd.DataFrame:
    """组合与股票池每个建仓日各行业的权重和差。port、pool：month_end、code、weight；industry：month_end、code、industry。

    返回month_end、industry、组合权重、股票池权重、权重差；行业偏离度为同一建仓日权重差绝对值之和除以2。
    """
    def by_ind(w):
        x = w.merge(industry, on=["month_end", "code"], how="left", validate="1:1")
        if x["industry"].isna().any():
            raise ValueError("有持仓缺行业")
        return x.groupby(["month_end", "industry"])["weight"].sum()
    t = pd.concat({"组合权重": by_ind(port), "股票池权重": by_ind(pool)}, axis=1).fillna(0.0)
    t["权重差"] = t["组合权重"] - t["股票池权重"]
    return t.reset_index()
