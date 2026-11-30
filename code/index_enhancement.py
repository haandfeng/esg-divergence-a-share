"""指数增强用到的计算，规则见docs/adr/0011-index-enhancement.md，供run_index_enhancement.py调用。

时点：建仓日为季末月的月末交易日，按收盘价调仓；指数权重是同一月末的中证800权重；
事前跟踪误差用截至建仓日（含）的最近250个交易日的日收益，都是建仓时已经知道的。
"""
import numpy as np
import pandas as pd

TE_DAYS = 250


def tilt_weights(bench: pd.DataFrame, ranked: pd.DataFrame, flip: bool, a: float, frac: float = 0.2) -> pd.DataFrame:
    """一个建仓日在指数权重上按信号加减仓。

    bench：code、weight，全部成分股的指数权重。ranked：code、signal，参与排序的股票（共同有效样本中剔除月末涨停、
    且在指数里的）。偏好低信号的一端，flip为真时偏好高的一端。每端只数为参与排序只数乘frac四舍五入、至少1只，
    同分按代码排序，与single_signal.signal_weights相同。偏好一端权重乘(1+a)，另一端乘(1−a)，中间不变；
    之后参与排序的股票按同一比例缩放，使合计等于原来的指数权重合计，其余成分股不动。返回code、weight。
    """
    if not set(ranked["code"]) <= set(bench["code"]):
        raise ValueError("参与排序的股票不全在指数里")
    if ranked["signal"].isna().any():
        raise ValueError("参与排序的股票缺信号")
    w = bench.set_index("code")["weight"].astype(float).copy()
    n = max(1, round(frac * len(ranked)))
    key = ranked["signal"] if flip else -ranked["signal"]
    order = ranked.assign(_key=key).sort_values(["_key", "code"], ascending=[False, True])["code"].tolist()
    total = w[order].sum()
    w[order[:n]] *= 1 + a
    w[order[-n:]] *= 1 - a
    w[order] *= total / w[order].sum()
    return w.rename("weight").reset_index()


def ex_ante_te(active: pd.Series, daily: pd.DataFrame, days: int = TE_DAYS) -> float:
    """主动权重在过去days个交易日上的年化波动：日收益矩阵（日期×股票，缺失按0计）乘主动权重，样本标准差乘√days。"""
    r = daily.reindex(columns=active.index).fillna(0.0).tail(days)
    if len(r) < 2:
        return float("nan")
    return float((r.to_numpy() @ active.to_numpy()).std(ddof=1) * np.sqrt(days))


def cap_active(bench: pd.DataFrame, port: pd.DataFrame, te: float, cap: float) -> tuple[pd.DataFrame, float]:
    """事前跟踪误差超过cap时，主动权重整体乘以cap/te。返回调整后的code、weight和缩放比例（不超过上限时为1）。"""
    b = bench.set_index("code")["weight"]
    p = port.set_index("code")["weight"].reindex(b.index).fillna(0.0)
    scale = 1.0 if not te > cap else cap / te
    out = b + (p - b) * scale
    return out.rename("weight").reset_index(), scale
