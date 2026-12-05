"""复现崔誉洪（2024）方案所需的因子构造、筛选和随机森林，规则见docs/adr/0020-replicate-cui-2024.md。

只放计算函数，便于单元测试；读数据、组合回测和写结果在run_cui_replication.py。
时点约定同factors.py：月末t收盘时形成信号，价格类信息用到t当天，财报只用公告日早于t的，
分红只用除权除息日不晚于t的。
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score

from common import to_ns
from factor_tests import neutralize
from factors import latest_available

MAD_K = 3.0          # 中位数加减3倍的1.4826倍MAD缩尾
WINDOW, MIN_OBS = 8, 3   # 时序因子回看8个月末，至少3个有值
CS_FACTORS = ["esg_mean", "esg_max_min", "esg_std", "esg_skew", "esg_max_min_mult_mean", "esg_std_mult_mean"]
TS_KINDS = ["pct", "acc", "std", "stable", "z"]


# ---------- 预处理 ----------

def winsorize_mad(x: pd.Series, k: float = MAD_K) -> pd.Series:
    """截面缩尾到中位数加减k×1.4826×MAD；MAD为0时不处理。"""
    med = x.median()
    mad = 1.4826 * (x - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return x
    return x.clip(med - k * mad, med + k * mad)


def zscore(x: pd.Series) -> pd.Series:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * np.nan


def preprocess(df: pd.DataFrame, col: str) -> pd.Series:
    """他的预处理：每月缩尾、标准化，对行业哑变量和对数流通市值回归取残差，残差再标准化。

    df需含month_end、industry、ln_mcap和col。返回与df同索引的序列，缺失的保持缺失。
    """
    tmp = df[["month_end", "industry", "ln_mcap"]].copy()
    tmp["x"] = df.groupby("month_end")[col].transform(lambda s: zscore(winsorize_mad(s)))
    tmp["r"] = neutralize(tmp, "x")
    return tmp.groupby("month_end")["r"].transform(zscore)


# ---------- ESG分歧因子 ----------

def cross_sectional_factors(pct: pd.DataFrame) -> pd.DataFrame:
    """pct：month_end、code、agency、score（0至100）。返回他的6个截面因子，对当月有评级的机构计算。

    标准差为样本标准差；偏度按他的式3-9，n÷((n−1)(n−2))×Σ((x−均值)/标准差)³，少于3家或标准差为0时缺失。
    """
    g = pct.groupby(["month_end", "code"])["score"]
    out = pd.DataFrame({"esg_mean": g.mean(), "esg_max_min": g.max() - g.min(), "esg_std": g.std(ddof=1),
                        "n": g.size()})
    tmp = pct.merge(out[["esg_mean", "esg_std"]].reset_index(), on=["month_end", "code"])
    tmp["c3"] = ((tmp["score"] - tmp["esg_mean"]) / tmp["esg_std"]) ** 3
    s3 = tmp.groupby(["month_end", "code"])["c3"].sum()
    n = out["n"]
    out["esg_skew"] = (n / ((n - 1) * (n - 2)) * s3).where((n >= 3) & (out["esg_std"] > 0))
    out["esg_max_min_mult_mean"] = out["esg_max_min"] * out["esg_mean"]
    out["esg_std_mult_mean"] = out["esg_std"] * out["esg_mean"]
    return out.drop(columns="n").reset_index()


def time_series_factors(pct: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """每家机构5个时序因子，列名为<机构>_<种类>。pct同上，months为全部月末，按顺序排好。

    序列为这家机构每个月末的评分，没有评级的月末为缺失；回看WINDOW个月末，至少MIN_OBS个有值。
    - pct：本月与上月评分的对数差；acc：本月pct减上月pct（ADR 0020把他的式3-13改为二阶差分）。
    - std：WINDOW个月的标准差；stable：WINDOW个月的均值除以1加标准差。
    - z：本月评分减上月为止WINDOW个月的均值，再除以上月为止WINDOW个月的标准差，标准差为0时缺失。
    """
    frames = []
    for agency, g in pct.groupby("agency"):
        wide = g.pivot(index="month_end", columns="code", values="score").reindex(months)
        logw = np.log(wide)
        d = logw - logw.shift(1)
        roll = wide.rolling(WINDOW, min_periods=MIN_OBS)
        mean, sd = roll.mean(), roll.std()
        prev_sd = sd.shift(1)
        parts = {"pct": d, "acc": d - d.shift(1), "std": sd, "stable": mean / (1 + sd),
                 "z": (wide - mean.shift(1)) / prev_sd.where(prev_sd > 0)}
        long = pd.concat({f"{agency}_{k}": v.stack(future_stack=True) for k, v in parts.items()}, axis=1)
        frames.append(long)
    out = pd.concat(frames, axis=1)
    out.index.names = ["month_end", "code"]
    # 只保留这只股票当月有这家机构评级的值：没有评级时滚动统计仍可能算出数，不用
    have = pct.assign(v=True).pivot_table(index=["month_end", "code"], columns="agency", values="v", aggfunc="any")
    have = have.reindex(out.index).fillna(False).astype(bool)
    for col in out.columns:
        out[col] = out[col].where(have[col.split("_")[0]])
    return out.reset_index()


# ---------- 传统因子 ----------

def daily_factors(daily: pd.DataFrame, month_ends: pd.DatetimeIndex) -> pd.DataFrame:
    """一只股票在每个月末的量价因子，见ADR 0020的表。只用正常交易的日子，近20个交易日至少15天。

    daily：date、open、high、low、close、preclose、amount、turn、tradestatus、ret。
    """
    d = daily.sort_values("date").set_index("date")
    t = d[d["tradestatus"] == 1].copy()
    rng = t["high"] - t["low"]
    t["amp"] = rng / t["preclose"]
    t["up"] = ((t["high"] - t[["open", "close"]].max(axis=1)) / rng).where(rng > 0)
    t["down"] = ((t[["open", "close"]].min(axis=1) - t["low"]) / rng).where(rng > 0)
    t["dturn"] = t["turn"].diff()
    wealth = (1 + d["ret"].fillna(0)).cumprod()
    t["wealth"] = wealth.reindex(t.index)
    r = t.rolling(20, min_periods=15)
    out = pd.DataFrame({
        "liq_turn_std": r["turn"].std(),
        "liq_vstd": r["amount"].sum() / r["ret"].std(),
        "corr_price_turn": t["close"].rolling(20, min_periods=15).corr(t["turn"]),
        "corr_ret_turn": t["ret"].rolling(20, min_periods=15).corr(t["dturn"]),
        "vol_highlow_std": r["amp"].std(),
        "candle_up_shadow": r["up"].mean(),
        "candle_down_shadow": r["down"].mean(),
        "mmt_avg_M": t["wealth"] / r["wealth"].mean(),
    })
    out = out.replace([np.inf, -np.inf], np.nan).reindex(month_ends, method="ffill")
    out.index.name = "month_end"
    first, last = d.index[0], d.index[-1]
    return out[(month_ends >= first) & (month_ends <= last)]


def dividend_yield(divs: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
    """dp_ttm：近12个月内除权除息的每股税前现金红利之和除以月末收盘价。

    窗口按月份算：月末t所在月及此前11个月，且除权除息日不晚于t。例如t为2022-04-29，
    窗口为2021年5月至2022年4月29日。
    divs：code、dividOperateDate、dividCashPsBeforeTax；closes：month_end、code、close。
    没有分红记录的股票股息率为0。
    """
    d = divs.assign(ex=to_ns(pd.to_datetime(divs["dividOperateDate"], errors="coerce")),
                    cash=pd.to_numeric(divs["dividCashPsBeforeTax"], errors="coerce"))
    d = d.dropna(subset=["ex", "cash"])
    d = d[d["cash"] > 0]
    m = closes[["month_end", "code"]].merge(d[["code", "ex", "cash"]], on="code", how="left")
    ex_month, t_month = m["ex"].dt.to_period("M"), m["month_end"].dt.to_period("M")
    inside = (m["ex"] <= m["month_end"]) & (ex_month > t_month - 12)
    cash = m["cash"].where(inside, 0.0).groupby([m["month_end"], m["code"]]).sum().rename("cash").reset_index()
    out = closes.merge(cash, on=["month_end", "code"], how="left")
    out["dp_ttm"] = (out["cash"].fillna(0.0) / out["close"]).where(out["close"] > 0)
    return out[["month_end", "code", "dp_ttm"]]


def report_yoy(profit: pd.DataFrame) -> pd.DataFrame:
    """净利率和平均ROE与上年同期相比的变化率：(本期−上年同期)÷|上年同期|。返回code、period_end、avail_date和两列。"""
    p = pd.DataFrame({"code": profit["code"], "period_end": to_ns(profit["statDate"]),
                      "avail_date": to_ns(profit["pubDate"]),
                      "npm": pd.to_numeric(profit["npMargin"], errors="coerce"),
                      "roe": pd.to_numeric(profit["roeAvg"], errors="coerce")})
    p["avail_date"] = p["avail_date"].clip(lower=p["period_end"] + pd.Timedelta(days=1))
    p = p.dropna(subset=["avail_date"]).drop_duplicates(["code", "period_end"], keep="last")
    prev = p[["code", "period_end", "npm", "roe"]].assign(period_end=p["period_end"] + pd.DateOffset(years=1))
    p = p.merge(prev, on=["code", "period_end"], how="left", suffixes=("", "_prev"))
    for col, out in [("npm", "npr_yoy_mrq"), ("roe", "roe_yoy_mrq")]:
        base = p[f"{col}_prev"].abs()
        p[out] = ((p[col] - p[f"{col}_prev"]) / base).where(base > 0)
    return p[["code", "period_end", "avail_date", "npr_yoy_mrq", "roe_yoy_mrq"]]


def yoy_asof(keys: pd.DataFrame, reports: pd.DataFrame, max_age_days: int = 400) -> pd.DataFrame:
    """每个（月末，股票）取公告日早于月末的最近一期，同factors.report_asof的规则。"""
    table = latest_available(reports)
    table = table.assign(code=table["code"].astype(str), avail_date=to_ns(table["avail_date"]),
                         period_end=to_ns(table["period_end"])).sort_values(["avail_date", "period_end"],
                                                                            kind="stable")
    left = keys[["month_end", "code"]].assign(month_end=to_ns(keys["month_end"])).sort_values("month_end")
    merged = pd.merge_asof(left, table, left_on="month_end", right_on="avail_date", by="code",
                           direction="backward", allow_exact_matches=False)
    stale = (merged["month_end"] - merged["period_end"]).dt.days > max_age_days
    for col in ["npr_yoy_mrq", "roe_yoy_mrq"]:
        merged.loc[stale, col] = np.nan
    return merged[["month_end", "code", "npr_yoy_mrq", "roe_yoy_mrq"]]


# ---------- IC、筛选和打分 ----------

def monthly_rank_ic(df: pd.DataFrame, cols: list[str], label: str = "ret_next", min_obs: int = 30) -> pd.DataFrame:
    """各因子每月与label的截面秩相关，行为月末，列为因子。"""
    def one(g):
        y = g[label].rank()
        out = {}
        for c in cols:
            ok = g[c].notna() & g[label].notna()
            out[c] = g.loc[ok, c].rank().corr(y[ok]) if ok.sum() >= min_obs else np.nan
        return pd.Series(out)
    return df.groupby("month_end").apply(one)


def monthly_corr(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """各月截面相关矩阵，行为(月末, 因子)。用于按月份累计平均相关系数。"""
    return df.groupby("month_end")[cols].corr()


def ir_table(ic: pd.DataFrame) -> pd.DataFrame:
    """IC均值、标准差和IR，行为因子。"""
    return pd.DataFrame({"IC均值": ic.mean(), "IC标准差": ic.std(), "月数": ic.notna().sum()}).assign(
        IR=lambda t: t["IC均值"] / t["IC标准差"])


def greedy_select(ir: pd.Series, corr: pd.DataFrame, n: int, max_corr: float) -> list[str]:
    """按|IR|从高到低选入，与已选入因子的相关系数绝对值超过max_corr的跳过，选满n个为止。

    corr为因子按方向调整前的平均相关矩阵；两个因子方向相反时，调整后的相关为原相关乘两个方向，
    这里用绝对值，结果相同。IR缺失的不选。
    """
    chosen = []
    for f in ir.dropna().abs().sort_values(ascending=False, kind="stable").index:
        if all(abs(corr.loc[f, c]) <= max_corr for c in chosen):
            chosen.append(f)
        if len(chosen) == n:
            break
    return chosen


def composite(df: pd.DataFrame, factors: list[str], signs: pd.Series, min_frac: float = 0.5,
              min_count: int | None = None) -> pd.Series:
    """按方向调整后的等权平均，缺失的不计；有值的因子少于需要的个数时为缺失。"""
    x = df[factors].mul(signs[factors], axis=1)
    need = min_count if min_count is not None else int(np.ceil(len(factors) * min_frac))
    return x.mean(axis=1).where(x.notna().sum(axis=1) >= need)


def top_n(df: pd.DataFrame, score: str, n: int = 100) -> pd.DataFrame:
    """每个月末在可买入的股票中取得分前n只等权，同分按股票代码。返回month_end、code、weight。"""
    s = df[df["can_buy"] & df[score].notna()].sort_values(["month_end", score, "code"],
                                                          ascending=[True, False, True])
    s = s.groupby("month_end").head(n)
    return s.assign(weight=1 / s.groupby("month_end")["code"].transform("size"))[["month_end", "code", "weight"]]


# ---------- 随机森林 ----------

RF_GRID = [{"max_depth": d, "ccp_alpha": a, "max_features": f}
           for d in range(3, 8) for a in (1e-8, 1e-7, 1e-6, 1e-5) for f in range(3, 10)]
RF_TREES, RF_SEED, RF_FOLDS = 10, 0, 5


def rf_model(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced", random_state=RF_SEED,
                                  n_jobs=-1, **params)


def cv_precision(X: np.ndarray, y: np.ndarray, months: np.ndarray, params: dict) -> float:
    """训练集按月份顺序分成RF_FOLDS段，轮流留一段做验证，返回正类精确率的平均值。"""
    uniq = np.unique(months)
    folds = np.array_split(uniq, RF_FOLDS)
    scores = []
    for f in folds:
        test = np.isin(months, f)
        m = rf_model(params).fit(X[~test], y[~test])
        scores.append(precision_score(y[test], m.predict(X[test]), zero_division=0))
    return float(np.mean(scores))
