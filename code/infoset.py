"""实验四信息集对照用到的计算，规则见docs/adr/0007-quarterly-rebalancing-and-experiments.md。

供run_infoset.py调用，实验六run_monthly_infoset.py通过参数按月使用，也便于单元测试。时点约定：建仓日是每年1、4、7、10月的月末交易日，按收盘价建仓，
持有到下一次建仓；持有期收益是月度面板的ret_3m（中途调出中证800的照常持有，退市后视为持有现金）。
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, t as t_dist

from backtest import COMMISSION, RF_ANNUAL, STAMP_AFTER, STAMP_BEFORE, rebalance_trades, run_portfolio, select_portfolio
from factor_tests import nw_mean_t

REBALANCE_MONTHS = (1, 4, 7, 10)
TOP_FRAC = 0.2       # 只做多组合买入得分前20%，多空诊断取前后各20%
MIN_TRAIN = 4        # 调参时最少用前4次建仓训练


def nw_lags(n: int) -> int:
    """按季度建仓的序列的Newey-West滞后阶数floor(4×(T/100)^(2/9))，T为期数。"""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def rebalance_dates(month_ends, first: str, last: str, months=REBALANCE_MONTHS) -> pd.DatetimeIndex:
    """月末交易日中属于months（默认1、4、7、10月）且在first至last之间的建仓日，按月份比较。

    每月调仓时months取1至12。
    """
    m = pd.DatetimeIndex(month_ends)
    p = m.to_period("M")
    keep = m.month.isin(list(months)) & (p >= pd.Period(first, "M")) & (p <= pd.Period(last, "M"))
    return m[keep].sort_values()

LEVEL, DIV, INTERACTION, LABEL = "esg_level", "esg_div", "esg_level_x_div", "ret_rank"


def build_features(df: pd.DataFrame, factors: list[str], level: str, div: str, ret: str = "ret_3m") -> pd.DataFrame:
    """在每个建仓日的截面内把特征和标签换成排名百分位（并列取平均名次）。

    df：共同有效样本，每个建仓日每只股票一行，含month_end、code、factors、level、div和ret_3m。
    返回的表保留其余列，传统因子沿用原列名，ESG评分水平和评级分歧改名为LEVEL、DIV，
    交互项INTERACTION是(评分百分位−0.5)×(分歧百分位−0.5)再换成排名百分位：两者同高或同低时取值高。
    LABEL是持有期收益ret的截面排名百分位，ret原样保留；季度建仓为ret_3m，每月调仓为ret_next。
    """
    out = df.copy()
    by = out.groupby("month_end")
    out[factors] = by[factors].rank(pct=True)
    out[LEVEL] = by[level].rank(pct=True)
    out[DIV] = by[div].rank(pct=True)
    out[LABEL] = by[ret].rank(pct=True)
    out["_centred"] = (out[LEVEL] - 0.5) * (out[DIV] - 0.5)
    out[INTERACTION] = out.groupby("month_end")["_centred"].rank(pct=True)
    return out.drop(columns="_centred")


def date_ic(df: pd.DataFrame, score: str = "score", label: str = "ret_3m") -> pd.Series:
    """每个建仓日得分与持有期收益的截面秩相关（Spearman），以month_end为索引。"""
    def one(g):
        g = g[[score, label]].dropna()
        return g[score].rank().corr(g[label].rank())
    return df.groupby("month_end")[[score, label]].apply(one)


def walk_forward_q(df: pd.DataFrame, features: list[str], fit, predict, n_init: int = 8,
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """扩展窗口：从第n_init+1个建仓日起，每次建仓用此前全部建仓日训练，预测当天的得分。

    前一个建仓日的持有期到当天收盘结束，标签已经实现，所以可以放进训练。
    fit(train, features)返回模型，predict(model, test)返回与test同索引的得分。
    返回样本外得分（month_end、code、score）和每次训练的窗口（含模型）。
    """
    dates = sorted(df["month_end"].unique())
    scores, windows = [], []
    for k in range(n_init, len(dates)):
        train = df[df["month_end"] < dates[k]]
        test = df[df["month_end"] == dates[k]]
        model = fit(train, features)
        scores.append(test[["month_end", "code"]].assign(score=predict(model, test)))
        windows.append({"month_end": dates[k], "train_first": dates[0], "train_last": dates[k - 1],
                        "train_dates": k, "train_rows": len(train), "model": model})
    return pd.concat(scores, ignore_index=True), pd.DataFrame(windows)


def tune_q(df: pd.DataFrame, features: list[str], fit, predict, grid: list[dict], n_init: int = 8,
           min_train: int = MIN_TRAIN, ret: str = "ret_3m") -> tuple[dict, pd.DataFrame]:
    """只调一次超参数：在前n_init个建仓日内滚动验证，依次用前min_train至n_init−1个训练、预测下一个。

    每组参数取各验证日秩IC的平均，返回平均最高的一组（并列取网格中靠前的）和全部结果。
    fit(train, features, **params)返回模型，predict(model, test)返回得分。ret为算验证秩IC用的持有期收益列，
    季度建仓为ret_3m，每月调仓为ret_next。
    """
    dates = sorted(df["month_end"].unique())[:n_init]
    rows = []
    for params in grid:
        ics = []
        for k in range(min_train, n_init):
            model = fit(df[df["month_end"] < dates[k]], features, **params)
            test = df[df["month_end"] == dates[k]]
            ics.append(date_ic(test.assign(score=predict(model, test)), label=ret).iloc[0])
        rows.append({**params, "验证平均秩IC": float(np.mean(ics)), "验证期数": len(ics)})
    table = pd.DataFrame(rows)
    return grid[int(np.argmax(table["验证平均秩IC"].to_numpy()))], table


def ic_difference(a: pd.Series, b: pd.Series, lags: int) -> dict:
    """两组每期秩IC之差a − b的均值、Newey-West t值和双侧p值，a、b以建仓日为索引，必须覆盖相同日期。

    p值同时给正态近似（statsmodels的默认）和自由度为期数−1的t分布两种。
    """
    if not a.index.sort_values().equals(b.index.sort_values()):
        raise ValueError("两组秩IC的建仓日不一致，不能逐期相减")
    diff = a - b.reindex(a.index)
    mean, t = nw_mean_t(diff, lags=lags)
    n = int(diff.notna().sum())
    return {"期数": n, "NW滞后阶数": lags, "IC差均值": mean, "NW_t值": t,
            "p值_正态": float(2 * norm.sf(abs(t))), "p值_t分布": float(2 * t_dist.sf(abs(t), df=n - 1))}


def shuffle_within_date(df: pd.DataFrame, col: str, rng: np.random.Generator) -> pd.DataFrame:
    """安慰剂：在每个建仓日内把col在股票之间随机打乱，其余列不动，返回新表。"""
    out = df.copy()
    values = out[col].to_numpy().copy()
    for idx in out.groupby("month_end").indices.values():
        values[idx] = rng.permutation(values[idx])
    out[col] = values
    return out


def placebo_position(real: float, placebo) -> dict:
    """真实统计量在安慰剂分布中的位置：低于真实值的安慰剂占比，以及是否超过95%分位（线性插值）。"""
    placebo = np.asarray(placebo, dtype=float)
    q95 = float(np.quantile(placebo, 0.95))
    return {"安慰剂次数": len(placebo), "安慰剂分位": float((placebo < real).mean()), "安慰剂95%分位": q95,
            "超过95%分位": bool(real > q95)}


def quarterly_bench(monthly: pd.Series, dates, horizon: int = 3) -> pd.Series:
    """基准在每个建仓日之后horizon个月（默认三个月）的累计收益。monthly以月末为索引，值为该月末到下月末的收益。"""
    monthly = monthly.sort_index()
    pos = monthly.index.get_indexer(pd.DatetimeIndex(dates))
    if (pos < 0).any():
        raise ValueError("基准缺少部分建仓日")
    values = [float((1 + monthly.iloc[p:p + horizon]).prod() - 1) if p + horizon <= len(monthly) else np.nan
              for p in pos]
    return pd.Series(values, index=pd.DatetimeIndex(dates))


PERIODS_PER_YEAR = 4


def quarterly_performance(port: pd.DataFrame, bench: pd.Series, rf_annual: float = RF_ANNUAL,
                          periods_per_year: int = PERIODS_PER_YEAR) -> dict:
    """季度建仓组合的扣费后绩效。port：month_end、net、turnover；bench：以建仓日为索引的基准持有期收益。

    年化收益按几何平均；年化波动率为季度收益标准差乘√4；夏普比率为季度收益减季度无风险利率后的均值
    除以标准差再乘√4；最大回撤按建仓日净值计，起点为1；信息比率为季度超额收益均值除以标准差乘√4。
    每月调仓时periods_per_year取12，上面的季度换成月、√4换成√12；输出的“季均单边换手率”即为每期平均。
    """
    r = port.set_index("month_end")["net"]
    b = bench.reindex(r.index)
    if b.isna().any():
        raise ValueError("基准缺少部分建仓日的收益")
    n, k = len(r), periods_per_year

    def annual(x):
        return float((1 + x).prod() ** (k / n) - 1)

    rf = (1 + rf_annual) ** (1 / k) - 1
    wealth = (1 + r).cumprod().to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    excess = r - b
    return {"期数": n, "年化收益": annual(r), "年化波动率": float(r.std() * np.sqrt(k)),
            "夏普比率": float((r - rf).mean() / r.std() * np.sqrt(k)), "最大回撤": float((1 - wealth / peak).max()),
            "基准年化收益": annual(b), "年化超额收益": annual(r) - annual(b),
            "信息比率": float(excess.mean() / excess.std() * np.sqrt(k)),
            "季均单边换手率": float(port["turnover"].mean())}


def long_short(scores: pd.DataFrame, frac: float = TOP_FRAC, ret: str = "ret_3m") -> pd.Series:
    """诊断用多空组合：每个建仓日得分前frac等权减后frac等权的持有期收益，不扣费。

    每边只数为截面只数乘frac四舍五入，至少1只；得分相同时按代码排序。
    """
    out = {}
    for m, g in scores.groupby("month_end"):
        n = max(1, round(frac * len(g)))
        g = g.sort_values(["score", "code"], ascending=[False, True])
        out[m] = g[ret].head(n).mean() - g[ret].tail(n).mean()
    return pd.Series(out)


def quarterly_portfolio(scores: pd.DataFrame, cost_mult: float = 1.0, frac: float = TOP_FRAC,
                        ret: str = "ret_3m") -> dict:
    """只做多组合：剔除月末涨停（can_buy为假）后买入得分前frac等权，持有到下次建仓。

    scores：month_end、code、score、ret_3m、can_buy。持有期内不交易，复用backtest的按期调仓计算，
    把持有期收益ret（季度建仓为ret_3m，每月调仓为ret_next）当作一期收益。cost_mult为成本倍数，2即佣金和冲击成本单边0.30%、印花税加倍。
    返回目标权重、调仓明细和每期组合收益。
    """
    weights = select_portfolio(scores, frac=frac)
    returns = scores[["month_end", "code"]].assign(ret_next=scores[ret])
    port = run_portfolio(weights, returns, commission=COMMISSION * cost_mult, stamp_before=STAMP_BEFORE * cost_mult,
                         stamp_after=STAMP_AFTER * cost_mult)
    return {"weights": weights, "trades": rebalance_trades(weights, returns), "port": port}
