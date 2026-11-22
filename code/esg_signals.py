"""ESG评分水平和评级分歧单因子检验用到的函数，供run_esg_signals.py调用，对应ADR 0007的实验一至三。

通用的秩IC、五分组、中性化和Fama-MacBeth回归在factor_tests.py里，这里只放实验一至三另外需要的：
各持有月的秩IC、季度建仓月、Romano–Wolf多重检验校正、按分歧分两半的五分组和评分乘分歧的交互项。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch.bootstrap import StationaryBootstrap
from scipy.stats import norm

from factor_tests import NW_LAGS, monthly_ic, quintile_returns, winsorize_zscore

# 季度建仓的月份：每年1、4、7、10月末
REBALANCE_MONTHS = (1, 4, 7, 10)


def rebalance_months(month_end: pd.Series) -> pd.Series:
    """标记季度建仓的月末。"""
    return pd.Series(pd.DatetimeIndex(month_end).month.isin(REBALANCE_MONTHS), index=month_end.index)


def quarterly_nw_lags(n_periods: int) -> int:
    """按季度建仓、持有期不重叠的序列的Newey-West滞后阶数：floor(4×(T/100)^(2/9))，见ADR 0007。"""
    return int(np.floor(4 * (n_periods / 100) ** (2 / 9)))


def horizon_ic(df: pd.DataFrame, signal: str, labels: list[str], min_obs: int = 30) -> pd.DataFrame:
    """信号与建仓后各月单月收益的月度秩IC，行为月末，列为各月收益。

    只保留每一列都有IC的月份，各持有月用同一批月份比较，衰减不会混进样本期的差异。
    """
    ic = pd.DataFrame({label: monthly_ic(df, signal, label, min_obs) for label in labels})
    return ic.dropna()


def decay_check(ic_means: pd.Series) -> dict:
    """实验六的衰减规则：第2、3个月秩IC均值的平均绝对值是否不到第1个月绝对值的一半。

    ic_means以持有月1、2、3为索引。
    """
    first = abs(ic_means[1])
    later = (abs(ic_means[2]) + abs(ic_means[3])) / 2
    return {"第1个月绝对值": first, "第2、3个月平均绝对值": later, "比值": later / first,
            "明显衰减": bool(later < first / 2)}


def romano_wolf_stepdown(t_obs: np.ndarray, t_boot: np.ndarray) -> np.ndarray:
    """Romano–Wolf逐步法的校正p值，双侧。

    t_obs为各假设的检验统计量；t_boot每行是一次自助抽样、已按原样本均值中心化的统计量。
    按|t|从大到小逐个检验，第k步只和尚未检验的假设的|t*|最大值比较；p值逐步取大，保证单调。
    """
    t_obs, t_boot = np.abs(np.asarray(t_obs, float)), np.abs(np.asarray(t_boot, float))
    order = np.argsort(-t_obs)
    p = np.empty(len(t_obs))
    prev = 0.0
    for k, j in enumerate(order):
        max_rest = t_boot[:, order[k:]].max(axis=1)
        prev = max(prev, float((max_rest >= t_obs[j]).mean()))
        p[j] = prev
    return p


def romano_wolf(series: pd.DataFrame, lags: int = NW_LAGS, block: int | None = None, reps: int = 10000,
                seed: int = 0) -> pd.DataFrame:
    """对几条时间序列的均值同时检验是否为0，用Romano–Wolf逐步法校正多重检验。

    统计量为均值除以Newey-West标准误。自助抽样用平稳块自助法，各列按同一组下标抽样，保留它们之间的
    相关；平均块长默认取滞后阶数加1。抽样统计量为抽样均值减原均值，再除以原样本的Newey-West标准误。
    只用各列都不缺失的期数。
    """
    data = series.dropna()
    x = data.to_numpy(dtype=float)
    means, ses = [], []
    for col in range(x.shape[1]):
        res = sm.OLS(x[:, col], np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        means.append(res.params[0])
        ses.append(res.bse[0])
    means, ses = np.array(means), np.array(ses)
    t_obs = means / ses
    bs = StationaryBootstrap(block or lags + 1, x, seed=seed)
    t_boot = np.array([(pos[0].mean(axis=0) - means) / ses for pos, _ in bs.bootstrap(reps)])
    return pd.DataFrame({"序列": data.columns, "期数": len(x), "均值": means, "NW_t值": t_obs,
                         "单独p值": 2 * norm.sf(np.abs(t_obs)), "RW_p值": romano_wolf_stepdown(t_obs, t_boot)})


def split_quintile_spread(df: pd.DataFrame, score: str, split: str, label: str = "ret_next",
                          n: int = 5) -> pd.DataFrame:
    """每个月按split的中位数把样本分成两半，各自按score做n组，返回两半的高减低收益和差。

    高于中位数的为高分歧一半，其余为低分歧一半。分组在每一半内部重新划分断点。
    """
    df = df.dropna(subset=[score, split, label])
    high = df[split] > df.groupby("month_end")[split].transform("median")
    out = pd.DataFrame({
        "低分歧高减低": quintile_returns(df[~high], score, label, n)["高减低"],
        "高分歧高减低": quintile_returns(df[high], score, label, n)["高减低"],
    })
    out["高减低之差"] = out["高分歧高减低"] - out["低分歧高减低"]
    return out


def interaction(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    """评分乘分歧的交互项：两个变量每月先缩尾、标准化，再相乘。任一个缺失的为缺失。"""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.dropna(subset=[a, b]).groupby("month_end"):
        out.loc[g.index] = winsorize_zscore(g[a]) * winsorize_zscore(g[b])
    return out
