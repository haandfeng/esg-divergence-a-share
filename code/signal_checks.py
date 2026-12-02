"""新信号的单因子检验和季度单信号组合，供ADR 0016、0018、0019的事后加做共用。

- prepare：在第二轮的共同有效样本（run_single_signal.load_common）上并入新信号，只留新信号都不缺的股票月份，
  再在这个样本内每月对行业哑变量和对数流通市值回归取残差，列名加_neu。
- ic_checks：中性值与下月收益的月度秩IC（NW滞后3阶）、五分组高减低，family里的信号一起做Romano–Wolf校正，
  做法同实验二（run_esg_signals.analyze）。
- portfolio_checks：季度建仓的单信号组合，选股、方向规则、成本和统计同ADR 0008（run_single_signal），
  股票池为这个样本中剔除月末涨停的股票。
"""
import numpy as np
import pandas as pd

import run_single_signal as ss
from esg_signals import romano_wolf
from factor_tests import ic_summary, monthly_ic, neutralize, nw_mean_t, quintile_returns
from single_signal import pool_weights, signal_weights

RW_REPS = 10000
WEIGHTINGS = {"equal": "等权", "mcap": "按市值加权"}


def prepare(signals: pd.DataFrame, cols: list[str], start: str = "2019-01") -> pd.DataFrame:
    """signals：month_end、code和cols。返回共同有效样本并入cols、cols都不缺的行，加cols各自的中性值。"""
    base = ss.load_common(start=start)
    df = base.merge(signals[["month_end", "code", *cols]], on=["month_end", "code"], how="inner", validate="1:1")
    df = df.dropna(subset=cols).reset_index(drop=True)
    for c in cols:
        df[f"{c}_neu"] = neutralize(df, c)
    if df[[f"{c}_neu" for c in cols]].isna().any().any():
        raise ValueError("有股票月份算不出中性值")
    return df


def ic_checks(df: pd.DataFrame, names: dict, family: list[str], seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """names：{信号列: 名称}，信号列是已中性化的列。返回秩IC表（family内带RW_p值）和五分组表。"""
    ic_rows, q_rows, series = [], [], {}
    for c, name in names.items():
        ic = monthly_ic(df, c)
        series[c] = ic
        ic_rows.append({"信号": name, **ic_summary(ic)})
        g = quintile_returns(df, c)
        mean, t = nw_mean_t(g["高减低"])
        q_rows.append({"信号": name, **{f"第{i}组(%)": g[i].mean() * 100 for i in range(1, 6)},
                       "高减低(%)": mean * 100, "高减低NW_t值": t, "月数": len(g)})
    ic_tab = pd.DataFrame(ic_rows)
    ic_tab["RW_p值"] = np.nan
    if len(family) > 1:
        rw = romano_wolf(pd.DataFrame({names[c]: series[c] for c in family}), reps=RW_REPS, seed=seed)
        ic_tab["RW_p值"] = ic_tab["信号"].map(rw.set_index("序列")["RW_p值"])
    return ic_tab, pd.DataFrame(q_rows)


def portfolio_checks(df: pd.DataFrame, specs: dict, families: list[list[str]], monthly, calendar, bench_m,
                     start: str, eval_from: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """specs：{组合名: (信号列, rule, flip_if, 信号名)}，rule和flip_if同run_single_signal.PORTFOLIOS。

    families：每种加权方式下一起做Romano–Wolf校正的组合名列表，不在任何族里的组合单独报告（RW_p值留空）。
    返回绩效表、相对同样加权股票池的收益差表和方向表。
    """
    signals = {}
    for sig, _, flip_if, sname in specs.values():
        signals[sig] = flip_if
        ss.SIGNAL_NAMES.setdefault(sig, sname)
    k, _, evals, dates, lags, bench, flips, dir_tab = ss.freq_setup(
        df, "季度", monthly, calendar, bench_m, signals=signals, start=start, eval_from=eval_from)
    perf, diffs = [], []
    for w, wname in WEIGHTINGS.items():
        runs = {"股票池": ss.run_weights(pool_weights(evals, weighting=w), evals)}
        for pname, (sig, rule, _, _) in specs.items():
            runs[pname] = ss.run_weights(signal_weights(evals, sig, rule, flips[sig], weighting=w), evals)
        nets = {n: r["port"].set_index("month_end")["net"] for n, r in runs.items()}
        for n, r in runs.items():
            if not r["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
                raise ValueError(f"{wname}{n}的建仓日与评估期不一致")
            perf.append({"加权方式": wname, "组合": n, **ss.perf_row(r["port"], nets["股票池"], bench, k)})
        done = set()
        for fam in families:
            diffs.append(ss.diff_rows({n: nets[n] for n in fam}, nets["股票池"], "季度", lags, wname))
            done |= set(fam)
        alone = [n for n in specs if n not in done]
        for n in alone:
            d = ss.diff_rows({n: nets[n]}, nets["股票池"], "季度", lags, wname)
            diffs.append(d.assign(RW_p值=np.nan))
    return pd.DataFrame(perf), pd.concat(diffs, ignore_index=True), dir_tab
