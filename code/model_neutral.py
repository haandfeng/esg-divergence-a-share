"""实验四Ridge预测得分做行业规模中性化，规则见docs/adr/0017-neutralized-model-scores.md。

- neutralize_scores：每个建仓日把score对行业哑变量和对数流通市值做截面最小二乘回归，取残差替换score，
  沿用factor_tests.neutralize（含常数项、行业哑变量去掉一个）。
- holding_size_pct、style_summary：描述风格押注，即持仓对数流通市值在股票池内的排名百分位，和相对股票池的行业偏离度
  （single_signal.industry_deviation，ADR 0012的定义）。
"""
import pandas as pd

from build_ratings import percentile_rank
from factor_tests import neutralize
from single_signal import industry_deviation


def neutralize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """scores：month_end、code、score、industry、ln_mcap。返回同样的行，score换成中性化后的残差。"""
    if scores[["industry", "ln_mcap", "score"]].isna().any().any():
        raise ValueError("有股票缺行业、市值或得分")
    res = neutralize(scores, "score", min_obs=1)   # 每个建仓日600只以上，不设最少只数（ADR 0017）
    if res.isna().any():
        raise ValueError("有建仓日算不出中性化得分")
    return scores.assign(score=res.to_numpy())


def holding_size_pct(weights: pd.DataFrame, pool: pd.DataFrame, universe: pd.DataFrame) -> pd.Series:
    """每个建仓日持仓（按权重加权）的对数流通市值在股票池内的排名百分位(名次−0.5)/n。

    pool：股票池的month_end、code（weight列可有可无）；universe：提供ln_mcap。持仓不在股票池里就报错。
    """
    u = pool[["month_end", "code"]].merge(universe[["month_end", "code", "ln_mcap"]], on=["month_end", "code"],
                                          how="left", validate="1:1")
    if u["ln_mcap"].isna().any():
        raise ValueError("股票池里有股票缺流通市值")
    u["pct"] = u.groupby("month_end")["ln_mcap"].transform(percentile_rank)
    w = weights.merge(u[["month_end", "code", "pct"]], on=["month_end", "code"], how="left", validate="1:1")
    if w["pct"].isna().any():
        raise ValueError("有持仓不在股票池里")
    return (w["weight"] * w["pct"]).groupby(w["month_end"]).sum() / w.groupby("month_end")["weight"].sum()


def style_summary(port: pd.DataFrame, pool: pd.DataFrame, universe: pd.DataFrame) -> dict:
    """组合相对股票池的行业偏离度和持仓市值百分位，各建仓日平均。

    port、pool：month_end、code、weight；universe：month_end、code、ln_mcap、industry，至少覆盖股票池。
    持仓不在股票池里就报错（ADR 0017）。
    """
    inside = port.merge(pool[["month_end", "code"]], on=["month_end", "code"], how="left", indicator=True)
    if (inside["_merge"] != "both").any():
        raise ValueError("有持仓不在股票池里")
    dev = industry_deviation(port, pool, universe[["month_end", "code", "industry"]])
    by_date = dev.groupby("month_end")["权重差"].apply(lambda x: x.abs().sum() / 2)
    return {"行业偏离度": float(by_date.mean()), "持仓市值百分位": float(holding_size_pct(port, pool, universe).mean())}
