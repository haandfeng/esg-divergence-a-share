"""单因子检验和回测共用的数据：月度面板合并ESG数据，以及共同有效样本的筛选规则。

- load_months：研究样本的每个股票月份一行，含传统因子、下月收益、交易状态和各口径的ESG变量，
  只取START以后的调仓月。不按下月收益是否存在筛选，需要标签的地方自己筛。
- available_factors：季度财报下载完之前，成长和杠杆因子缺失太多，暂不纳入。这一规则只看数据
  是否取到，与因子表现无关。
- common_sample：机构组合各家都有评级、所用因子都不缺失的股票月份，即共同有效样本。
"""
import pandas as pd

from build_panel import FACTORS
from common import PROCESSED

START = pd.Timestamp("2020-01-01")
MAX_MISSING = 0.30


def load_months(start: pd.Timestamp = START) -> pd.DataFrame:
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    esg = pd.read_parquet(PROCESSED / "esg_monthly.parquet")
    df = panel.merge(esg, on=["month_end", "code"], how="inner")
    return df[df["month_end"] >= start].reset_index(drop=True)


def available_factors(df: pd.DataFrame, factors=FACTORS, max_missing: float = MAX_MISSING) -> list[str]:
    """缺失率不超过max_missing的传统因子，保持factors里的顺序。"""
    return [f for f in factors if df[f].isna().mean() <= max_missing]


def common_sample(df: pd.DataFrame, features: list[str], ok_col: str = "ok") -> pd.DataFrame:
    """机构组合各家都有评级（ok_col为真）、features都不缺失的股票月份。"""
    keep = df[ok_col] & df[features].notna().all(axis=1)
    return df[keep].reset_index(drop=True)
