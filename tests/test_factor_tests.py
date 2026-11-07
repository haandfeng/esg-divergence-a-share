"""factor_tests.py的单元测试：用已知关系的模拟数据检查IC、分组收益和Fama-MacBeth回归。"""
import numpy as np
import pandas as pd
import pytest

from factor_tests import fama_macbeth, ic_summary, monthly_ic, neutralize, quintile_returns, winsorize_zscore


def simulated_panel(beta=0.01, months=36, stocks=300, seed=0):
    """下月收益 = beta × 因子 + 噪声；另有一个与收益无关的因子。"""
    rng = np.random.default_rng(seed)
    rows = []
    for m in pd.date_range("2020-01-31", periods=months, freq="ME"):
        f = rng.normal(size=stocks)
        noise_factor = rng.normal(size=stocks)
        ret = beta * f + rng.normal(scale=0.05, size=stocks)
        rows.append(pd.DataFrame({"month_end": m, "code": [f"s{i}" for i in range(stocks)],
                                  "f": f, "z": noise_factor, "ret_next": ret,
                                  "ln_mcap": rng.normal(22, 1, stocks),
                                  "industry": rng.choice(["A", "B", "C"], stocks)}))
    return pd.concat(rows, ignore_index=True)


def test_winsorize_zscore_standardizes_and_clips():
    x = pd.Series(np.r_[np.random.default_rng(1).normal(size=999), 1e6])
    z = winsorize_zscore(x)
    assert z.mean() == pytest.approx(0, abs=1e-12) and z.std() == pytest.approx(1)
    # 极端值被压到99%分位数，标准化后与正态分布的上尾相当，而不是几十个标准差
    assert z.iloc[-1] < 4


def test_ic_detects_a_true_relation_and_not_a_false_one():
    df = simulated_panel()
    good, noise = ic_summary(monthly_ic(df, "f")), ic_summary(monthly_ic(df, "z"))
    assert good["IC均值"] > 0.1 and good["NW_t值"] > 5
    assert abs(noise["NW_t值"]) < 3


def test_quintile_spread_is_positive_and_monotonic_for_a_true_factor():
    q = quintile_returns(simulated_panel(), "f")
    means = q[[1, 2, 3, 4, 5]].mean()
    assert means.is_monotonic_increasing
    assert q["高减低"].mean() > 0


def test_fama_macbeth_recovers_the_standardized_coefficient():
    out = fama_macbeth(simulated_panel(), ["f", "z"]).set_index("变量")
    # 因子本身标准差为1，缩尾后标准差略小，系数应接近0.01
    assert out.loc["f", "系数均值"] == pytest.approx(0.01, rel=0.15)
    assert abs(out.loc["z", "NW_t值"]) < 3


def test_neutralized_factor_is_orthogonal_to_size_and_industry():
    df = simulated_panel(months=3)
    df["g"] = df["f"] + 0.5 * (df["ln_mcap"] - 22) + df["industry"].map({"A": 1.0, "B": 0.0, "C": -1.0})
    df["g_neutral"] = neutralize(df, "g")
    for _, m in df.groupby("month_end"):
        assert abs(np.corrcoef(m["g_neutral"], m["ln_mcap"])[0, 1]) < 1e-8
        assert m.groupby("industry")["g_neutral"].mean().abs().max() < 1e-8


def test_quintile_raw_returns_without_demeaning():
    # 50只股票，得分越高收益越高；每组10只，第k组的收益为(10k − 5.5)/1000
    df = pd.DataFrame({"month_end": pd.Timestamp("2022-01-28"), "s": range(50),
                       "ret_next": [i / 1000 for i in range(50)]})
    q = quintile_returns(df, "s", excess=False).iloc[0]
    assert q[1] == pytest.approx(0.0045) and q[5] == pytest.approx(0.0445)
    assert q["高减低"] == pytest.approx(0.04)
