"""Ridge得分中性化（ADR 0017）的单元测试，预期值手算。"""
import numpy as np
import pandas as pd
import pytest

from model_neutral import holding_size_pct, neutralize_scores, style_summary


def test_neutralize_scores_removes_industry_and_size():
    # 得分 = 行业效应 + 2×ln_mcap + 残差；残差在每个行业内和为0且与ln_mcap不相关时，中性化得分就是残差
    d = pd.Timestamp("2021-01-29")
    n = 60
    rng = np.random.default_rng(0)
    ind = np.repeat(["A", "B", "C"], n // 3)
    ln = rng.normal(size=n)
    e = rng.normal(size=n)
    df = pd.DataFrame({"month_end": d, "code": [f"s{i}" for i in range(n)], "industry": ind, "ln_mcap": ln})
    # 先把e对行业和ln_mcap回归取残差，构造出精确的“真实残差”
    X = np.column_stack([pd.get_dummies(ind).to_numpy(float), ln])
    resid = e - X @ np.linalg.lstsq(X, e, rcond=None)[0]
    df["score"] = np.where(ind == "A", 1.0, np.where(ind == "B", -3.0, 0.5)) + 2 * ln + resid
    out = neutralize_scores(df)
    assert out["score"].to_numpy() == pytest.approx(resid, abs=1e-10)
    assert list(out["code"]) == list(df["code"])


def test_holding_size_pct_hand_calculated():
    d = pd.Timestamp("2021-01-29")
    universe = pd.DataFrame({"month_end": d, "code": list("abcde"), "ln_mcap": [1.0, 4.0, 2.0, 3.0, 9.0]})
    # e月末涨停，在评估样本里但不在股票池里；股票池a至d内ln_mcap的排名百分位(名次−0.5)/4：
    # a=0.125，c=0.375，d=0.625，b=0.875。若在含e的五只里排，b变为0.7，结果不同。
    pool = pd.DataFrame({"month_end": d, "code": list("abcd"), "weight": 0.25})
    w = pd.DataFrame({"month_end": d, "code": ["b", "c"], "weight": [0.7, 0.3]})
    # 0.7×0.875+0.3×0.375=0.725；不加权为0.625
    assert holding_size_pct(w, pool, universe).loc[d] == pytest.approx(0.725)


def test_holding_outside_pool_raises():
    d = pd.Timestamp("2021-01-29")
    universe = pd.DataFrame({"month_end": d, "code": list("abcde"), "ln_mcap": [1.0, 4.0, 2.0, 3.0, 9.0],
                             "industry": ["X", "X", "Y", "Y", "Y"]})
    pool = pd.DataFrame({"month_end": d, "code": list("abcd"), "weight": 0.25})
    port = pd.DataFrame({"month_end": d, "code": ["a", "e"], "weight": [0.5, 0.5]})
    with pytest.raises(ValueError, match="不在股票池"):
        style_summary(port, pool, universe)
    with pytest.raises(ValueError, match="不在股票池"):
        holding_size_pct(port, pool, universe)


def test_style_summary_industry_deviation():
    d = pd.Timestamp("2021-01-29")
    universe = pd.DataFrame({"month_end": d, "code": list("abcd"), "ln_mcap": [1.0, 4.0, 2.0, 3.0],
                             "industry": ["X", "X", "Y", "Y"]})
    pool = pd.DataFrame({"month_end": d, "code": list("abcd"), "weight": 0.25})
    port = pd.DataFrame({"month_end": d, "code": ["a", "b", "c"], "weight": [0.5, 0.3, 0.2]})
    s = style_summary(port, pool, universe)
    # 组合X行业0.8、Y行业0.2，股票池各0.5：偏离度=(0.3+0.3)/2=0.3
    assert s["行业偏离度"] == pytest.approx(0.3)
    # 0.5×0.125+0.3×0.875+0.2×0.375=0.4
    assert s["持仓市值百分位"] == pytest.approx(0.4)
