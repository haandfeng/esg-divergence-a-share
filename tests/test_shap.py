"""run_shap.py的单元测试：SHAP汇总的手算例子，以及种子平均后的SHAP满足可加性。"""
import numpy as np
import pandas as pd
import pytest

from models import LABEL, fit_xgb, predict
from run_shap import binned_mean, explain_model, mean_abs, pair_strength


def test_mean_abs_takes_absolute_value_before_averaging():
    # 两个样本、两个因子：因子1为1和-3，平均绝对值为2（先平均再取绝对值会得到1）；因子2为-2和4，平均绝对值为3
    values = np.array([[1.0, -2.0], [-3.0, 4.0]])
    assert mean_abs(values).tolist() == [2.0, 3.0]


def test_pair_strength_adds_both_halves_and_takes_absolute_value_per_sample():
    # 两个样本、两个因子。样本1：φ01=0.5、φ10=0.5，交互合计1.0；样本2：φ01=-1、φ10=-1，交互合计-2.0。
    # 非对角线 = (|1.0| + |-2.0|) / 2 = 1.5（只取一半会得到0.75，先平均再取绝对值会得到0.5）。
    # 对角线是主效应：因子0为(2, -4)，平均绝对值3；因子1为(1, 1)，平均绝对值1。
    inter = np.array([[[2.0, 0.5], [0.5, 1.0]],
                      [[-4.0, -1.0], [-1.0, 1.0]]])
    s = pair_strength(inter)
    assert s[0, 1] == pytest.approx(1.5) and s[1, 0] == pytest.approx(1.5)
    assert s[0, 0] == pytest.approx(3.0) and s[1, 1] == pytest.approx(1.0)


def test_binned_mean_uses_fixed_zero_to_one_edges_closed_on_the_right_and_includes_zero():
    # 五组等宽，边界固定为0、0.2、0.4、0.6、0.8、1，右闭，0落在第1组。
    # 第1组：0、0.15、0.2（0.2是右闭边界），y为1、3、5，均值3；第2组：0.3，y为7；第3组：0.5，y为9；
    # 第4组：0.7，y为11；第5组没有样本。
    # 若按数据范围0至0.7等分，0.15和0.2会落进第2组、0.3进第3组，样本数变成[1, 2, 1, 1, 1]；
    # 若漏掉include_lowest，0被丢弃，第1组样本数变成2；若边界左闭，0.2进第2组，第1组样本数也变成2。
    x = pd.Series([0.0, 0.15, 0.2, 0.3, 0.5, 0.7])
    y = pd.Series([1.0, 3.0, 5.0, 7.0, 9.0, 11.0])
    out = binned_mean(x, y)
    assert out["样本数"].tolist() == [3, 1, 1, 1, 0]
    assert out.loc[1, "SHAP均值"] == pytest.approx(3.0)
    assert out.loc[2, "SHAP均值"] == pytest.approx(7.0)
    assert out.loc[3, "SHAP均值"] == pytest.approx(9.0)
    assert out.loc[4, "SHAP均值"] == pytest.approx(11.0)
    assert np.isnan(out.loc[5, "SHAP均值"])


def test_explain_model_averages_seeds_and_satisfies_additivity_with_the_averaged_score():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.random(400), "b": rng.random(400), "c": rng.random(400)})
    df[LABEL] = df["a"] + df["a"] * df["b"] + rng.normal(scale=0.1, size=400)
    model = fit_xgb(df, ["a", "b", "c"], seeds=[0, 1, 2], max_depth=3, n_estimators=30, min_child_weight=5)
    e = explain_model(model, df[["a", "b", "c"]].to_numpy())
    score = predict(model, df).to_numpy()
    # 基准值 + 各因子SHAP之和 = 3个模型预测的平均；只取第一个种子的SHAP做不到这一点
    assert e["base"] + e["values"].sum(axis=1) == pytest.approx(score, abs=1e-4)
    assert e["by_seed"].shape == (3, 400, 3)
    assert e["values"] == pytest.approx(e["by_seed"].mean(axis=0))
    first_only = e["base"] + e["by_seed"][0].sum(axis=1)
    assert np.abs(first_only - score).max() > 1e-3
    # 交互值按行加总等于SHAP值；a与b有乘积项，它们之间的交互应明显大于a与c之间的
    assert e["interaction"].sum(axis=2) == pytest.approx(e["values"], abs=1e-4)
    s = pair_strength(e["interaction"])
    assert s[0, 1] > 3 * s[0, 2]
