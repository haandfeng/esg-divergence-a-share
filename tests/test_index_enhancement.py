import numpy as np
import pandas as pd
import pytest

from index_enhancement import cap_active, ex_ante_te, tilt_weights


def _bench():
    # 6只成分股：a至e参与排序，f是金融股，不参与
    return pd.DataFrame({"code": list("abcdef"), "weight": [0.1, 0.1, 0.2, 0.2, 0.1, 0.3]})


def _ranked():
    # 信号越低越偏好：a最低，e最高
    return pd.DataFrame({"code": list("abcde"), "signal": [-2.0, -1.0, 0.0, 1.0, 2.0]})


def test_tilt_weights_hand_computed():
    # 5只×0.2=1只每端。a加仓0.1×1.5=0.15，e减仓0.1×0.5=0.05，b、c、d不变；
    # 参与排序的合计原为0.7，加减后0.15+0.1+0.2+0.2+0.05=0.7，缩放比例为1；f保持0.3
    out = tilt_weights(_bench(), _ranked(), flip=False, a=0.5).set_index("code")["weight"]
    assert out.to_dict() == pytest.approx({"a": 0.15, "b": 0.1, "c": 0.2, "d": 0.2, "e": 0.05, "f": 0.3})
    assert out.sum() == pytest.approx(1.0)


def test_tilt_weights_flip_and_rescale():
    # 翻转后偏好高信号：e加仓、a减仓。改指数权重使加减不对称：a=0.05、e=0.15，其余同上
    bench = pd.DataFrame({"code": list("abcdef"), "weight": [0.05, 0.1, 0.2, 0.2, 0.15, 0.3]})
    out = tilt_weights(bench, _ranked(), flip=True, a=0.5).set_index("code")["weight"]
    # 加减后：a=0.025，e=0.225，合计0.025+0.1+0.2+0.2+0.225=0.75，要缩放回0.7，比例0.7/0.75
    s = 0.7 / 0.75
    assert out["a"] == pytest.approx(0.025 * s)
    assert out["e"] == pytest.approx(0.225 * s)
    assert out["c"] == pytest.approx(0.2 * s)
    assert out["f"] == pytest.approx(0.3)   # 不参与排序的不缩放
    assert out.sum() == pytest.approx(1.0)


def test_ex_ante_te_hand_computed():
    # 主动权重x=+0.1、y=−0.1；两天日收益x为1%和−1%，y为0：主动日收益0.001和−0.001，
    # 样本标准差为0.001×√2，年化乘√250
    daily = pd.DataFrame({"x": [0.01, -0.01], "y": [0.0, 0.0]})
    te = ex_ante_te(pd.Series({"x": 0.1, "y": -0.1}), daily)
    assert te == pytest.approx(0.001 * np.sqrt(2) * np.sqrt(250))


def test_cap_active_scales_only_when_above_cap():
    bench = pd.DataFrame({"code": ["x", "y"], "weight": [0.5, 0.5]})
    port = pd.DataFrame({"code": ["x", "y"], "weight": [0.7, 0.3]})
    out, scale = cap_active(bench, port, te=0.06, cap=0.03)
    assert scale == pytest.approx(0.5)
    assert out.set_index("code")["weight"].to_dict() == pytest.approx({"x": 0.6, "y": 0.4})
    same, scale = cap_active(bench, port, te=0.02, cap=0.03)
    assert scale == 1.0
    assert same.set_index("code")["weight"].to_dict() == pytest.approx({"x": 0.7, "y": 0.3})
