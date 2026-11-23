"""div_volatility.py的单元测试，对应ADR 0009，预期值都在注释里手算。"""
import numpy as np
import pandas as pd
import pytest

from div_volatility import CONTROLS, future_vol, vol_fm_coefs, vol_quintiles

JAN, FEB, MAR, APR = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29", "2024-04-30"])


def toy_panel():
    """四个月末的面板，行故意打乱。

    A四个月都在，vol依次为1、2、3、4；B二月不在面板里，一、三、四月为10、30、40；C只在一月，为100。
    月末日历取自整个面板，四个月都有股票，所以日历是一至四月。
    """
    rows = [(APR, "A", 4.0), (JAN, "C", 100.0), (MAR, "B", 30.0), (JAN, "A", 1.0), (FEB, "A", 2.0),
            (JAN, "B", 10.0), (APR, "B", 40.0), (MAR, "A", 3.0)]
    return pd.DataFrame(rows, columns=["month_end", "code", "vol_20d"])


def test_future_vol_aligns_by_code_and_calendar_month():
    out = future_vol(toy_panel(), 1).set_index(["month_end", "code"])["vol_f1"]
    # A：一月取二月的2，二月取三月的3，三月取四月的4，四月之后没有月末，缺失。
    assert out[(JAN, "A")] == 2.0 and out[(FEB, "A")] == 3.0 and out[(MAR, "A")] == 4.0
    assert np.isnan(out[(APR, "A")])
    # B二月不在面板里，一月的下月波动为缺失。若按该股票的下一行取，会错拿三月的30。
    assert np.isnan(out[(JAN, "B")])
    # B三月取四月的40。C之后不在面板里，缺失；若按整张表错一行，C会拿到别的股票的值。
    assert out[(MAR, "B")] == 40.0
    assert np.isnan(out[(JAN, "C")])
    # 输出与输入的股票月份一一对应
    assert len(out) == len(toy_panel()) and out.index.is_unique


def test_future_vol_skips_k_calendar_months():
    out = future_vol(toy_panel(), 2).set_index(["month_end", "code"])["vol_f2"]
    # 第2个月末：A一月取三月的3、二月取四月的4；B一月取三月的30，二月不在面板里不影响。
    assert out[(JAN, "A")] == 3.0 and out[(FEB, "A")] == 4.0
    assert out[(JAN, "B")] == 30.0
    assert np.isnan(out[(MAR, "A")]) and np.isnan(out[(MAR, "B")])
    out3 = future_vol(toy_panel(), 3).set_index(["month_end", "code"])["vol_f3"]
    assert out3[(JAN, "A")] == 4.0 and out3[(JAN, "B")] == 40.0
    assert np.isnan(out3[(FEB, "A")])


def regression_month(month_end):
    """一个月120只股票，之后的波动恰好等于当月波动，信号=当月波动+与它无关的噪声。

    当月波动取1、2、3、4，噪声取−0.5、0、0.5，12种组合各10只；每种组合内对数市值0、1交替，
    前5只为行业X、后5只为行业Y。每个变量的最小值、最大值都至少有10只，1%和99%分位缩尾不改变数值。
    """
    vol, noise, rep = np.meshgrid([1.0, 2.0, 3.0, 4.0], [-0.5, 0.0, 0.5], np.arange(10), indexing="ij")
    vol, noise, rep = vol.ravel(), noise.ravel(), rep.ravel()
    return pd.DataFrame({"month_end": month_end, "vol_20d": vol, "sig": vol + noise,
                         "ln_mcap": (rep % 2).astype(float), "industry": np.where(rep < 5, "X", "Y"),
                         "vol_f1": vol})


def test_fama_macbeth_controls_current_volatility():
    df = pd.concat([regression_month(JAN), regression_month(FEB)], ignore_index=True)
    coefs = vol_fm_coefs(df, "sig", "vol_f1")
    assert "vol_20d" in CONTROLS and "ln_mcap" in CONTROLS
    assert list(coefs.columns) == ["sig", "vol_20d", "ln_mcap"]
    # 控制当月波动后，之后的波动完全由当月波动解释，信号的系数为0。
    # 若漏了当月波动这个控制变量，信号与当月波动相关，系数为正，测试失败。
    assert coefs["sig"].to_numpy() == pytest.approx([0.0, 0.0], abs=1e-10)
    # 当月波动标准化后的系数等于它的样本标准差：总体方差(1+4+9+16)/4−2.5²=1.25，样本方差1.25×120/119。
    assert coefs["vol_20d"].to_numpy() == pytest.approx([np.sqrt(1.25 * 120 / 119)] * 2)
    assert coefs["ln_mcap"].to_numpy() == pytest.approx([0.0, 0.0], abs=1e-10)


def test_vol_quintiles_report_raw_volatility_levels():
    # 一个月50只，信号为0至49，之后的波动=信号/10。五组各10只：第1组信号0至9，平均波动0.45；
    # 第5组40至49，平均4.45；高减低4.0。若沿用收益的超额口径（减去当月平均2.45），第1组会变成−2.0。
    df = pd.DataFrame({"month_end": JAN, "sig": np.arange(50.0), "vol_f1": np.arange(50.0) / 10})
    out = vol_quintiles(df, "sig", "vol_f1").iloc[0]
    assert out[1] == pytest.approx(0.45)
    assert out[5] == pytest.approx(4.45)
    assert out["高减低"] == pytest.approx(4.0)
