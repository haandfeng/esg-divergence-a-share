import numpy as np
import pandas as pd
import pytest

from backtest import select_portfolio
from run_supplementary import months_from, risk_metrics, screen_low_esg


def test_screen_low_esg_removes_the_bottom_fifth_and_keeps_the_holding_count():
    m = pd.Timestamp("2022-01-28")
    sample = pd.DataFrame({"month_end": m, "code": list("abcde"), "esg_level": [1.0, 2.0, 3.0, 4.0, 5.0]})
    # 排名百分位依次为0.2、0.4、0.6、0.8、1.0；ESG最低的a得分最高，剔除前会被选中
    scores = pd.DataFrame({"month_end": m, "code": list("abcde"), "score": [0.9, 0.5, 0.8, 0.1, 0.2],
                           "can_buy": True})
    out = screen_low_esg(scores, sample, frac=0.2)
    assert out.loc[out["code"] == "a", "score"].item() == -np.inf    # 恰在0.2上也剔除；用<会留下a
    assert out.loc[out["code"] != "a", "score"].tolist() == [0.5, 0.8, 0.1, 0.2]
    assert select_portfolio(scores)["code"].tolist() == ["a"]
    picked = select_portfolio(out)
    assert picked["code"].tolist() == ["c"] and picked["weight"].tolist() == [1.0]   # 5只的20%，仍是1只
    with pytest.raises(ValueError, match="找不到"):
        screen_low_esg(scores, sample.iloc[1:], frac=0.2)


def test_risk_metrics_downside_volatility_and_down_month_mean_by_hand():
    months = pd.to_datetime(["2022-01-28", "2022-02-28", "2022-03-31", "2022-04-29"])
    port = pd.DataFrame({"month_end": months, "net": [0.02, -0.03, 0.01, -0.04], "turnover": 0.3})
    bench = pd.Series([0.01, -0.02, -0.01, 0.03], index=months)
    out = risk_metrics(port, bench)
    # 下行部分为0、-0.03、0、-0.04，平方均值(0.0009+0.0016)/4=0.000625，开方0.025，乘√12
    # 只对负值月份取均值会得到√0.00125≈0.0354，再乘√12，测试会失败
    assert out["下行波动率"] == pytest.approx(0.025 * np.sqrt(12))
    # 基准下跌的是第2、3个月，组合在这两个月为-0.03和0.01
    assert out["基准下跌月数"] == 2
    assert out["基准下跌月份平均收益"] == pytest.approx(-0.01)


def test_months_from_compares_by_month():
    port = pd.DataFrame({"month_end": pd.to_datetime(["2022-12-30", "2023-01-31", "2023-02-28"]), "net": 0.0})
    assert months_from(port, "2023-01")["month_end"].dt.strftime("%Y-%m").tolist() == ["2023-01", "2023-02"]
