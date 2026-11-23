"""实验六每月调仓的信息集对照：训练窗口、调参的验证月份，以及infoset.py按月使用时的参数。"""
import numpy as np
import pandas as pd
import pytest

from infoset import LABEL, tune_q, walk_forward_q
from run_monthly_infoset import MIN_TRAIN, N_INIT


def monthly_frame(n_months: int, n_stocks: int = 10) -> pd.DataFrame:
    """2019年1月起n_months个月末、每月n_stocks只股票，特征x为1至n_stocks的排名百分位。"""
    dates = pd.date_range("2019-01-31", periods=n_months, freq="ME")
    rows = [{"month_end": d, "code": f"s{i}", "x": (i + 1) / n_stocks} for d in dates for i in range(n_stocks)]
    return pd.DataFrame(rows)


def test_monthly_retraining_uses_only_months_whose_next_month_return_is_realized():
    # 26个月末（2019-01至2021-02），首次训练24个月：2021年1月末用2019-01至2020-12训练，
    # 2月末再加上2021年1月。1月的下月收益到2月末收盘才实现，所以1月末训练不能含1月本身；
    # 把预测当月也放进训练（<=）时训练月数会是25和26
    df = monthly_frame(26)
    df[LABEL] = df["x"]
    dates = sorted(df["month_end"].unique())
    seen = []

    def fit(train, features):
        seen.append(sorted(train["month_end"].unique()))
        return None

    scores, windows = walk_forward_q(df, ["x"], fit, lambda model, test: test["x"], n_init=N_INIT)
    assert N_INIT == 24
    assert [len(s) for s in seen] == [24, 25]
    assert seen[0][0] == pd.Timestamp("2019-01-31") and seen[0][-1] == pd.Timestamp("2020-12-31")
    assert seen[1][-1] == pd.Timestamp("2021-01-31")
    assert sorted(scores["month_end"].unique()) == dates[24:]
    assert windows["train_dates"].tolist() == [24, 25]


def test_tuning_validates_twelve_times_on_2020_months_with_the_earlier_months_as_training():
    # 首次训练窗口24个月。12次验证：用前12个月（2019年）训练、预测2020年1月，……，用前23个月训练、预测2020年12月。
    # 误把最少训练月数写成11时会多出2019年12月一次验证；写成13时会少掉2020年1月
    df = monthly_frame(30)
    df[LABEL] = df["x"]
    df["ret_next"] = df["x"]
    dates = sorted(df["month_end"].unique())
    log = []

    def fit(train, features, sign):
        return {"sign": sign, "train": sorted(train["month_end"].unique())}

    def predict(model, test):
        log.append((model["train"], test["month_end"].iloc[0]))
        return model["sign"] * test["x"]

    best, table = tune_q(df, ["x"], fit, predict, [{"sign": 1}], n_init=N_INIT, min_train=MIN_TRAIN,
                         ret="ret_next")
    assert MIN_TRAIN == 12
    valid = [m for _, m in log]
    assert valid == list(pd.date_range("2020-01-31", "2020-12-31", freq="ME"))
    for train, m in log:
        assert train == [d for d in dates if d < m]
    assert table["验证期数"].tolist() == [12]


def test_rebalance_dates_can_keep_every_month():
    from infoset import rebalance_dates
    months = pd.to_datetime(["2018-12-28", "2019-01-31", "2019-02-28", "2019-03-29", "2026-01-30"])
    out = rebalance_dates(months, "2019-01", "2025-12", months=range(1, 13))
    assert list(out) == list(pd.to_datetime(["2019-01-31", "2019-02-28", "2019-03-29"]))


def test_build_features_ranks_the_given_return_column():
    # 标签按ret_next排名：0.3、0.1、0.2得1、1/3、2/3；按ret_3m排名会是1/3、2/3、1
    from infoset import build_features
    df = pd.DataFrame({"month_end": pd.Timestamp("2021-01-29"), "code": list("abc"), "f1": [1.0, 2.0, 3.0],
                       "lv": [1.0, 2.0, 3.0], "dv": [3.0, 2.0, 1.0], "ret_next": [0.3, 0.1, 0.2],
                       "ret_3m": [0.0, 0.1, 0.2]})
    out = build_features(df, ["f1"], level="lv", div="dv", ret="ret_next")
    assert out[LABEL].tolist() == pytest.approx([1.0, 1 / 3, 2 / 3])


def test_bench_over_one_month_is_the_monthly_return():
    from infoset import quarterly_bench
    monthly = pd.Series([0.1, 0.2, 0.3], index=pd.to_datetime(["2021-01-29", "2021-02-26", "2021-03-31"]))
    out = quarterly_bench(monthly, pd.to_datetime(["2021-02-26", "2021-03-31"]), horizon=1)
    assert out.tolist() == pytest.approx([0.2, 0.3])


def test_monthly_performance_annualizes_with_twelve_periods():
    # 12个月，扣费后收益交替0.02、−0.01，基准0：净值(1.02×0.99)^6=1.010^6，年化即为12期累计1.0612−1。
    # 超额收益均值0.005，样本标准差√(12×0.015²/11)=0.015667，信息比率0.005/0.015667×√12=1.1055；
    # 按季度√4算会是0.638
    from infoset import quarterly_performance
    idx = pd.date_range("2021-01-31", periods=12, freq="ME")
    net = [0.02, -0.01] * 6
    port = pd.DataFrame({"month_end": idx, "net": net, "turnover": 0.5})
    out = quarterly_performance(port, pd.Series(0.0, index=idx), periods_per_year=12)
    assert out["年化收益"] == pytest.approx((1.02 * 0.99) ** 6 - 1)
    assert out["信息比率"] == pytest.approx(0.005 / np.sqrt(12 * 0.015 ** 2 / 11) * np.sqrt(12))


def test_portfolio_and_long_short_use_the_given_return_column():
    # 5只股票取前1只；按ret_next算，持有s4收益0.1，扣费后0.9985×1.1−1。多空为前1减后1：0.1−0=0.1
    from infoset import long_short, quarterly_portfolio
    df = pd.DataFrame({"month_end": pd.Timestamp("2021-01-29"), "code": [f"s{i}" for i in range(5)],
                       "score": np.arange(5.0), "ret_next": [0.0, 0.0, 0.0, 0.0, 0.1], "can_buy": True})
    port = quarterly_portfolio(df, ret="ret_next")["port"]
    assert port["net"].tolist() == pytest.approx([0.9985 * 1.1 - 1])
    assert long_short(df, frac=0.2, ret="ret_next").tolist() == pytest.approx([0.1])
