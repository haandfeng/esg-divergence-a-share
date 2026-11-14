import pandas as pd
import pytest

from run_robustness import (chosen_from_tuning, check_against_main, interleave, sample_change, scaled_cost_ports,
                            with_rating_spec)

SMALL_GRIDS = {"Ridge": (None, [{"alpha": 0.1}, {"alpha": 1.0}, {"alpha": 10.0}]),
               "XGBoost": (None, [{"max_depth": 2, "n_estimators": 100, "min_child_weight": 50},
                                  {"max_depth": 4, "n_estimators": 100, "min_child_weight": 50}])}


def test_with_rating_spec_moves_the_chosen_spec_onto_the_main_columns():
    df = pd.DataFrame({"esg_level": [0.1], "esg_div": [0.2], "ok": [True],
                       "esg_level_4": [0.5], "esg_div_4": [0.6], "ok_4": [False], "ep": [9.0]})
    out = with_rating_spec(df, "_4")
    assert out.loc[0, "esg_level"] == 0.5 and out.loc[0, "esg_div"] == 0.6 and not out.loc[0, "ok"]
    assert out.loc[0, "ep"] == 9.0
    assert df.loc[0, "esg_level"] == 0.1                          # 原表不变
    assert with_rating_spec(df, "").equals(df)


def test_chosen_from_tuning_returns_the_selected_grid_entry_with_grid_types():
    # 选中的是各组的第2行，选第1行或取验证期IC最高的都会错；读CSV时整数列会变成浮点数
    tuning = pd.DataFrame([
        {"模型": "Ridge", "信息集": "基准", "alpha": 0.1, "选中": False},
        {"模型": "Ridge", "信息集": "基准", "alpha": 1.0, "选中": True},
        {"模型": "XGBoost", "信息集": "基准", "max_depth": 2.0, "n_estimators": 100.0, "min_child_weight": 50.0,
         "选中": False},
        {"模型": "XGBoost", "信息集": "基准", "max_depth": 4.0, "n_estimators": 100.0, "min_child_weight": 50.0,
         "选中": True},
    ])
    chosen = chosen_from_tuning(tuning, SMALL_GRIDS)
    assert chosen == {("Ridge", "基准"): {"alpha": 1.0},
                      ("XGBoost", "基准"): {"max_depth": 4, "n_estimators": 100, "min_child_weight": 50}}
    assert isinstance(chosen["XGBoost", "基准"]["max_depth"], int)
    tuning.loc[0, "选中"] = True
    with pytest.raises(ValueError, match="恰有一组"):
        chosen_from_tuning(tuning, SMALL_GRIDS)
    tuning.loc[[0, 1], "选中"] = [False, True]
    tuning.loc[1, "alpha"] = 2.5
    with pytest.raises(ValueError, match="找不到"):
        chosen_from_tuning(tuning, SMALL_GRIDS)


def toy_cost_case():
    # 第1个月A、B各0.5，收益0.10和0；第2个月（2023年6月，印花税减半前）全部换成B，收益0.04
    m1, m2 = pd.Timestamp("2023-05-31"), pd.Timestamp("2023-06-30")
    weights = pd.DataFrame({"month_end": [m1, m1, m2], "code": ["A", "B", "B"], "weight": [0.5, 0.5, 1.0]})
    sample = pd.DataFrame({"month_end": [m1, m1, m2], "code": ["A", "B", "B"], "ret_next": [0.10, 0.0, 0.04]})
    return {("M", "x"): {"holdings": weights.assign(score=1.0)}}, sample


def test_scaled_cost_ports_double_commission_and_stamp_duty_and_keep_the_holdings():
    results, sample = toy_cost_case()
    p1 = scaled_cost_ports(results, sample, 1)["M", "x"].set_index("month_end")
    p2 = scaled_cost_ports(results, sample, 2)["M", "x"].set_index("month_end")
    # 手算：第1个月买入1.0，成本1.0×0.0015，加倍后0.003；毛收益0.05
    assert p1.loc["2023-05-31", "cost"] == pytest.approx(0.0015)
    assert p2.loc["2023-05-31", "cost"] == pytest.approx(0.003)
    assert p2.loc["2023-05-31", "net"] == pytest.approx(0.997 * 1.05 - 1)
    # 第2个月调仓前A为0.5×1.1/1.05=0.5238095、B为0.4761905，全部换成B：卖出A，买入B 0.5238095，
    # 卖出还付印花税。加倍后佣金0.003、印花税0.002：0.5238095×0.003 + 0.5238095×(0.003+0.002)
    sold = 0.5 * 1.1 / 1.05
    assert p1.loc["2023-06-30", "cost"] == pytest.approx(sold * 0.0015 + sold * (0.0015 + 0.001))
    assert p2.loc["2023-06-30", "cost"] == pytest.approx(sold * 0.008)
    assert p2.loc["2023-06-30", "net"] == pytest.approx((1 - sold * 0.008) * 1.04 - 1)
    # 持仓不变，毛收益和换手率与成本无关
    assert p1["gross"].tolist() == pytest.approx(p2["gross"].tolist())
    assert p1["turnover"].tolist() == pytest.approx(p2["turnover"].tolist())


def test_scaled_cost_ports_double_the_stamp_duty_after_the_cut_too():
    # 与上一个例子相同，只是两个月都在2023年8月28日印花税减半之后：第2个月卖出A的税为0.0005，加倍后0.001
    results, sample = toy_cost_case()
    shift = {pd.Timestamp("2023-05-31"): pd.Timestamp("2023-09-29"),
             pd.Timestamp("2023-06-30"): pd.Timestamp("2023-10-31")}
    results = {k: {"holdings": r["holdings"].assign(month_end=r["holdings"]["month_end"].map(shift))}
               for k, r in results.items()}
    sample = sample.assign(month_end=sample["month_end"].map(shift))
    p1 = scaled_cost_ports(results, sample, 1)["M", "x"].set_index("month_end")
    p2 = scaled_cost_ports(results, sample, 2)["M", "x"].set_index("month_end")
    sold = 0.5 * 1.1 / 1.05
    assert p1.loc["2023-10-31", "cost"] == pytest.approx(sold * 0.0015 + sold * (0.0015 + 0.0005))
    assert p2.loc["2023-10-31", "cost"] == pytest.approx(sold * 0.003 + sold * (0.003 + 0.001))


def test_sample_change_counts_by_year_out_of_sample_and_overall():
    d = pd.Timestamp
    base = pd.DataFrame({"month_end": [d("2021-12-31")] * 2 + [d("2022-01-28")] * 2, "code": list("ABAB")})
    other = pd.DataFrame({"month_end": [d("2021-12-31"), d("2022-01-28"), d("2022-01-28")], "code": list("AAC")})
    out = sample_change(base, other, first_test="2022-01", last_test="2022-01").set_index("期间")
    # 2022年1月28日早于自然月末，样本外期按月份比较，仍应计入
    expected = {"2021": (2, 1, 1, 50.0, 0), "2022": (2, 2, 1, 50.0, 1),
                "样本外期2022-01至2022-01": (2, 2, 1, 50.0, 1), "全期": (4, 3, 2, 50.0, 1)}
    for label, (n_base, n_other, n_both, kept, new) in expected.items():
        row = out.loc[label]
        assert (row["主口径"], row["该口径"], row["共有"], row["新增"]) == (n_base, n_other, n_both, new)
        assert row["保留比例(%)"] == pytest.approx(kept)


def test_interleave_puts_each_groups_specs_next_to_each_other_in_spec_order():
    a = pd.DataFrame({"模型": ["M1", "M2"], "信息集": ["x", "x"], "v": [1, 2]})
    b = pd.DataFrame({"模型": ["M1", "M2"], "信息集": ["x", "x"], "v": [10, 20]})
    out = interleave({"主口径": a, "成本加倍": b}, ["模型", "信息集"], order=["主口径", "成本加倍"])
    assert out[["口径", "模型", "v"]].values.tolist() == [["主口径", "M1", 1], ["成本加倍", "M1", 10],
                                                          ["主口径", "M2", 2], ["成本加倍", "M2", 20]]
    assert list(out.columns)[0] == "口径"


def test_check_against_main_accepts_equal_metrics_and_rejects_a_difference(tmp_path):
    pd.DataFrame({"信息集": ["x"], "年化收益": [0.05], "夏普比率": [0.4]}).to_csv(tmp_path / "ew_metrics.csv", index=False)
    pd.DataFrame({"信息集": ["x"], "年化收益": [0.06], "夏普比率": [0.5]}).to_csv(tmp_path / "ridge_metrics.csv", index=False)
    pd.DataFrame({"信息集": ["x"], "年化收益": [0.07], "夏普比率": [0.6]}).to_csv(tmp_path / "xgb_metrics.csv", index=False)
    metrics = pd.DataFrame({"模型": ["等权打分", "Ridge", "XGBoost"], "信息集": "x",
                            "年化收益": [0.05, 0.06, 0.07], "夏普比率": [0.4, 0.5, 0.6]})
    check_against_main(metrics, tmp_path)
    # 两个模型的夏普比率各差0.01和0.03，报错里的最大差异应是0.03，不是求和的0.04，也不是平均的0.0133
    metrics.loc[2, "夏普比率"] = 0.61
    metrics.loc[1, "夏普比率"] = 0.53
    with pytest.raises(ValueError, match="夏普比率.*0.03"):
        check_against_main(metrics, tmp_path)
    # 模型和信息集对不上时也要报错：缺一行，或多一行
    metrics.loc[1, "夏普比率"], metrics.loc[2, "夏普比率"] = 0.5, 0.6
    with pytest.raises(ValueError, match="对不上"):
        check_against_main(metrics.iloc[:2], tmp_path)
    extra = pd.concat([metrics, metrics.iloc[[0]].assign(信息集="y")], ignore_index=True)
    with pytest.raises(ValueError, match="对不上"):
        check_against_main(extra, tmp_path)
