"""起用起点敏感性（ADR 0015）的单元测试：自定义起用规则、天数折成月末和各口径的评级，预期值都是手算的。"""
import pandas as pd
import pytest

from build_ratings import latest_available
from start_sensitivity import CONFIGS, config_inputs, month_end_lag


def P(s):
    return pd.Period(s, "M")


# ---------- 期末后若干天折成第几个月末 ----------

@pytest.mark.parametrize("period_end, days, expected", [
    # 1月31日+65天=4月6日（2019年不是闰年），第一次能用的月末是4月30日，即第三个月末
    ("2019-01", 65, 3),
    # 闰年2020：1月31日+65天=4月5日，仍是4月30日
    ("2020-01", 65, 3),
    # 4月30日+65天=7月4日；7月31日+65天=10月4日；10月31日+65天=次年1月4日
    ("2019-04", 65, 3),
    ("2019-07", 65, 3),
    ("2019-10", 65, 3),
    # 32天：1月31日+32天=3月4日，3月31日起用，即第二个月末（ADR 0007的华证变体）
    ("2019-01", 32, 2),
    # 正好落在月末当天：4月30日+92天=7月31日，当天就能用，第三个月末
    ("2019-04", 92, 3),
    # 7月31日+92天=10月31日，第三个月末；+93天=11月1日，第四个月末
    ("2019-07", 92, 3),
    ("2019-07", 93, 4),
])
def test_month_end_lag(period_end, days, expected):
    assert month_end_lag(P(period_end), days) == expected


# ---------- 自定义起用规则 ----------

def test_latest_available_accepts_rule_dict_for_hz_delay():
    """华证推迟一期：2018-10一期从2019-04月末起用，主口径是2019-01；其余机构不受影响。"""
    r = pd.DataFrame({"agency": ["hz", "hz", "hz", "wind"], "code": ["a"] * 4,
                      "period_end": [P("2018-07"), P("2018-10"), P("2019-01"), P("2021-12")],
                      "score": [1.0, 2.0, 3.0, 9.0]})
    months = [P("2019-01"), P("2019-03"), P("2019-04"), P("2022-01")]
    rules = {"lag": {"hz": 6}, "first_live": {}}
    out = latest_available(r, months, rules).set_index(["month", "agency"])["period_end"]
    # 2019-01和2019-03只能用2018-07一期（2018-07+6=2019-01），2019-04用2018-10一期
    assert out[(P("2019-01"), "hz")] == P("2018-07")
    assert out[(P("2019-03"), "hz")] == P("2018-07")
    assert out[(P("2019-04"), "hz")] == P("2018-10")
    # 2022-01：2019-01一期2019-07起用，是最新的；Wind 2021年评级照主口径2022-01起用
    assert out[(P("2022-01"), "hz")] == P("2019-01")
    assert out[(P("2022-01"), "wind")] == P("2021-12")
    main = latest_available(r, months, "main").set_index(["month", "agency"])["period_end"]
    assert main[(P("2019-01"), "hz")] == P("2018-10")


# ---------- 各口径的输入 ----------

def test_configs_are_main_hz_delay_and_four_drops():
    assert list(CONFIGS) == ["main", "hz6m", "drop_hz", "drop_sd", "drop_ml", "drop_bbg"]


def test_config_inputs_drop_one_agency_and_delay_hz():
    r = pd.DataFrame({"agency": ["hz", "wind", "sd", "ml", "bbg", "ftse"], "code": ["a"] * 6,
                      "period_end": [P("2018-10")] + [P("2018-12")] * 5, "score": range(6)})
    ratings, rules = config_inputs(r, "drop_sd")
    assert sorted(ratings["agency"]) == ["bbg", "ftse", "hz", "ml", "wind"]
    assert rules == "main"
    ratings, rules = config_inputs(r, "hz6m")
    assert len(ratings) == 6
    assert rules == {"lag": {"hz": 6}, "first_live": {}}
    ratings, rules = config_inputs(r, "main")
    assert len(ratings) == 6 and rules == "main"
