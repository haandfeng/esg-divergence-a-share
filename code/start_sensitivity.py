"""可得日没有核实的四家机构：华证推迟一期和逐家去掉的口径定义，规则见docs/adr/0015-start-point-sensitivity.md。

- month_end_lag：期末后若干天第一次能用的月末，相对期末月份差几个月。用来说明华证按期末后65天起用
  与主口径的第三个月末相同。
- CONFIGS和config_inputs：主口径、华证推迟一期（第L期从L之后第六个月末起用）、
  华证、商道融绿、盟浪、彭博各去掉一家，给出每个口径的评级和起用规则，交给build_ratings.latest_available。
"""
import pandas as pd

CONFIGS = {
    "main": "主口径",
    "hz6m": "华证推迟一期",
    "drop_hz": "去掉华证",
    "drop_sd": "去掉商道融绿",
    "drop_ml": "去掉盟浪",
    "drop_bbg": "去掉彭博",
}
HZ_DELAY_LAG = 6  # 主口径华证为3个月，晚一期再加3个月


def month_end_lag(period_end: pd.Period, days: int) -> int:
    """期末月末之后days天那一天起，第一次能用的月末（当天是月末就用当天）与期末月份相差的月数。"""
    day = period_end.end_time.normalize() + pd.Timedelta(days=days)
    return (day.to_period("M") - period_end).n


def config_inputs(ratings: pd.DataFrame, key: str) -> tuple[pd.DataFrame, str | dict]:
    """一个口径用的评级和起用规则。规则是build_ratings.VARIANTS的名字或同样格式的字典。"""
    if key not in CONFIGS:
        raise KeyError(key)
    if key == "hz6m":
        return ratings, {"lag": {"hz": HZ_DELAY_LAG}, "first_live": {}}
    if key.startswith("drop_"):
        return ratings[ratings["agency"] != key.removeprefix("drop_")].reset_index(drop=True), "main"
    return ratings, "main"
