"""复算ADR 0012保存的季度收益，不改变信号、样本或交易规则。

输入results/within_industry的returns_by_period.csv、performance.csv及vs_pool.csv。
输出results/within_industry_audit下的核对、全年份、HAC阶数和年度影响表。
NW公式与factor_tests.nw_mean_t使用的未作小样本修正的Bartlett HAC一致；
这里用标准库独立实现，便于在未安装完整研究环境时核对已保存收益。
年度按建仓年份分组，包含该年10月建仓持有至次年1月的收益，并非日历年收益。
运行：python code/audit_within_industry_returns.py。
"""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "results" / "within_industry"
OUT = ROOT / "results" / "within_industry_audit"
WEIGHTINGS = ("等权", "按市值加权")
LAGS = tuple(range(5))
MAIN_LAG = 2
PER_YEAR = 4


def nw_mean(values, lags):
    """返回均值、HAC标准误、t值及双侧正态近似p值。"""
    n = len(values)
    if n < 2 or not 0 <= lags < n or not all(math.isfinite(x) for x in values):
        raise ValueError("需要至少两期有限收益，且0 <= lags < 期数")
    mean = math.fsum(values) / n
    residuals = [x - mean for x in values]
    meat = math.fsum(x * x for x in residuals)
    for lag in range(1, lags + 1):
        cross = math.fsum(residuals[i] * residuals[i - lag] for i in range(lag, n))
        meat += 2 * (1 - lag / (lags + 1)) * cross
    if meat <= 0:
        raise ValueError("HAC方差为零或负，无法计算t值")
    se = math.sqrt(meat) / n
    t_value = mean / se
    return mean, se, t_value, math.erfc(abs(t_value) / math.sqrt(2))


def annual_return(values):
    """季度收益连乘后按每年PER_YEAR期折算，不能对收益差直接取CAGR。"""
    if not values or not all(math.isfinite(x) and x >= -1 for x in values):
        raise ValueError("需要非空且不低于-100%的有限收益")
    return math.prod(1 + x for x in values) ** (PER_YEAR / len(values)) - 1


def read_rows(name):
    with (SOURCE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(rows, columns):
    def fmt(value):
        return f"{value:.6f}" if isinstance(value, float) else str(value)
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(fmt(row[c]) for c in columns) + " |" for row in rows),
    ])


def main():
    rows, performance, old_tests = (read_rows(name) for name in
                                   ("returns_by_period.csv", "performance.csv", "vs_pool.csv"))
    dates = [row["建仓日"] for row in rows]
    if dates != sorted(set(dates)):
        raise ValueError("建仓日必须唯一且按时间升序")
    quarter_ids = [int(d[:4]) * PER_YEAR + (int(d[5:7]) - 1) // 3 for d in dates]
    if any(int(d[5:7]) not in (1, 4, 7, 10) for d in dates) or any(
            b - a != 1 for a, b in zip(quarter_ids, quarter_ids[1:])):
        raise ValueError("输入必须是连续的1、4、7、10月建仓收益，不能跳期")
    years = sorted({d[:4] for d in dates})
    checks, annual, lag_rows, omission = [], [], [], []
    for weighting in WEIGHTINGS:
        strategy = [float(r[f"行业内分歧最低组，{weighting}"]) for r in rows]
        pool = [float(r[f"股票池，{weighting}"]) for r in rows]
        active = [s - p for s, p in zip(strategy, pool)]
        mean, se, t_value, p_value = nw_mean(active, MAIN_LAG)
        old = next(r for r in old_tests if r["成本"] == "主口径" and
                   r["组合"] == "行业内分歧最低组" and r["加权方式"] == weighting)
        old_perf = next(r for r in performance if r["成本"] == "主口径" and
                        r["组合"] == "行业内分歧最低组" and r["加权方式"] == weighting)
        annual_gap = annual_return(strategy) - annual_return(pool)
        errors = [abs(mean - float(old["每期收益差均值"])),
                  abs(t_value - float(old["NW_t值"])),
                  abs(annual_gap - float(old_perf["相对股票池年化超额"]))]
        if max(errors) > 1e-10:
            raise ValueError(f"{weighting}与原报告不一致：{errors}")
        checks.append({"加权方式": weighting, "期数": len(active),
                       "年化收益差_pp": annual_gap * 100, "季度均值差_pp": mean * 100,
                       "NW_t": t_value, "正态p值": p_value,
                       "原报告RW_p_未复算": float(old["RW_p值"]),
                       "为正期数": sum(x > 0 for x in active), "与原结果最大误差": max(errors)})
        for lag in LAGS:
            _, _, t_lag, p_lag = nw_mean(active, lag)
            lag_rows.append({"加权方式": weighting, "滞后阶数": lag, "NW_t": t_lag,
                             "正态p值": p_lag})
        for year in years:
            ids = [i for i, d in enumerate(dates) if d.startswith(year)]
            sa, pa = [strategy[i] for i in ids], [pool[i] for i in ids]
            annual.append({"加权方式": weighting, "建仓年": year, "期数": len(ids),
                           "组合折算年收益_pct": annual_return(sa) * 100,
                           "股票池折算年收益_pct": annual_return(pa) * 100,
                           "折算年收益差_pp": (annual_return(sa) - annual_return(pa)) * 100,
                           "为正期数": sum(active[i] > 0 for i in ids)})
            remaining = [x for x, d in zip(active, dates) if not d.startswith(year)]
            omission.append({"加权方式": weighting, "去掉建仓年": year,
                             "剩余期数": len(remaining),
                             "剩余季度均值差_pp": math.fsum(remaining) / len(remaining) * 100})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("reproduction.csv", checks), ("by_building_year.csv", annual),
                       ("lag_sensitivity.csv", lag_rows), ("year_influence.csv", omission)):
        write_rows(name, data)
    hashes = {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() for name in
              ("returns_by_period.csv", "performance.csv", "vs_pool.csv")}
    (OUT / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    sections = [
        "# 行业内选股已有收益的复算", "",
        "由`code/audit_within_industry_returns.py`生成，对应ADR 0023。仅复算ADR 0012保存的收益，不重建信号、持仓或交易。",
        f"建仓日从{dates[0]}至{dates[-1]}，共{len(dates)}期；季度建仓，沿用已保存的扣费收益。",
        "", "## 与原报告的核对", "",
        "pp为百分点。年化收益差是两条收益序列各自CAGR之差，检验基于逐期收益差均值。p值为双侧正态近似。",
        "原报告RW值只引用，未在本次复算；其校正族不覆盖此前全部探索。", "",
        table(checks, list(checks[0])), "", "## 全部滞后阶数", "",
        "滞后0至4阶全部并列，不按结果挑选；原报告使用的阶数保持不变。", "",
        table(lag_rows, list(lag_rows[0])), "", "## 全部建仓年份", "",
        "按建仓年分组，不是日历年；10月建仓持有至次年1月。仅作描述，不按年份挑选主样本。", "",
        table(annual, list(annual[0])), "", "## 年度影响", "",
        "分别去掉每个完整建仓年份，描述剩余季度均值差。剩余序列存在时间缺口，不重排后计算HAC检验。", "",
        table(omission, list(omission[0])), "", "## 结论的范围", "",
        "本核对只能验证保存收益对应的算术和上述统计敏感性，不能验证评级可得日、原始数据、交易可执行性或选择偏差。",
        "该策略的来源替换、时点变体以及新时期验证仍须按ADR 0023执行，不能据此声称已完成。", "",
    ]
    (OUT / "summary.md").write_text("\n".join(sections), encoding="utf-8")
    print(table(checks, list(checks[0])))


if __name__ == "__main__":
    main()
