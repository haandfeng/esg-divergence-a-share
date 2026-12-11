"""单独生成已核实改代码错误的修正版输入及季度Ridge复算，不覆盖旧数据/结果。

只修正同一主体新旧代码的连接，保持评级滞后、样本期、模型、选股规则和成本。
运行：DYLD_LIBRARY_PATH=.venv/libomp/lib .venv/bin/python code/recompute_identity_correction.py
输出：data/processed/identity_correction/与results/data_conventions_audit/identity_correction/。
这次核对不替代其余模型、月度辅助、安慰剂和全部稳健性的正式统一重跑。
"""
import json

import numpy as np
import pandas as pd

import run_infoset as exp4
import run_single_signal as ss
from build_panel import FACTORS
from build_ratings import MEASURES, SUFFIX, VARIANTS, compute_measures, dedupe_ratings, latest_available, load_ratings
from common import PROCESSED, ROOT, write_parquet
from factors import stock_monthly
from industry_infosets import METHODS, difference_stats, prediction_weights
from infoset import ic_difference, nw_lags, quarterly_bench
from security_identity import connected_daily, identity_code
from single_signal import pool_weights

OUT = ROOT / "results" / "data_conventions_audit" / "identity_correction"
CACHE = PROCESSED / "identity_correction"
KEY = ["month_end", "code"]


def corrected_inputs():
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    original = panel.copy()
    daily = pd.read_parquet(PROCESSED / "daily.parquet")
    connected = connected_daily(daily[daily["code"].isin(["sz.300114", "sz.302132"])])
    calendar = pd.DatetimeIndex(sorted(panel["month_end"].unique()))
    rebuilt = stock_monthly(connected, calendar)
    rows = panel["code"].isin(["sz.300114", "sz.302132"])
    for col in rebuilt.columns.intersection(panel.columns):
        panel.loc[rows, col] = rebuilt.reindex(panel.loc[rows, "month_end"])[col].to_numpy()
    # 财务因子沿用已经按当时实际代码与原始pubDate核对过的面板值。
    panel["security_code"] = panel["code"]
    panel["code"] = identity_code(panel["code"])
    if panel.duplicated(KEY).any():
        raise ValueError("连接后同一月末出现同一主体的两个代码")
    panel["sample"] = ~panel["is_financial"] & ~panel["is_st"] & panel["traded"]
    panel["has_label"] = panel["ret_next"].notna()
    panel["can_buy"] = panel["sample"] & ~panel["limit_up"]
    price_diff = original.loc[rows, KEY + ["ret_next", "ret_3m"]].copy()
    price_diff["corrected_ret_next"] = panel.loc[rows, "ret_next"].to_numpy()
    price_diff["corrected_ret_3m"] = panel.loc[rows, "ret_3m"].to_numpy()
    changed = ~np.isclose(price_diff["ret_next"], price_diff["corrected_ret_next"], equal_nan=True, atol=1e-12, rtol=0)
    changed |= ~np.isclose(price_diff["ret_3m"], price_diff["corrected_ret_3m"], equal_nan=True, atol=1e-12, rtol=0)
    price_diff[changed].to_csv(OUT / "changed_return_labels.csv", index=False)

    ratings, _ = load_ratings()
    ratings["code"] = identity_code(ratings["code"])
    ratings, conflicts = dedupe_ratings(ratings)
    if conflicts:
        raise ValueError("连接评级代码后出现不同取值，需先核实，不能直接选择")
    source = panel[panel["month_end"].between("2019-01-01", "2025-12-31")].copy()
    source["month"] = source["month_end"].dt.to_period("M")
    pool = source[source["sample"]].reset_index(drop=True)
    month_end = source.drop_duplicates("month").set_index("month")["month_end"]
    measures = pool[["month", "code"]].copy()
    pits = []
    for variant in VARIANTS:
        pit = latest_available(ratings, sorted(month_end.index), variant)
        pit = pit.merge(source[["month", "code", "sample"]], on=["month", "code"], validate="many_to_one")
        m = compute_measures(pit, pool)
        measures = measures.merge(m.rename(columns={c: c + SUFFIX[variant] for c in MEASURES}),
                                  on=["month", "code"], validate="one_to_one")
        pit["month_end"] = pit["month"].map(month_end)
        pit["variant"] = variant
        pits.append(pit)
    measures.insert(0, "month_end", measures["month"].map(month_end))
    measures = measures.drop(columns="month")
    write_parquet(panel, CACHE / "monthly_panel.parquet", index=False)
    write_parquet(measures, CACHE / "esg_measures.parquet", index=False)
    pit = pd.concat(pits, ignore_index=True).drop(columns="month")
    for col in ["period_end", "available_month"]:
        pit[col] = pit[col].astype(str)
    write_parquet(pit, CACHE / "ratings_pit.parquet", index=False)
    original_esg = pd.read_parquet(PROCESSED / "esg_measures.parquet")
    original_esg["code"] = identity_code(original_esg["code"])
    compare = original_esg[KEY + ["in_common", "n_agencies"]].merge(
        measures[KEY + ["in_common", "n_agencies"]], on=KEY, suffixes=("_before", "_after"), validate="one_to_one")
    changed = (compare["in_common_before"] != compare["in_common_after"]) | (compare["n_agencies_before"] != compare["n_agencies_after"])
    compare[changed].to_csv(OUT / "changed_rating_coverage.csv", index=False)
    return panel, measures, {"common_before": int(original_esg["in_common"].sum()),
                             "common_after": int(measures["in_common"].sum()),
                             "changed_coverage_rows": int(changed.sum())}


def evaluate(panel, measures, version):
    full = panel.merge(measures, on=KEY, validate="one_to_one")
    full = full[full["sample"] & full["month_end"].between("2019-01-01", "2025-12-31")]
    full = full[full["month_end"].dt.month.isin([1, 4, 7, 10])]
    sample = exp4.common_sample(full)
    runs = exp4.run_config(sample, ["Ridge"])
    dates = runs["Ridge", "基准信息集"]["ic"].index
    covariance = full[KEY + ["industry"]]
    evaluation = sample[sample["month_end"].isin(dates)].assign(ret_h=lambda x: x["ret_3m"])
    performance, differences, ic_rows = [], [], []
    ports = {}
    monthly_bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    bench = quarterly_bench(monthly_bench, dates)
    pools = {method: ss.run_weights(pool_weights(evaluation, weighting="equal" if method == "original" else "mcap"),
                                   evaluation)["port"].set_index("month_end")["net"] for method in METHODS}
    for name in exp4.INFO_SETS:
        run = runs["Ridge", name]
        scores = run["scores"].merge(covariance, on=KEY, validate="one_to_one")
        scores = scores.merge(sample[KEY + ["ln_mcap"]], on=KEY, validate="one_to_one")
        for method, method_name in METHODS.items():
            weights = prediction_weights(scores, method)
            result = ss.run_weights(weights, evaluation)
            ports[method, name] = result["port"].set_index("month_end")["net"]
            performance.append({"版本": version, "构建方式": method_name, "信息集": name,
                                **ss.perf_row(result["port"], pools[method], bench, 4)})
    for method, method_name in METHODS.items():
        differences.append({"版本": version, "构建方式": method_name, **difference_stats(
            ports[method, "分歧信息集"], ports[method, "评分信息集"], nw_lags(len(dates)))})
    ic_rows.append({"版本": version, **ic_difference(runs["Ridge", "分歧信息集"]["ic"],
                     runs["Ridge", "评分信息集"]["ic"], nw_lags(len(dates)))})
    return performance, differences, ic_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    corrected_panel, corrected_measures, facts = corrected_inputs()
    versions = [("原结果复算", pd.read_parquet(PROCESSED / "monthly_panel.parquet"),
                 pd.read_parquet(PROCESSED / "esg_measures.parquet")),
                ("代码连接修正", corrected_panel, corrected_measures)]
    performance, differences, ic = [], [], []
    for name, panel, measures in versions:
        print(name, flush=True)
        p, d, i = evaluate(panel, measures, name)
        performance.extend(p); differences.extend(d); ic.extend(i)
    pd.DataFrame(performance).to_csv(OUT / "performance.csv", index=False)
    pd.DataFrame(differences).to_csv(OUT / "increment.csv", index=False)
    pd.DataFrame(ic).to_csv(OUT / "ic.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(performance).to_string(index=False))
    print(json.dumps(facts, ensure_ascii=False))


if __name__ == "__main__":
    main()
