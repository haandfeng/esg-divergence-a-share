"""为完整初稿重算实际引用的核心结果，统一使用已核实的证券身份纠错版输入。

不改论文题目、样本期、模型网格、方向、选股比例或成本，不覆盖历史结果。
DYLD_LIBRARY_PATH=.venv/libomp/lib .venv/bin/python -u code/build_thesis_draft_results.py
"""
import json

import numpy as np
import pandas as pd

import run_esg_signals as signals
import run_hz_ifind as hzi
import run_infoset as q
import run_monthly_infoset as m
import run_single_signal as ss
from build_panel import FACTORS
from build_ratings import MEASURES, load_ratings
from common import PROCESSED, ROOT
from esg_signals import romano_wolf
from factor_tests import neutralize
from ifind import load_hz_ifind
from industry_infosets import METHODS, difference_stats, matched_pair, prediction_weights
from infoset import build_features, ic_difference, nw_lags, placebo_position, quarterly_bench
from run_start_sensitivity import build as build_variant
from security_identity import identity_code
from single_signal import pool_weights, signal_flips, within_industry_weights
from start_sensitivity import config_inputs

OUT = ROOT / "results" / "thesis_draft_20261209"
CACHE = PROCESSED / "identity_correction"
KEY = ["month_end", "code"]


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False)


def correct(rows, series, lags):
    frame = pd.DataFrame(series)
    if frame.isna().any().any():
        raise ValueError("比较族没有覆盖相同日期")
    rw = romano_wolf(frame, lags=lags, reps=10000, seed=0).set_index("序列")["RW_p值"]
    for row, key in zip(rows, frame.columns):
        row["RW_p值"] = float(rw[key])


def core_sample(panel, measures):
    full = panel.merge(measures, on=KEY, validate="one_to_one")
    dates = q.rebalance_dates(full["month_end"].unique(), q.FIRST, q.LAST)
    full = full[full["sample"] & full["month_end"].isin(dates)]
    sample = q.common_sample(full)
    return sample.merge(full[KEY + ["industry"]], on=KEY, validate="one_to_one")


def portfolios(sample, runs, bench_m, config, scope="自身样本"):
    rows, pairs, returns = [], [], []
    dates = runs["Ridge", "基准信息集"]["ic"].index
    evaluation = sample[sample["month_end"].isin(dates)].assign(ret_h=lambda x: x["ret_3m"])
    bench = quarterly_bench(bench_m, dates)
    for cost in [1., 2.]:
        nets = {}
        for method, method_name in METHODS.items():
            pool = ss.run_weights(pool_weights(evaluation, weighting="equal" if method == "original" else "mcap"),
                                  evaluation, cost)["port"].set_index("month_end")["net"]
            for name in q.INFO_SETS:
                scores = runs["Ridge", name]["scores"].merge(sample[KEY + ["industry", "ln_mcap"]], on=KEY)
                port = ss.run_weights(prediction_weights(scores, method), evaluation, cost)["port"]
                net = port.set_index("month_end")["net"]
                nets[method, name] = net
                meta = {"口径": config, "样本": scope, "成本倍数": cost, "构建方式": method_name, "信息集": name}
                rows.append({**meta, **ss.perf_row(port, pool, bench, 4)})
                returns.append(pd.DataFrame({**meta, "建仓日": net.index, "收益": net.to_numpy(), "股票池": pool.to_numpy()}))
        tests, family = [], {}
        for method, label in METHODS.items():
            a, b = nets[method, "分歧信息集"], nets[method, "评分信息集"]
            tests.append({"口径": config, "样本": scope, "成本倍数": cost, "构建方式": label,
                          **difference_stats(a, b, nw_lags(len(dates)))})
            family[label] = a - b
        if cost == 1.:
            correct(tests, family, nw_lags(len(dates)))
        pairs.extend(tests)
    return rows, pairs, returns


def auxiliary(panel, measures, label, bench_m):
    full = measures[measures["in_common"]].merge(panel, on=KEY, validate="one_to_one")
    full = full[full["sample"] & full["month_end"].between("2019-01-01", "2025-12-31")].copy()
    full["dv_neu"] = neutralize(full, "div_sd")
    sample = ss.freq_sample(full, "季度", None, None)
    evaluation = sample[sample["month_end"] >= "2021-01-01"]
    dates = pd.DatetimeIndex(sorted(evaluation["month_end"].unique()))
    flips = signal_flips(sample, {"dv_neu": "positive", "div_sd": "positive"}, dates, horizon=3)
    bench = quarterly_bench(bench_m, dates)
    rows, tests, family = [], [], {}
    for weighting in ["equal", "mcap"]:
        pool = ss.run_weights(pool_weights(evaluation, weighting=weighting), evaluation)["port"].set_index("month_end")["net"]
        for signal in ["dv_neu", "div_sd"]:
            w = within_industry_weights(evaluation, signal, flips[signal]["flips"], weighting=weighting)
            p = ss.run_weights(w, evaluation)["port"]
            net = p.set_index("month_end")["net"]
            rows.append({"口径": label, "信号": signal, "权重": weighting, **ss.perf_row(p, pool, bench, 4)})
            tests.append({"口径": label, "信号": signal, "权重": weighting,
                          **difference_stats(net, pool, nw_lags(len(dates)))})
            family[weighting + signal] = net - pool
    correct(tests, family, nw_lags(len(dates)))
    return rows, tests


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(CACHE / "monthly_panel.parquet")
    measures = pd.read_parquet(CACHE / "esg_measures.parquet")
    panel_path = str((CACHE / "monthly_panel.parquet").resolve())
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    common = measures[measures["in_common"]].merge(panel, on=KEY, validate="one_to_one")
    desc = common[["esg_level", "div_sd", *FACTORS]].describe(percentiles=[.25, .5, .75]).T.reset_index(names="变量")
    save("descriptive", desc)
    save("correlation", common[["esg_level", "div_sd", *FACTORS]].corr(method="spearman").reset_index(names="变量"))
    yearly = common.groupby(common["month_end"].dt.year).agg(股票月份=("code", "size"),
                    公司数=("code", "nunique"), 平均机构数=("n_agencies", "mean"))
    save("coverage", yearly.reset_index(names="年份"))
    print("单因子复算", flush=True)
    df = signals.load(measures=measures, panel_file=panel_path)
    tables = signals.analyze(df)
    for name, table in tables.items():
        save(name, table)
    sample = core_sample(panel, measures)
    print("季度三个模型", flush=True)
    qr = q.run_config(sample, ["Ridge", "等权打分", "XGBoost"])
    qdiff, qperf, qic = [], [], []
    bench_q = quarterly_bench(bench_m, qr["Ridge", "基准信息集"]["ic"].index)
    for model in ["Ridge", "等权打分", "XGBoost"]:
        qdiff += q.diff_rows(qr, model, "主口径")
        qperf += q.portfolio_rows(qr, model, bench_q, "主口径")[0]
        for name in q.INFO_SETS:
            qic.append({"模型": model, "信息集": name, "IC均值": qr[model, name]["ic"].mean()})
    save("quarterly_ic_difference", pd.DataFrame(qdiff))
    save("quarterly_performance", pd.DataFrame(qperf))
    save("quarterly_ic", pd.DataFrame(qic))
    print("季度200次安慰剂", flush=True)
    plc = q.placebo(sample, qr)
    save("quarterly_placebo", plc)
    real = ic_difference(qr["Ridge", "分歧信息集"]["ic"], qr["Ridge", "评分信息集"]["ic"], 2)
    placebo_summary = {"季度": placebo_position(real["IC差均值"], plc["IC差均值"])}

    print("月度三个模型", flush=True)
    full = panel.merge(measures, on=KEY, validate="one_to_one")
    full = full[full["sample"] & full["month_end"].between("2019-01-01", "2025-12-31")]
    monthly = m.common_sample(full)
    ranked = build_features(monthly, FACTORS, level="lv_raw", div="dv_raw", ret="ret_next")
    mr = {(model, name): m.run_infoset(ranked, model, name)
          for model in ["Ridge", "等权打分", "XGBoost"] for name in q.INFO_SETS}
    mdiff, mperf = [], []
    bench = quarterly_bench(bench_m, mr["Ridge", "基准信息集"]["ic"].index, horizon=1)
    for model in ["Ridge", "等权打分", "XGBoost"]:
        for a, b in q.COMPARISONS:
            mdiff.append({"模型": model, "比较": a + "减" + b, **ic_difference(mr[model, a]["ic"], mr[model, b]["ic"], 3)})
        mperf += m.portfolio_rows(mr, model, bench, "主口径")[0]
    save("monthly_ic_difference", pd.DataFrame(mdiff))
    save("monthly_performance", pd.DataFrame(mperf))
    print("月度200次安慰剂", flush=True)
    plc = m.placebo(monthly, mr["Ridge", "评分信息集"]["ic"])
    save("monthly_placebo", plc)
    real = ic_difference(mr["Ridge", "分歧信息集"]["ic"], mr["Ridge", "评分信息集"]["ic"], 3)
    placebo_summary["月度"] = placebo_position(real["IC差均值"], plc["IC差均值"])
    (OUT / "placebo_summary.json").write_text(json.dumps(placebo_summary, ensure_ascii=False, indent=2))

    print("来源、时点和成本敏感性", flush=True)
    raw, _ = load_ratings()
    raw["code"] = identity_code(raw["code"])
    hp = panel[panel["month_end"].between("2019-01-01", "2025-12-31")].copy()
    hp["month"] = hp["month_end"].dt.to_period("M")
    configs = {"主口径": measures}
    for key, replacement in [("华证XC1等级", hzi.xc1_hz_grades()), ("华证iFinD等级", load_hz_ifind())]:
        replacement["code"] = identity_code(replacement["code"])
        configs[key] = hzi.build_measures(hzi.replace_agency(raw, "hz", replacement), hp)[0]
    rating, rules = config_inputs(raw, "hz6m")
    configs["华证推迟一期"] = build_variant(rating, rules, hp)
    configs["年度评级推迟一个季度"] = measures[KEY + [x + "_lag1q" for x in MEASURES]].rename(columns={x + "_lag1q": x for x in MEASURES})
    perf, tests, rets, aux_perf, aux_tests = [], [], [], [], []
    all_ic = []
    for label, mm in configs.items():
        print(label, flush=True)
        s = core_sample(panel, mm)
        run = qr if label == "主口径" else q.run_config(s, ["Ridge"])
        p, t, rr = portfolios(s, run, bench_m, label)
        perf += p; tests += t; rets += rr
        a, b = auxiliary(panel, mm, label, bench_m)
        aux_perf += a; aux_tests += b
        all_ic += q.diff_rows(run, "Ridge", label)
        if label != "主口径":
            for scope in ["主口径交集", "变体交集"]:
                left, right = matched_pair(sample, s)
                intersect = left if scope == "主口径交集" else right
                run_i = q.run_config(intersect, ["Ridge"])
                p, t, rr = portfolios(intersect, run_i, bench_m, label, scope)
                perf += p; tests += t; rets += rr
    save("industry_performance", pd.DataFrame(perf))
    save("industry_increment", pd.DataFrame(tests))
    save("industry_returns", pd.concat(rets, ignore_index=True))
    save("auxiliary_performance", pd.DataFrame(aux_perf))
    save("auxiliary_tests", pd.DataFrame(aux_tests))
    save("sensitivity_ic", pd.DataFrame(all_ic))
    returns = pd.concat(rets, ignore_index=True)
    family = {}
    for (label, method), g in returns[(returns["样本"] == "自身样本") & (returns["成本倍数"] == 1.)].groupby(["口径", "构建方式"]):
        wide = g.pivot(index="建仓日", columns="信息集", values="收益")
        family[label + "｜" + method] = wide["分歧信息集"] - wide["评分信息集"]
    save("selection_audit", romano_wolf(pd.DataFrame(family), lags=2, reps=10000, seed=0))
    manifest = {"input": str(CACHE), "data_version": "2026-12-09证券身份纠错版", "common_stock_months": len(common),
                "common_companies": int(common["code"].nunique()), "factor_complete_stock_months": int(common[FACTORS].notna().all(axis=1).sum()),
                "main_period": "2019-01至2025-12", "oos_period": "2021-01至2025-12", "quarterly_dates": 20,
                "monthly_dates": 60, "placebo_reps": 200, "status": "complete"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("正文引用结果统一复算完成", flush=True)


if __name__ == "__main__":
    main()
