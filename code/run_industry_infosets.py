"""ADR 0023固定对照：Ridge三类信息集、原组合与行业约束组合，以及单信号辅助。

先复现旧结果，之后完整报告五个来源/时点口径、自身与交集样本、原成本与加倍成本。
不改训练、信息可得日、样本外期、选股比例或旧结果。原始数据见Release data-2026-12-05。
输出results/industry_infosets/；重新生成的预测得分写data/processed/industry_infosets/。
运行：uv run python code/run_industry_infosets.py。
"""
import hashlib
import json

import numpy as np
import pandas as pd

import run_hz_ifind as hzi
import run_infoset as exp4
import run_single_signal as ss
from build_ratings import MEASURES, load_ratings
from common import PROCESSED, ROOT, write_parquet
from esg_signals import romano_wolf
from factor_tests import neutralize
from ifind import load_hz_ifind
from industry_infosets import METHODS, difference_stats, matched_pair, prediction_weights
from infoset import ic_difference, nw_lags, quarterly_bench
from model_neutral import style_summary
from run_factor_tests import to_markdown
from run_start_sensitivity import build as build_variant
from single_signal import pool_weights, signal_flips, within_industry_weights
from start_sensitivity import config_inputs

OUT = ROOT / "results" / "industry_infosets"
CACHE = PROCESSED / "industry_infosets"
CONFIGS = {"main": "主口径", "xc1grade": "华证XC1等级", "ifind": "华证iFinD等级",
           "hz6m": "华证推迟一期", "annual_lag": "年度评级推迟一个季度"}
SIGNALS = {"dv_neu": "行业规模残差", "div_sd": "原始分歧"}
WEIGHTS = {"equal": "等权", "mcap": "市值加权"}
COSTS = {1.: "原成本", 2.: "成本加倍"}
REPS, SEED = ss.RW_REPS, ss.RW_SEED


def correct(rows, series, lags):
    """同一明确比较族的RW校正；所有行来自完全相同的建仓日期。"""
    frame = pd.DataFrame(series)
    if frame.isna().any().any():
        raise ValueError("多重检验族的日期或收益不一致")
    nonzero = frame.columns[(frame != 0).any(axis=0)]
    rw = pd.Series(1., index=frame.columns)
    if len(nonzero):
        estimated = romano_wolf(frame[nonzero], lags=lags, reps=REPS, seed=SEED).set_index("序列")["RW_p值"]
        rw.loc[nonzero] = estimated
    for row in rows:
        row["RW_p值"] = float(rw[row.pop("_family_key")])


def load_configs():
    measures = pd.read_parquet(PROCESSED / "esg_measures.parquet")
    original, _ = load_ratings()
    panel = hzi.load_panel()
    out = {"main": measures}
    for key, rating in (("xc1grade", hzi.xc1_hz_grades()), ("ifind", load_hz_ifind())):
        out[key], _ = hzi.build_measures(hzi.replace_agency(original, "hz", rating), panel)
        print(f"评级来源度量完成：{CONFIGS[key]}", flush=True)
    rating, rules = config_inputs(original, "hz6m")
    out["hz6m"] = build_variant(rating, rules, panel)
    cols = ["month_end", "code", *[f"{c}_lag1q" for c in MEASURES]]
    out["annual_lag"] = measures[cols].rename(columns={f"{c}_lag1q": c for c in MEASURES})
    return out


def core_sample(measures):
    full = exp4.load(measures)
    sample = exp4.common_sample(full)
    # ln_mcap已在传统因子中；这里只补行业，避免同名列被加后缀。
    return sample.merge(full[["month_end", "code", "industry"]], on=["month_end", "code"],
                        validate="1:1")


def meta(scope, config):
    return {"样本": scope, "数据口径": CONFIGS[config]}


def yearly_rows(net, pool, metadata):
    rows = []
    for year, values in net.groupby(net.index.year):
        b = pool.reindex(values.index)
        a_year = float((1 + values).prod() ** (4 / len(values)) - 1)
        b_year = float((1 + b).prod() ** (4 / len(values)) - 1)
        rows.append({**metadata, "建仓年": year, "期数": len(values), "组合折算年收益": a_year,
                     "股票池折算年收益": b_year, "折算年收益差": a_year - b_year,
                     "为正期数": int((values > b).sum())})
    return rows


def evaluate_core(sample, scope, config, bench_m, tables):
    metadata = meta(scope, config)
    result = exp4.run_config(sample, ["Ridge"])
    dates = result["Ridge", "基准信息集"]["ic"].index
    lags = nw_lags(len(dates))
    bench = quarterly_bench(bench_m, dates)
    evaluation = sample[sample["month_end"].isin(dates)].assign(ret_h=lambda x: x["ret_3m"])
    for date, g in evaluation.groupby("month_end"):
        if not np.isfinite(g["ret_h"]).all():
            raise ValueError(f"{date}季度收益缺失")
    universe = evaluation[["month_end", "code", "industry", "ln_mcap"]]
    covariance = sample[["month_end", "code", "industry", "ln_mcap"]]
    nets_by_cost, details = {}, {}
    tuning = []
    for name in exp4.INFO_SETS:
        run = result["Ridge", name]
        scores = run["scores"].merge(covariance, on=["month_end", "code"], validate="1:1")
        write_parquet(scores, CACHE / f"{config}_{scope}_{name}.parquet", index=False)
        t = run["tuning"].copy()
        t["信息集"] = name
        t["选中alpha"] = run["best"]["alpha"]
        tuning.append(t.assign(**metadata))
    tables["tuning"].append(pd.concat(tuning, ignore_index=True))
    ic_rows = exp4.diff_rows(result, "Ridge", CONFIGS[config])
    tables["ic"].append(pd.DataFrame([{**metadata, **row} for row in ic_rows]))
    for cost, cost_name in COSTS.items():
        nets, pools, vs_rows, vs_family = {}, {}, [], {}
        for method, method_name in METHODS.items():
            pool_w = pool_weights(evaluation, weighting="equal" if method == "original" else "mcap")
            pool = ss.run_weights(pool_w, evaluation, cost)["port"].set_index("month_end")["net"]
            pools[method] = pool
            for name in exp4.INFO_SETS:
                scores = result["Ridge", name]["scores"].merge(covariance, on=["month_end", "code"], validate="1:1")
                weights = prediction_weights(scores, method)
                r = ss.run_weights(weights, evaluation, cost)
                net = r["port"].set_index("month_end")["net"]
                nets[method, name] = net
                label = f"{method_name}：{name}"
                m = {**metadata, "成本": cost_name, "构建方式": method_name, "信息集": name}
                tables["performance"].append(pd.DataFrame([{**m, **ss.perf_row(r["port"], pool, bench, 4)}]))
                vs_rows.append({**m, **difference_stats(net, pool, lags), "_family_key": label})
                vs_family[label] = net - pool
                if cost == 1.:
                    details[label] = r
                    tables["style"].append(pd.DataFrame([{**m, **style_summary(weights, pool_w, universe)}]))
                    tables["yearly"].append(pd.DataFrame(yearly_rows(net, pool, m)))
                tables["returns"].append(pd.DataFrame({"建仓日": net.index, **m, "组合收益": net.to_numpy(),
                                                       "股票池收益": pool.to_numpy(), "中证800收益": bench.reindex(net.index).to_numpy()}))
        if cost == 1.:
            correct(vs_rows, vs_family, lags)
        else:
            for row in vs_rows:
                row.pop("_family_key")
                row["RW_p值"] = np.nan
        tables["vs_pool"].append(pd.DataFrame(vs_rows))
        pair_rows, pair_family = [], {}
        for method, method_name in METHODS.items():
            a, b = nets[method, "分歧信息集"], nets[method, "评分信息集"]
            pair_rows.append({**metadata, "成本": cost_name, "构建方式": method_name,
                              **difference_stats(a, b, lags), "_family_key": method_name})
            pair_family[method_name] = a - b
        if cost == 1.:
            correct(pair_rows, pair_family, lags)
        else:
            for row in pair_rows:
                row.pop("_family_key")
                row["RW_p值"] = np.nan
        tables["increment"].append(pd.DataFrame(pair_rows))
        nets_by_cost[cost] = nets
    if scope == "自身样本" and config == "main":
        tables["reproduction"].append(check_original(result, nets_by_cost[1.], bench))
        tables["stuck"].append(exp4.stuck_table(details, "Ridge"))


def check_original(result, nets, bench):
    """先核对原Ridge的三条净收益、IC增量和t值，避免将实现差异当成新结论。"""
    old_perf = pd.read_csv(exp4.OUT_DIR / "performance.csv")
    old_perf = old_perf[(old_perf["检验"] == "主口径") & (old_perf["模型"] == "Ridge")].set_index("信息集")
    rows = []
    for name in exp4.INFO_SETS:
        net = nets["original", name]
        value = float((1 + net).prod() ** (4 / len(net)) - 1)
        rows.append({"核对项": f"{name}原组合年化收益", "旧值": old_perf.loc[name, "年化收益"], "新值": value})
    old = pd.read_csv(exp4.OUT_DIR / "ic_diff.csv")
    old = old[(old["检验"] == "主检验设定") & (old["比较"] == "分歧信息集减评分信息集")].iloc[0]
    new = ic_difference(result["Ridge", "分歧信息集"]["ic"], result["Ridge", "评分信息集"]["ic"],
                        nw_lags(len(bench)))
    for key in ("IC差均值", "NW_t值"):
        rows.append({"核对项": key, "旧值": old[key], "新值": new[key]})
    frame = pd.DataFrame(rows)
    frame["绝对差"] = (frame["新值"] - frame["旧值"]).abs()
    if frame["绝对差"].max() > 1e-10:
        raise ValueError("原Ridge结果未复现，不能解释新对照：\n" + frame.to_string())
    return frame


def evaluate_aux(sample, scope, config, bench_m, tables):
    metadata = meta(scope, config)
    if scope != "自身样本":
        sample = sample.copy()
        sample["dv_neu"] = neutralize(sample, "div_sd")
    q = ss.freq_sample(sample, "季度", None, None)
    evaluation = q[q["month_end"].dt.to_period("M") >= pd.Period(ss.EVAL_FROM, "M")]
    dates = pd.DatetimeIndex(sorted(evaluation["month_end"].unique()))
    flips = signal_flips(q, {s: "positive" for s in SIGNALS}, dates, horizon=3)
    lags = nw_lags(len(dates))
    bench = quarterly_bench(bench_m, dates)
    for signal, label in SIGNALS.items():
        d = flips[signal]["table"].assign(**metadata, 信号=label)
        tables["directions"].append(d)
    for cost, cost_name in COSTS.items():
        rows, family = [], {}
        for weighting, wname in WEIGHTS.items():
            pool_w = pool_weights(evaluation, weighting=weighting)
            pool = ss.run_weights(pool_w, evaluation, cost)["port"].set_index("month_end")["net"]
            for signal, label in SIGNALS.items():
                weights = within_industry_weights(evaluation, signal, flips[signal]["flips"], weighting=weighting)
                r = ss.run_weights(weights, evaluation, cost)
                net = r["port"].set_index("month_end")["net"]
                m = {**metadata, "成本": cost_name, "信号": label, "权重": wname}
                rows.append({**m, **difference_stats(net, pool, lags), "_family_key": f"{label}：{wname}"})
                family[f"{label}：{wname}"] = net - pool
                tables["aux_performance"].append(pd.DataFrame([{**m, **ss.perf_row(r["port"], pool, bench, 4)}]))
                if cost == 1.:
                    tables["aux_yearly"].append(pd.DataFrame(yearly_rows(net, pool, m)))
                if scope == "自身样本" and config == "main" and signal == "dv_neu" and cost == 1.:
                    old = pd.read_csv(ROOT / "results" / "within_industry" / "vs_pool.csv")
                    old = old[(old["成本"] == "主口径") & (old["组合"] == "行业内分歧最低组") &
                              (old["加权方式"] == ("等权" if weighting == "equal" else "按市值加权"))].iloc[0]
                    current = difference_stats(net, pool, lags)
                    err = max(abs(old["每期收益差均值"] - current["季度收益差均值"]), abs(old["NW_t值"] - current["NW_t值"]))
                    if err > 1e-10:
                        raise ValueError("单信号行业内策略未复现")
                    tables["reproduction"].append(pd.DataFrame([{"核对项": f"单信号{wname}NW_t值", "旧值": old["NW_t值"],
                                                                  "新值": current["NW_t值"], "绝对差": err}]))
        if cost == 1.:
            correct(rows, family, lags)
        else:
            for row in rows:
                row.pop("_family_key")
                row["RW_p值"] = np.nan
        tables["aux_tests"].append(pd.DataFrame(rows))


def write_summary(tables):
    def own(df):
        return df[(df["样本"] == "自身样本") & (df["成本"] == "原成本")].copy()
    def display(df, columns, percent=()):
        t = df[list(columns)].copy()
        for c in percent:
            t[c] = t[c] * 100
            unit = "百分点" if c in ("相对股票池年化超额", "相对中证800年化超额", "季度收益差均值",
                                     "均值差95CI下限", "均值差95CI上限") else "%"
            t = t.rename(columns={c: c + f"({unit})"})
        return to_markdown(t, 4)
    main_perf = own(tables["performance"])
    main_perf = main_perf[main_perf["数据口径"] == CONFIGS["main"]]
    increment = own(tables["increment"])
    aux = own(tables["aux_tests"])
    columns = ["数据口径", "构建方式", "季度收益差均值", "NW_t值", "p值_正态", "p值_t分布", "RW_p值",
               "均值差95CI下限", "均值差95CI上限"]
    lines = ["# 多因子行业约束对照与单信号辅助验证", "",
             "由`code/run_industry_infosets.py`生成，固定设计见ADR 0023。原题目和原实验四主检验保持不变。",
             "本轮为基于已知结果的探索性加做；数据到2026年1月，尚没有独立的新时期验证。", "",
             "## 原结果复现", "", to_markdown(tables["reproduction"], 12), "",
             "## 主口径的Ridge扣费组合表现", "",
             "每种构建方式下三个信息集使用同一股票样本。各自与同样加权的股票池比较；年化差为两条CAGR之差。", "",
             display(main_perf, ["构建方式", "信息集", "年化收益", "相对股票池年化超额", "相对中证800年化超额",
                                 "最大回撤", "年化单边换手率"],
                     ["年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"]), "",
             "## 分歧信息集减评分信息集的扣费收益差", "",
             "分歧信息集同时包含分歧与评分乘分歧。五个口径全部报告；每个口径内两种构建方式作为一个RW族，未跨全部历史探索校正。",
             "区间是季度均值差基于HAC标准误和T−1自由度t分布的近似95%区间，不是CAGR差的区间。", "",
             display(increment, columns, ["季度收益差均值", "均值差95CI下限", "均值差95CI上限"]), "",
             "## 跨口径选择的补充核对", "",
             "看到组内结果后，额外把本轮全部数据口径和构建方式放入同一个比较族，以检查挑选有利口径的影响。",
             "这是对保存收益的事后选择审计，不替换原来登记的组内检验，也不覆盖本轮之前的全部历史尝试。",
             "本表均值以小数收益表示，0.01对应1个百分点。", "",
             to_markdown(tables["selection_audit"], 4), "",
             "## 全部口径的单信号辅助对照", "",
             "残差与原始分歧、等权与市值加权四个版本每个口径内统一RW校正；历史方向翻转见directions.csv。", "",
             display(aux, ["数据口径", "信号", "权重", "季度收益差均值", "NW_t值", "p值_t分布", "RW_p值"],
                     ["季度收益差均值"]), "",
             "## 共同股票交集的来源与时点比较", "",
             "交集对照固定两边模型训练和评估的股票范围，重新做模型特征排名、调参和选股；单信号残差也在交集内重算。",
             "评级百分位和分歧度量仍取各口径覆盖范围内预先计算的数值，交集对照不完全分离度量构建阶段的覆盖影响。",
             "所有口径和两种构建方式均保留。", "",
             display(tables["increment"][(tables["increment"]["样本"] != "自身样本") &
                                          (tables["increment"]["成本"] == "原成本")],
                     ["样本", *columns], ["季度收益差均值", "均值差95CI下限", "均值差95CI上限"]), "",
             "## 输出与解释范围", "",
             "performance.csv、increment.csv、vs_pool.csv及aux_开头各表包含完整样本和交集样本、原成本和加倍成本。",
             "yearly.csv与aux_yearly.csv按建仓年份分组，仅作描述；行业权重仅在建仓日匹配，持有期自然漂移。",
             "style.csv、stuck.csv报告风格和卖不出偏差；卖出按收盘价、退市后收益为0等原回测局限仍存在。",
             "本轮没有搜索阈值、样本期、成本或检验方向，不能据单一显著格子声称分歧稳定有效。", ""]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def selection_audit(returns):
    """对本轮全部自身样本口径的分歧减评分收益差做统一RW核对。"""
    r = returns[(returns["样本"] == "自身样本") & (returns["成本"] == "原成本")]
    wide = r.pivot(index="建仓日", columns=["数据口径", "构建方式", "信息集"], values="组合收益")
    values = {}
    for config in CONFIGS.values():
        for method in METHODS.values():
            label = f"{config}｜{method}"
            values[label] = wide[config, method, "分歧信息集"] - wide[config, method, "评分信息集"]
    frame = pd.DataFrame(values)
    if frame.isna().any().any():
        raise ValueError("跨口径收益序列不完整")
    out = romano_wolf(frame, lags=nw_lags(len(frame)), reps=REPS, seed=SEED)
    return out.rename(columns={"RW_p值": "本轮全口径RW_p值"})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = ("performance", "increment", "vs_pool", "returns", "style", "yearly", "tuning", "ic", "reproduction",
            "stuck", "aux_performance", "aux_tests", "aux_yearly", "directions")
    tables = {key: [] for key in keys}
    measures = load_configs()
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    core = {k: core_sample(m) for k, m in measures.items()}
    aux = {k: ss.load_common(m) for k, m in measures.items()}
    for key in CONFIGS:
        print(f"自身样本：{CONFIGS[key]}", flush=True)
        evaluate_core(core[key], "自身样本", key, bench_m, tables)
        evaluate_aux(aux[key], "自身样本", key, bench_m, tables)
    for key in CONFIGS:
        if key == "main":
            continue
        pair_core = matched_pair(core["main"], core[key])
        pair_aux = matched_pair(aux["main"], aux[key])
        scope = f"与{CONFIGS[key]}交集"
        for config, c, a in zip(("main", key), pair_core, pair_aux):
            print(f"{scope}：{CONFIGS[config]}", flush=True)
            evaluate_core(c, scope, config, bench_m, tables)
            evaluate_aux(a, scope, config, bench_m, tables)
    combined = {key: pd.concat(frames, ignore_index=True) for key, frames in tables.items()}
    combined["selection_audit"] = selection_audit(combined["returns"])
    for key, frame in combined.items():
        frame.to_csv(OUT / f"{key}.csv", index=False)
    source_hashes = {}
    for name in ("monthly_panel.parquet", "benchmark_monthly.parquet", "esg_measures.parquet"):
        source_hashes[name] = hashlib.sha256((PROCESSED / name).read_bytes()).hexdigest()
    manifest = {"data_release": "data-2026-12-05", "raw_zip_sha256": "34874dea113cb04049121a56371a0e4e1349976551c4e13a5c6732ce58ede459",
                "configs": CONFIGS, "methods": METHODS, "costs": COSTS, "RW_reps": REPS, "RW_seed": SEED,
                "processed_sha256": source_hashes, "status": "completed",
                "model": "Ridge", "feature_sets": {n: exp4.FACTORS + fs for n, fs in exp4.INFO_SETS.items()},
                "selection_audit": "本轮五个口径与两种构建方式共十条分歧减评分收益差，运行后补做的统一RW核对",
                "independent_new_period_validation": False}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_summary(combined)
    print(f"全部固定对照完成：{OUT}", flush=True)


if __name__ == "__main__":
    main()
