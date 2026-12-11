"""按ADR 0024执行固定四种追加探索，不改变原主检验或论文。

运行：DYLD_LIBRARY_PATH=.venv/libomp/lib .venv/bin/python -u code/run_model_adaptation.py
"""
from functools import partial
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

import run_infoset as q
import run_single_signal as ss
from build_panel import FACTORS
from build_thesis_draft_results import core_sample
from common import ROOT
from esg_signals import romano_wolf
from industry_infosets import METHODS, difference_stats, prediction_weights
from infoset import build_features, date_ic, ic_difference, quarterly_bench, tune_q, walk_forward_q
from model_adaptation import (fit_decay_ridge, fit_recent_ic, fit_rolling_ridge,
                              predict_recent_ic, HALF_LIFE_QUARTERS, WINDOW_QUARTERS)
from models import predict, RIDGE_GRID
from single_signal import pool_weights

OUT = ROOT / "results/model_adaptation_20261210"
SOURCE = ROOT / "data/processed/identity_correction"
KEY = ["month_end", "code"]
NAMES = {"original": "原扩展窗口Ridge", "rolling8": "最近8季度Ridge",
         "decay8": "半衰期8季度Ridge", "ic8": "最近8季度IC加权", "xgb": "原XGBoost"}
NEW = ["rolling8", "decay8", "ic8", "xgb"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_manifest(manifest):
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def run_model(model, ranked, name):
    features = FACTORS + q.INFO_SETS[name]
    if model in ("original", "xgb"):
        fit, pred, best, tuning = q.model_spec("Ridge" if model == "original" else "XGBoost", ranked, features)
    elif model in ("rolling8", "decay8"):
        fun = fit_rolling_ridge if model == "rolling8" else fit_decay_ridge
        best, tuning = tune_q(ranked, features, fun, predict, RIDGE_GRID, n_init=8)
        fit, pred = partial(fun, **best), predict
    else:
        fit, pred, best, tuning = fit_recent_ic, predict_recent_ic, {}, None
    scores, windows = walk_forward_q(ranked, features, fit, pred, n_init=8)
    if tuning is not None:
        tuning.assign(模型=NAMES[model], 信息集=name).to_csv(OUT / f"{model}_{name}_tuning.csv", index=False)
    train_rows, params = [], []
    for w in windows.itertuples():
        effective = ranked[ranked["month_end"] < w.month_end]
        if model in ("rolling8", "ic8"):
            dates = sorted(effective["month_end"].unique())[-WINDOW_QUARTERS:]
            effective = effective[effective["month_end"].isin(dates)]
        assert (pd.Timestamp(w.month_end).to_period("M") - effective["month_end"].max().to_period("M")).n >= 3
        train_rows.append({"模型": NAMES[model], "信息集": name, "预测日": w.month_end,
                           "训练首日": effective["month_end"].min(), "训练末日": effective["month_end"].max(),
                           "季度数": effective["month_end"].nunique(), "股票季度数": len(effective),
                           "参数": json.dumps(best, ensure_ascii=False)})
        if model == "ic8":
            weights = w.model
        elif model != "xgb":
            weights = pd.Series(w.model["models"][0].coef_, index=features)
        else:
            continue
        params.extend({"模型": NAMES[model], "信息集": name, "预测日": w.month_end,
                       "特征": f, "系数或IC权重": float(v)} for f, v in weights.items())
    return scores, train_rows, params


def correct(rows, family):
    table = pd.DataFrame(family)
    assert not table.isna().any().any()
    rw = romano_wolf(table, lags=2, reps=10000, seed=0).set_index("序列")["RW_p值"]
    for row in rows:
        row["RW_p值"] = float(rw[row.pop("_key")])


def summary(perf, ic, comparisons, reproductions):
    lines = ["# 针对预测关系变化的有限模型对照", "", "2026-12-10。ADR 0024预登记的追加探索；四种做法运行后没有继续搜索窗口、阈值或样本期。原主检验和论文未改。", "",
             "数据为证券身份纠错版，原三信息集、全部20次季度评价、两种既有构建方式及原/加倍成本固定。三种新训练或打分方法加原XGBoost行业内构建对照，共新增四种做法，新数据阶段累计36种。", "",
             "## 全部主成本结果", "",
             "传统/评分/分歧三列是三个嵌套信息集的扣费年化收益；分歧信息集包括分歧及交互项。", "",
             "| 构建 | 方法 | 传统 | 加评分 | 再加分歧 | 分歧减评分 | 分歧平均IC | 分歧夏普 | 分歧最大回撤 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    one = perf[perf["成本倍数"] == 1]
    for method in METHODS.values():
        for name in NAMES.values():
            p = one[(one["构建方式"] == method) & (one["模型"] == name)].set_index("信息集")
            a, b, c = [p.loc[x] for x in q.INFO_SETS]
            ic_c = ic[(ic["模型"] == name) & (ic["信息集"] == "分歧信息集")].iloc[0]["平均IC"]
            lines.append(f"| {method} | {name} | {100*a['年化收益']:.3f}% | {100*b['年化收益']:.3f}% | {100*c['年化收益']:.3f}% | {100*(c['年化收益']-b['年化收益']):+.3f}个百分点 | {ic_c:.5f} | {c['夏普比率']:.3f} | {100*c['最大回撤']:.2f}% |")
    lines += ["", "## 完整统计及复现", "",
              "`performance.csv`含60行：5种方法×3信息集×2种构建×2成本。`returns.csv`保留所有逐期净/毛收益、成本和换手；`ic.csv`保留逐期IC。", "",
              "`return_comparisons.csv`按预登记的16项收益比较统一校正；`ic_comparisons.csv`按8项IC比较统一校正。保存效应、t值、p值和区间，不依据局部结果换主终点。这些只处理本轮比较，不能清除此前探索的选择影响。", "",
              f"`reproduction.csv`的{len(reproductions)}项原结果核对全部通过。原Ridge两种构建及XGBoost原等权结果与纠错版对齐。", "",
              "调参只用首次训练期的时间顺序验证；新候选没有独立的未见历史测试集，旧20期上的改进属于探索发现。预登记全文及代码快照保存在本目录，输入和代码哈希见manifest.json。", "",
              "## 后续使用", "",
              "先分别判断绝对绩效、相对原模型改善、相对评分模型的分歧增量及股票池竞争力；不能只依据最高年化收益选择论文主模型。若有候选，需固定规则后增加未参与选择的新时期验证，或明确作为探索性改进报告。", ""]
    (OUT / "summary.md").write_text("\n".join(lines))


def main():
    if (OUT / "manifest.json").exists():
        raise RuntimeError("结果目录已有运行记录；不自动覆盖")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores").mkdir(exist_ok=True)
    (OUT / "code_snapshot").mkdir(exist_ok=True)
    files = [SOURCE / "monthly_panel.parquet", SOURCE / "esg_measures.parquet",
             ROOT / "data/processed/benchmark_monthly.parquet",
             ROOT / "docs/adr/0024-model-adaptation-exploration.md"]
    code_names = ["model_adaptation.py", "run_model_adaptation.py", "models.py", "infoset.py",
                  "backtest.py", "single_signal.py", "industry_infosets.py", "run_infoset.py",
                  "run_single_signal.py", "build_thesis_draft_results.py", "esg_signals.py", "factor_tests.py"]
    files += [ROOT / "code" / x for x in code_names]
    for name in code_names:
        shutil.copy2(ROOT / "code" / name, OUT / "code_snapshot" / name)
    shutil.copy2(ROOT / "docs/adr/0024-model-adaptation-exploration.md", OUT / "design_before_run.md")
    manifest = {"date": "2026-12-10", "status": "running", "additional_approaches": 4,
                "cumulative_approaches": 36, "window_quarters": WINDOW_QUARTERS,
                "half_life_quarters": HALF_LIFE_QUARTERS, "hashes": {str(x.relative_to(ROOT)): sha256(x) for x in files},
                "methods": NAMES, "completed": [], "note": "已知历史数据上的追加探索；不是独立新样本验证"}
    save_manifest(manifest)
    panel = pd.read_parquet(SOURCE / "monthly_panel.parquet")
    measures = pd.read_parquet(SOURCE / "esg_measures.parquet")
    sample = core_sample(panel, measures)
    ranked = build_features(sample, FACTORS, level="lv_raw", div="dv_raw")
    dates = pd.DatetimeIndex(sorted(sample["month_end"].unique())[8:])
    assert len(dates) == 20
    evaluation = sample[sample["month_end"].isin(dates)].assign(ret_h=lambda x: x["ret_3m"])
    bench_m = pd.read_parquet(ROOT / "data/processed/benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    bench = quarterly_bench(bench_m, dates)
    pools = {(method, cost): ss.run_weights(pool_weights(evaluation, weighting="equal" if method == "original" else "mcap"), evaluation, cost)["port"].set_index("month_end")["net"]
             for method in METHODS for cost in [1., 2.]}
    old_ic = pd.read_csv(ROOT / "results/thesis_draft_20261209/quarterly_ic.csv")
    old_perf = pd.read_csv(ROOT / "results/thesis_draft_20261209/industry_performance.csv")
    old_xgb = pd.read_csv(ROOT / "results/thesis_draft_20261209/quarterly_performance.csv")
    performance, returns, ic_values, ic_rows, train_rows, params, repro = [], [], {}, [], [], [], []
    nets = {}
    for model, label in NAMES.items():
        for name in q.INFO_SETS:
            print(f"开始：{label}，{name}", flush=True)
            scores, w, c = run_model(model, ranked, name)
            train_rows.extend(w); params.extend(c)
            scores = scores.merge(sample[KEY + ["can_buy", "ret_3m", "industry", "ln_mcap"]], on=KEY, validate="1:1")
            assert pd.DatetimeIndex(sorted(scores["month_end"].unique())).equals(dates)
            scores.to_parquet(OUT / "scores" / f"{model}_{name}.parquet", index=False)
            ic = date_ic(scores)
            ic_values[model, name] = ic
            ic_rows.append({"模型": label, "信息集": name, "平均IC": float(ic.mean()), "正IC期数": int((ic > 0).sum()), "期数": len(ic)})
            if model in ("original", "xgb"):
                old = old_ic[(old_ic["模型"] == ("Ridge" if model == "original" else "XGBoost")) & (old_ic["信息集"] == name)].iloc[0]["IC均值"]
                assert np.isclose(ic.mean(), old, atol=1e-12, rtol=0)
                repro.append({"项目": label + name + "IC", "本次": ic.mean(), "原值": old})
            for method, method_name in METHODS.items():
                weights = prediction_weights(scores, method)
                assert np.allclose(weights.groupby("month_end")["weight"].sum(), 1)
                for cost in [1., 2.]:
                    port = ss.run_weights(weights, evaluation, cost)["port"]
                    nets[model, name, method, cost] = port.set_index("month_end")["net"]
                    metadata = {"模型": label, "信息集": name, "构建方式": method_name, "成本倍数": cost}
                    row = {**metadata, **ss.perf_row(port, pools[method, cost], bench, 4)}
                    performance.append(row)
                    returns.append(port.assign(**metadata))
                    if model == "original":
                        old = old_perf[(old_perf["口径"] == "主口径") & (old_perf["样本"] == "自身样本") & (old_perf["成本倍数"] == cost) & (old_perf["构建方式"] == method_name) & (old_perf["信息集"] == name)].iloc[0]
                    elif model == "xgb" and method == "original" and cost == 1:
                        old = old_xgb[(old_xgb["模型"] == "XGBoost") & (old_xgb["信息集"] == name)].iloc[0]
                    else:
                        old = None
                    if old is not None:
                        assert np.isclose(row["年化收益"], old["年化收益"], atol=1e-12, rtol=0)
                        repro.append({"项目": label + name + method_name + str(cost) + "CAGR", "本次": row["年化收益"], "原值": old["年化收益"]})
            pd.DataFrame(performance).to_csv(OUT / "performance.csv", index=False)
            pd.concat(returns, ignore_index=True).to_csv(OUT / "returns.csv", index=False)
            pd.DataFrame(ic_rows).to_csv(OUT / "ic_summary.csv", index=False)
            pd.DataFrame(train_rows).to_csv(OUT / "training_windows.csv", index=False)
            pd.DataFrame(params).to_csv(OUT / "coefficients_or_ic_weights.csv", index=False)
            manifest["completed"].append([model, name]); save_manifest(manifest)
            print(f"完成：平均IC {ic.mean():.5f}", flush=True)
    pd.concat([pd.DataFrame({"模型": NAMES[m], "信息集": n, "建仓日": s.index, "IC": s.to_numpy()})
               for (m, n), s in ic_values.items()], ignore_index=True).to_csv(OUT / "ic.csv", index=False)
    ret_tests, ret_family, ic_tests, ic_family = [], {}, [], {}
    for model in NEW:
        for comparison, ref_model, ref_info in [("分歧减评分", model, "评分信息集"), ("分歧减原Ridge分歧", "original", "分歧信息集")]:
            key = model + comparison
            a, b = ic_values[model, "分歧信息集"], ic_values[ref_model, ref_info]
            ic_tests.append({"模型": NAMES[model], "比较": comparison, **ic_difference(a, b, 2), "_key": key})
            ic_family[key] = a - b
            for method, method_name in METHODS.items():
                a, b = nets[model, "分歧信息集", method, 1.], nets[ref_model, ref_info, method, 1.]
                key = model + comparison + method
                ret_tests.append({"模型": NAMES[model], "比较": comparison, "构建方式": method_name,
                                  **difference_stats(a, b, 2), "_key": key})
                ret_family[key] = a - b
    assert len(ret_tests) == 16 and len(ic_tests) == 8
    correct(ret_tests, ret_family); correct(ic_tests, ic_family)
    pd.DataFrame(ret_tests).to_csv(OUT / "return_comparisons.csv", index=False)
    pd.DataFrame(ic_tests).to_csv(OUT / "ic_comparisons.csv", index=False)
    pd.DataFrame(repro).to_csv(OUT / "reproduction.csv", index=False)
    performance = pd.DataFrame(performance)
    assert len(performance) == 60 and len(ic_rows) == 15
    summary(performance, pd.DataFrame(ic_rows), ret_tests, repro)
    manifest.update(status="complete", performance_rows=60, ic_rows=15, oos_dates=20,
                    reproduction_checks=len(repro), quarterly_sample_rows=len(sample))
    save_manifest(manifest)
    print(f"完整结果写入：{OUT}", flush=True)


if __name__ == "__main__":
    main()
