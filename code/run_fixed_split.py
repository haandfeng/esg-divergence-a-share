"""ADR 0021：照文献按时间前60%固定训练多因子模型，另做用全样本挑传统因子的前视对照。

规则见docs/adr/0021-fixed-split-and-full-sample-screening.md。其余沿用实验六（run_monthly_infoset.py）：
- 每个月末建仓，2019年1月至2025年12月共84个月末，共同有效样本、特征的排名百分位和三类信息集同实验四、六。
- 前50个月（2019-01至2023-02）只训练一次，2023年3月至2025年12月共34个月用同一个模型预测（fixed_split.fixed_split）。
  Ridge和XGBoost在训练期最后12个月逐月验证选一次超参数，网格同实验四；等权打分的方向见下。
- 两个版本：
  - 不挑因子：11个传统因子全进，等权打分的方向按训练期平均秩IC定。结论以它为准。
  - 全样本挑因子（前视对照）：用全部84个月的秩IC、不调整的t值绝对值不小于2挑传统因子，不到3个取|t|最大的3个；
    等权打分所有特征的方向按全部84个月的平均秩IC定。用到了样本外期的信息，不是可以执行的策略。
- 比较：样本外期各月的秩IC差，Newey-West滞后3阶。组合：剔除月末涨停后买入得分前20%等权，持有一个月，
  成本同ADR 0007；相对中证800全收益指数、中证800价格指数和等权股票池各报一遍。
- 对照：实验六扩展窗口每月重训的同一组合，用实验六选中的超参数重跑，只取样本外期；秩IC与
  results/monthly_infoset/ic_by_date.csv逐月核对。

输出：results/fixed_split/下的CSV和summary.md。
运行：uv run python code/run_fixed_split.py（XGBoost耗时较长，宜放后台）。
"""
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import fit_equal_weight, predict_equal_weight
from build_panel import FACTORS
from common import PROCESSED, ROOT
from factor_tests import nw_mean_t
from fixed_split import fixed_split, screen_factors
from infoset import (DIV, INTERACTION, LEVEL, build_features, date_ic, ic_difference, quarterly_bench,
                     quarterly_performance, quarterly_portfolio, tune_q, walk_forward_q)
from models import fit_ridge, fit_xgb, predict
from run_factor_tests import NAMES, to_markdown
from run_infoset import COMPARISONS, INFO_SETS, TUNED
from run_monthly_infoset import N_INIT as EXP6_N_INIT, RET, common_sample, load

N_TRAIN = 50          # 2019-01至2023-02
N_VALID = 12          # 训练期最后12个月逐月验证选超参数
T_MIN, MIN_KEEP = 2.0, 3
NW_LAGS = 3
PERIODS = 12
MODELS = ["Ridge", "等权打分", "XGBoost"]
VERSIONS = ["不挑因子", "全样本挑因子"]
OUT_DIR = ROOT / "results" / "fixed_split"
EXP6_TUNING = ROOT / "results" / "monthly_infoset" / "tuning.csv"
EXP6_IC = ROOT / "results" / "monthly_infoset" / "ic_by_date.csv"
ESG_FEATURES = [LEVEL, DIV, INTERACTION]
FIT = {"Ridge": fit_ridge, "XGBoost": fit_xgb}


def model_spec(model: str, ranked: pd.DataFrame, features: list[str], directions_full: pd.Series | None):
    """返回(fit, predict, 选中的超参数, 调参表)。directions_full不为空时，等权打分用全样本方向。"""
    if model == "等权打分":
        if directions_full is None:
            return partial(fit_equal_weight, label=RET), predict_equal_weight, None, None
        return (lambda train, feats: directions_full.loc[feats]), predict_equal_weight, None, None
    fit, grid = TUNED[model]
    best, table = tune_q(ranked, features, fit, predict, grid, n_init=N_TRAIN, min_train=N_TRAIN - N_VALID, ret=RET)
    return partial(fit, **best), predict, best, table


def exp6_params(model: str, name: str) -> dict:
    """实验六为该模型、信息集选中的超参数。"""
    t = pd.read_csv(EXP6_TUNING)
    row = t[(t["模型"] == model) & (t["信息集"] == name) & t["选中"]].iloc[0]
    if model == "Ridge":
        return {"alpha": float(row["alpha"])}
    return {"max_depth": int(row["max_depth"]), "n_estimators": int(row["n_estimators"]),
            "min_child_weight": int(row["min_child_weight"])}


def exp6_scores(ranked: pd.DataFrame, model: str, name: str) -> pd.DataFrame:
    """实验六的扩展窗口：前24个月首次训练，此后每月用此前全部月份重训。"""
    features = FACTORS + INFO_SETS[name]
    if model == "等权打分":
        fit, pred = partial(fit_equal_weight, label=RET), predict_equal_weight
    else:
        fit, pred = partial(FIT[model], **exp6_params(model, name)), predict
    scores, _ = walk_forward_q(ranked, features, fit, pred, n_init=EXP6_N_INIT)
    return scores


def performance(scores: pd.DataFrame, benches: dict[str, pd.Series]) -> tuple[dict, pd.Series]:
    """扣费后绩效，相对每个基准各报年化超额、信息比率和跑赢的月数。"""
    port = quarterly_portfolio(scores, ret=RET)["port"]
    r = port.set_index("month_end")["net"]
    first = next(iter(benches))
    base = quarterly_performance(port, benches[first], periods_per_year=PERIODS)
    out = {k: base[k] for k in ["期数", "年化收益", "年化波动率", "夏普比率", "最大回撤"]}
    out["月均单边换手率"] = base["季均单边换手率"]
    for bname, b in benches.items():
        perf = quarterly_performance(port, b, periods_per_year=PERIODS)
        out[f"相对{bname}年化超额"] = perf["年化超额收益"]
        out[f"相对{bname}信息比率"] = perf["信息比率"]
        out[f"跑赢{bname}月数"] = int((r - b.reindex(r.index) > 0).sum())
    return out, r


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    sample = common_sample(df)
    ranked = build_features(sample, FACTORS, level="lv_raw", div="dv_raw", ret=RET)
    dates = sorted(ranked["month_end"].unique())
    test_dates = pd.DatetimeIndex(dates[N_TRAIN:])

    # 全样本挑因子：用全部84个月，含样本外期
    kept, screen = screen_factors(sample, FACTORS, label=RET, t_min=T_MIN, min_keep=MIN_KEEP)
    screen["因子名"] = screen["因子"].map(NAMES)
    directions_full = fit_equal_weight(ranked, FACTORS + ESG_FEATURES, label=RET)
    factor_sets = {"不挑因子": FACTORS, "全样本挑因子": kept}

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")
    test_ranked = ranked[ranked["month_end"].isin(test_dates)]
    pool = quarterly_portfolio(test_ranked.assign(score=0.0), frac=1.0, ret=RET)["port"].set_index("month_end")["net"]
    benches = {"中证800全收益": quarterly_bench(bench_m["bench_ret_next"], test_dates, horizon=1),
               "中证800价格": quarterly_bench(bench_m["bench_price_ret_next"], test_dates, horizon=1),
               "等权股票池": pool}

    ics, diffs, perfs, ic_mean, tuning, rets, windows = [], [], [], [], [], {}, []
    for version in VERSIONS:
        for model in MODELS:
            ic_by = {}
            for name in INFO_SETS:
                print(f"{version}，{model}，{name}", flush=True)
                features = factor_sets[version] + INFO_SETS[name]
                dfull = directions_full if version == "全样本挑因子" else None
                fit, pred, best, table = model_spec(model, ranked, features, dfull)
                scores, info = fixed_split(ranked, features, fit, pred, n_train=N_TRAIN)
                scores = scores.merge(ranked[["month_end", "code", "can_buy", RET]], on=["month_end", "code"])
                ic = date_ic(scores, label=RET)
                ic_by[name] = ic
                ics.append(ic.rename("秩IC").reset_index().assign(版本=version, 模型=model, 信息集=name))
                m, t = nw_mean_t(ic, lags=NW_LAGS)
                ic_mean.append({"版本": version, "模型": model, "信息集": name, "期数": len(ic), "秩IC均值": m, "NW_t值": t})
                perf, r = performance(scores, benches)
                perfs.append({"版本": version, "模型": model, "信息集": name, **perf})
                rets[f"{version}|{model}|{name}"] = r
                if table is not None:
                    tuning.append(table.assign(版本=version, 模型=model, 信息集=name, 选中=[g == best for g in TUNED[model][1]]))
                windows.append({"版本": version, "模型": model, "信息集": name, "特征数": len(features),
                                "训练首月": info["train_first"].date(), "训练末月": info["train_last"].date(),
                                "样本外首月": info["test_first"].date(), "样本外末月": info["test_last"].date(),
                                "训练股票月份": info["train_rows"], "超参数": "" if best is None else str(best)})
            for a, b in COMPARISONS:
                diffs.append({"版本": version, "模型": model, "比较": f"{a}减{b}",
                              **ic_difference(ic_by[a], ic_by[b], lags=NW_LAGS)})

    # 对照：实验六的扩展窗口，只取样本外期
    exp6_ic = pd.read_csv(EXP6_IC, parse_dates=["month_end"])
    check = []
    for model in MODELS:
        ic_by = {}
        for name in INFO_SETS:
            print(f"实验六对照，{model}，{name}", flush=True)
            scores = exp6_scores(ranked, model, name)
            scores = scores.merge(ranked[["month_end", "code", "can_buy", RET]], on=["month_end", "code"])
            full_ic = date_ic(scores, label=RET)
            ref = exp6_ic[(exp6_ic["模型"] == model) & (exp6_ic["信息集"] == name)].set_index("month_end")["秩IC"]
            check.append({"模型": model, "信息集": name, "月数": len(full_ic),
                          "与实验六秩IC的最大绝对差": float((full_ic - ref.reindex(full_ic.index)).abs().max())})
            scores = scores[scores["month_end"].isin(test_dates)]
            ic = full_ic.reindex(test_dates)
            ic_by[name] = ic
            ics.append(ic.rename("秩IC").rename_axis("month_end").reset_index().assign(版本="实验六扩展窗口", 模型=model, 信息集=name))
            m, t = nw_mean_t(ic, lags=NW_LAGS)
            ic_mean.append({"版本": "实验六扩展窗口", "模型": model, "信息集": name, "期数": len(ic), "秩IC均值": m, "NW_t值": t})
            perf, r = performance(scores, benches)
            perfs.append({"版本": "实验六扩展窗口", "模型": model, "信息集": name, **perf})
            rets[f"实验六扩展窗口|{model}|{name}"] = r
        for a, b in COMPARISONS:
            diffs.append({"版本": "实验六扩展窗口", "模型": model, "比较": f"{a}减{b}",
                          **ic_difference(ic_by[a], ic_by[b], lags=NW_LAGS)})

    diffs, perfs, ic_mean, check = map(pd.DataFrame, [diffs, perfs, ic_mean, check])
    tuning = pd.concat(tuning, ignore_index=True)
    returns = pd.DataFrame(rets).assign(**{k: v.reindex(test_dates).to_numpy() for k, v in benches.items()})
    screen.to_csv(OUT_DIR / "screening.csv", index=False)
    diffs.to_csv(OUT_DIR / "ic_diff.csv", index=False)
    perfs.to_csv(OUT_DIR / "performance.csv", index=False)
    ic_mean.to_csv(OUT_DIR / "ic_mean.csv", index=False)
    tuning.to_csv(OUT_DIR / "tuning.csv", index=False)
    pd.concat(ics, ignore_index=True).to_csv(OUT_DIR / "ic_by_date.csv", index=False)
    returns.rename_axis("month_end").to_csv(OUT_DIR / "returns_by_month.csv")
    pd.DataFrame(windows).to_csv(OUT_DIR / "windows.csv", index=False)
    check.to_csv(OUT_DIR / "exp6_check.csv", index=False)
    write_summary(sample, dates, kept, screen, diffs, perfs, ic_mean, check, pd.DataFrame(windows), benches)
    print(f"结果写到{OUT_DIR}")


def pct(x):
    return f"{100 * x:.2f}"


def write_summary(sample, dates, kept, screen, diffs, perfs, ic_mean, check, windows, benches):
    n_by = sample.groupby("month_end").size()
    main = diffs[(diffs["版本"] == "不挑因子") & (diffs["模型"] == "Ridge")
                 & (diffs["比较"] == "分歧信息集减评分信息集")].iloc[0]
    sig = bool(main["p值_正态"] <= 0.05)
    verdict = ("补充分析显示，按前60%固定训练时，加入评级分歧后模型的样本外秩IC显著提高" if sig and main["IC差均值"] > 0
               else "补充分析没有发现按前60%固定训练时加入评级分歧后模型的样本外秩IC显著提高")
    if sig and main["IC差均值"] < 0:
        verdict = "补充分析显示，按前60%固定训练时，加入评级分歧后模型的样本外秩IC显著降低"
    L = ["# 照文献按时间前60%固定训练，另做用全样本挑因子的前视对照", "",
         "由`code/run_fixed_split.py`生成，规则见`docs/adr/0021-fixed-split-and-full-sample-screening.md`。"
         "这是看过结果后加做的，结论写成“补充分析显示”。全样本挑因子的版本用到了样本外期的信息，只作前视对照。", "",
         "## 样本和切分", "",
         f"- 每月共同有效样本{n_by.min()}至{n_by.max()}只，{len(dates)}个月末（{dates[0].date()}至{dates[-1].date()}）。",
         f"- 前{N_TRAIN}个月（{dates[0].date()}至{dates[N_TRAIN - 1].date()}）只训练一次；"
         f"样本外期{len(dates) - N_TRAIN}个月（{dates[N_TRAIN].date()}至{dates[-1].date()}）用同一个模型预测。",
         "- 实验六扩展窗口的对照用实验六选中的超参数重跑，秩IC与实验六逐月核对，最大绝对差："
         + "；".join(f"{r.模型}{r.信息集}{r.与实验六秩IC的最大绝对差:.1e}" for r in check.itertuples()) + "。", "",
         "## 判断", "", f"- Ridge、不挑因子：分歧信息集减评分信息集的秩IC差均值{main['IC差均值']:.4f}，NW t值{main['NW_t值']:.2f}，"
         f"p值{main['p值_正态']:.3f}（正态近似），{main['p值_t分布']:.3f}（t分布）。{verdict}。", "",
         "## 全样本挑因子", "",
         f"用全部{len(dates)}个月（含样本外期）的秩IC，不调整的t值绝对值不小于{T_MIN:g}的保留，不到{MIN_KEEP}个取|t|最大的{MIN_KEEP}个。"
         f"保留：{'、'.join(NAMES.get(f, f) for f in kept)}。", ""]
    s = screen[["因子名", "月数", "IC均值", "t值", "保留"]].copy()
    L += [to_markdown(s.round({"IC均值": 4, "t值": 2})), "",
          "## 秩IC差", "", "样本外期每月一个值，Newey-West滞后3阶。只有第一节写的一行用于判断，其余只作描述。", ""]
    d = diffs[["版本", "模型", "比较", "期数", "IC差均值", "NW_t值", "p值_正态", "p值_t分布"]].copy()
    L += [to_markdown(d.round({"IC差均值": 4, "NW_t值": 2, "p值_正态": 3, "p值_t分布": 3})), "",
          "## 各模型的样本外秩IC", "", to_markdown(ic_mean.round({"秩IC均值": 4, "NW_t值": 2})), "",
          "## 组合表现", "",
          "样本外期每月末剔除涨停后买入得分前20%等权，扣费后。年化收益按几何平均；年化超额为组合年化收益减基准年化收益；"
          "信息比率为逐月收益差的均值除以标准差乘√12。等权股票池为同一共同有效样本剔除涨停后全部等权买入，同样扣费。", ""]
    bench_ann = {k: (1 + v).prod() ** (PERIODS / len(v)) - 1 for k, v in benches.items()}
    L.append("样本外期基准年化收益：" + "；".join(f"{k}{pct(v)}%" for k, v in bench_ann.items()) + "。")
    L.append("")
    cols = ["版本", "模型", "信息集", "年化收益", "相对中证800全收益年化超额", "相对中证800价格年化超额", "相对等权股票池年化超额",
            "相对等权股票池信息比率", "跑赢中证800价格月数", "夏普比率", "最大回撤", "月均单边换手率"]
    p = perfs[cols].copy()
    for c in ["年化收益", "相对中证800全收益年化超额", "相对中证800价格年化超额", "相对等权股票池年化超额", "最大回撤", "月均单边换手率"]:
        p[c] = (100 * p[c]).round(2)
    p = p.rename(columns={c: c + "(%)" for c in ["年化收益", "相对中证800全收益年化超额", "相对中证800价格年化超额",
                                                 "相对等权股票池年化超额", "最大回撤", "月均单边换手率"]})
    L += [to_markdown(p.round(2)), "", "## 选中的超参数和训练窗口", "", to_markdown(windows), ""]
    (OUT_DIR / "summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
