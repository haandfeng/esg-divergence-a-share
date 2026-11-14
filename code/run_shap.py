"""SHAP解释：分歧信息集上的XGBoost怎样使用各因子，尤其是评级分歧。

SHAP只解释模型的预测，不能证明增量、统计显著性或独立Alpha，也不能证明没有过拟合。增量结论以
results/backtest/的样本外对照为准。相关因子之间，SHAP的归因分配可能变化。

做法：
- 按run_backtest.py的做法重新训练分歧信息集的XGBoost：同样的共同有效样本、排名预处理、网格调参、5个种子和
  扩展窗口。先核对预测得分、秩IC和扣费后收益与results/backtest/xgb_*.csv一致，核对通过才计算SHAP。
- 每个训练窗口（2022至2025年，每年1月末重训一次）的5个种子模型，各自用TreeExplainer（树路径依赖口径）
  在该窗口所预测的样本外月份上计算SHAP，然后5个种子取平均。预测得分是5个模型预测值的平均，SHAP对模型
  线性可加，所以平均后的SHAP就是这个得分的SHAP：基准值 + 各因子SHAP之和 = 预测得分，脚本逐窗口核对。
- 汇总：四个窗口样本外期的股票月份合在一起（每个股票月份由它所属窗口的模型解释），计算各因子的平均绝对SHAP、
  评级分歧的依赖关系和因子两两之间的交互。SHAP的单位是预测得分，即下月收益截面排名百分位的预测值。

输出：results/shap/下的CSV、图和summary.md。
运行：uv run python code/run_shap.py（先运行build_panel.py、build_esg.py和run_backtest.py）
"""
from functools import partial

import matplotlib
import numpy as np
import pandas as pd
import shap

from backtest import rank_pct, walk_forward
from common import PROCESSED, ROOT
from dataset import available_factors, common_sample, load_months
from models import LABEL, SEEDS, TUNE_VALID, XGB_GRID, fit_xgb, predict, tune
from run_backtest import FIRST_TEST, INFO_SETS, LAST_TEST, evaluate
from run_backtest import OUT_DIR as BACKTEST_DIR
from run_factor_tests import NAMES, to_markdown

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  要在选定后端之后导入

OUT_DIR = ROOT / "results" / "shap"
INFO_SET, MODEL = "分歧信息集", "XGBoost"
FOCUS = "esg_div"                     # 要看的因子：评级分歧
N_BINS = 5                            # 评级分歧排名百分位分成几组，看作用方向
DEPENDENCE_BINS = 20                  # 依赖图右侧的分组数
TOP_SHOWN = 5                         # summary里列出的最强交互对数和相关系数个数
TOLERANCE = 1e-9                      # 复现核对允许的最大差异
ADDITIVITY_TOLERANCE = 1e-4           # 可加性核对：xgboost内部用float32，容许这个量级的差异

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# ---------- 重新训练并核对 ----------

def prepare() -> tuple[pd.DataFrame, pd.DataFrame, list[str], pd.Series]:
    """与run_backtest.main相同的样本和预处理：返回共同有效样本、排名后的样本、分歧信息集的因子和基准收益。

    这几行是复制的，run_backtest.py不归本任务改动；复制是否走样由check_reproduction核对。
    """
    df = load_months()
    traditional = available_factors(df[df["ok"]])
    features_all = traditional + ["esg_level", "esg_div"]
    sample = common_sample(df, features_all)
    ranked = sample.copy()
    ranked[features_all] = rank_pct(sample, features_all)
    ranked[LABEL] = rank_pct(sample, ["ret_next"])["ret_next"]
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    return sample, ranked, traditional + INFO_SETS[INFO_SET], bench


def retrain(ranked: pd.DataFrame, features: list[str]):
    """调一次超参数，再扩展窗口训练：返回选中的超参数、验证结果、样本外预测得分和各窗口的模型。"""
    best, table = tune(ranked, features, fit_xgb, predict, XGB_GRID)
    scores, windows = walk_forward(ranked, features, partial(fit_xgb, **best), predict, FIRST_TEST, LAST_TEST)
    return best, table, scores, windows


def _max_diff(new: pd.Series, old: pd.Series, what: str) -> float:
    """两个以同一索引对齐的序列的最大绝对差；索引不同直接报错。"""
    if len(new) != len(old) or not new.index.sort_values().equals(old.index.sort_values()):
        raise AssertionError(f"{what}：重新训练的结果与results/backtest里的行不一致")
    return float((new - old.reindex(new.index)).abs().max())


def check_reproduction(scores, sample, bench, best, table) -> pd.DataFrame:
    """核对重新训练的结果与正式对照一致：超参数选择、持仓的预测得分、秩IC、扣费后月收益。

    差异超过TOLERANCE就报错，不继续计算SHAP。返回核对表。
    """
    def read(name):
        t = pd.read_csv(BACKTEST_DIR / name)
        return t[t["信息集"] == INFO_SET] if "信息集" in t else t

    tuning = read("tuning.csv")
    tuning = tuning[tuning["模型"] == MODEL]
    params = list(XGB_GRID[0])        # 网格里搜索的全部超参数
    ref_best = tuning[tuning["选中"]].iloc[0]
    same_choice = all(int(ref_best[p]) == best[p] for p in params)
    key = lambda t: t[params].astype(int).astype(str).agg("-".join, axis=1)   # noqa: E731
    tune_diff = _max_diff(table.set_index(key(table))["验证期平均秩IC"],
                          tuning.set_index(key(tuning))["验证期平均秩IC"], "超参数验证结果")

    out = evaluate(scores, sample, bench)
    ic_ref = read("xgb_ic.csv").assign(month_end=lambda t: pd.to_datetime(t["month_end"])).set_index("month_end")
    monthly_ref = read("xgb_monthly.csv").assign(month_end=lambda t: pd.to_datetime(t["month_end"])
                                                 ).set_index("month_end")
    held_ref = read("xgb_holdings.csv").assign(month_end=lambda t: pd.to_datetime(t["month_end"])
                                               ).set_index(["month_end", "code"])
    held = out["holdings"].set_index(["month_end", "code"])
    port = out["port"].set_index("month_end")
    rows = [
        {"核对项": "超参数验证期秩IC（8组网格）", "条数": len(table), "最大绝对差": tune_diff,
         "备注": "选中的超参数与正式对照" + ("相同" if same_choice else "不同")},
        {"核对项": "入选持仓的预测得分", "条数": len(held),
         "最大绝对差": _max_diff(held["score"], held_ref["score"], "持仓得分"), "备注": ""},
        {"核对项": "样本外月度秩IC", "条数": len(out["ic"]),
         "最大绝对差": _max_diff(out["ic"], ic_ref["ic"], "秩IC"), "备注": ""},
        {"核对项": "扣费后月收益", "条数": len(port),
         "最大绝对差": _max_diff(port["net"], monthly_ref["net"], "扣费后月收益"), "备注": ""},
        {"核对项": "月度换手率", "条数": len(port),
         "最大绝对差": _max_diff(port["turnover"], monthly_ref["turnover"], "月度换手率"), "备注": ""},
    ]
    checks = pd.DataFrame(rows)
    if not same_choice or (checks["最大绝对差"] > TOLERANCE).any():
        raise AssertionError(f"重新训练的结果与results/backtest不一致，不计算SHAP：\n{checks.to_string()}")
    return checks


# ---------- SHAP的计算与汇总 ----------

def explain_model(model: dict, X: np.ndarray) -> dict:
    """一个训练窗口的模型在X上的SHAP：每个种子模型各算一次，再取平均。

    返回：by_seed（种子×样本×因子的SHAP）、values（5个种子的平均）、base（基准值，各模型的平均）、
    interaction（样本×因子×因子的SHAP交互值，各模型的平均）。TreeExplainer不给背景数据，
    用树路径依赖口径，不对因子之间的相关性做单独处理。
    """
    X = np.asarray(X, dtype=np.float32)       # xgboost内部按float32比较分裂点
    by_seed, bases, interaction = [], [], 0.0
    for m in model["models"]:
        explainer = shap.TreeExplainer(m)
        by_seed.append(explainer.shap_values(X))
        bases.append(float(np.ravel(explainer.expected_value)[0]))
        interaction = interaction + explainer.shap_interaction_values(X) / len(model["models"])
    by_seed = np.stack(by_seed)
    return {"by_seed": by_seed, "values": by_seed.mean(axis=0), "base": float(np.mean(bases)),
            "interaction": interaction}


def mean_abs(values: np.ndarray) -> np.ndarray:
    """各因子的平均绝对SHAP（样本维取绝对值再平均）。values：样本×因子。"""
    return np.abs(values).mean(axis=0)


def pair_strength(interaction: np.ndarray) -> np.ndarray:
    """因子两两之间的交互强度，因子×因子。

    非对角线是第i、j个因子的交互合计|φij + φji|的样本平均（shap_interaction_values把一对因子的
    交互平分在φij和φji里，所以要加起来）；对角线是主效应|φii|的样本平均。
    """
    strength = np.abs(interaction + interaction.transpose(0, 2, 1)).mean(axis=0)
    np.fill_diagonal(strength, np.abs(np.einsum("nii->ni", interaction)).mean(axis=0))
    return strength


def binned_mean(x: pd.Series, y: pd.Series, n_bins: int = N_BINS) -> pd.DataFrame:
    """x是0到1的排名百分位，等宽分成n_bins组，每组的样本数和y的均值。"""
    edges = np.linspace(0, 1, n_bins + 1)
    group = pd.cut(x, edges, include_lowest=True, labels=range(1, n_bins + 1))
    out = y.groupby(group, observed=False).agg(["size", "mean"])
    return out.rename(columns={"size": "样本数", "mean": "SHAP均值"}).rename_axis("分组")


def explain_windows(windows: pd.DataFrame, ranked: pd.DataFrame, scores: pd.DataFrame, features: list[str]):
    """每个训练窗口解释它所预测的样本外月份，核对可加性，返回合并后的结果。"""
    month = ranked["month_end"].dt.to_period("M")
    parts, by_seed, inter, bases, additivity = [], [], [], [], []
    for w in windows.itertuples():
        test = ranked[(ranked["month_end"].dt.year == w.year) & (month >= pd.Period(FIRST_TEST, "M"))
                      & (month <= pd.Period(LAST_TEST, "M"))]
        e = explain_model(w.model, test[features].to_numpy())
        # 可加性：基准值 + 各因子SHAP之和 = 该窗口模型的预测得分，也等于回测里使用的得分
        pred = e["base"] + e["values"].sum(axis=1)
        used = scores.set_index(["month_end", "code"])["score"].reindex(
            pd.MultiIndex.from_frame(test[["month_end", "code"]])).to_numpy()
        gap = float(np.abs(pred - used).max())
        # 交互值按行加总应等于SHAP值
        gap_inter = float(np.abs(e["interaction"].sum(axis=2) - e["values"]).max())
        if gap > ADDITIVITY_TOLERANCE or gap_inter > ADDITIVITY_TOLERANCE:
            raise AssertionError(f"{w.year}年窗口的SHAP不满足可加性：与得分差{gap:.2e}，交互值加总差{gap_inter:.2e}")
        additivity.append({"重训年份": w.year, "解释的股票月份数": len(test), "基准值": e["base"],
                           "与预测得分的最大绝对差": gap, "交互值加总与SHAP的最大绝对差": gap_inter})
        parts.append(test[["month_end", "code"]].assign(重训年份=w.year, score=used))
        by_seed.append(e["by_seed"])
        inter.append(e["interaction"])
        bases.append(e["base"])
    index = pd.concat(parts, ignore_index=True)
    return {"index": index, "by_seed": np.concatenate(by_seed, axis=1), "values": np.concatenate(
        [b.mean(axis=0) for b in by_seed]), "interaction": np.concatenate(inter), "bases": bases,
        "additivity": pd.DataFrame(additivity)}


# ---------- 结果表 ----------

def importance_table(values, by_seed, interaction, features) -> pd.DataFrame:
    """各因子的平均绝对SHAP、占比、排名，5个种子各自的最小最大值，以及主效应的平均绝对值。"""
    total = mean_abs(values)
    seeds = np.stack([mean_abs(v) for v in by_seed])          # 种子×因子
    out = pd.DataFrame({"因子": [NAMES[f] for f in features], "代码": features, "平均绝对SHAP": total,
                        "占比(%)": total / total.sum() * 100,
                        "种子最小": seeds.min(axis=0), "种子最大": seeds.max(axis=0),
                        "主效应平均绝对值": np.diag(pair_strength(interaction))})
    out["排名"] = out["平均绝对SHAP"].rank(ascending=False).astype(int)
    return out.sort_values("平均绝对SHAP", ascending=False).reset_index(drop=True)


def importance_by_year(index, values, features) -> pd.DataFrame:
    rows = []
    for year, g in index.groupby("重训年份"):
        total = mean_abs(values[g.index.to_numpy()])
        rows.append(pd.DataFrame({"重训年份": year, "因子": [NAMES[f] for f in features], "平均绝对SHAP": total,
                                  "占比(%)": total / total.sum() * 100,
                                  "排名": pd.Series(total).rank(ascending=False).astype(int)}))
    return pd.concat(rows, ignore_index=True)


def direction_tables(index, ranked_x: pd.Series, shap_focus: np.ndarray):
    """评级分歧作用方向：排名分组的SHAP均值（合计和分窗口），以及排名与SHAP的秩相关。"""
    y = pd.Series(shap_focus, index=index.index)
    pooled = binned_mean(ranked_x, y).assign(重训年份="合计")
    parts = [pooled] + [binned_mean(ranked_x[g.index], y[g.index]).assign(重训年份=str(year))
                        for year, g in index.groupby("重训年份")]
    bins = pd.concat(parts).reset_index()
    rows = []
    for label, g in [("合计", index), *[(str(y_), g) for y_, g in index.groupby("重训年份")]]:
        sub = bins[bins["重训年份"] == label].set_index("分组")["SHAP均值"]
        rows.append({"重训年份": label, "样本数": len(g),
                     "排名与SHAP的秩相关": ranked_x[g.index].corr(y[g.index], method="spearman"),
                     "平均绝对SHAP": float(y[g.index].abs().mean()),
                     "最高组减最低组的SHAP均值": float(sub.iloc[-1] - sub.iloc[0])})
    return bins, pd.DataFrame(rows)


def interaction_table(strength, features) -> pd.DataFrame:
    """所有因子对的交互强度，由强到弱。"""
    rows = [{"因子A": NAMES[features[i]], "因子B": NAMES[features[j]], "平均绝对交互": strength[i, j]}
            for i in range(len(features)) for j in range(i + 1, len(features))]
    return pd.DataFrame(rows).sort_values("平均绝对交互", ascending=False).reset_index(drop=True)


def feature_correlations(ranked_oos: pd.DataFrame, features) -> pd.DataFrame:
    """样本外各月截面内因子排名百分位两两相关系数的月度平均。"""
    mats = [g[features].corr().to_numpy() for _, g in ranked_oos.groupby("month_end")]
    labels = [NAMES[f] for f in features]
    return pd.DataFrame(np.mean(mats, axis=0), index=labels, columns=labels)


# ---------- 图 ----------

def plot_importance(imp: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    d = imp.iloc[::-1]
    colors = ["#c0392b" if c == FOCUS else "#7f8c8d" for c in d["代码"]]
    ax.barh(d["因子"], d["平均绝对SHAP"], color=colors)
    # 柱是5个种子平均后的SHAP的平均绝对值；黑线是5个种子各自单独计算的最小到最大。
    # 种子平均会抵消各模型里互不一致的部分，所以柱不一定落在黑线之内
    ax.hlines(range(len(d)), d["种子最小"], d["种子最大"], color="black", lw=1.2)
    ax.set_xlabel("平均绝对SHAP（预测得分的单位；黑线为单个种子模型的范围）")
    ax.set_title(f"{MODEL}（{INFO_SET}）：各因子的平均绝对SHAP")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_dependence(x, y, color, color_name, by_year: pd.DataFrame, path):
    """左：评级分歧排名与其SHAP的散点，颜色为交互最强的因子的排名；右：各窗口等宽20组的SHAP均值。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sc = axes[0].scatter(x, y, c=color, s=3, alpha=0.4, cmap="coolwarm", rasterized=True)
    fig.colorbar(sc, ax=axes[0], label=f"{color_name}（排名百分位）")
    axes[0].set_xlabel("评级分歧（排名百分位）")
    axes[0].set_ylabel("评级分歧的SHAP")
    axes[0].set_title("依赖图：全部样本外股票月份")
    axes[0].axhline(0, color="black", lw=0.5)
    for year, g in by_year.groupby("重训年份"):
        axes[1].plot(g["x"], g["y"], marker="o", ms=3, label=f"{year}年窗口" if year != "合计" else "合计",
                     lw=2.2 if year == "合计" else 1, color="black" if year == "合计" else None)
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_xlabel(f"评级分歧（排名百分位，等宽{DEPENDENCE_BINS}组）")
    axes[1].set_ylabel("每组评级分歧SHAP的均值")
    axes[1].set_title("分窗口的分组均值")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_interactions(strength: np.ndarray, features, path):
    labels = [NAMES[f] for f in features]
    order = np.argsort(-np.diag(strength))
    s = strength[np.ix_(order, order)].copy()
    np.fill_diagonal(s, np.nan)          # 主效应比交互大得多，画在一起会盖住交互之间的差别，主效应见importance.csv
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(np.ma.masked_invalid(s), cmap="Reds")
    ax.set_xticks(range(len(labels)), [labels[i] for i in order], rotation=60, ha="right")
    ax.set_yticks(range(len(labels)), [labels[i] for i in order])
    fig.colorbar(im, ax=ax, label="两个因子的交互合计的平均绝对值（预测得分的单位）")
    ax.set_title("SHAP两两交互的强度（因子按主效应由大到小排列，对角线留空）")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def dependence_bins(x: pd.Series, y: pd.Series, index: pd.DataFrame, n: int = DEPENDENCE_BINS) -> pd.DataFrame:
    """依赖图右侧用的数据：合计和分窗口，等宽n组的组中点和SHAP均值。"""
    rows = []
    for label, idx in [("合计", index.index), *[(str(yr), g.index) for yr, g in index.groupby("重训年份")]]:
        b = binned_mean(x[idx], y[idx], n)
        rows.append(pd.DataFrame({"重训年份": label, "x": (b.index.astype(int) - 0.5) / n, "y": b["SHAP均值"].to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def main():
    sample, ranked, features, bench = prepare()
    best, table, scores, windows = retrain(ranked, features)
    checks = check_reproduction(scores, sample, bench, best, table)
    print(checks.to_string(index=False))

    res = explain_windows(windows, ranked, scores, features)
    print(res["additivity"].to_string(index=False))
    index, values, by_seed, inter = res["index"], res["values"], res["by_seed"], res["interaction"]
    oos = ranked.set_index(["month_end", "code"]).loc[pd.MultiIndex.from_frame(index[["month_end", "code"]])]
    oos = oos.reset_index()
    k = features.index(FOCUS)

    imp = importance_table(values, by_seed, inter, features)
    imp_year = importance_by_year(index, values, features)
    strength = pair_strength(inter)
    pairs = interaction_table(strength, features)
    bins, direction = direction_tables(index, oos[FOCUS], values[:, k])
    corr = feature_correlations(oos, features)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks.to_csv(OUT_DIR / "reproduction.csv", index=False)
    res["additivity"].to_csv(OUT_DIR / "additivity.csv", index=False)
    imp.drop(columns="代码").to_csv(OUT_DIR / "importance.csv", index=False)
    imp_year.to_csv(OUT_DIR / "importance_by_year.csv", index=False)
    bins.to_csv(OUT_DIR / "esg_div_bins.csv", index=False)
    direction.to_csv(OUT_DIR / "esg_div_direction.csv", index=False)
    pairs.to_csv(OUT_DIR / "interactions.csv", index=False)
    corr.to_csv(OUT_DIR / "feature_correlations.csv")

    plot_importance(imp, OUT_DIR / "importance.png")
    partner = pairs[(pairs["因子A"] == NAMES[FOCUS]) | (pairs["因子B"] == NAMES[FOCUS])].iloc[0]
    partner_name = partner["因子B"] if partner["因子A"] == NAMES[FOCUS] else partner["因子A"]
    partner_code = next(f for f in features if NAMES[f] == partner_name)
    y_focus = pd.Series(values[:, k], index=index.index)
    plot_dependence(oos[FOCUS], y_focus, oos[partner_code], partner_name,
                    dependence_bins(oos[FOCUS], y_focus, index), OUT_DIR / "dependence_esg_div.png")
    plot_interactions(strength, features, OUT_DIR / "interactions.png")

    write_summary(best, table, checks, res, imp, imp_year, bins, direction, pairs, corr, oos, features, windows)


def pattern(means: list[float]) -> str:
    """一组按分歧排名由低到高排列的SHAP均值的形状：单调上升、单调下降或不单调。"""
    steps = np.diff(means)
    if (steps > 0).all():
        return "随评级分歧排名上升而单调上升"
    if (steps < 0).all():
        return "随评级分歧排名上升而单调下降"
    return "不随评级分歧排名单调变化"


def write_summary(best, table, checks, res, imp, imp_year, bins, direction, pairs, corr, oos, features, windows):
    index = res["index"]
    n_months, n_rows = index["month_end"].nunique(), len(index)
    score_sd = index.groupby("month_end")["score"].std().mean()
    focus_name, level_name = NAMES[FOCUS], NAMES["esg_level"]
    row = imp[imp["代码"] == FOCUS].iloc[0]
    level_row = imp[imp["代码"] == "esg_level"].iloc[0]
    n_feat = len(features)
    incremental = pd.read_csv(BACKTEST_DIR / "xgb_incremental.csv")
    inc = incremental[incremental["比较"] == f"{INFO_SET}减评分信息集"].iloc[0]
    valid_ic = table["验证期平均秩IC"]

    win = windows[["year", "train_first", "train_last", "train_months"]].copy()
    win["训练期"] = [f"{a:%Y-%m}至{b:%Y-%m}" for a, b in zip(win["train_first"], win["train_last"])]
    win = win.rename(columns={"year": "重训年份", "train_months": "训练月数"})[["重训年份", "训练期", "训练月数"]]
    win = win.merge(res["additivity"][["重训年份", "解释的股票月份数", "基准值"]], on="重训年份")

    imp_show = imp.drop(columns="代码").rename(columns={"种子最小": "单个种子最小", "种子最大": "单个种子最大"})
    imp_show.insert(0, "排名", imp_show.pop("排名"))
    imp_show["占比(%)"] = imp_show["占比(%)"].map("{:.1f}".format)
    by_year = imp_year[imp_year["因子"] == focus_name].drop(columns="因子")
    by_year = by_year.assign(**{"占比(%)": by_year["占比(%)"].map("{:.1f}".format)})

    pooled = bins[bins["重训年份"] == "合计"]["SHAP均值"].tolist()
    wide = bins.pivot(index="分组", columns="重训年份", values="SHAP均值")[["合计", *sorted(set(bins["重训年份"]) - {"合计"})]]
    wide.index = [f"第{g}组" + ("（分歧最低）" if g == 1 else "（分歧最高）" if g == N_BINS else "") for g in wide.index]
    wide = wide.rename_axis("评级分歧排名分组").reset_index()
    sizes = bins[bins["重训年份"] == "合计"]["样本数"].tolist()
    yearly = direction[direction["重训年份"] != "合计"]
    total = direction[direction["重训年份"] == "合计"].iloc[0]
    positive = int((yearly["排名与SHAP的秩相关"] > 0).sum())

    mine = pairs[(pairs["因子A"] == focus_name) | (pairs["因子B"] == focus_name)].copy()
    mine["对方"] = np.where(mine["因子A"] == focus_name, mine["因子B"], mine["因子A"])
    mine["在全部因子对中的排名"] = pairs.reset_index().set_index(["因子A", "因子B"]).loc[
        list(zip(mine["因子A"], mine["因子B"])), "index"].to_numpy() + 1
    mine = mine[["对方", "平均绝对交互", "在全部因子对中的排名"]].reset_index(drop=True)
    top_pairs = pairs.head(TOP_SHOWN)
    c = corr[focus_name].drop(focus_name)
    c_show = c.reindex(c.abs().sort_values(ascending=False).index).head(TOP_SHOWN).rename("月度截面相关系数均值").rename_axis("因子")
    others = corr.drop(index=focus_name, columns=focus_name)          # 其余因子之间，不含评级分歧
    upper = others.where(np.triu(np.ones(others.shape, dtype=bool), k=1)).stack()     # 每对只取一次
    strongest = upper.abs().sort_values(ascending=False).head(3)
    strongest_text = "；".join(f"{a}与{b}（{corr.loc[a, b]:.2f}）" for a, b in strongest.index)

    lines = [
        f"# SHAP解释：{MODEL}在{INFO_SET}上怎样使用各因子",
        "",
        f"本文件由`code/run_shap.py`生成。解释对象是正式对照（`results/backtest/`）里的主模型，即{INFO_SET}上的{MODEL}，"
        f"共{n_feat}个因子（{'、'.join(NAMES[f] for f in features)}），样本外期{FIRST_TEST}至{LAST_TEST}，"
        f"{n_months}个调仓月、{n_rows}个股票月份。",
        "",
        "**解读边界。**SHAP只描述模型怎样使用各因子来排序股票，不能证明评级分歧有增量，不能证明统计显著性或独立超额收益，"
        "也不能证明模型没有过拟合。增量结论以样本外对照为准："
        f"{MODEL}上{INFO_SET}减评分信息集的月均扣费后收益差为{inc['月均收益差'] * 100:.3f}%，Newey-West t值{inc['NW_t值']:.2f}"
        "（`results/backtest/xgb_incremental.csv`）。下面的结果只是预测关联，不作因果解读。"
        "相关因子之间，SHAP的归因分配可能变化：一个因子的作用可能被分给与它相关的因子，所以各因子的排名和大小"
        "只对这个模型和这组因子成立。",
        "",
        "## 做法",
        "",
        f"- 重新训练：与正式对照相同的共同有效样本、排名预处理、网格调参和{len(SEEDS)}个固定种子{SEEDS}，扩展窗口每年1月末重训。"
        f"调参选中的超参数为树深{best['max_depth']}、树的棵数{best['n_estimators']}、叶子最少样本{best['min_child_weight']}，"
        f"固定参数见`code/models.py`。核对见下一节，核对通过才计算SHAP。",
        "- SHAP：对每个训练窗口的每个种子模型，用TreeExplainer（树路径依赖口径，不用背景数据）在该窗口所预测的样本外股票月份上计算，"
        f"然后{len(SEEDS)}个种子取平均。预测得分是{len(SEEDS)}个模型预测值的平均，SHAP对模型线性可加，"
        "所以平均后的SHAP就是回测实际使用的预测得分的SHAP：基准值加各因子SHAP之和等于预测得分。",
        f"- 汇总：{len(windows)}个窗口的样本外股票月份合在一起，每个股票月份由它所属窗口的模型解释。SHAP的单位是预测得分，"
        f"即下月收益截面排名百分位的预测值；样本外各月预测得分的月内标准差平均为{score_sd:.4f}，可作参照。",
        "- 交互：用SHAP交互值，同样按窗口和种子计算后平均。一对因子的交互强度是两个方向的交互值之和的绝对值再平均，"
        "主效应是对角线交互值的绝对值平均。",
        "",
        to_markdown(win, digits=4),
        "",
        "## 复现核对",
        "",
        "重新训练的结果与`results/backtest/`里XGBoost、分歧信息集的各个结果逐项比较，最大绝对差需不超过"
        f"{TOLERANCE:g}。",
        "",
        to_markdown(checks, digits=3),
        "",
        "可加性：基准值加各因子SHAP之和与回测使用的预测得分的最大绝对差，以及交互值按行加总与SHAP的最大绝对差，"
        f"都需不超过{ADDITIVITY_TOLERANCE:g}（xgboost内部用单精度，所以不是0）。",
        "",
        to_markdown(res["additivity"], digits=7),
        "",
        "## 各因子的平均绝对SHAP",
        "",
        f"平均绝对SHAP是各股票月份SHAP绝对值的平均，衡量模型的预测得分平均在多大程度上依赖这个因子。"
        f"{focus_name}的平均绝对SHAP为{row['平均绝对SHAP']:.5f}，占全部因子合计的{row['占比(%)']:.1f}%，"
        f"在{n_feat}个因子中排第{int(row['排名'])}；{level_name}为{level_row['平均绝对SHAP']:.5f}，"
        f"占{level_row['占比(%)']:.1f}%，排第{int(level_row['排名'])}。排第1的{imp.iloc[0]['因子']}为{imp.iloc[0]['平均绝对SHAP']:.5f}。"
        f"\"单个种子\"两列是把{len(SEEDS)}个种子模型分别解释、各自求平均绝对SHAP后的最小和最大值；种子平均会抵消各模型里不一致的部分，"
        "所以种子平均的结果可能略低于单个种子的最小值。",
        "",
        "![各因子的平均绝对SHAP](importance.png)",
        "",
        to_markdown(imp_show, digits=5),
        "",
        f"{focus_name}分窗口的平均绝对SHAP和排名（各窗口的训练数据不同，排名可能变化）：",
        "",
        to_markdown(by_year, digits=5),
        "",
        "## 评级分歧的作用方向",
        "",
        f"把{focus_name}的排名百分位等宽分成{N_BINS}组，看每组的SHAP均值：均值为正表示这一组的股票得分被评级分歧抬高，为负表示被压低。"
        f"合计{n_rows}个股票月份，各组样本数依次为{'、'.join(str(s) for s in sizes)}，SHAP均值依次为"
        f"{'、'.join(f'{v:.5f}' for v in pooled)}，{pattern(pooled)}，SHAP均值最大的是第{int(np.argmax(pooled)) + 1}组、"
        f"最小的是第{int(np.argmin(pooled)) + 1}组；最高组减最低组为{total['最高组减最低组的SHAP均值']:.5f}，"
        f"排名与SHAP的秩相关为{total['排名与SHAP的秩相关']:.3f}。分窗口看，排名与SHAP的秩相关为"
        f"{'、'.join(f'{r.重训年份}年{r.排名与SHAP的秩相关:.3f}' for r in yearly.itertuples())}，"
        f"{len(yearly)}个窗口里{positive}个为正，" + ("方向一致。" if positive in (0, len(yearly)) else "方向不一致。")
        + "同一因子在不同窗口里的作用方向和强弱取决于各窗口的训练数据，这里不能把任何一个窗口的形状当作稳定的规律。",
        "",
        "![评级分歧的依赖图](dependence_esg_div.png)",
        "",
        "左图每个点是一个样本外股票月份，横轴是评级分歧的排名百分位，纵轴是评级分歧的SHAP，颜色是与评级分歧交互最强的因子"
        "的排名百分位；点在横轴上呈竖条，是因为评级是年度数据，同一年内同一只股票的评级分歧基本不变。"
        f"右图是各窗口的等宽{DEPENDENCE_BINS}组均值。",
        "",
        to_markdown(wide, digits=5),
        "",
        to_markdown(direction, digits=5),
        "",
        "## 主要交互",
        "",
        f"全部{len(pairs)}个因子对里，交互最强的前{TOP_SHOWN}对是：" + "；".join(
            f"{r.因子A}与{r.因子B}（{r.平均绝对交互:.5f}）" for r in top_pairs.itertuples()) + "。"
        f"{focus_name}的主效应为{row['主效应平均绝对值']:.5f}，占它平均绝对SHAP的{row['主效应平均绝对值'] / row['平均绝对SHAP'] * 100:.0f}%；"
        f"与它交互最强的是{mine.iloc[0]['对方']}（{mine.iloc[0]['平均绝对交互']:.5f}，在{len(pairs)}对中排第"
        f"{int(mine.iloc[0]['在全部因子对中的排名'])}），为它主效应的{mine.iloc[0]['平均绝对交互'] / row['主效应平均绝对值'] * 100:.0f}%。{focus_name}与各因子的交互见下表，全部因子对见`interactions.csv`，"
        "热力图见`interactions.png`。",
        "",
        to_markdown(mine, digits=5),
        "",
        "![SHAP两两交互](interactions.png)",
        "",
        "## 因子之间的相关性",
        "",
        "SHAP把预测的变化分给各个因子，因子之间相关时，同一份预测信息给谁多少并不唯一，换一组因子或换一个解释口径，"
        f"分配都可能不同。样本外各月截面内，{focus_name}与其他因子的排名百分位相关系数的月度平均，绝对值最大为"
        f"{c.abs().max():.3f}（{c.abs().idxmax()}），下表列出最大的{TOP_SHOWN}个；其余因子之间相关最强的{len(strongest)}对是{strongest_text}。"
        "全部相关系数见`feature_correlations.csv`。",
        "",
        to_markdown(c_show.reset_index(), digits=3),
        "",
        "## 需要说明的局限",
        "",
        f"- 超参数的依据弱：验证期（{TUNE_VALID[0]}至{TUNE_VALID[1]}）里，{len(table)}组候选的平均秩IC在{valid_ic.min():.3f}至"
        f"{valid_ic.max():.3f}之间，选中的一组为{valid_ic.max():.3f}（见`docs/research-limitations.md`）。"
        "SHAP解释的是这个模型的使用方式，不说明它使用得对。",
        "- 评级是年度数据，有效的新信息每年只更新一次（见`docs/research-limitations.md`）。训练期内同一只股票的评级分歧大部分月份"
        f"取值相同，模型可能把它当作区分股票的标记，而不是随时间变化的信息；首个窗口（{win.iloc[0]['重训年份']}年）的训练数据只有"
        f"{win.iloc[0]['训练月数']}个月，这一点最突出。",
        f"- 样本外期只有{n_months}个月，SHAP是在这些月份的预测上汇总的，没有给出置信区间。各窗口、各种子的差别只能说明解释的稳定程度。",
        "- SHAP描述的是预测得分的构成，不是收益的来源。不能据此说评级分歧使收益升高或降低。",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
