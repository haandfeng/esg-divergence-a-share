"""补充样本（任务36）：首次训练从2015年开始的信息集对照，规则见docs/adr/0014-supplementary-sample-from-2015.md。
这是看过结果后加做的，结论写成“补充分析显示”，主检验的结论不变，与results/infoset/并列报告。

- 建仓日为2015年1月至2025年10月每年1、4、7、10月末，共同有效样本和特征同实验四（run_infoset.common_sample、
  infoset.build_features），数据为加工脚本--long生成的补充样本文件。
- 首次训练用前N_INIT_LONG=24次建仓（2015年1月至2020年10月），样本外仍从2021年1月起；超参数在这24次内
  滚动验证一次，依次用前4至23次训练、预测下一次（infoset.tune_q），网格和种子不变。
- 只做Ridge：分歧信息集减评分信息集、评分信息集减基准信息集的样本外秩IC差（NW滞后按infoset.nw_lags）；
  200次安慰剂（run_infoset.placebo，种子同主检验）；三类信息集选股组合扣费后的绩效；各信息集样本外的平均秩IC。
- 主检验的已提交结果读自results/infoset/，并列列出。

输出：results/long_infoset/下的CSV和summary.md
运行：uv run python code/run_long_infoset.py（先运行三个加工脚本的--long）
"""
import pandas as pd

import run_infoset as exp4
from common import PROCESSED, ROOT
from factor_tests import nw_mean_t
from infoset import nw_lags, placebo_position, quarterly_bench
from long_sample import LONG_FIRST
from models import RIDGE_GRID
from run_factor_tests import to_markdown
from run_infoset import fmt_p

OUT_DIR = ROOT / "results" / "long_infoset"
N_INIT_LONG = 24
OOS_FROM = pd.Period("2021-01", "M")
LABEL = "补充样本（首次训练从2015年起）"
MAIN_LABEL = "主样本（首次训练从2019年起）"


def oos_ic_rows(res: dict, label: str) -> list[dict]:
    rows = []
    for name in exp4.INFO_SETS:
        ic = res["Ridge", name]["ic"]
        mean, t = nw_mean_t(ic, lags=nw_lags(len(ic)))
        rows.append({"样本": label, "信息集": name, "期数": len(ic), "平均秩IC": mean, "NW_t值": t,
                     "选中的alpha": res["Ridge", name]["best"]["alpha"]})
    return rows


def main_oos_ic() -> list[dict]:
    """已提交的主检验Ridge各信息集样本外秩IC（results/infoset/ic_by_date.csv）和选中的alpha。"""
    ic = pd.read_csv(exp4.OUT_DIR / "ic_by_date.csv")
    tuning = pd.read_csv(exp4.OUT_DIR / "tuning.csv")
    tuning = tuning[tuning["选中"] & (tuning["口径"] == "主口径") & (tuning["模型"] == "Ridge")].set_index("信息集")
    rows = []
    for name in exp4.INFO_SETS:
        s = ic[(ic["模型"] == "Ridge") & (ic["信息集"] == name)]["秩IC"]
        mean, t = nw_mean_t(s.reset_index(drop=True), lags=nw_lags(len(s)))
        rows.append({"样本": MAIN_LABEL, "信息集": name, "期数": len(s), "平均秩IC": mean, "NW_t值": t,
                     "选中的alpha": tuning.loc[name, "alpha"]})
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    measures = pd.read_parquet(PROCESSED / "esg_measures_long.parquet")
    df = exp4.load(measures, panel_file="monthly_panel_long.parquet", first=str(LONG_FIRST))
    sample = exp4.common_sample(df)
    dates = sorted(sample["month_end"].unique())
    oos = [d for d in dates if pd.Period(d, "M") >= OOS_FROM]
    if len(dates) - len(oos) != N_INIT_LONG:
        raise ValueError(f"2021年以前有{len(dates) - len(oos)}次建仓，应为{N_INIT_LONG}次")
    sizes = sample.groupby("month_end").size()

    print("Ridge三类信息集", flush=True)
    res = exp4.run_config(sample, ["Ridge"], n_init=N_INIT_LONG)
    oos_dates = res["Ridge", "基准信息集"]["ic"].index
    if list(oos_dates) != list(pd.DatetimeIndex(oos)):
        raise ValueError("样本外建仓日不是2021年1月起的各次")

    diffs = pd.DataFrame(exp4.diff_rows(res, "Ridge", LABEL))
    old = pd.read_csv(exp4.OUT_DIR / "ic_diff.csv")
    old = old[old["检验"] == "主检验设定"].assign(检验=MAIN_LABEL)
    diffs = pd.concat([diffs, old], ignore_index=True)

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly_long.parquet").set_index("month_end")["bench_ret_next"]
    perf = pd.DataFrame(exp4.portfolio_rows(res, "Ridge", quarterly_bench(bench_m, oos_dates), LABEL)[0])
    old_perf = pd.read_csv(exp4.OUT_DIR / "performance.csv")
    old_perf = old_perf[(old_perf["检验"] == "主口径") & (old_perf["模型"] == "Ridge")].assign(检验=MAIN_LABEL)
    perf = pd.concat([perf, old_perf[perf.columns]], ignore_index=True)

    ics = pd.DataFrame(oos_ic_rows(res, LABEL) + main_oos_ic())
    tuning = pd.concat([res["Ridge", n]["tuning"].assign(信息集=n, 选中=[g == res["Ridge", n]["best"] for g in RIDGE_GRID])
                        for n in exp4.INFO_SETS], ignore_index=True)

    print("安慰剂", flush=True)
    plc = exp4.placebo(sample, res, n_init=N_INIT_LONG)
    real = diffs[(diffs["检验"] == LABEL) & (diffs["比较"] == "分歧信息集减评分信息集")].iloc[0]
    pos, pos_t = placebo_position(real["IC差均值"], plc["IC差均值"]), placebo_position(real["NW_t值"], plc["NW_t值"])
    old_plc = pd.read_csv(exp4.OUT_DIR / "placebo.csv")
    old_real = old[old["比较"] == "分歧信息集减评分信息集"].iloc[0]
    plc_tab = pd.DataFrame([
        {"样本": LABEL, "真实IC差": real["IC差均值"], **{f"IC差{k}": v for k, v in pos.items()},
         **{f"t值{k}": v for k, v in pos_t.items()}},
        {"样本": MAIN_LABEL, "真实IC差": old_real["IC差均值"],
         **{f"IC差{k}": v for k, v in placebo_position(old_real["IC差均值"], old_plc["IC差均值"]).items()},
         **{f"t值{k}": v for k, v in placebo_position(old_real["NW_t值"], old_plc["NW_t值"]).items()}}])

    for t, f in [(diffs, "ic_diff.csv"), (perf, "performance.csv"), (ics, "oos_ic.csv"), (tuning, "tuning.csv"),
                 (plc, "placebo.csv"), (plc_tab, "placebo_position.csv"),
                 (sizes.rename("只数").rename_axis("建仓日").reset_index(), "sample_sizes.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(diffs, perf, ics, tuning, plc_tab, sizes, len(oos_dates))
    print(f"结果写到{OUT_DIR}")


def write_summary(diffs, perf, ics, tuning, plc_tab, sizes, n_oos):
    dv = diffs.assign(p值_正态=diffs["p值_正态"].map(fmt_p), p值_t分布=diffs["p值_t分布"].map(fmt_p))
    pct = ["年化收益", "年化超额收益", "最大回撤", "季均单边换手率"]
    pv = perf[["检验", "信息集", "期数", *pct, "信息比率", "夏普比率", "多空NW_t值"]].copy()
    for c in pct:
        pv[c] = pv[c] * 100
    pv = pv.rename(columns={c: f"{c}(%)" for c in pct})
    pre = sizes[sizes.index.to_period("M") < OOS_FROM]
    post = sizes[sizes.index.to_period("M") >= OOS_FROM]
    lines = [
        "# 补充样本：首次训练从2015年起的信息集对照",
        "",
        "由`code/run_long_infoset.py`生成，做法见`docs/adr/0014-supplementary-sample-from-2015.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”，不改变实验四主检验的结论。只做Ridge，“主样本”几行取自`results/infoset/`。",
        "",
        f"首次训练用2015年1月至2020年10月的{N_INIT_LONG}次建仓，每次共同有效样本{pre.min()}至{pre.max()}只；"
        f"样本外为2021年1月起的{n_oos}次，每次{post.min()}至{post.max()}只，与主检验相同。",
        "",
        "## 秩IC差",
        "",
        to_markdown(dv, 4),
        "",
        "## 安慰剂对照",
        "",
        "每个建仓日把评级分歧在股票之间打乱，重新调参、训练和预测，200次。分位为真实值在安慰剂分布中的位置。",
        "",
        to_markdown(plc_tab, 4),
        "",
        "## 各信息集的样本外平均秩IC",
        "",
        "每次建仓一个秩IC，NW t值；用来看训练期变长后基准模型的样本外表现是否改善。",
        "",
        to_markdown(ics, 4),
        "",
        "## 选股组合（扣费后，相对中证800全收益指数）",
        "",
        to_markdown(pv, 3),
        "",
        "## 调参",
        "",
        to_markdown(tuning, 4),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
