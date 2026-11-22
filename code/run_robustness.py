"""稳健性检验：四家口径、5月起用、成本加倍，各自重跑正式对照的主要结果。

三组检验是旧数据阶段ADR 0002、0003预先定好的（旧数据阶段，该ADR已删除，原文见git提交91dfe1a），只做这三组，不另外寻找显著的子样本：
- 四家口径：评级机构加盟浪，评级分歧和ESG评分水平由四家算出，共同有效样本改为四家都有评级的股票月份。
  三类信息集共用这个样本，基准信息集也随之改变。
- 5月起用：第t年评级从t+1年5月末起使用（主口径为1月末），评级变量和共同有效样本都会变。
- 成本加倍：佣金和冲击成本、卖出印花税都乘2，沿用主口径的预测得分和持仓，只重算成本、收益和增量检验，
  不重新训练。秩IC、五分组和卖不出的持仓不涉及成本，与主口径相同，不重复报告。
四家口径和5月起用要重新训练。超参数沿用主口径在验证期选定的那一组（results/backtest/tuning.csv），
不重新调参，以免多出研究者自由度；传统因子也沿用主口径的那一组。网格、种子、组合规则不变。

先用同一套流程重跑一遍主口径，核对绩效与results/backtest/下已有的结果一致，再做三组检验。
主口径、四家口径、5月起用走的是同一段代码，差别只来自评级口径。

输出：results/robustness/下的CSV和summary.md，各表第一列为口径。
运行：uv run python code/run_robustness.py（先运行build_panel.py、build_esg.py和run_backtest.py）
"""
import numpy as np
import pandas as pd

from backtest import (COMMISSION, STAMP_AFTER, STAMP_BEFORE, STAMP_CUT, ranges_table, run_portfolio,
                      summary_ranges)
from common import PROCESSED, ROOT
from dataset import available_factors, load_months
from factor_tests import NW_LAGS
from run_backtest import FIRST_TEST, LAST_TEST, MODELS, TUNED, incremental_table, performance_table, \
    result_tables, run_comparison
from run_backtest import OUT_DIR as MAIN_DIR
from run_factor_tests import NAMES, to_markdown

OUT_DIR = ROOT / "results" / "robustness"
SPECS = {"主口径": "", "四家口径": "_4", "5月起用": "_may"}    # 口径名和build_esg.py里的列名后缀
COST_LABEL = "成本加倍"
COST_MULTIPLE = 2
ORDER = [*SPECS, COST_LABEL]                                 # 各表里口径出现的顺序


def with_rating_spec(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """把某个口径的评级变量换到esg_level、esg_div、ok三列上，其余列不变，后面的流程不用区分口径。"""
    out = df.copy()
    for col in ["esg_level", "esg_div", "ok"]:
        out[col] = df[f"{col}{suffix}"]
    return out


def chosen_from_tuning(tuning: pd.DataFrame, tuned: dict = TUNED) -> dict:
    """从tuning.csv取出主口径每个（模型，信息集）选中的超参数，取值取自网格本身，类型与调参时一致。"""
    chosen = {}
    for (model, name), g in tuning.groupby(["模型", "信息集"], sort=False):
        picked = g[g["选中"].astype(bool)]
        if len(picked) != 1:
            raise ValueError(f"{model}，{name}应恰有一组选中的超参数，实际{len(picked)}组")
        row = picked.iloc[0]
        match = [p for p in tuned[model][1] if all(np.isclose(row[k], v) for k, v in p.items())]
        if len(match) != 1:
            raise ValueError(f"{model}，{name}选中的超参数在网格里找不到唯一对应：{row.dropna().to_dict()}")
        chosen[model, name] = match[0]
    return chosen


def scaled_cost_ports(results: dict, sample: pd.DataFrame, multiple: float) -> dict:
    """沿用已有持仓，只把交易成本乘multiple后重算每个（模型，信息集）的组合月度收益。

    results是run_comparison的结果：每个组合的holdings里有逐月持仓权重，权重只取决于预测得分，和成本无关。
    佣金和冲击成本、卖出印花税（减半前后两档）都乘multiple。
    """
    returns = sample[["month_end", "code", "ret_next"]]
    return {key: run_portfolio(r["holdings"][["month_end", "code", "weight"]], returns,
                               commission=COMMISSION * multiple, stamp_before=STAMP_BEFORE * multiple,
                               stamp_after=STAMP_AFTER * multiple)
            for key, r in results.items()}


def sample_change(base: pd.DataFrame, other: pd.DataFrame, first_test: str = FIRST_TEST,
                  last_test: str = LAST_TEST) -> pd.DataFrame:
    """另一个口径的共同有效样本相对主口径的变化，按年份、样本外期和全期统计股票月份数。

    base、other：各自的共同有效样本，含month_end、code。共有是两者都在的股票月份，
    保留比例是共有占主口径样本的比例，新增是只在另一个口径里的股票月份。
    样本外期按月份比较，不受月末交易日早于自然月末的影响。
    """
    keys = ["month_end", "code"]
    both = base[keys].merge(other[keys], on=keys)
    first, last = pd.Period(first_test, "M"), pd.Period(last_test, "M")
    selectors = {str(y): lambda m, y=y: m.dt.year == y for y in sorted(base["month_end"].dt.year.unique())}
    selectors[f"样本外期{first_test}至{last_test}"] = lambda m: (m >= first) & (m <= last)
    selectors["全期"] = lambda m: m.notna()
    rows = []
    for label, select in selectors.items():
        n_base, n_other, n_both = (int(select(d["month_end"].dt.to_period("M")).sum()) for d in (base, other, both))
        rows.append({"期间": label, "主口径": n_base, "该口径": n_other, "共有": n_both,
                     "保留比例(%)": n_both / n_base * 100 if n_base else np.nan, "新增": n_other - n_both})
    return pd.DataFrame(rows)


def interleave(frames: dict, keys: list[str], order: list[str] = ORDER) -> pd.DataFrame:
    """把各口径的同一张表叠在一起，同一组（keys）的各口径行相邻，方便并列比较，第一列为口径。

    frames：口径名到表的字典，每张表含keys列；组的先后顺序取第一张表，口径的先后顺序取order。
    """
    first = next(iter(frames.values()))
    rank = {tuple(r): i for i, r in enumerate(first[keys].itertuples(index=False))}
    stacked = pd.concat([f.assign(口径=label) for label, f in frames.items()], ignore_index=True)
    stacked["_group"] = [rank[tuple(r)] for r in stacked[keys].itertuples(index=False)]
    stacked["_spec"] = stacked["口径"].map({label: i for i, label in enumerate(order)})
    stacked = stacked.sort_values(["_group", "_spec"], kind="stable").drop(columns=["_group", "_spec"])
    return stacked[["口径", *[c for c in stacked.columns if c != "口径"]]].reset_index(drop=True)


def check_against_main(metrics: pd.DataFrame, main_dir=MAIN_DIR, tol: float = 1e-9):
    """核对重跑的主口径绩效与results/backtest/下已有结果一致，不一致说明流程或超参数沿用有误。"""
    saved = pd.concat([pd.read_csv(main_dir / f"{prefix}_metrics.csv").assign(模型=model)
                       for model, prefix in MODELS.items()], ignore_index=True)
    new = metrics.merge(saved, on=["模型", "信息集"], suffixes=("", "_已有"))
    if len(new) != len(metrics) or len(new) != len(saved):
        raise ValueError("主口径绩效的模型和信息集与已有结果对不上")
    for col in [c for c in metrics.columns if c not in ("模型", "信息集")]:
        gap = (new[col] - new[f"{col}_已有"]).abs().max()
        if gap > tol:
            raise ValueError(f"重跑的主口径{col}与results/backtest不一致，最大差异{gap:.3g}")


def oos_counts(sample: pd.DataFrame, first_test: str = FIRST_TEST, last_test: str = LAST_TEST) -> pd.Series:
    """样本外期每个调仓月的共同有效样本股票数。"""
    month = sample["month_end"].dt.to_period("M")
    oos = sample[(month >= pd.Period(first_test, "M")) & (month <= pd.Period(last_test, "M"))]
    return oos.groupby("month_end").size()


def first_windows(runs: dict) -> pd.DataFrame:
    """各口径首次重训的训练期和训练月数，取等权打分第一个信息集的第一次重训。"""
    rows = []
    for label, run in runs.items():
        first = run["directions"].iloc[0]
        rows.append({"口径": label, "重训年份": first["重训年份"], "训练期": first["训练期"],
                     "训练月数": first["训练月数"]})
    return pd.DataFrame(rows)


def main():
    df = load_months()
    traditional = available_factors(df[df["ok"]])
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    chosen = chosen_from_tuning(pd.read_csv(MAIN_DIR / "tuning.csv"))

    runs, tables = {}, {}
    for label, suffix in SPECS.items():
        print(f"== {label}")
        runs[label] = run_comparison(with_rating_spec(df, suffix), traditional, bench, chosen)
        tables[label] = result_tables(runs[label]["results"], bench)
    check_against_main(tables["主口径"]["metrics"])
    print("主口径重跑结果与results/backtest一致")

    main_run = runs["主口径"]
    same = performance_table(scaled_cost_ports(main_run["results"], main_run["sample"], 1), bench)
    pd.testing.assert_frame_equal(same, tables["主口径"]["metrics"], check_exact=False, atol=1e-12)
    ports = scaled_cost_ports(main_run["results"], main_run["sample"], COST_MULTIPLE)
    tables[COST_LABEL] = {
        "metrics": performance_table(ports, bench), "incremental": incremental_table(ports),
        "monthly": pd.concat([p.assign(模型=m, 信息集=n) for (m, n), p in ports.items()], ignore_index=True)}

    changes = {label: sample_change(main_run["sample"], runs[label]["sample"]) for label in list(SPECS)[1:]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_tables = {"metrics": ("metrics", ["模型", "信息集"]), "incremental": ("incremental", ["模型", "比较"]),
                  "ic": ("ic_summary", ["模型", "信息集"]), "quintiles": ("quintile_summary", ["模型", "信息集"]),
                  "unsellable": ("unsellable_summary", ["模型", "信息集", "年份"])}
    for name, (key, group) in csv_tables.items():
        interleave({label: t[key] for label, t in tables.items() if key in t}, group).to_csv(
            OUT_DIR / f"{name}.csv", index=False)
    pd.concat([t["monthly"].assign(口径=label) for label, t in tables.items()], ignore_index=True).to_csv(
        OUT_DIR / "monthly.csv", index=False)
    pd.concat([c.assign(口径=label) for label, c in changes.items()], ignore_index=True)[
        ["口径", *changes["四家口径"].columns]].to_csv(OUT_DIR / "sample_change.csv", index=False)
    write_summary(tables, runs, changes, traditional)
    print(f"已写入{OUT_DIR}")


def range_tables(tables: dict) -> dict:
    """每个口径的主要数字范围；成本加倍只有绩效和增量检验两张表，其余项不报告。"""
    out = {}
    for label, t in tables.items():
        out[label] = ranges_table(summary_ranges(
            t["metrics"], ic=t.get("ic_summary"), incremental=t["incremental"],
            quintiles=t.get("quintile_summary"), stuck=t.get("unsellable_summary")))
    return out


def write_summary(tables: dict, runs: dict, changes: dict, traditional: list[str]):
    metrics_cols = ["模型", "信息集", "月数", "年化收益", "年化超额收益", "年化波动率", "夏普比率", "信息比率",
                    "最大回撤", "月均单边换手率"]
    pct = ["年化收益", "年化超额收益", "年化波动率", "最大回撤", "月均单边换手率"]

    def percent(df):
        out = df.copy()
        out[[c for c in pct if c in out]] = out[[c for c in pct if c in out]] * 100
        return out.rename(columns={c: f"{c}(%)" for c in pct})

    counts = {label: oos_counts(run["sample"]) for label, run in runs.items()}
    perf = interleave({label: t["metrics"][metrics_cols] for label, t in tables.items()}, ["模型", "信息集"])
    inc = interleave({label: t["incremental"] for label, t in tables.items()}, ["模型", "比较"])
    inc["月均收益差"] = inc["月均收益差"] * 100
    ic = interleave({label: t["ic_summary"][["模型", "信息集", "IC均值", "NW_t值"]]
                     for label, t in tables.items() if "ic_summary" in t}, ["模型", "信息集"])
    cost = {"佣金和冲击成本": COMMISSION * COST_MULTIPLE, "印花税": STAMP_BEFORE * COST_MULTIPLE,
            "减半后印花税": STAMP_AFTER * COST_MULTIPLE}
    lines = [
        "# 稳健性检验：四家口径、5月起用、成本加倍",
        "",
        "只做ADR 0002、0003预先定好的三组检验，不另外寻找显著的子样本。结果按预测关联解读，不作因果表述。"
        "样本外月数有限，三组检验的差异也要放在这个前提下看。",
        "",
        f"- 主口径：华证、Wind、商道融绿三家，第t年评级从t+1年1月末起使用。传统因子{len(traditional)}个，"
        f"与results/backtest/summary.md相同：{'、'.join(NAMES[f] for f in traditional)}。",
        "- 四家口径：评级机构再加盟浪，评级分歧和ESG评分水平由四家算出，共同有效样本为四家都有评级的股票月份。"
        "三类信息集共用这个样本，基准信息集的样本也随之改变。",
        "- 5月起用：第t年评级从t+1年5月末起使用，1至4月仍用上一年度的评级，评级变量和共同有效样本随之改变。",
        f"- 成本加倍：佣金和冲击成本单边{cost['佣金和冲击成本']:.2%}，卖出印花税{cost['印花税']:.2%}"
        f"（{STAMP_CUT:%Y-%m-%d}前）和{cost['减半后印花税']:.2%}（之后），都是主口径的{COST_MULTIPLE}倍；沿用主口径的预测得分和持仓，"
        "不重新训练。秩IC、五分组和卖不出的持仓不涉及成本，与主口径相同，不重复报告。",
        "- 重新训练：四家口径和5月起用沿用主口径在验证期选定的超参数（见results/backtest/tuning.csv），不重新调参。"
        "等权打分的因子方向仍由各口径自己的训练期决定。",
        "- 核对：主口径用同一段代码重跑，绩效与results/backtest/下已有结果一致，成本参数不变时重算的绩效与重跑一致。",
        "",
        "## 共同有效样本的变化",
        "",
        "共有是两个口径都在共同有效样本里的股票月份，保留比例是共有占主口径样本的比例，新增是只在该口径里的股票月份。"
        "四家口径要求四家都有评级，样本是主口径的子集；5月起用的1至4月改用上一年度的评级，样本不是子集。"
        "样本的缩减会影响训练集的规模，首次重训用的训练月份见后面的表。",
        "",
        *[line for label, c in changes.items()
          for line in [f"### {label}", "", to_markdown(c, digits=1), ""]],
        "首次重训（样本外第一个月）的训练期和训练月数，训练月数只统计有共同有效样本的月份：",
        "",
        to_markdown(first_windows(runs)),
        "",
        "样本外期每月的共同有效样本股票数：",
        "",
        to_markdown(pd.DataFrame([{"口径": label, "月数": len(c), "每月最少": int(c.min()), "每月最多": int(c.max())}
                                  for label, c in counts.items()])),
        "",
        "## 扣费后绩效",
        "",
        "同一模型和信息集的各口径相邻排列。",
        "",
        to_markdown(percent(perf)),
        "",
        "## 增量检验",
        "",
        f"后一个信息集的月度扣费后收益减前一个信息集，t值经Newey-West调整，滞后{NW_LAGS}阶。",
        "",
        to_markdown(inc.rename(columns={"月均收益差": "月均收益差(%)"})),
        "",
        "## 样本外秩IC",
        "",
        "成本加倍不改变预测得分，秩IC与主口径相同，不再单列。",
        "",
        to_markdown(ic),
        "",
        "## 各口径的主要数字范围",
        "",
        "由程序从各口径的结果表算出，每项为各模型和信息集组合中的最小值和最大值，取法同results/backtest/summary.md。",
        "",
        *[line for label, t in range_tables(tables).items() for line in [f"### {label}", "", to_markdown(t), ""]],
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
