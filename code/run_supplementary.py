"""补充分析：样本外期起点的敏感性和ESG负面剔除。

两项都是看到主结果后加做的，做法在运行之前写进docs/adr/0004-post-hoc-supplementary-analyses.md：
- 样本外期起点。主设定是扩展窗口、每年1月重训，超参数不变时推后起点，各月预测得分与主设定相同，
  所以分两组：截取，沿用主设定的组合月度收益，只算2023-01和2024-01以后的月份；
  重新调参，把调参的验证段移到起点之前的半年，重训后在对应样本外期重算。网格、种子、组合规则和成本不变。
- ESG负面剔除。每个调仓日把共同有效样本中ESG评分水平排名百分位不高于0.2的股票剔除，持股只数不变，
  从其余股票中按主设定的预测得分选取，不重新训练。比较剔除前后的波动率、下行波动率、基准下跌月份的
  平均收益、最大回撤和收益，并对月度扣费后收益差做Newey-West检验。
主设定的超参数取自results/backtest/tuning.csv；先重跑主设定，核对绩效与results/backtest/一致。

输出：results/supplementary/下的CSV和summary.md。
运行：uv run python code/run_supplementary.py（先运行run_backtest.py）
"""
import numpy as np
import pandas as pd

from backtest import paired_difference, performance, rank_pct, run_portfolio, select_portfolio
from common import PROCESSED, ROOT
from dataset import available_factors, load_months
from run_backtest import LAST_TEST, incremental_table, performance_table, run_comparison, tuning_table
from run_backtest import OUT_DIR as MAIN_DIR
from run_factor_tests import to_markdown
from run_robustness import check_against_main, chosen_from_tuning

OUT_DIR = ROOT / "results" / "supplementary"
# 样本外期起点，以及重新调参时的训练段和验证段
LATER_STARTS = {"2023-01": (("2020-01", "2022-06"), ("2022-07", "2022-12")),
                "2024-01": (("2020-01", "2023-06"), ("2023-07", "2023-12"))}
SCREEN_FRAC = 0.2


def months_from(port: pd.DataFrame, first: str) -> pd.DataFrame:
    """组合月度收益中从first（如"2023-01"）起的月份，按月份比较。"""
    return port[port["month_end"].dt.to_period("M") >= pd.Period(first, "M")].reset_index(drop=True)


def screen_low_esg(scores: pd.DataFrame, sample: pd.DataFrame, frac: float = SCREEN_FRAC) -> pd.DataFrame:
    """把每月ESG评分水平排名百分位不高于frac的股票的得分设为负无穷，其余不变。

    scores：month_end、code、score、can_buy；sample：共同有效样本，含esg_level。排名在共同有效样本的当月截面内算。
    can_buy不变，所以select_portfolio的持股只数不变，被剔除的股票排在最后、不会入选。
    """
    rank = sample[["month_end", "code"]].assign(esg_rank=rank_pct(sample, ["esg_level"])["esg_level"])
    out = scores.merge(rank, on=["month_end", "code"], how="left")
    if out["esg_rank"].isna().any():
        raise ValueError("有预测得分的股票月份在共同有效样本中找不到ESG评分水平")
    out["score"] = out["score"].where(out["esg_rank"] > frac, -np.inf)
    return out.drop(columns="esg_rank")


def risk_metrics(port: pd.DataFrame, bench: pd.Series) -> dict:
    """performance的扣费后绩效，加下行波动率和基准下跌月份的平均收益。

    下行波动率：月度扣费后收益中负值部分（正值记0）的平方均值开方，乘√12。
    基准下跌月份：中证800全收益指数下月收益为负的月份，取这些月份组合扣费后收益的均值。
    """
    r = port.set_index("month_end")["net"]
    b = bench.reindex(r.index)
    return {**performance(port, bench),
            "下行波动率": float(np.sqrt((r.clip(upper=0) ** 2).mean()) * np.sqrt(12)),
            "基准下跌月数": int((b < 0).sum()),
            "基准下跌月份平均收益": float(r[b < 0].mean())}


def screened_ports(results: dict, sample: pd.DataFrame) -> dict:
    """主设定每个（模型，信息集）在ESG负面剔除后的组合月度收益，预测得分沿用主设定。"""
    returns = sample[["month_end", "code", "ret_next"]]
    return {key: run_portfolio(select_portfolio(screen_low_esg(r["scores"], sample)), returns)
            for key, r in results.items()}


def screen_table(base: dict, screened: dict, bench: pd.Series) -> pd.DataFrame:
    """每个组合剔除前后的风险和收益指标并列，以及剔除后减剔除前的月度收益差检验。"""
    rows = []
    for (model, name), port in base.items():
        for label, p in [("剔除前", port), ("剔除后", screened[model, name])]:
            rows.append({"模型": model, "信息集": name, "做法": label, **risk_metrics(p, bench)})
    return pd.DataFrame(rows)


def screen_difference(base: dict, screened: dict) -> pd.DataFrame:
    nets = {k: p.set_index("month_end")["net"] for k, p in base.items()}
    return pd.DataFrame([{"模型": m, "信息集": n,
                          **paired_difference(screened[m, n].set_index("month_end")["net"], nets[m, n])}
                         for m, n in base])


def main():
    df = load_months()
    traditional = available_factors(df[df["ok"]])
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    chosen = chosen_from_tuning(pd.read_csv(MAIN_DIR / "tuning.csv"))

    print("== 主设定")
    main_run = run_comparison(df, traditional, bench, chosen)
    base = {k: r["port"] for k, r in main_run["results"].items()}
    check_against_main(performance_table(base, bench))
    print("主设定重跑结果与results/backtest一致")

    split_perf, split_inc, tuning = [], [], []
    for first, (train, valid) in LATER_STARTS.items():
        cut = {k: months_from(p, first) for k, p in base.items()}
        print(f"== 起点{first}，重新调参")
        run = run_comparison(df, traditional, bench, None, first_test=first, tune_train=train, tune_valid=valid)
        retuned = {k: r["port"] for k, r in run["results"].items()}
        for label, ports in [("截取", cut), ("重新调参", retuned)]:
            info = {"样本外起点": first, "做法": label}
            split_perf.append(performance_table(ports, bench).assign(**info))
            split_inc.append(incremental_table(ports).assign(**info))
        tuning.append(run["tuning"].assign(样本外起点=first))
    main_inc = incremental_table(base).assign(样本外起点="2022-01", 做法="主设定")
    main_perf = performance_table(base, bench).assign(样本外起点="2022-01", 做法="主设定")
    split_perf = pd.concat([main_perf, *split_perf], ignore_index=True)
    split_inc = pd.concat([main_inc, *split_inc], ignore_index=True)
    tuning = pd.concat(tuning, ignore_index=True)

    print("== ESG负面剔除")
    screened = screened_ports(main_run["results"], main_run["sample"])
    screen = screen_table(base, screened, bench)
    diff = screen_difference(base, screened)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split_perf.to_csv(OUT_DIR / "split_metrics.csv", index=False)
    split_inc.to_csv(OUT_DIR / "split_incremental.csv", index=False)
    tuning.to_csv(OUT_DIR / "split_tuning.csv", index=False)
    screen.to_csv(OUT_DIR / "screen_metrics.csv", index=False)
    diff.to_csv(OUT_DIR / "screen_difference.csv", index=False)
    pd.concat([p.assign(模型=m, 信息集=n) for (m, n), p in screened.items()], ignore_index=True).to_csv(
        OUT_DIR / "screen_monthly.csv", index=False)
    write_summary(split_perf, split_inc, tuning, screen, diff)
    print(split_inc.round(4).to_string(index=False))
    print(diff.round(4).to_string(index=False))
    print(f"已写入{OUT_DIR}")


def write_summary(split_perf, split_inc, tuning, screen, diff):
    def percent(df, cols):
        out = df.copy()
        out[cols] = out[cols] * 100
        return out.rename(columns={c: f"{c}(%)" for c in cols})

    order = ["样本外起点", "做法", "模型"]
    inc = percent(split_inc[[*order, "比较", "月数", "月均收益差", "NW_t值"]], ["月均收益差"])
    perf = percent(split_perf[[*order, "信息集", "月数", "年化收益", "年化超额收益", "信息比率", "最大回撤"]],
                   ["年化收益", "年化超额收益", "最大回撤"])
    picked = pd.concat([tuning_table(g.drop(columns="样本外起点")).assign(样本外起点=first)
                        for first, g in tuning.groupby("样本外起点", sort=False)], ignore_index=True)
    risk_cols = ["年化波动率", "下行波动率", "基准下跌月份平均收益", "最大回撤", "年化收益", "年化超额收益"]
    shown = percent(screen[["模型", "信息集", "做法", *risk_cols, "信息比率", "基准下跌月数"]], risk_cols)
    wide = screen.pivot_table(index=["模型", "信息集"], columns="做法", values=["年化波动率", "下行波动率"],
                              sort=False)
    n_vol = int((wide["年化波动率"]["剔除后"] < wide["年化波动率"]["剔除前"]).sum())
    n_down = int((wide["下行波动率"]["剔除后"] < wide["下行波动率"]["剔除前"]).sum())
    firsts = "、".join(LATER_STARTS)
    lines = [
        "# 补充分析：样本外期起点的敏感性和ESG负面剔除",
        "",
        "两项都是看到主结果后加做的，做法在运行前写进ADR 0004。主结论仍以ADR 0003的设定为准，"
        "这里的结果只作补充，按预测关联解读，不作因果表述。",
        "",
        "## 一、样本外期起点",
        "",
        f"主设定的样本外期从2022-01到{LAST_TEST}。扩展窗口每年1月重训，超参数不变时，推后起点不会改变各月的预测得分，"
        f"所以分两组：截取，沿用主设定的组合月度收益，只算起点{firsts}以后的月份；"
        "重新调参，把调参的验证段移到新起点之前的半年，重训后重算。截取组的组合是主设定组合的一段，"
        "首月不重新建仓，换手率不可比，未列出。重新调参组从新起点首月重新建仓，"
        "所以没有超参数的等权打分在两组之间也略有差别。",
        "",
        "### 增量检验",
        "",
        "后一个信息集的月度扣费后收益减前一个信息集，t值经Newey-West调整，滞后3阶。",
        "",
        to_markdown(inc),
        "",
        "### 扣费后绩效",
        "",
        to_markdown(perf),
        "",
        "### 重新调参选中的超参数",
        "",
        "候选网格与主设定相同，全部结果见split_tuning.csv。",
        "",
        to_markdown(picked),
        "",
        "## 二、ESG负面剔除",
        "",
        f"每个调仓日剔除共同有效样本中ESG评分水平排名百分位不高于{SCREEN_FRAC}的股票，持股只数不变，"
        "按主设定的预测得分从其余股票中选取，不重新训练。下行波动率为月度扣费后收益负值部分的平方均值开方乘√12；"
        "基准下跌月份为中证800全收益指数下月收益为负的月份。评分信息集和分歧信息集本来已用到ESG评分水平，"
        "再按它剔除，同一信息用了两次。",
        "",
        f"{len(wide)}个组合中，剔除后年化波动率下降的有{n_vol}个，下行波动率下降的有{n_down}个。"
        "波动率的差异没有做显著性检验。",
        "",
        to_markdown(shown),
        "",
        "### 剔除后减剔除前的月度扣费后收益差",
        "",
        "t值经Newey-West调整，滞后3阶。",
        "",
        to_markdown(percent(diff, ["月均收益差"])),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
