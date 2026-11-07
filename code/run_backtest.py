"""端到端最小回测：等权打分，三类信息集，扣费后与中证800全收益指数比较。

规则见docs/adr/0003-rolling-training-and-portfolio-rules.md：
- 样本为主口径的共同有效样本，三类信息集用同一样本；因子每月在截面换成排名百分位。
- 扩展窗口，每年1月末重训：等权打分按训练期平均秩IC判断各因子方向。样本外期为2022年1月至2025年11月。
- 剔除月末涨停后买入预测得分前20%，等权持有一个月；卖出按收盘价；单边0.15%加卖出印花税。
当前面板还没有成长和杠杆因子（季度财报未下完），传统因子按dataset.available_factors取，
补齐财报后要重跑。这一步只为跑通流程、检查时点对齐，结果不作结论。

输出：results/backtest/下的CSV和summary.md
运行：uv run python code/run_backtest.py（先运行build_panel.py和build_esg.py）
"""
import pandas as pd

from backtest import (fit_equal_weight, performance, predict_equal_weight, rank_pct, run_portfolio,
                      select_portfolio, walk_forward)
from common import PROCESSED, ROOT
from dataset import available_factors, common_sample, load_months
from run_factor_tests import NAMES, to_markdown

OUT_DIR = ROOT / "results" / "backtest"
FIRST_TEST, LAST_TEST = "2022-01", "2025-11"
INFO_SETS = {"基准信息集": [], "评分信息集": ["esg_level"], "分歧信息集": ["esg_level", "esg_div"]}


def main():
    df = load_months()
    traditional = available_factors(df[df["ok"]])
    features_all = traditional + ["esg_level", "esg_div"]
    sample = common_sample(df, features_all)
    ranked = sample.copy()
    ranked[features_all] = rank_pct(sample, features_all)
    returns = sample[["month_end", "code", "ret_next"]]
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics, monthly, directions, holdings = [], [], [], []
    for name, extra in INFO_SETS.items():
        features = traditional + extra
        scores, windows = walk_forward(ranked, features, fit_equal_weight, predict_equal_weight,
                                       FIRST_TEST, LAST_TEST)
        scores = scores.merge(sample[["month_end", "code", "can_buy"]], on=["month_end", "code"])
        weights = select_portfolio(scores)
        port = run_portfolio(weights, returns)
        metrics.append({"信息集": name, **performance(port, bench)})
        monthly.append(port.assign(信息集=name))
        holdings.append(weights.merge(scores, on=["month_end", "code"]).assign(信息集=name))
        for w in windows.itertuples():
            directions.append({"信息集": name, "重训年份": w.year,
                               "训练期": f"{w.train_first:%Y-%m}至{w.train_last:%Y-%m}",
                               "训练月数": w.train_months, **{NAMES[f]: int(d) for f, d in w.model.items()}})

    metrics, directions = pd.DataFrame(metrics), pd.DataFrame(directions)
    monthly = pd.concat(monthly, ignore_index=True)
    metrics.to_csv(OUT_DIR / "ew_metrics.csv", index=False)
    monthly.to_csv(OUT_DIR / "ew_monthly.csv", index=False)
    directions.to_csv(OUT_DIR / "ew_directions.csv", index=False)
    pd.concat(holdings, ignore_index=True).to_csv(OUT_DIR / "ew_holdings.csv", index=False)
    write_summary(metrics, directions, monthly, sample, traditional)
    print(metrics.round(4).to_string(index=False))


def write_summary(metrics, directions, monthly, sample, traditional):
    month = sample["month_end"].dt.to_period("M")
    oos = sample[(month >= FIRST_TEST) & (month <= LAST_TEST)]
    per_month = oos.groupby("month_end").size()
    pct = ["年化收益", "年化波动率", "最大回撤", "基准年化收益", "年化超额收益", "月均单边换手率"]
    shown = metrics.copy()
    shown[pct] = (shown[pct] * 100).round(2)
    shown = shown.rename(columns={c: f"{c}(%)" for c in pct})
    holdings = monthly.groupby("信息集")["n_holdings"].agg(["min", "max"]).reindex(list(INFO_SETS))
    fewest = monthly.loc[monthly["n_holdings"].idxmin(), "month_end"]
    limit_up = int((~oos.loc[oos["month_end"] == fewest, "can_buy"]).sum())
    lines = [
        "# 端到端最小回测：等权打分",
        "",
        "按ADR 0003跑通整条样本外流程，检查时点对齐和基准组合。当前面板还没有成长和杠杆因子，"
        "只有等权打分一种模型，结果不作结论，季度财报补齐后要重跑。",
        "",
        f"- 样本：主口径共同有效样本，样本外期{FIRST_TEST}至{LAST_TEST}，共{per_month.size}个月，"
        f"每月{per_month.min()}至{per_month.max()}只股票。",
        f"- 传统因子：{'、'.join(NAMES[f] for f in traditional)}。评分信息集加ESG评分水平，分歧信息集再加评级分歧。",
        "- 规则：因子每月截面排名；每年1月末重训，按训练期平均秩IC定方向，得分为方向调整后排名的平均；"
        "剔除月末涨停后买入得分前20%等权持有；单边0.15%加卖出印花税（2023-08-28前0.1%，之后0.05%）；卖出按收盘价。",
        "- 口径：年化收益按几何平均；夏普比率为月收益减月度无风险利率（年1.5%折算）后的均值除以标准差乘√12；"
        "最大回撤按月末净值；年化超额收益为组合与中证800全收益指数年化收益之差；信息比率用月度超额收益；"
        "换手率为单边，首月建仓计100%，期末不清仓。",
        f"- 每月持股：{'；'.join(f'{k}{v['min']}至{v['max']}只' for k, v in holdings.iterrows())}。"
        f"持股最少的是{fewest:%Y-%m-%d}，当月共同有效样本中有{limit_up}只月末涨停、买不进。",
        "",
        "## 扣费后绩效",
        "",
        to_markdown(shown),
        "",
        "## 各次重训的训练期和因子方向",
        "",
        "1为因子值越高得分越高，-1为越低得分越高。",
        "",
        to_markdown(directions),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
