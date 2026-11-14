"""画第5章的累计净值图：三个模型各一幅，每幅含三个信息集的选股组合和中证800全收益指数。

数据含义：results/backtest/{ew,ridge,xgb}_monthly.csv里的net是扣费后月收益，月份为调仓日，
收益从该调仓日持有到下一个调仓日；基准取data/processed/benchmark_monthly.parquet的bench_ret_next
（中证800全收益指数下月收益，只用于这张图，与run_backtest.py里的基准相同）。
净值以首个调仓日（2022年1月）为1，样本外共47个月。
输出：results/chapter5_stats/cumulative.png
运行：uv run python results/chapter5_stats/make_chapter5_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BT = ROOT / "results" / "backtest"
MODELS = {"等权打分": "ew", "Ridge": "ridge", "XGBoost": "xgb"}
COLORS = {"基准信息集": "#1b6ca8", "评分信息集": "#e08a1e", "分歧信息集": "#2a9d5c"}
plt.rcParams["font.sans-serif"] = ["Heiti TC", "STHeiti", "PingFang SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def wealth(ret: pd.Series) -> pd.Series:
    """以首个调仓日为1的累计净值，第k个点对应持有第k个月结束时。"""
    w = (1 + ret).cumprod()
    start = pd.Series([1.0], index=[ret.index[0]])
    w.index = w.index + pd.offsets.MonthEnd(1)
    return pd.concat([start, w])


def main():
    bench = pd.read_parquet(ROOT / "data" / "processed" / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (model, prefix) in zip(axes, MODELS.items()):
        monthly = pd.read_csv(BT / f"{prefix}_monthly.csv", parse_dates=["month_end"])
        for name, g in monthly.groupby("信息集", sort=False):
            r = g.set_index("month_end")["net"]
            ax.plot(wealth(r), label=name, color=COLORS[name], lw=1.6)
        ax.plot(wealth(bench.reindex(r.index)), label="中证800全收益指数", color="#555555", lw=1.4, ls="--")
        ax.set_title(model)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", labelrotation=30)
    axes[0].set_ylabel("累计净值，2022年1月末为1")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "chapter5_stats" / "cumulative.png", dpi=200)


if __name__ == "__main__":
    main()
