"""ESG单因子分组组合：按年调仓，同样的做法按月调仓作对照。

规则为旧数据阶段ADR 0005的设定（旧数据阶段，该ADR已删除，原文见git提交91dfe1a），过程见docs/experiment-log.md的实验三：
- 8种做法：ESG评分水平和评级分歧，原始值和行业规模中性化，1月末（主口径评级）和5月末（5月起用口径评级）。
- 每个调仓日，在三家都有评级、因子值和中性化所需变量都不缺失的股票中，按因子值从低到高分五组，
  每组买入月末未涨停的股票，等权。
- 按年调仓：只在每年1月末或5月末调仓，持有到下一个调仓日，权重随涨跌漂移，期间不交易。
  中途调出中证800的股票继续持有，收益由日线计算；退市后收益按0计。
- 按月调仓：每个月末按当月可用的评级重新分组，月份与按年调仓相同，只作对照。
- 成本与ADR 0003相同（backtest.run_portfolio）。主要指标为第5组减第1组月度扣费后收益差的
  Newey-West t值；8种做法都报告，单个做法的显著标准按8次检验做Bonferroni调整。

输出：results/annual_sort/下的CSV和summary.md。
运行：uv run python code/run_annual_sort.py（先运行build_panel.py和build_esg.py）
"""
from statistics import NormalDist

import numpy as np
import pandas as pd

from backtest import paired_difference, performance, run_portfolio
from common import PROCESSED, ROOT
from dataset import load_months
from factor_tests import neutralize, nw_mean_t
from run_backtest import LAST_TEST
from run_factor_tests import to_markdown

OUT_DIR = ROOT / "results" / "annual_sort"
N_GROUPS = 5
FACTORS = {"esg_level": "ESG评分水平", "esg_div": "评级分歧"}
SCALES = {"原始": False, "行业规模中性": True}
TIMINGS = {"1月末": (1, ""), "5月末": (5, "_may")}     # 调仓月份，build_esg.py里该口径的列名后缀
N_SPECS = len(FACTORS) * len(SCALES) * len(TIMINGS)
ALPHA = 0.05
T_CRITICAL = NormalDist().inv_cdf(1 - ALPHA / (2 * N_SPECS))   # 双侧，Bonferroni调整
FREQS = ["按年调仓", "按月调仓"]


def monthly_returns(daily: pd.DataFrame, month_ends: pd.DatetimeIndex) -> pd.DataFrame:
    """每只股票每个调仓日到下一个调仓日的收益，规则与factors.stock_monthly的ret_next相同。

    停牌日收益为0；上市前为缺失；退市后净值不再变化，收益为0。返回month_end、code、ret_next。
    """
    parts = []
    for code, d in daily.groupby("code", sort=False):
        d = d.sort_values("date").set_index("date")
        wealth = (1 + d["ret"].fillna(0)).cumprod().reindex(month_ends, method="ffill")
        wealth[month_ends < d.index[0]] = np.nan
        parts.append(pd.DataFrame({"month_end": month_ends, "code": code,
                                   "ret_next": (wealth.shift(-1) / wealth - 1).to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def assign_groups(df: pd.DataFrame, value: str, n: int = N_GROUPS) -> pd.Series:
    """每个调仓日按value从低到高分n组（1为最低），并列按出现顺序，与factor_tests.quintile_returns相同。"""
    return df.groupby("month_end")[value].transform(
        lambda x: pd.qcut(x.rank(method="first"), n, labels=False) + 1).astype(int)


def group_targets(df: pd.DataFrame, months) -> pd.DataFrame:
    """调仓日各组的目标权重：组内月末未涨停的股票等权。df含month_end、code、group、can_buy。"""
    picked = df[df["month_end"].isin(months) & df["can_buy"]]
    size = picked.groupby(["month_end", "group"])["code"].transform("size")
    return picked[["month_end", "group", "code"]].assign(weight=1 / size)


def buy_and_hold_weights(targets: pd.DataFrame, returns: pd.DataFrame, months) -> pd.DataFrame:
    """一个组合在每个月的权重：调仓日取targets，其余月份由上月权重按涨跌漂移，期间不交易。

    targets：month_end、code、weight，只含调仓日；months：从第一个调仓日起的全部月份。
    漂移的算法与backtest.rebalance_trades相同（缺失收益按0），所以run_portfolio在非调仓月份的换手为0。
    """
    ret = returns.set_index(["month_end", "code"])["ret_next"]
    by_month = {m: g.set_index("code")["weight"] for m, g in targets.groupby("month_end")}
    held, parts = None, []
    for m in sorted(months):
        w = by_month.get(m, held)
        if w is None:
            continue
        parts.append(pd.DataFrame({"month_end": m, "code": w.index, "weight": w.to_numpy()}))
        r = pd.Series(ret.reindex(pd.MultiIndex.from_product([[m], w.index])).to_numpy(), index=w.index).fillna(0.0)
        held = w * (1 + r) / (1 + float((w * r).sum()))
    return pd.concat(parts, ignore_index=True)


def spec_sample(df: pd.DataFrame, factor: str, suffix: str, neutral: bool) -> pd.DataFrame:
    """一种做法的分组样本和分组值：该口径三家都有评级、因子值、行业和对数流通市值都不缺失。"""
    col = f"{factor}{suffix}"
    s = df[df[f"ok{suffix}"] & df[[col, "industry", "ln_mcap"]].notna().all(axis=1)].copy()
    s["value"] = neutralize(s, col) if neutral else s[col]
    return s.dropna(subset=["value"])


def run_spec(sample: pd.DataFrame, month: int, returns: pd.DataFrame, last: str = LAST_TEST) -> dict:
    """一种做法按年调仓和按月调仓的各组组合月度收益，{(调仓频率, 组号): run_portfolio的输出}。"""
    sample = sample.assign(group=assign_groups(sample, "value"))
    first = sample.loc[sample["month_end"].dt.month == month, "month_end"].min()
    period = sample["month_end"].dt.to_period("M")
    months = sorted(sample.loc[(sample["month_end"] >= first) & (period <= pd.Period(last, "M")),
                               "month_end"].unique())
    annual = [m for m in months if pd.Timestamp(m).month == month]
    out = {}
    for freq, rebalance in [("按年调仓", annual), ("按月调仓", months)]:
        targets = group_targets(sample, rebalance)
        for g in range(1, N_GROUPS + 1):
            t = targets[targets["group"] == g].drop(columns="group")
            weights = buy_and_hold_weights(t, returns, months) if freq == "按年调仓" else t
            out[freq, g] = run_portfolio(weights, returns)
    return out


def spec_tables(ports: dict, bench: pd.Series, info: dict) -> tuple[list, list]:
    """一种做法的各组绩效行和两种调仓频率的高减低检验行。"""
    perf, hl = [], []
    for (freq, g), p in ports.items():
        perf.append({**info, "调仓频率": freq, "组": g, **performance(p, bench)})
    for freq in FREQS:
        top, bottom = (ports[freq, g].set_index("month_end")["net"] for g in (N_GROUPS, 1))
        diff = paired_difference(top, bottom)
        excess_mean, excess_t = nw_mean_t(top - bench.reindex(top.index))
        hl.append({**info, "调仓频率": freq, "月数": diff["月数"], "高减低月均(%)": diff["月均收益差"] * 100,
                   "高减低NW_t值": diff["NW_t值"], "显著": abs(diff["NW_t值"]) > T_CRITICAL,
                   "第5组月均超额(%)": excess_mean * 100, "第5组超额NW_t值": excess_t,
                   "调仓月换手率均值(%)": float(ports[freq, N_GROUPS].loc[
                       ports[freq, N_GROUPS]["turnover"] > 1e-9, "turnover"].mean() * 100),
                   "月均单边换手率(%)": float(ports[freq, N_GROUPS]["turnover"].mean() * 100)})
    return perf, hl


def main():
    df = load_months()
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    month_ends = pd.DatetimeIndex(sorted(df["month_end"].unique()))
    daily = pd.read_parquet(PROCESSED / "daily.parquet", columns=["date", "code", "ret"])
    returns = monthly_returns(daily, month_ends)

    perf, hl, monthly = [], [], []
    for factor, fname in FACTORS.items():
        for scale, neutral in SCALES.items():
            for timing, (month, suffix) in TIMINGS.items():
                info = {"因子": fname, "口径": scale, "调仓时点": timing}
                print("，".join(info.values()))
                ports = run_spec(spec_sample(df, factor, suffix, neutral), month, returns)
                p, h = spec_tables(ports, bench, info)
                perf += p
                hl += h
                monthly += [port.assign(**info, 调仓频率=f, 组=g) for (f, g), port in ports.items()]
    perf, hl = pd.DataFrame(perf), pd.DataFrame(hl)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    perf.to_csv(OUT_DIR / "group_metrics.csv", index=False)
    hl.to_csv(OUT_DIR / "high_minus_low.csv", index=False)
    pd.concat(monthly, ignore_index=True).to_csv(OUT_DIR / "monthly.csv", index=False)
    write_summary(perf, hl)
    print(hl.round(3).to_string(index=False))


def write_summary(perf: pd.DataFrame, hl: pd.DataFrame):
    keys = ["因子", "口径", "调仓时点", "调仓频率"]
    groups = perf.pivot_table(index=keys, columns="组", values="年化收益", sort=False) * 100
    groups.columns = [f"第{g}组年化(%)" for g in groups.columns]
    top = perf[perf["组"] == N_GROUPS].set_index(keys)[["年化超额收益", "信息比率", "最大回撤"]]
    top = top.assign(年化超额收益=top["年化超额收益"] * 100, 最大回撤=top["最大回撤"] * 100).rename(
        columns={"年化超额收益": "第5组年化超额(%)", "信息比率": "第5组信息比率", "最大回撤": "第5组最大回撤(%)"})
    annual = hl[hl["调仓频率"] == "按年调仓"]
    n_sig = int(annual["显著"].sum())
    lines = [
        "# ESG单因子分组组合：按年调仓与按月调仓",
        "",
        "按ADR 0005运行，做法在运行前写定，过程见docs/experiment-log.md的实验三。这是看过前两次实验结果后"
        "提出的新尝试，结果按预测关联解读，不作因果表述。",
        "",
        f"- {N_SPECS}种做法：{'、'.join(FACTORS.values())}，{'和'.join(SCALES)}两种口径，"
        f"{'和'.join(TIMINGS)}两个调仓时点。每个调仓日按因子值分{N_GROUPS}组，组内月末未涨停的股票等权。",
        "- 按年调仓持有到下一个调仓日，期间不交易；按月调仓每月重新分组，月份相同，只作对照。"
        "成本为单边0.15%加卖出印花税。",
        f"- 显著标准：{N_SPECS}种做法都报告，单个做法高减低的|t|要大于{T_CRITICAL:.2f}，"
        f"即双侧{ALPHA:.0%}的水平按{N_SPECS}次检验做Bonferroni调整。t值经Newey-West调整，滞后3阶。",
        f"- 按年调仓的{N_SPECS}种做法中，达到这一标准的有{n_sig}种。",
        "",
        "## 高减低检验",
        "",
        "第5组减第1组的月度扣费后收益差。第5组超额为第5组扣费后收益减中证800全收益指数，t值只作描述。"
        "调仓月换手率均值只算有交易的月份；按年调仓的月均单边换手率含不交易的月份。",
        "",
        to_markdown(hl, digits=3),
        "",
        "## 各组年化收益和第5组表现",
        "",
        "扣费后，年化收益按几何平均，超额收益相对中证800全收益指数。",
        "",
        to_markdown(groups.join(top).reset_index(), digits=2),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
