"""实验三之后的三项核对，回答作者看过结果后的追问，都是描述性的，不是新的做法，不计入尝试次数。

1. 1月末和5月末调仓用的是不是同一年的评级：同一年两个时点共有的股票，评级变量的秩相关。
2. 相同月份比较1月末和5月末的高减低：只取两者都有收益的月份，按自然年拆开。
3. 中小市值是否跑赢大公司：共同有效样本按对数流通市值分五组的等权年化收益，等权和流通市值加权的全样本，
   以及中证800全收益指数，扣费前，2020-01至2025-11。
4. 只买第5组能多赚多少：按年调仓时第5组减五组平均的月度扣费后收益差。
输出：同目录下的checks.md。
运行：PYTHONPATH=code uv run python results/annual_sort/check_explanations.py（先运行code/run_annual_sort.py）
"""
import numpy as np
import pandas as pd

from common import PROCESSED, ROOT
from dataset import load_months
from factor_tests import nw_mean_t
from run_backtest import LAST_TEST
from run_factor_tests import to_markdown

DIR = ROOT / "results" / "annual_sort"


def annual(r: pd.Series) -> float:
    return float(((1 + r).prod() ** (12 / len(r)) - 1) * 100)


def same_ratings(df):
    rows = []
    for y in sorted(df["month_end"].dt.year.unique()):
        jan = df[(df.month_end.dt.year == y) & (df.month_end.dt.month == 1) & df.ok][["code", "esg_level", "esg_div"]]
        may = df[(df.month_end.dt.year == y) & (df.month_end.dt.month == 5) & df.ok_may][
            ["code", "esg_level_may", "esg_div_may"]]
        m = jan.merge(may, on="code")
        rows.append({"年": int(y), "1月末样本": len(jan), "5月末样本": len(may), "共有": len(m),
                     "评分水平秩相关": m.esg_level.rank().corr(m.esg_level_may.rank()),
                     "评级分歧秩相关": m.esg_div.rank().corr(m.esg_div_may.rank())})
    return pd.DataFrame(rows)


def jan_vs_may(mon):
    mon = mon[(mon["因子"] == "ESG评分水平") & (mon["调仓频率"] == "按年调仓")]
    total, by_year = [], []
    for scale in ["原始", "行业规模中性"]:
        hl = {}
        for t in ["1月末", "5月末"]:
            g = mon[(mon["口径"] == scale) & (mon["调仓时点"] == t)].pivot(index="month_end", columns="组", values="net")
            hl[t] = g[5] - g[1]
        both = pd.DataFrame(hl).dropna()
        for t in both:
            m, tv = nw_mean_t(both[t])
            total.append({"口径": scale, "调仓时点": t, "共同月数": len(both), "高减低月均(%)": m * 100, "NW_t值": tv})
        yearly = both.groupby(both.index.year).mean() * 100
        by_year.append(yearly.rename(columns=lambda c: f"{scale}，{c}(%)"))
    return pd.DataFrame(total), pd.concat(by_year, axis=1).rename_axis("年").reset_index()


def size_check(df, bench):
    s = df[df.ok & df.ret_next.notna() & df.ln_mcap.notna()
           & (df.month_end.dt.to_period("M") <= pd.Period(LAST_TEST, "M"))].copy()
    s["市值组"] = s.groupby("month_end")["ln_mcap"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) + 1)
    q = s.groupby(["month_end", "市值组"])["ret_next"].mean().unstack()
    s["w"] = np.exp(s["ln_mcap"])
    cw = s.groupby("month_end")[["ret_next", "w"]].apply(lambda g: np.average(g.ret_next, weights=g.w))
    ew = s.groupby("month_end")["ret_next"].mean()
    rows = [{"组合": f"市值第{k}组（1最小）", "年化(%)": annual(q[k])} for k in q]
    rows += [{"组合": "全样本等权", "年化(%)": annual(ew)}, {"组合": "全样本流通市值加权", "年化(%)": annual(cw)},
             {"组合": "中证800全收益指数", "年化(%)": annual(bench.reindex(ew.index))}]
    m1, t1 = nw_mean_t(q[1] - q[5])
    m2, t2 = nw_mean_t(ew - cw)
    tests = pd.DataFrame([{"比较": "市值最小组减最大组", "月均差(%)": m1 * 100, "NW_t值": t1},
                          {"比较": "全样本等权减流通市值加权", "月均差(%)": m2 * 100, "NW_t值": t2}])
    yearly = ((ew - cw).groupby(ew.index.year).sum() * 100).rename("等权减市值加权，当年月度差之和(%)")
    return pd.DataFrame(rows), tests, yearly.rename_axis("年").reset_index(), len(ew)


def top_vs_average(mon):
    mon = mon[mon["调仓频率"] == "按年调仓"]
    rows = []
    for (f, s, t), g in mon.groupby(["因子", "口径", "调仓时点"], sort=False):
        p = g.pivot(index="month_end", columns="组", values="net")
        m, tv = nw_mean_t(p[5] - p.mean(axis=1))
        rows.append({"因子": f, "口径": s, "调仓时点": t, "月均(%)": m * 100, "约合每年(%)": m * 1200, "NW_t值": tv})
    return pd.DataFrame(rows)


def main():
    df = load_months()
    bench = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    mon = pd.read_csv(DIR / "monthly.csv", parse_dates=["month_end"])
    total, by_year = jan_vs_may(mon)
    sizes, size_tests, size_years, n_months = size_check(df, bench)
    lines = [
        "# 实验三之后的核对",
        "",
        "回答作者看过实验三结果后的追问，都是描述性的，不是新的做法，不计入尝试次数。t值经Newey-West调整，滞后3阶。",
        "",
        "## 一、1月末和5月末用的是不是同一年的评级",
        "",
        "同一年1月末（主口径）和5月末（5月起用口径）都有评级的股票，两个时点评级变量的秩相关。",
        "",
        to_markdown(same_ratings(df)),
        "",
        "## 二、相同月份比较1月末和5月末调仓",
        "",
        "ESG评分水平按年调仓，只取两种时点都有收益的月份，第5组减第1组的月度扣费后收益差。",
        "",
        to_markdown(total),
        "",
        to_markdown(by_year, digits=2),
        "",
        "## 三、中小市值是否跑赢大公司",
        "",
        f"主口径共同有效样本，{n_months}个月，扣费前。",
        "",
        to_markdown(sizes, digits=2),
        "",
        to_markdown(size_tests),
        "",
        to_markdown(size_years, digits=1),
        "",
        "## 四、只买第5组能多赚多少",
        "",
        "按年调仓时第5组减五组平均的月度扣费后收益差，五组平均近似于在分组样本中等权买入全部可买股票。",
        "",
        to_markdown(top_vs_average(mon)),
        "",
    ]
    (DIR / "checks.md").write_text("\n".join(lines), encoding="utf-8")
    print("已写入", DIR / "checks.md")


if __name__ == "__main__":
    main()
