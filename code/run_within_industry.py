"""看过结果后加做：分歧最低组的行业偏离和行业内选股，规则见docs/adr/0012-within-industry-selection.md。

- 股票池、信号、方向规则、季度建仓、评估期、成本和统计同第二轮（run_single_signal的load_common、freq_setup、
  run_weights、perf_row）。行业为研究样本的证监会行业（industry列），与信号中性化用的相同。
- 行业偏离，只作描述：分歧最低组（等权、按市值加权）与同样加权的股票池，每个建仓日按行业加总权重
  （single_signal.industry_deviation），行业偏离度为权重差绝对值之和除以2。
- 行业内选股：single_signal.within_industry_weights，不到MIN_INDUSTRY只的行业整体持有，行业权重与同样加权的
  股票池一致；等权、按市值加权两个版本各与同样加权的股票池比较，两项为一族做Romano–Wolf校正。
  原来的分歧最低组一并重算列出，用来对照和核对。

输出：results/within_industry/下的CSV和summary.md
运行：uv run python code/run_within_industry.py（先运行build_panel.py和build_ratings.py）
"""
import pandas as pd
from scipy.stats import norm

import run_single_signal as ss
from common import PROCESSED, RAW, ROOT
from esg_signals import romano_wolf
from factor_tests import nw_mean_t
from run_factor_tests import to_markdown
from single_signal import MIN_INDUSTRY, industry_deviation, pool_weights, signal_weights, within_industry_weights

OUT_DIR = ROOT / "results" / "within_industry"
FREQ = "季度"
WEIGHTINGS = {"equal": "等权", "mcap": "按市值加权"}
TOP_K = 3   # 报告平均超配、低配最多的行业数
# 证监会行业分类（2012）的门类名称；制造业细分到两位代码，名称从BaoStock行业文件里取
LETTER_NAMES = {"A": "农、林、牧、渔业", "B": "采矿业", "D": "电力、热力、燃气及水生产和供应业", "E": "建筑业",
                "F": "批发和零售业", "G": "交通运输、仓储和邮政业", "H": "住宿和餐饮业",
                "I": "信息传输、软件和信息技术服务业", "J": "金融业", "K": "房地产业", "L": "租赁和商务服务业",
                "M": "科学研究和技术服务业", "N": "水利、环境和公共设施管理业", "O": "居民服务、修理和其他服务业",
                "P": "教育", "Q": "卫生和社会工作", "R": "文化、体育和娱乐业", "S": "综合"}


def industry_names() -> dict:
    """行业代码到名称：门类用LETTER_NAMES，制造业两位代码用BaoStock行业文件里的写法，如C38电气机械和器材制造业。"""
    names = dict(LETTER_NAMES)
    for path in sorted((RAW / "baostock" / "industry").glob("*.csv")):
        t = pd.read_csv(path, dtype=str, usecols=["industry"])["industry"].dropna()
        found = t.str.extract(r"^(C\d{2})(.+)$").dropna()
        names.update(dict(zip(found[0], found[1])))
    return names


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = ss.load_common()
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    monthly, calendar = ss.stock_monthly_returns(df["code"].unique())
    k, _, evals, dates, lags, bench, flips, _ = ss.freq_setup(df, FREQ, monthly, calendar, bench_m)
    flip = flips["dv_neu"]
    industry = evals[["month_end", "code", "industry"]]

    weights, devs, small = {}, [], []
    for w, wname in WEIGHTINGS.items():
        weights[("股票池", w)] = pool_weights(evals, weighting=w)
        weights[("分歧最低组", w)] = signal_weights(evals, "dv_neu", "lowest", flip, weighting=w)
        weights[("行业内分歧最低组", w)] = within_industry_weights(evals, "dv_neu", flip, weighting=w)
        for name in ["分歧最低组", "行业内分歧最低组"]:
            d = industry_deviation(weights[(name, w)], weights[("股票池", w)], industry)
            devs.append(d.assign(组合=name, 加权方式=wname))
    devs = pd.concat(devs, ignore_index=True)
    buy = evals[evals["can_buy"]]
    n_ind = buy.groupby(["month_end", "industry"]).size()
    small = pd.DataFrame({"建仓日": n_ind.index.get_level_values(0).unique()})
    small["行业数"] = n_ind.groupby(level=0).size().to_numpy()
    small[f"不到{MIN_INDUSTRY}只的行业数"] = (n_ind < MIN_INDUSTRY).groupby(level=0).sum().to_numpy()
    small[f"不到{MIN_INDUSTRY}只的行业的股票数"] = n_ind.where(n_ind < MIN_INDUSTRY, 0).groupby(level=0).sum().to_numpy()

    perf, diffs, by_period = [], [], []
    for cost_mult, label in [(1.0, "主口径"), (2.0, "成本加倍")]:
        runs = {key: ss.run_weights(wt, evals, cost_mult) for key, wt in weights.items()}
        nets = {key: r["port"].set_index("month_end")["net"] for key, r in runs.items()}
        frame = {}
        for (name, w), r in runs.items():
            if not r["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
                raise ValueError(f"{name}{w}的建仓日与评估期不一致")
            pool = nets[("股票池", w)]
            perf.append({"成本": label, "加权方式": WEIGHTINGS[w], "组合": name, **ss.perf_row(r["port"], pool, bench, k)})
            if name != "股票池":
                d = nets[(name, w)] - pool
                mean, t = nw_mean_t(d, lags=lags)
                diffs.append({"成本": label, "加权方式": WEIGHTINGS[w], "组合": name, "期数": len(d),
                              "每期收益差均值": mean, "为正期数": int((d > 0).sum()), "NW_t值": t,
                              "单独p值": float(2 * norm.sf(abs(t)))})
                if name == "行业内分歧最低组":
                    frame[WEIGHTINGS[w]] = d
        if label == "主口径":
            rw = romano_wolf(pd.DataFrame(frame), lags=lags, reps=ss.RW_REPS, seed=ss.RW_SEED).set_index("序列")
            for row in diffs:
                if row["成本"] == label and row["组合"] == "行业内分歧最低组":
                    row["RW_p值"] = float(rw.loc[row["加权方式"], "RW_p值"])
            by_period.append(pd.DataFrame({"建仓日": dates, "中证800全收益": bench.to_numpy(),
                                           **{f"{n}，{WEIGHTINGS[w]}": s.to_numpy() for (n, w), s in nets.items()}}))
    perf, diffs, by_period = pd.DataFrame(perf), pd.DataFrame(diffs), pd.concat(by_period)
    repro = reproduction(diffs)

    for t, f in [(perf, "performance.csv"), (diffs, "vs_pool.csv"), (devs, "industry_weights.csv"),
                 (small, "small_industries.csv"), (by_period, "returns_by_period.csv"), (repro, "reproduction.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(perf, diffs, devs, small, repro, dates, lags)
    print(f"结果写到{OUT_DIR}")


def reproduction(diffs: pd.DataFrame) -> pd.DataFrame:
    """重算的分歧最低组与results/single_signal/weighting/已提交的季度结果比较。"""
    old = pd.read_csv(ss.WEIGHT_DIR / "vs_pool.csv")
    old = old[(old["频率"] == FREQ) & (old["组合"] == "分歧最低组")]
    rows = []
    for r in diffs[diffs["组合"] == "分歧最低组"].itertuples():
        o = old[(old["族"] == r.加权方式) & (old["成本"] == r.成本)].iloc[0]
        rows.append({"成本": r.成本, "加权方式": r.加权方式, "已提交收益差均值": o["每期收益差均值"],
                     "本次重算": r.每期收益差均值, "差的绝对值": abs(o["每期收益差均值"] - r.每期收益差均值)})
    return pd.DataFrame(rows)


NAMES = industry_names()


def deviation_tables(devs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summ = (devs.assign(绝对差=devs["权重差"].abs()).groupby(["加权方式", "组合", "month_end"])["绝对差"].sum() / 2)
    summ = summ.groupby(["加权方式", "组合"]).agg(["mean", "min", "max"]).mul(100).reset_index()
    summ.columns = ["加权方式", "组合", "行业偏离度平均(%)", "最小(%)", "最大(%)"]
    low = devs[devs["组合"] == "分歧最低组"]
    n_dates = low["month_end"].nunique()
    # 各行业在全部建仓日的平均权重差，没有该行业的建仓日按0计
    avg = low.groupby(["加权方式", "industry"])["权重差"].sum().div(n_dates).mul(100).rename("平均权重差(%)")
    rows = []
    for w, g in avg.groupby(level=0):
        g = g.droplevel(0).sort_values()
        for side, part in [("超配", g.tail(TOP_K)[::-1]), ("低配", g.head(TOP_K))]:
            rows += [{"加权方式": w, "方向": side, "行业": i, "行业名称": NAMES.get(i, ""), "平均权重差(%)": v}
                     for i, v in part.items()]
    return summ, pd.DataFrame(rows)


def write_summary(perf, diffs, devs, small, repro, dates, lags):
    summ, top = deviation_tables(devs)
    dv = diffs.copy()
    dv["每期收益差均值(%)"] = dv.pop("每期收益差均值") * 100
    main = dv[(dv["成本"] == "主口径")]
    pct = ["年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"]
    pv = perf[["成本", "加权方式", "组合", "期数", *pct, "相对股票池信息比率"]].copy()
    for c in pct:
        pv[c] = pv[c] * 100
    pv = pv.rename(columns={c: f"{c}(%)" for c in pct})
    pv["相对股票池信息比率"] = pv["相对股票池信息比率"].astype(object).where(pv["组合"] != "股票池", "—")
    lines = [
        "# 分歧最低组的行业偏离和行业内选股",
        "",
        "由`code/run_within_industry.py`生成，做法见`docs/adr/0012-within-industry-selection.md`。行业内选股是看过结果后加做的，"
        "结论写成“补充分析显示”；行业偏离只作描述。",
        "",
        f"- 季度建仓{len(dates)}次（{dates.min():%Y-%m}至{dates.max():%Y-%m}），NW滞后{lags}阶；行业为证监会行业。",
        f"- 股票池每个建仓日有{small['行业数'].min()}至{small['行业数'].max()}个行业，其中不到{MIN_INDUSTRY}只的"
        f"{small.iloc[:, 2].min()}至{small.iloc[:, 2].max()}个、合计{small.iloc[:, 3].min()}至{small.iloc[:, 3].max()}只，整体持有。",
        f"- 重算的分歧最低组与已提交的第二轮结果最大绝对差{repro['差的绝对值'].max():.2e}。",
        "",
        "## 行业偏离，只作描述",
        "",
        "行业偏离度为同一建仓日组合与同样加权股票池各行业权重差绝对值之和除以2。行业内选股的组合按构造应为0，列出来作核对。",
        "",
        to_markdown(summ, 2),
        "",
        f"分歧最低组平均超配、低配最多的{TOP_K}个行业（各建仓日权重差的平均，没有该行业的建仓日按0计）：",
        "",
        to_markdown(top, 2),
        "",
        "## 相对同样加权的股票池",
        "",
        "扣费后每期收益减同样加权的股票池。RW_p值只对行业内选股的两项（一族）做；原来的分歧最低组是第二轮已有结果的重算，"
        "只列单独检验。",
        "",
        to_markdown(main.drop(columns="成本"), 4),
        "",
        "成本加倍：",
        "",
        to_markdown(dv[dv["成本"] == "成本加倍"].drop(columns=["成本", "RW_p值"], errors="ignore"), 4),
        "",
        "## 绩效",
        "",
        to_markdown(pv, 2),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
