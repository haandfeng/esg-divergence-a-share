"""看过结果后加做：在中证800权重上按评级分歧加减仓的指数增强组合，规则见docs/adr/0011-index-enhancement.md。

- 指数权重：iFinD F9导出的中证800月末成分和权重（ifind.load_index_weights），每个建仓日用当月末的一份。
- 信号和方向：主口径评级分歧的行业规模中性值和ADR 0008的方向规则，取自run_single_signal.load_common、freq_setup。
- 加减仓：共同有效样本中剔除月末涨停、且在指数里的股票参与排序，偏好一端20%权重乘(1+a)，另一端乘(1−a)，
  参与排序的股票同比例缩放回原合计（index_enhancement.tilt_weights）。
- 跟踪误差上限：截至建仓日最近250个交易日的日收益估计事前跟踪误差，超过上限时主动权重整体缩小
  （ex_ante_te、cap_active）。主口径a=0.5、上限3%；变体a=1.0、上限5%。
- 指数复制组合：按指数权重买入全部成分股，与增强组合同样扣费，是主要比较基准；另报中证800全收益指数。
- 持有期收益：每只成分股从建仓日起三个月的月度收益连乘（single_signal.compound_returns），不限于此后仍在指数里，
  退市后按0计；组合、换手和成本沿用run_single_signal.run_weights，卖不出的持仓用run_infoset.stuck_table统计。
- 统计：增强组合扣费后每期收益减复制组合，均值的Newey-West t值，滞后按infoset.nw_lags；评估期2021年1月至2025年10月。

输出：results/index_enhancement/下的CSV和summary.md
运行：uv run python code/run_index_enhancement.py（先运行build_panel.py和build_ratings.py）
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import run_single_signal as ss
from common import PROCESSED, ROOT
from factor_tests import nw_mean_t
from ifind import load_index_weights
from index_enhancement import TE_DAYS, cap_active, ex_ante_te, tilt_weights
from infoset import nw_lags, quarterly_performance
from run_factor_tests import to_markdown
from run_infoset import stuck_table
from single_signal import TOP_FRAC, compound_returns

OUT_DIR = ROOT / "results" / "index_enhancement"
FREQ = "季度"
SPECS = {"主口径": {"a": 0.5, "cap": 0.03}, "变体：a=1.0，上限5%": {"a": 1.0, "cap": 0.05}}
REPLICA = "指数复制组合"


def holding_returns(index_w: pd.DataFrame, dates) -> tuple[pd.DataFrame, list[str]]:
    """每个建仓日全部成分股的三个月持有期收益ret_h。返回样本和日线里完全没有的成分股代码。"""
    keys = index_w[index_w["month_end"].isin(dates)][["month_end", "code"]]
    monthly, calendar = ss.stock_monthly_returns(keys["code"].unique())
    missing = sorted(set(keys["code"]) - set(monthly["code"]))
    return compound_returns(monthly, keys, 3, calendar), missing


def daily_returns(codes, first: pd.Timestamp) -> pd.DataFrame:
    d = pd.read_parquet(PROCESSED / "daily.parquet", columns=["date", "code", "ret"],
                        filters=[("code", "in", sorted(codes)), ("date", ">=", first)])
    return d.pivot(index="date", columns="code", values="ret").sort_index()


def build_weights(index_w, df, flips, dates, daily, a, cap):
    """每个建仓日的增强组合权重，以及事前跟踪误差、缩放比例等记录。"""
    weights, log = [], []
    for d in dates:
        bench = index_w[index_w["month_end"] == d][["code", "weight"]]
        bench = bench.assign(weight=bench["weight"] / bench["weight"].sum())   # 合计偏离1的部分按比例摊掉
        g = df[(df["month_end"] == d) & df["can_buy"] & df["code"].isin(bench["code"])]
        ranked = g[["code", "dv_neu"]].rename(columns={"dv_neu": "signal"})
        port = tilt_weights(bench, ranked, flip=bool(flips.loc[d]), a=a, frac=TOP_FRAC)
        active = port.set_index("code")["weight"] - bench.set_index("code")["weight"]
        te = ex_ante_te(active, daily[daily.index <= d], days=TE_DAYS)
        port, scale = cap_active(bench, port, te, cap)
        final = port.set_index("code")["weight"] - bench.set_index("code")["weight"]
        weights.append(port.assign(month_end=d))
        log.append({"建仓日": d, "成分股": len(bench), "参与排序": len(ranked),
                    "参与排序的指数权重(%)": 100 * bench[bench["code"].isin(ranked["code"])]["weight"].sum(),
                    "方向": "买高" if flips.loc[d] else "买低", "事前跟踪误差(%)": 100 * te, "缩放比例": scale,
                    "主动权重绝对值之和的一半(%)": 50 * final.abs().sum()})
    return pd.concat(weights, ignore_index=True), pd.DataFrame(log)


def compare(net: pd.Series, ref: pd.Series, lags: int, k: int) -> dict:
    d = net - ref.reindex(net.index)
    mean, t = nw_mean_t(d, lags=lags)
    return {"每期收益差均值": mean, "NW_t值": t, "p值": float(2 * norm.sf(abs(t))), "为正期数": int((d > 0).sum()),
            "事后跟踪误差": float(d.std() * np.sqrt(k))}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = ss.load_common()
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    monthly, calendar = ss.stock_monthly_returns(df["code"].unique())
    k, _, _, dates, lags, bench_q, flips, dir_tab = ss.freq_setup(df, FREQ, monthly, calendar, bench_m)
    flips = flips["dv_neu"]

    index_w = load_index_weights()
    absent = [d for d in dates if d not in set(index_w["month_end"])]
    if absent:
        raise ValueError(f"iFinD权重缺这些建仓日：{absent}")
    sample, missing = holding_returns(index_w, dates)
    codes = index_w[index_w["month_end"].isin(dates)]["code"].unique()
    daily = daily_returns(codes, dates.min() - pd.Timedelta(days=500))

    replica = index_w[index_w["month_end"].isin(dates)].copy()
    replica["weight"] = replica["weight"] / replica.groupby("month_end")["weight"].transform("sum")
    weights, logs = {REPLICA: replica[["month_end", "code", "weight"]]}, []
    for name, spec in SPECS.items():
        w, log = build_weights(index_w, df, flips, dates, daily, spec["a"], spec["cap"])
        weights[name] = w
        logs.append(log.assign(口径=name))
    logs = pd.concat(logs, ignore_index=True)

    perf, tests, by_period, stuck = [], [], [], []
    for cost_mult, label in [(1.0, "主口径"), (2.0, "成本加倍")]:
        runs = {n: ss.run_weights(w, sample, cost_mult) for n, w in weights.items()}
        nets = {n: r["port"].set_index("month_end")["net"] for n, r in runs.items()}
        for n, r in runs.items():
            if not r["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
                raise ValueError(f"{n}的建仓日与评估期不一致")
            vs_rep = quarterly_performance(r["port"], nets[REPLICA], periods_per_year=k)
            vs_idx = quarterly_performance(r["port"], bench_q, periods_per_year=k)
            perf.append({"成本": label, "组合": n, "期数": vs_idx["期数"], "年化收益": vs_idx["年化收益"],
                         "相对复制组合年化超额": vs_rep["年化超额收益"], "相对复制组合信息比率": vs_rep["信息比率"],
                         "相对中证800年化超额": vs_idx["年化超额收益"], "相对中证800信息比率": vs_idx["信息比率"],
                         "最大回撤": vs_idx["最大回撤"], "年化单边换手率": vs_idx["季均单边换手率"] * k})
            refs = {"中证800全收益": bench_q} if n == REPLICA else {REPLICA: nets[REPLICA], "中证800全收益": bench_q}
            for ref_name, ref in refs.items():
                tests.append({"成本": label, "组合": n, "比较基准": ref_name, "期数": len(nets[n]),
                              **compare(nets[n], ref, lags, k)})
        if label == "主口径":
            by_period.append(pd.DataFrame({"建仓日": dates, **{n: s.to_numpy() for n, s in nets.items()},
                                           "中证800全收益": bench_q.to_numpy()}))
            st = stuck_table(runs, FREQ).rename(columns={"模型": "频率", "信息集": "组合"})
            stuck.append(st.rename(columns={"卖不出权重季均(%)": "卖不出权重每期平均(%)"}))
    perf, tests = pd.DataFrame(perf), pd.DataFrame(tests)
    by_period, stuck = pd.concat(by_period), pd.concat(stuck)
    fin = fin_share(index_w, dates)

    for t, f in [(perf, "performance.csv"), (tests, "vs_replica.csv"), (logs, "rebalance_log.csv"),
                 (by_period, "returns_by_period.csv"), (stuck, "unsellable.csv")]:
        t.to_csv(OUT_DIR / f, index=False)
    write_summary(perf, tests, logs, stuck, dates, lags, missing, fin)
    print(f"结果写到{OUT_DIR}")


def fin_share(index_w: pd.DataFrame, dates) -> pd.Series:
    """各建仓日金融股占指数权重，金融股按月度面板的is_financial。"""
    p = pd.read_parquet(PROCESSED / "monthly_panel.parquet", columns=["month_end", "code", "is_financial"])
    m = index_w[index_w["month_end"].isin(dates)].merge(p, on=["month_end", "code"], how="left")
    return m[m["is_financial"] == True].groupby("month_end")["weight"].sum()  # noqa: E712


def pct(t: pd.DataFrame, cols) -> pd.DataFrame:
    t = t.copy()
    for c in cols:
        t[c] = t[c] * 100
    return t.rename(columns={c: f"{c}(%)" for c in cols})


def write_summary(perf, tests, logs, stuck, dates, lags, missing, fin):
    main = tests[(tests["成本"] == "主口径") & (tests["组合"] == "主口径") & (tests["比较基准"] == REPLICA)].iloc[0]
    sig = main["p值"] < 0.05
    pv = pct(perf, ["年化收益", "相对复制组合年化超额", "相对中证800年化超额", "最大回撤", "年化单边换手率"])
    pv["相对复制组合信息比率"] = pv["相对复制组合信息比率"].astype(object).where(pv["组合"] != REPLICA, "—")
    tv = pct(tests, ["每期收益差均值", "事后跟踪误差"])
    lg = logs.groupby("口径").agg(建仓次数=("建仓日", "size"), 参与排序最少=("参与排序", "min"),
                                参与排序最多=("参与排序", "max"),
                                参与排序的指数权重平均=("参与排序的指数权重(%)", "mean"),
                                事前跟踪误差平均=("事前跟踪误差(%)", "mean"), 事前跟踪误差最大=("事前跟踪误差(%)", "max"),
                                被缩放次数=("缩放比例", lambda s: int((s < 1).sum())), 缩放比例最小=("缩放比例", "min"),
                                主动权重一半平均=("主动权重绝对值之和的一半(%)", "mean")).reset_index()
    flips = logs[logs["口径"] == "主口径"]["方向"].value_counts().to_dict()
    lines = [
        "# 指数增强：在中证800权重上按评级分歧加减仓",
        "",
        "由`code/run_index_enhancement.py`生成，做法见`docs/adr/0011-index-enhancement.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”。",
        "",
        f"- 季度建仓{len(dates)}次（{dates.min():%Y-%m}至{dates.max():%Y-%m}），NW滞后{lags}阶。"
        f"主口径a={SPECS['主口径']['a']}、事前跟踪误差上限{SPECS['主口径']['cap']:.0%}；"
        f"变体a={SPECS['变体：a=1.0，上限5%']['a']}、上限{SPECS['变体：a=1.0，上限5%']['cap']:.0%}。",
        f"- 方向规则（主口径各建仓日）：{'，'.join(f'{k}{v}次' for k, v in flips.items())}。",
        f"- 金融股占指数权重：各建仓日{100 * fin.min():.1f}%至{100 * fin.max():.1f}%。"
        f"日线里完全没有的成分股{len(missing)}只{('：' + '、'.join(missing)) if missing else ''}，这些股票持有期收益按0计。",
        "",
        "## 主要比较",
        "",
        f"主口径增强组合扣费后每期收益减指数复制组合：均值{100 * main['每期收益差均值']:.3f}%，NW t值{main['NW_t值']:.2f}，"
        f"双侧p值{main['p值']:.3f}，在5%水平{'显著' if sig else '不显著'}；{main['为正期数']}期中为正，"
        f"事后跟踪误差{100 * main['事后跟踪误差']:.2f}%。",
        "",
        to_markdown(tv, 4),
        "",
        "## 绩效",
        "",
        "年化收益按几何平均；相对复制组合和相对中证800全收益指数各一套超额和信息比率。",
        "",
        to_markdown(pv, 2),
        "",
        "## 加减仓和跟踪误差的控制",
        "",
        "每次建仓的明细在`rebalance_log.csv`。主动权重一半为主动权重绝对值之和除以2，即主动份额。",
        "",
        to_markdown(lg, 2),
        "",
        "## 卖不出的持仓",
        "",
        "建仓日应卖出但停牌或跌停的持仓，回测仍按收盘价卖出：",
        "",
        to_markdown(stuck, 2),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
