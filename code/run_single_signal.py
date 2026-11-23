"""第二轮：只按一个ESG信号选股的组合与等权股票池对照，规则见docs/adr/0008-single-signal-portfolios-against-equal-weight-pool.md。

这一轮是看过第一轮结果后加做的，结论写成“补充分析显示”，不改变实验四主检验的结论。
- 股票池：每个建仓日的共同有效样本（ADR 0006，in_common为真），剔除月末涨停的股票（can_buy）。
  等权股票池把股票池里的全部股票等权买入，是主要比较基准。
- 信号：ESG评分水平和主口径评级分歧（div_sd）的行业规模中性值，每个月末在共同有效样本内对行业哑变量和
  对数流通市值回归取残差（factor_tests.neutralize，与实验二相同）。
- 三个单信号组合：分歧最低组（买分歧最低20%）、剔除分歧最高组（剔除最高20%，其余等权）、
  评分最高组（买评分最高20%），见single_signal.signal_weights。
- 方向：每个建仓日用此前已经结束的持有期中信号与持有期收益的平均秩IC，从2019年1月起累计；
  分歧的平均秩IC为正时翻转，评分的为负时翻转（single_signal.choose_directions）。
- 频率：季度（1、4、7、10月末，持有期收益ret_3m，主要结果）、月度（每个月末，ret_next）、
  年度（每年1月末，持有期收益为12个月的月度收益连乘，single_signal.compound_returns）。
  季度和月度从2021年1月起评估，年度为2021至2025年的5次，只作描述。
- 组合、换手、成本、卖不出的持仓沿用backtest.run_portfolio、run_infoset.stuck_table；成本加倍另报。
- 统计：各组合扣费后每期收益减等权股票池的收益，均值的Newey-West t值（季度滞后2阶，月度3阶），
  季度和月度各自对三个单信号组合做Romano–Wolf校正（esg_signals.romano_wolf）。
- 多因子：重跑实验四（季度）和实验六（月度）里Ridge三类信息集的选股组合，与等权股票池同样比较；
  不做安慰剂和稳健性检验，不覆盖results/infoset/和results/monthly_infoset/。

输出：results/single_signal/下的CSV和summary.md。
运行：uv run python code/run_single_signal.py（先运行build_panel.py和build_ratings.py）
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import run_infoset as exp4
import run_monthly_infoset as exp6
from backtest import COMMISSION, STAMP_AFTER, STAMP_BEFORE, rebalance_trades, run_portfolio
from build_panel import FACTORS
from common import PROCESSED, ROOT
from esg_signals import romano_wolf
from factor_tests import neutralize, nw_mean_t
from factors import stock_monthly
from infoset import build_features, date_ic, nw_lags, quarterly_bench, quarterly_performance, quarterly_portfolio, \
    rebalance_dates
from run_factor_tests import to_markdown
from run_infoset import fmt_p, stuck_table
from single_signal import DIRECTION_START, TOP_FRAC, choose_directions, compound_returns, pool_weights, signal_weights

OUT_DIR = ROOT / "results" / "single_signal"
EVAL_FROM = "2021-01"
RW_REPS, RW_SEED = 10000, 0
POOL = "等权股票池"
# 组合名：(信号列, 选股规则, 平均秩IC取什么符号时翻转)
PORTFOLIOS = {"分歧最低组": ("dv_neu", "lowest", "positive"),
              "剔除分歧最高组": ("dv_neu", "drop_highest", "positive"),
              "评分最高组": ("lv_neu", "highest", "negative")}
SIGNAL_NAMES = {"dv_neu": "评级分歧", "lv_neu": "ESG评分水平"}
# 频率：建仓月份、最后一次建仓、持有月数（每年期数为12除以持有月数）
FREQS = {"季度": ((1, 4, 7, 10), "2025-10", 3), "月度": (tuple(range(1, 13)), "2025-12", 1),
         "年度": ((1,), "2025-01", 12)}
TESTED = ["季度", "月度"]   # 年度只作描述


def load_common() -> pd.DataFrame:
    """2019年1月至2025年12月每个月末的共同有效样本，加上ESG评分水平和评级分歧的行业规模中性值。"""
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet",
                            columns=["month_end", "code", "sample", "can_buy", "industry", "ln_mcap", "ret_next",
                                     "ret_3m"])
    m = pd.read_parquet(PROCESSED / "esg_measures.parquet", columns=["month_end", "code", "in_common", "esg_level",
                                                                     "div_sd"])
    df = m[m["in_common"]].merge(panel, on=["month_end", "code"], how="left", validate="1:1")
    if (df["sample"] != True).any():  # noqa: E712，合并不上的为缺失
        raise ValueError("共同有效样本里有股票月份不在研究样本中")
    p = df["month_end"].dt.to_period("M")
    df = df[(p >= pd.Period(DIRECTION_START, "M")) & (p <= pd.Period("2025-12", "M"))].reset_index(drop=True)
    df["lv_neu"] = neutralize(df, "esg_level")
    df["dv_neu"] = neutralize(df, "div_sd")
    if df[["lv_neu", "dv_neu"]].isna().any().any():
        raise ValueError("有股票月份算不出行业规模中性值")
    return df


def stock_monthly_returns(codes) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """这些股票在每个月末的下月收益，不限于当时的中证800成分，按factors.stock_monthly的同一规则从日线计算。"""
    calendar = pd.DatetimeIndex(sorted(pd.read_parquet(PROCESSED / "monthly_panel.parquet",
                                                       columns=["month_end"])["month_end"].unique()))
    daily = pd.read_parquet(PROCESSED / "daily.parquet", filters=[("code", "in", sorted(codes))])
    parts = [stock_monthly(g, calendar)[["ret_next"]].assign(code=code).reset_index()
             for code, g in daily.groupby("code", sort=False)]
    return pd.concat(parts, ignore_index=True), calendar


def freq_sample(df: pd.DataFrame, freq: str, monthly: pd.DataFrame, calendar) -> pd.DataFrame:
    """某个频率的建仓日样本，持有期收益放在ret_h列。年度用月度收益连乘，季度、月度用月度面板的ret_3m、ret_next。"""
    months, last, horizon = FREQS[freq]
    dates = rebalance_dates(df["month_end"].unique(), DIRECTION_START, last, months=months)
    s = df[df["month_end"].isin(dates)].copy()
    if freq == "年度":
        s = s.merge(compound_returns(monthly, s[["month_end", "code"]], 12, calendar), on=["month_end", "code"])
    else:
        s["ret_h"] = s["ret_3m" if horizon == 3 else "ret_next"]
    if s["ret_h"].isna().any():
        raise ValueError(f"{freq}样本里有股票缺持有期收益")
    return s.reset_index(drop=True)


def run_weights(weights: pd.DataFrame, sample: pd.DataFrame, cost_mult: float = 1.0) -> dict:
    """按目标权重逐期调仓，持有期收益当作一期收益，沿用backtest.run_portfolio的成本和漂移计算。"""
    returns = sample[["month_end", "code"]].assign(ret_next=sample["ret_h"])
    port = run_portfolio(weights, returns, commission=COMMISSION * cost_mult, stamp_before=STAMP_BEFORE * cost_mult,
                         stamp_after=STAMP_AFTER * cost_mult)
    return {"port": port, "trades": rebalance_trades(weights, returns)}


def perf_row(port: pd.DataFrame, pool_net: pd.Series, bench: pd.Series, k: int) -> dict:
    """扣费后绩效：相对中证800全收益指数和相对等权股票池各算一遍，沿用infoset.quarterly_performance。"""
    vs_bench = quarterly_performance(port, bench, periods_per_year=k)
    vs_pool = quarterly_performance(port, pool_net, periods_per_year=k)
    return {"期数": vs_bench["期数"], "年化收益": vs_bench["年化收益"],
            "不扣费年化收益": float((1 + port["gross"]).prod() ** (k / len(port)) - 1),
            "相对股票池年化超额": vs_pool["年化超额收益"], "相对股票池信息比率": vs_pool["信息比率"],
            "相对中证800年化超额": vs_bench["年化超额收益"], "相对中证800信息比率": vs_bench["信息比率"],
            "夏普比率": vs_bench["夏普比率"], "最大回撤": vs_bench["最大回撤"],
            "每期单边换手率": vs_bench["季均单边换手率"], "年化单边换手率": vs_bench["季均单边换手率"] * k}


def diff_rows(nets: dict, pool_net: pd.Series, freq: str, lags: int | None, family: str) -> pd.DataFrame:
    """各组合每期收益减等权股票池收益的均值、NW t值、单独p值和同一族内的Romano–Wolf校正p值。

    lags为None（年度）时只报均值和为正的期数，不做检验。
    """
    diffs = pd.DataFrame({name: net - pool_net.reindex(net.index) for name, net in nets.items()})
    rows = []
    for name in diffs:
        d = diffs[name]
        row = {"频率": freq, "族": family, "组合": name, "期数": len(d), "每期收益差均值": float(d.mean()),
               "为正期数": int((d > 0).sum())}
        if lags is not None:
            _, t = nw_mean_t(d, lags=lags)
            row.update({"NW滞后阶数": lags, "NW_t值": t, "单独p值": float(2 * norm.sf(abs(t)))})
        rows.append(row)
    out = pd.DataFrame(rows)
    if lags is not None:
        rw = romano_wolf(diffs, lags=lags, reps=RW_REPS, seed=RW_SEED).set_index("序列")
        out["RW_p值"] = out["组合"].map(rw["RW_p值"])
    return out


def ridge_scores() -> dict:
    """重跑实验四（季度）和实验六（月度）的Ridge三类信息集，返回{频率: {信息集: 样本外得分}}。"""
    q = exp4.run_config(exp4.common_sample(exp4.load()), ["Ridge"])
    ranked = build_features(exp6.common_sample(exp6.load()), FACTORS, level="lv_raw", div="dv_raw", ret=exp6.RET)
    m = {}
    for name in exp4.INFO_SETS:
        print(f"  月度Ridge，{name}", flush=True)
        m[name] = exp6.run_infoset(ranked, "Ridge", name)["scores"]
    return {"季度": {name: q["Ridge", name]["scores"] for name in exp4.INFO_SETS}, "月度": m}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_common()
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    print("个股月度收益", flush=True)
    monthly, calendar = stock_monthly_returns(df["code"].unique())

    # 核对：季度样本上用月度收益连乘3个月，应与月度面板的ret_3m一致
    q = freq_sample(df, "季度", monthly, calendar)
    check = q[["month_end", "code", "ret_h"]].merge(compound_returns(monthly, q[["month_end", "code"]], 3, calendar),
                                                    on=["month_end", "code"])
    compound_gap = float((check["ret_h_x"] - check["ret_h_y"]).abs().max())
    if compound_gap > 1e-9:
        raise ValueError(f"月度收益连乘与ret_3m不一致，最大差{compound_gap}")

    print("Ridge重跑", flush=True)
    ridge = ridge_scores()

    perf, diffs, dirs, stuck, by_period, sizes = [], [], [], [], [], []
    for freq, (_, _, horizon) in FREQS.items():
        print(freq, flush=True)
        k = 12 // horizon
        sample = freq_sample(df, freq, monthly, calendar)
        evals = sample[sample["month_end"].dt.to_period("M") >= pd.Period(EVAL_FROM, "M")]
        dates = pd.DatetimeIndex(sorted(evals["month_end"].unique()))
        lags = None if freq not in TESTED else (nw_lags(len(dates)) if freq == "季度" else exp6.NW_LAGS_M)
        bench = quarterly_bench(bench_m, dates, horizon=horizon)

        # 方向
        flips, dir_tab = {}, pd.DataFrame({"频率": freq, "建仓日": dates.strftime("%Y-%m-%d")})
        for sig, flip_if in [("dv_neu", "positive"), ("lv_neu", "negative")]:
            ic = date_ic(sample, score=sig, label="ret_h")
            d = choose_directions(ic, dates, horizon=horizon, flip_if=flip_if)
            flips[sig] = pd.Series(d["翻转"].to_numpy(), index=dates)
            name = SIGNAL_NAMES[sig]
            low_good = sig == "dv_neu"
            dir_tab[f"{name}已结束期数"] = d["已结束期数"].to_numpy()
            dir_tab[f"{name}平均秩IC"] = d["平均秩IC"].to_numpy()
            dir_tab[f"{name}方向"] = np.where(d["翻转"] == low_good, "买高", "买低")
        dirs.append(dir_tab)

        weights = {POOL: pool_weights(evals)}
        for name, (sig, rule, _) in PORTFOLIOS.items():
            weights[name] = signal_weights(evals, sig, rule, flips[sig])
        sizes.append(pd.DataFrame({"频率": freq, "组合": list(weights),
                                   "每期只数最少": [w.groupby("month_end").size().min() for w in weights.values()],
                                   "每期只数最多": [w.groupby("month_end").size().max() for w in weights.values()]}))
        ridge_w = {}
        if freq in ridge:
            for name, scores in ridge[freq].items():
                # quarterly_portfolio默认读ret_3m列；月度的持有期收益是ret_next，改名后同样处理
                ridge_w[f"Ridge{name}"] = scores.rename(columns={"ret_next": "ret_3m"})

        for cost_mult, label in [(1.0, "主口径"), (2.0, "成本加倍")]:
            runs = {name: run_weights(w, evals, cost_mult) for name, w in weights.items()}
            for name, scores in ridge_w.items():
                p = quarterly_portfolio(scores, cost_mult=cost_mult)
                runs[name] = {"port": p["port"], "trades": p["trades"]}
            nets = {name: r["port"].set_index("month_end")["net"] for name, r in runs.items()}
            pool_net = nets[POOL]
            for name, r in runs.items():
                if not r["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
                    raise ValueError(f"{freq}{name}的建仓日与股票池不一致")
                perf.append({"频率": freq, "成本": label, "组合": name, **perf_row(r["port"], pool_net, bench, k)})
            single = {n: nets[n] for n in PORTFOLIOS}
            fam = diff_rows(single, pool_net, freq, lags, "单信号组合")
            if ridge_w:
                fam = pd.concat([fam, diff_rows({n: nets[n] for n in ridge_w}, pool_net, freq, lags, "Ridge信息集")])
            if label == "成本加倍" and lags is not None:
                fam = fam.drop(columns="RW_p值")   # Romano–Wolf只对主口径做
            diffs.append(fam.assign(成本=label))
            if label == "主口径":
                st = stuck_table({n: r for n, r in runs.items()}, freq).rename(columns={"模型": "频率", "信息集": "组合"})
                stuck.append(st.rename(columns={"卖不出权重季均(%)": "卖不出权重每期平均(%)"}))
                by_period.append(pd.DataFrame({"频率": freq, "建仓日": dates, **{n: s.to_numpy() for n, s in nets.items()},
                                               "中证800全收益": bench.to_numpy()}))

    perf, diffs = pd.DataFrame(perf), pd.concat(diffs, ignore_index=True)
    dirs, stuck, sizes = pd.concat(dirs, ignore_index=True), pd.concat(stuck, ignore_index=True), pd.concat(sizes)
    by_period = pd.concat(by_period, ignore_index=True)
    repro = reproduction_check(perf)

    perf.to_csv(OUT_DIR / "performance.csv", index=False)
    diffs.to_csv(OUT_DIR / "vs_pool.csv", index=False)
    dirs.to_csv(OUT_DIR / "directions.csv", index=False)
    stuck.to_csv(OUT_DIR / "unsellable.csv", index=False)
    by_period.to_csv(OUT_DIR / "returns_by_period.csv", index=False)
    write_summary(df, perf, diffs, dirs, stuck, sizes, by_period, repro, compound_gap)
    print(f"结果写到{OUT_DIR}")


def reproduction_check(perf: pd.DataFrame) -> pd.DataFrame:
    """重跑的Ridge组合相对中证800的年化超额收益，与实验四、六已提交的结果比较。"""
    rows = []
    for freq, path, col in [("季度", exp4.OUT_DIR / "performance.csv", "年化超额收益"),
                            ("月度", ROOT / "results" / "monthly_infoset" / "performance.csv", "年化超额收益")]:
        old = pd.read_csv(path)
        old = old[(old["检验"].isin(["主口径", "成本加倍"])) & (old["模型"] == "Ridge")]
        for r in old.itertuples():
            new = perf[(perf["频率"] == freq) & (perf["成本"] == r.检验) & (perf["组合"] == f"Ridge{r.信息集}")]
            rows.append({"频率": freq, "成本": r.检验, "信息集": r.信息集, "已提交结果": getattr(r, col),
                         "本次重跑": float(new["相对中证800年化超额"].iloc[0])})
    out = pd.DataFrame(rows)
    out["差的绝对值"] = (out["本次重跑"] - out["已提交结果"]).abs()
    return out


PCT = ["年化收益", "不扣费年化收益", "相对股票池年化超额", "相对中证800年化超额", "最大回撤", "每期单边换手率",
       "年化单边换手率"]


def perf_view(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for c in PCT:
        t[c] = t[c] * 100
    # 等权股票池相对自己的信息比率是0除以0，显示为短横线
    t["相对股票池信息比率"] = t["相对股票池信息比率"].astype(object).where(t["组合"] != POOL, "—")
    return t.drop(columns=["频率", "成本"]).rename(columns={c: f"{c}(%)" for c in PCT})


def diff_view(t: pd.DataFrame) -> pd.DataFrame:
    t = t.dropna(axis=1, how="all").copy()
    t["每期收益差均值(%)"] = t.pop("每期收益差均值") * 100
    if "NW滞后阶数" in t:
        t["NW滞后阶数"] = t["NW滞后阶数"].astype(int)
    for c in ["单独p值", "RW_p值"]:
        if c in t:
            t[c] = t[c].map(fmt_p)
    keep = ["族", "组合", "期数", "每期收益差均值(%)", "为正期数", "NW滞后阶数", "NW_t值", "单独p值", "RW_p值"]
    return t[[c for c in keep if c in t]]


def write_summary(df, perf, diffs, dirs, stuck, sizes, by_period, repro, compound_gap):
    n_by = df.groupby("month_end").size()
    q_perf = perf[(perf["频率"] == "季度") & (perf["成本"] == "主口径")].set_index("组合")
    q_diff = diffs[(diffs["频率"] == "季度") & (diffs["成本"] == "主口径")].set_index("组合")
    pool_q = q_perf.loc[POOL]

    def headline(name):
        p, d = q_perf.loc[name], q_diff.loc[name]
        return (f"- {name}：扣费后年化{100 * p['年化收益']:.2f}%，相对等权股票池年化超额{100 * p['相对股票池年化超额']:.2f}%，"
                f"每期收益差均值{100 * d['每期收益差均值']:.2f}%，NW t值{d['NW_t值']:.2f}，Romano–Wolf校正p值{fmt_p(d['RW_p值'])}；"
                f"相对中证800全收益指数年化超额{100 * p['相对中证800年化超额']:.2f}%。")

    names = list(PORTFOLIOS) + [f"Ridge{n}" for n in exp4.INFO_SETS]
    n_periods = perf[perf["组合"] == POOL].groupby("频率")["期数"].first().astype(int)
    q_dates = by_period.loc[by_period["频率"] == "季度", "建仓日"]
    q_end = pd.Period(q_dates.max(), "M") + FREQS["季度"][2]
    sig_q = [n for n in names if q_diff.loc[n, "RW_p值"] < 0.05]
    m_diff = diffs[(diffs["频率"] == "月度") & (diffs["成本"] == "主口径")].set_index("组合")
    sig_m = [n for n in names if m_diff.loc[n, "RW_p值"] < 0.05]

    sections = []
    for freq in FREQS:
        for label in ["主口径", "成本加倍"]:
            p = perf[(perf["频率"] == freq) & (perf["成本"] == label)]
            d = diffs[(diffs["频率"] == freq) & (diffs["成本"] == label)]
            sections += [f"### {freq}，{label}", "", "扣费后绩效：", "", to_markdown(perf_view(p), 2), "",
                         "相对等权股票池的逐期收益差：", "", to_markdown(diff_view(d), 3), ""]

    annual = by_period[by_period["频率"] == "年度"].dropna(axis=1, how="all").copy()
    annual_cols = [c for c in annual.columns if c not in ("频率", "建仓日")]
    annual["建仓日"] = annual["建仓日"].dt.strftime("%Y-%m-%d")
    annual[annual_cols] = annual[annual_cols] * 100
    annual = annual.drop(columns="频率").rename(columns={c: f"{c}(%)" for c in annual_cols})

    dir_sections = []
    for freq in FREQS:
        t = dirs[dirs["频率"] == freq].drop(columns="频率")
        n_flip = {s: int((t[f"{s}方向"] != ("买低" if s == "评级分歧" else "买高")).sum()) for s in SIGNAL_NAMES.values()}
        dir_sections += [f"### {freq}", "",
                         f"{len(t)}个建仓日中，评级分歧的方向翻转为买高{n_flip['评级分歧']}次，"
                         f"ESG评分水平翻转为买低{n_flip['ESG评分水平']}次。", "", to_markdown(t, 4), ""]

    stuck_view = stuck.copy()
    sizes_view = sizes.astype({"每期只数最少": int, "每期只数最多": int})
    pool_rows = perf[(perf["组合"] == POOL) & (perf["成本"] == "主口径")].set_index("频率")

    lines = [
        "# 第二轮：单信号组合与等权股票池对照",
        "",
        "由`code/run_single_signal.py`生成，规则见`docs/adr/0008-single-signal-portfolios-against-equal-weight-pool.md`。"
        "这一轮是看过第一轮结果后加做的，结论写成“补充分析显示”，不改变实验四主检验的结论。",
        "",
        "## 主要结果：季度建仓",
        "",
        f"季度建仓{int(pool_q['期数'])}次（{EVAL_FROM}起），等权股票池扣费后年化{100 * pool_q['年化收益']:.2f}%"
        f"（不扣费{100 * pool_q['不扣费年化收益']:.2f}%），相对中证800全收益指数年化超额{100 * pool_q['相对中证800年化超额']:.2f}%。"
        "下面的超额收益都是扣费后的；单信号组合和Ridge三类信息集各自做Romano–Wolf校正。",
        "",
        *[headline(n) for n in names],
        "",
        f"- 季度频率下校正后在5%水平显著的：{'、'.join(sig_q) if sig_q else '没有'}；"
        f"月度频率下：{'、'.join(sig_m) if sig_m else '没有'}。",
        "",
        "## 样本",
        "",
        f"- 共同有效样本{n_by.index.min():%Y-%m}至{n_by.index.max():%Y-%m}每个月末{n_by.min()}至{n_by.max()}只，"
        f"共{len(df)}个股票月份；方向规则的秩IC从{DIRECTION_START}起累计，组合从{EVAL_FROM}起评估。",
        f"- 等权股票池与各组合每期的持股只数：",
        "",
        to_markdown(sizes_view, 0),
        "",
        "- 各频率等权股票池扣费后年化收益："
        + "；".join(f"{f}{100 * pool_rows.loc[f, '年化收益']:.2f}%（{int(pool_rows.loc[f, '期数'])}期）" for f in FREQS) + "。",
        "",
        "## 各频率的组合表现",
        "",
        f"扣费后收益；年化按每年期数折算，信息比率和夏普比率乘每年期数的平方根。相对股票池的年化超额为组合年化收益"
        f"减等权股票池年化收益，信息比率为逐期收益差的均值除以标准差。换手率为单边，首期从空仓建仓计100%。"
        f"成本加倍为佣金和冲击成本单边{2 * COMMISSION:.2%}、印花税{2 * STAMP_BEFORE:.2%}和{2 * STAMP_AFTER:.2%}，"
        "组合和等权股票池都按加倍成本计。逐期收益差的t值用Newey-West标准误，p值为正态近似的双侧p值；"
        "RW_p值是Romano–Wolf校正p值，“族”内的组合一起校正，只对主口径的季度和月度做。年度只作描述。",
        "",
        *sections,
        "### 年度建仓各年的收益",
        "",
        "每年1月末建仓，持有12个月，扣费后：",
        "",
        to_markdown(annual, 2),
        "",
        "## 每个建仓日选出的方向",
        "",
        "平均秩IC为此前已经结束的持有期中，信号（行业规模中性值）与持有期收益秩IC的平均。评级分歧默认买低"
        "（分歧最低组买最低、剔除分歧最高组剔除最高），平均秩IC为正时改为买高；ESG评分水平默认买高，为负时改为买低。",
        "",
        *dir_sections,
        "## 卖不出的持仓",
        "",
        "建仓日应卖出但停牌或跌停的持仓（回测仍按收盘价卖出，表现可能被高估），主口径成本：",
        "",
        to_markdown(stuck_view, 2),
        "",
        "## 重跑的Ridge组合与实验四、六的核对",
        "",
        "本次重跑的Ridge组合相对中证800的年化超额收益，与`results/infoset/`和`results/monthly_infoset/`已提交结果的比较"
        f"（最大差{repro['差的绝对值'].max():.2e}）：",
        "",
        to_markdown(repro, 6),
        "",
        "## ADR没有写到、由本次运行拍板的细节",
        "",
        "- 股票池用ADR 0006的共同有效样本（in_common为真），不要求11个传统因子齐全；剔除月末涨停只影响买入，"
        "中性化和方向规则的秩IC在剔除前的共同有效样本上算，与实验二一致。实验四、六的Ridge样本另要求传统因子齐全，"
        "股票略少，比较时仍以同一个等权股票池为基准，因为ADR 0008定的基准就是它。",
        "- 评级分歧用主口径div_sd，两个信号的行业规模中性值在每个月末的共同有效样本内计算（factor_tests.neutralize）。",
        f"- 每组只数为可买入只数乘{TOP_FRAC:.0%}四舍五入，至少1只；剔除分歧最高组剔除同样只数，其余全买；"
        "信号相同时按代码排序，与实验四的选股规则一致。",
        "- 方向规则的“已经结束的持有期”按月份判断：建仓日加持有月数不晚于当前建仓日的才计入，季度为此前全部季度建仓日，"
        "月度为此前全部月末，年度为至少12个月前的1月末。秩IC用持有期收益（季度ret_3m、月度ret_next、年度12个月连乘），"
        "这个频率的建仓日才计入，例如季度只用1、4、7、10月末。平均秩IC恰为0时不翻转。",
        "- 年度的持有期收益由个股月度收益连乘12个月，个股月度收益按factors.stock_monthly从日线计算，"
        "不限于当时的中证800成分；退市后视为持有现金，与ret_3m的处理相同。"
        f"用同样方法连乘3个月与月度面板的ret_3m核对，最大差{compound_gap:.1e}。",
        "- 年度的基准为中证800全收益指数12个月的累计收益；年度不做t检验和Romano–Wolf校正，只报逐期收益差和为正的年数。",
        f"- Romano–Wolf用平稳块自助法，{RW_REPS}次，随机种子{RW_SEED}，平均块长为滞后阶数加1，与实验二相同。"
        "Ridge三类信息集另作一族校正，ADR没有要求，作为描述。",
        "- 成本加倍时，逐期收益差同样报均值和t值，不做Romano–Wolf校正。",
        "- 重跑Ridge时调参、训练和选股与实验四、六完全相同，只保存逐期收益，不做安慰剂、稳健性检验和SHAP；"
        f"Ridge组合的期数和建仓日与单信号组合相同（季度{n_periods['季度']}次、月度{n_periods['月度']}个月）。",
        f"- “不扣费年化收益”另列，便于与主会话的描述性核对对照；本表季度建仓的最后一个持有期到{q_end}月末。",
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
