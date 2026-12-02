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

加权方式对照（ADR 0008“加权方式对照”一节，看过等权结果后加做）：三个单信号组合另按信号、市值、风险加权，
股票池另按市值、风险加权（single_signal.signal_weights、pool_weights的weighting参数）；按市值和按风险加权的组合
与同样加权的股票池比较，按信号加权的与等权股票池比较，每种加权方式的三个组合为一族做Romano–Wolf校正。

输出：results/single_signal/下的CSV和summary.md；加权方式对照写到results/single_signal/weighting/。
运行：uv run python code/run_single_signal.py（先运行build_panel.py和build_ratings.py）；
加权方式对照：uv run python code/run_single_signal.py --weighting（读等权的已提交结果做核对，要先运行前一条）；
分歧度量对照：--measures，辅助一、辅助二换掉主口径评级分歧，结果写到results/single_signal/measures/；
组合的风险指标：--risk，读前三条写出的逐期收益，结果写到results/single_signal/risk/，最后运行
"""
import sys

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
from infoset import build_features, nw_lags, quarterly_bench, quarterly_performance, quarterly_portfolio, \
    rebalance_dates
from run_factor_tests import to_markdown
from run_infoset import fmt_p, stuck_table
from single_signal import DIRECTION_START, TOP_FRAC, compound_returns, pool_weights, risk_metrics, signal_flips, \
    signal_weights

OUT_DIR = ROOT / "results" / "single_signal"
EVAL_FROM = "2021-01"
RW_REPS, RW_SEED = 10000, 0
POOL = "等权股票池"
# 组合名：(信号列, 选股规则, 平均秩IC取什么符号时翻转)
PORTFOLIOS = {"分歧最低组": ("dv_neu", "lowest", "positive"),
              "剔除分歧最高组": ("dv_neu", "drop_highest", "positive"),
              "评分最高组": ("lv_neu", "highest", "negative")}
SIGNAL_NAMES = {"dv_neu": "评级分歧", "lv_neu": "ESG评分水平", "dr_neu": "评级分歧辅助一", "df_neu": "评级分歧辅助二"}
DEFAULT_SIGNALS = {"dv_neu": "positive", "lv_neu": "negative"}
# 频率：建仓月份、最后一次建仓、持有月数（每年期数为12除以持有月数）
FREQS = {"季度": ((1, 4, 7, 10), "2025-10", 3), "月度": (tuple(range(1, 13)), "2025-12", 1),
         "年度": ((1,), "2025-01", 12)}
TESTED = ["季度", "月度"]   # 年度只作描述


def load_common(measures: pd.DataFrame | None = None, panel_file: str = "monthly_panel.parquet",
                start: str = DIRECTION_START) -> pd.DataFrame:
    """start（默认2019年1月）至2025年12月每个月末的共同有效样本，加上ESG评分水平和评级分歧的行业规模中性值。

    measures默认读esg_measures.parquet，传入时需有同名列。补充样本传入长样本的度量、面板文件名和2015-01。
    """
    panel = pd.read_parquet(PROCESSED / panel_file,
                            columns=["month_end", "code", "sample", "can_buy", "industry", "ln_mcap", "vol_20d",
                                     "ret_next", "ret_3m"])
    cols = ["month_end", "code", "in_common", "esg_level", "div_sd", "div_resid", "div_fm"]
    m = pd.read_parquet(PROCESSED / "esg_measures.parquet", columns=cols) if measures is None else measures[cols]
    df = m[m["in_common"]].merge(panel, on=["month_end", "code"], how="left", validate="1:1")
    if (df["sample"] != True).any():  # noqa: E712，合并不上的为缺失
        raise ValueError("共同有效样本里有股票月份不在研究样本中")
    p = df["month_end"].dt.to_period("M")
    df = df[(p >= pd.Period(start, "M")) & (p <= pd.Period("2025-12", "M"))].reset_index(drop=True)
    df["lv_neu"] = neutralize(df, "esg_level")
    df["dv_neu"] = neutralize(df, "div_sd")
    df["dr_neu"] = neutralize(df, "div_resid")   # 辅助一、辅助二只用于分歧度量对照
    df["df_neu"] = neutralize(df, "div_fm")
    if df[["lv_neu", "dv_neu", "dr_neu", "df_neu"]].isna().any().any():
        raise ValueError("有股票月份算不出行业规模中性值")
    return df


def stock_monthly_returns(codes, suffix: str = "") -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """这些股票在每个月末的下月收益，不限于当时的中证800成分，按factors.stock_monthly的同一规则从日线计算。

    suffix为"_long"时读补充样本的面板和日线。
    """
    calendar = pd.DatetimeIndex(sorted(pd.read_parquet(PROCESSED / f"monthly_panel{suffix}.parquet",
                                                       columns=["month_end"])["month_end"].unique()))
    daily = pd.read_parquet(PROCESSED / f"daily{suffix}.parquet", filters=[("code", "in", sorted(codes))])
    parts = [stock_monthly(g, calendar)[["ret_next"]].assign(code=code).reset_index()
             for code, g in daily.groupby("code", sort=False)]
    return pd.concat(parts, ignore_index=True), calendar


def freq_sample(df: pd.DataFrame, freq: str, monthly: pd.DataFrame, calendar,
                start: str = DIRECTION_START) -> pd.DataFrame:
    """某个频率的建仓日样本，持有期收益放在ret_h列。年度用月度收益连乘，季度、月度用月度面板的ret_3m、ret_next。"""
    months, last, horizon = FREQS[freq]
    dates = rebalance_dates(df["month_end"].unique(), start, last, months=months)
    s = df[df["month_end"].isin(dates)].copy()
    if freq == "年度":
        s = s.merge(compound_returns(monthly, s[["month_end", "code"]], 12, calendar), on=["month_end", "code"])
    else:
        s["ret_h"] = s["ret_3m" if horizon == 3 else "ret_next"]
    if s["ret_h"].isna().any():
        raise ValueError(f"{freq}样本里有股票缺持有期收益")
    return s.reset_index(drop=True)


def freq_setup(df: pd.DataFrame, freq: str, monthly: pd.DataFrame, calendar, bench_m: pd.Series,
               signals: dict | None = None, start: str = DIRECTION_START, eval_from: str = EVAL_FROM,
               eval_to: str | None = None):
    """一个频率的建仓日样本、评估期、NW滞后阶数、基准和每个建仓日的方向，等权和加权方式对照共用。

    返回每年期数k、全部建仓日样本、评估期样本、评估期建仓日、滞后阶数（年度为None）、中证800全收益指数的
    持有期收益、{信号: 是否翻转}和方向表。signals为{信号列: flip_if}，默认是评级分歧主口径和ESG评分水平。
    start为方向规则开始累计、建仓样本开始的月份；评估期为eval_from至eval_to（含），eval_to为None时到最后。
    补充样本（ADR 0014）用start="2015-01"，分两段评估。
    """
    horizon = FREQS[freq][2]
    k = 12 // horizon
    sample = freq_sample(df, freq, monthly, calendar, start=start)
    period = sample["month_end"].dt.to_period("M")
    keep = period >= pd.Period(eval_from, "M")
    if eval_to is not None:
        keep &= period <= pd.Period(eval_to, "M")
    evals = sample[keep]
    dates = pd.DatetimeIndex(sorted(evals["month_end"].unique()))
    lags = None if freq not in TESTED else (nw_lags(len(dates)) if freq == "季度" else exp6.NW_LAGS_M)
    bench = quarterly_bench(bench_m, dates, horizon=horizon)
    signals = DEFAULT_SIGNALS if signals is None else signals
    found = signal_flips(sample, signals, dates, horizon=horizon, start=start)
    flips, dir_tab = {}, pd.DataFrame({"频率": freq, "建仓日": dates.strftime("%Y-%m-%d")})
    for sig in signals:
        d = found[sig]["table"]
        flips[sig] = found[sig]["flips"]
        name = SIGNAL_NAMES[sig]
        low_good = signals[sig] == "positive"   # 分歧类信号默认买低，平均秩IC为正时翻转
        dir_tab[f"{name}已结束期数"] = d["已结束期数"].to_numpy()
        dir_tab[f"{name}平均秩IC"] = d["平均秩IC"].to_numpy()
        dir_tab[f"{name}方向"] = np.where(d["翻转"] == low_good, "买高", "买低")
    return k, sample, evals, dates, lags, bench, flips, dir_tab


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
        k, sample, evals, dates, lags, bench, flips, dir_tab = freq_setup(df, freq, monthly, calendar, bench_m)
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
        n_flip = {s: int((t[f"{s}方向"] != ("买低" if s == "评级分歧" else "买高")).sum()) for s in (SIGNAL_NAMES[x] for x in DEFAULT_SIGNALS)}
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

# ---- 加权方式对照（ADR 0008“加权方式对照”一节） ----

WEIGHT_DIR = OUT_DIR / "weighting"
WEIGHTING_NAMES = {"equal": "等权", "signal": "按信号加权", "mcap": "按市值加权", "risk": "按风险加权"}
POOL_NAMES = {"equal": POOL, "mcap": "按市值加权股票池", "risk": "按风险加权股票池"}
# 按信号加权的组合与等权股票池比较，因为股票池没有可以排序的信号
POOL_FOR = {"equal": "equal", "signal": "equal", "mcap": "mcap", "risk": "risk"}


def weighting_perf_row(port: pd.DataFrame, refs: dict, bench: pd.Series, k: int) -> dict:
    """扣费后绩效，另对refs里的每个参照（对应股票池、等权版本）算年化超额和信息比率；参照为None时留空。"""
    vb = quarterly_performance(port, bench, periods_per_year=k)
    row = {"期数": vb["期数"], "年化收益": vb["年化收益"],
           "不扣费年化收益": float((1 + port["gross"]).prod() ** (k / len(port)) - 1)}
    for label, ref in refs.items():
        v = quarterly_performance(port, ref, periods_per_year=k) if ref is not None else None
        row[f"相对{label}年化超额"] = v["年化超额收益"] if v else np.nan
        row[f"相对{label}信息比率"] = v["信息比率"] if v else np.nan
    row.update({"相对中证800年化超额": vb["年化超额收益"], "相对中证800信息比率": vb["信息比率"],
                "最大回撤": vb["最大回撤"], "每期单边换手率": vb["季均单边换手率"],
                "年化单边换手率": vb["季均单边换手率"] * k})
    return row


def main_weighting():
    """三个单信号组合各按四种方式加权（含等权），股票池按等权、市值、风险三种方式加权，结果写到WEIGHT_DIR。"""
    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_common()
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    print("个股月度收益", flush=True)
    monthly, calendar = stock_monthly_returns(df["code"].unique())

    perf, diffs, stuck, by_period, sizes = [], [], [], [], []
    for freq in FREQS:
        print(freq, flush=True)
        k, _, evals, dates, lags, bench, flips, _ = freq_setup(df, freq, monthly, calendar, bench_m)
        weights = {("股票池", w): pool_weights(evals, weighting=w) for w in POOL_NAMES}
        for name, (sig, rule, _) in PORTFOLIOS.items():
            for w in WEIGHTING_NAMES:
                weights[(name, w)] = signal_weights(evals, sig, rule, flips[sig], weighting=w)
        for (name, w), wt in weights.items():
            by = wt.groupby("month_end")
            sizes.append({"频率": freq, "组合": POOL_NAMES[w] if name == "股票池" else name, "加权方式": WEIGHTING_NAMES[w],
                          "每期只数最少": int(by.size().min()), "每期只数最多": int(by.size().max()),
                          "单只最大权重的每期平均(%)": 100 * float(by["weight"].max().mean()),
                          "单只最大权重的最大值(%)": 100 * float(wt["weight"].max())})

        for cost_mult, label in [(1.0, "主口径"), (2.0, "成本加倍")]:
            runs = {key: run_weights(wt, evals, cost_mult) for key, wt in weights.items()}
            nets = {key: r["port"].set_index("month_end")["net"] for key, r in runs.items()}
            for key, r in runs.items():
                if not r["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
                    raise ValueError(f"{freq}{key}的建仓日与股票池不一致")
            for (name, w), r in runs.items():
                is_pool = name == "股票池"
                pool_key = ("股票池", POOL_FOR[w])
                refs = {"对应股票池": None if is_pool else nets[pool_key],
                        "等权版本": None if w == "equal" else nets[(name, "equal")]}
                perf.append({"频率": freq, "成本": label, "组合": POOL_NAMES[w] if is_pool else name,
                             "加权方式": WEIGHTING_NAMES[w], "对应股票池": POOL_NAMES[POOL_FOR[w]],
                             **weighting_perf_row(r["port"], refs, bench, k)})
            for w in WEIGHTING_NAMES:
                fam = diff_rows({n: nets[(n, w)] for n in PORTFOLIOS}, nets[("股票池", POOL_FOR[w])], freq, lags,
                                WEIGHTING_NAMES[w])
                if label == "成本加倍" and lags is not None:
                    fam = fam.drop(columns="RW_p值")   # Romano–Wolf只对主口径做
                diffs.append(fam.assign(成本=label, 对应股票池=POOL_NAMES[POOL_FOR[w]]))
            if label == "主口径":
                st = stuck_table({f"{POOL_NAMES[w] if n == '股票池' else n}，{WEIGHTING_NAMES[w]}": r
                                  for (n, w), r in runs.items()}, freq)
                stuck.append(st.rename(columns={"模型": "频率", "信息集": "组合",
                                                "卖不出权重季均(%)": "卖不出权重每期平均(%)"}))
                by_period.append(pd.DataFrame({"频率": freq, "建仓日": dates, "中证800全收益": bench.to_numpy(),
                                               **{f"{POOL_NAMES[w] if n == '股票池' else n}，{WEIGHTING_NAMES[w]}":
                                                  s.to_numpy() for (n, w), s in nets.items()}}))

    perf, diffs = pd.DataFrame(perf), pd.concat(diffs, ignore_index=True)
    stuck, sizes, by_period = pd.concat(stuck, ignore_index=True), pd.DataFrame(sizes), pd.concat(by_period)
    repro = equal_weight_check(perf, diffs)
    buy = df[df["can_buy"] & (df["month_end"].dt.to_period("M") >= pd.Period(EVAL_FROM, "M"))]
    data_facts = {"可买入股票月份": len(buy), "缺流通市值": int(buy["ln_mcap"].isna().sum()),
                  "缺20日波动率": int(buy["vol_20d"].isna().sum()),
                  "信号并列": int(sum(buy.duplicated(["month_end", s]).sum() for s in DEFAULT_SIGNALS))}
    perf.to_csv(WEIGHT_DIR / "performance.csv", index=False)
    diffs.to_csv(WEIGHT_DIR / "vs_pool.csv", index=False)
    stuck.to_csv(WEIGHT_DIR / "unsellable.csv", index=False)
    sizes.to_csv(WEIGHT_DIR / "holdings.csv", index=False)
    by_period.to_csv(WEIGHT_DIR / "returns_by_period.csv", index=False)
    write_weighting_summary(perf, diffs, stuck, sizes, repro, data_facts)
    print(f"结果写到{WEIGHT_DIR}")


def equal_weight_check(perf: pd.DataFrame, diffs: pd.DataFrame) -> pd.DataFrame:
    """等权版本应与results/single_signal/下已提交的等权结果完全一致：比较扣费后年化收益和逐期收益差的t值。"""
    old_p, old_d = pd.read_csv(OUT_DIR / "performance.csv"), pd.read_csv(OUT_DIR / "vs_pool.csv")
    new_p = perf[perf["加权方式"] == "等权"]
    m = new_p.merge(old_p, on=["频率", "成本", "组合"], suffixes=("", "_已提交"))
    new_d = diffs[diffs["族"] == "等权"]
    md = new_d.merge(old_d[old_d["族"] == "单信号组合"], on=["频率", "成本", "组合"], suffixes=("", "_已提交"))
    if len(m) != len(new_p) or len(md) != len(new_d):
        raise ValueError("等权版本在已提交结果里找不到对应的行")
    rows = [{"项目": "扣费后年化收益", "行数": len(m), "最大差": float((m["年化收益"] - m["年化收益_已提交"]).abs().max())},
            {"项目": "每期收益差均值", "行数": len(md),
             "最大差": float((md["每期收益差均值"] - md["每期收益差均值_已提交"]).abs().max())}]
    t = md.dropna(subset=["NW_t值"])
    rows.append({"项目": "NW t值", "行数": len(t), "最大差": float((t["NW_t值"] - t["NW_t值_已提交"]).abs().max())})
    r = md.dropna(subset=["RW_p值"])
    rows.append({"项目": "RW校正p值", "行数": len(r), "最大差": float((r["RW_p值"] - r["RW_p值_已提交"]).abs().max())})
    out = pd.DataFrame(rows)
    if (out["最大差"] > 1e-9).any():
        raise ValueError(f"等权版本与已提交结果不一致：\n{out}")
    return out


W_PCT = ["年化收益", "不扣费年化收益", "相对对应股票池年化超额", "相对等权版本年化超额", "相对中证800年化超额", "最大回撤",
         "每期单边换手率", "年化单边换手率"]


def weighting_perf_view(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for c in W_PCT:
        t[c] = t[c] * 100
    t = t.drop(columns=["频率", "成本"]).astype(object).where(t.notna(), "—")
    return t.rename(columns={c: f"{c}(%)" for c in W_PCT})


def write_weighting_summary(perf, diffs, stuck, sizes, repro, data_facts):
    main_p = perf[perf["成本"] == "主口径"]
    main_d = diffs[diffs["成本"] == "主口径"]
    q_d = main_d[main_d["频率"] == "季度"].set_index(["族", "组合"])
    q_p = main_p[main_p["频率"] == "季度"].set_index(["组合", "加权方式"])
    n_q = int(main_p.loc[(main_p["频率"] == "季度") & (main_p["组合"] == POOL), "期数"].iloc[0])

    head = []
    for w in ["signal", "mcap", "risk", "equal"]:
        wn = WEIGHTING_NAMES[w]
        head.append(f"- {wn}（与{POOL_NAMES[POOL_FOR[w]]}比较）：" + "；".join(
            f"{n}相对股票池年化超额{100 * q_p.loc[(n, wn), '相对对应股票池年化超额']:.2f}%，"
            f"t值{q_d.loc[(wn, n), 'NW_t值']:.2f}，校正p值{fmt_p(q_d.loc[(wn, n), 'RW_p值'])}" for n in PORTFOLIOS) + "。")
    pools = [f"- {POOL_NAMES[w]}：扣费后年化{100 * q_p.loc[(POOL_NAMES[w], WEIGHTING_NAMES[w]), '年化收益']:.2f}%，"
             f"相对中证800全收益指数年化超额{100 * q_p.loc[(POOL_NAMES[w], WEIGHTING_NAMES[w]), '相对中证800年化超额']:.2f}%"
             + ("" if w == "equal" else
                f"，相对等权股票池年化超额{100 * q_p.loc[(POOL_NAMES[w], WEIGHTING_NAMES[w]), '相对等权版本年化超额']:.2f}%")
             + "。" for w in POOL_NAMES]
    sig = {f: [f"{fam}的{n}" for (fam, n), r in main_d[main_d["频率"] == f].set_index(["族", "组合"]).iterrows()
               if r["RW_p值"] < 0.05] for f in TESTED}

    sections = []
    for freq in FREQS:
        for label in ["主口径", "成本加倍"]:
            p = perf[(perf["频率"] == freq) & (perf["成本"] == label)]
            d = diffs[(diffs["频率"] == freq) & (diffs["成本"] == label)]
            sections += [f"### {freq}，{label}", "", "扣费后绩效：", "", to_markdown(weighting_perf_view(p), 2), "",
                         "相对对应股票池的逐期收益差（“族”为加权方式，同一族的三个组合一起校正）：", "",
                         to_markdown(diff_view(d), 3), ""]

    lines = [
        "# 第二轮加做：加权方式对照",
        "",
        "由`code/run_single_signal.py --weighting`生成，规则见`docs/adr/0008-single-signal-portfolios-against-equal-weight-pool.md`"
        "的“加权方式对照”一节。这是看过等权结果后加做的，结论写成“补充分析显示”。选股、方向、频率、评估期、成本和统计方法"
        "与`results/single_signal/`的等权结果相同，只改组合内的权重；等权的行是同一结果的重算，用来核对。",
        "",
        "## 主要结果：季度建仓",
        "",
        f"季度建仓{n_q}次（{EVAL_FROM}起），扣费后。按市值加权和按风险加权的组合与同样加权的股票池比较，"
        "按信号加权的组合与等权股票池比较；每种加权方式的三个组合为一族做Romano–Wolf校正。",
        "",
        *head,
        "",
        "三种股票池：",
        "",
        *pools,
        "",
        "- 校正后在5%水平显著的：" + "；".join(f"{f}{'、'.join(v) if v else '没有'}" for f, v in sig.items()) + "。",
        "",
        "## 各频率、各加权方式的组合表现",
        "",
        "扣费后收益；年化按每年期数折算。“相对对应股票池”“相对等权版本”“相对中证800”的年化超额为组合年化收益减参照的"
        "年化收益，信息比率为逐期收益差的均值除以标准差乘每年期数的平方根；参照就是组合自己时记为短横线。"
        "按市值加权和按风险加权股票池的“相对等权版本”就是相对等权股票池。换手率为单边，按上期权重漂移后到本期目标权重"
        f"的买入金额计算，首期从空仓建仓计100%。成本加倍为佣金和冲击成本单边{2 * COMMISSION:.2%}、印花税"
        f"{2 * STAMP_BEFORE:.2%}和{2 * STAMP_AFTER:.2%}。逐期收益差的t值用Newey-West标准误，p值为正态近似的双侧p值；"
        "RW_p值只对主口径的季度和月度做。年度只作描述。",
        "",
        *sections,
        "## 持股只数和集中度",
        "",
        to_markdown(sizes, 2),
        "",
        "## 卖不出的持仓",
        "",
        "建仓日应卖出但停牌或跌停的持仓（回测仍按收盘价卖出），主口径成本：",
        "",
        to_markdown(stuck, 2),
        "",
        "## 等权版本与已提交结果的核对",
        "",
        "本次重算的等权版本与`results/single_signal/`下已提交的等权结果比较：",
        "",
        to_markdown(repro, 6),
        "",
        "## ADR没有写到、由本次运行拍板的细节",
        "",
        "- 流通市值取月度面板ln_mcap的指数，即建仓日收盘价乘流通股本；20日波动率取月度面板的vol_20d，"
        "是建仓日前20个交易日日收益的标准差（至少15个交易日），停牌时沿用最近一个可算的值。两者都在建仓日当天取。"
        f"评估期内可买入的{data_facts['可买入股票月份']}个股票月份中，缺流通市值的{data_facts['缺流通市值']}个，"
        f"缺20日波动率的{data_facts['缺20日波动率']}个，后者就是“波动率缺失不买入”实际剔除的股票月份数。",
        "- 按风险加权时，先按原规则选股，再在选出的股票里去掉波动率缺失的，余下的按波动率倒数加权；"
        "不先剔除缺失再选股，这样选股与等权版本完全相同。按风险加权的股票池同样去掉波动率缺失的股票。",
        "- 按信号加权时，“好的一端”是方向规则当期偏好的一端：分歧最低组和剔除分歧最高组默认分歧越低权重越大，"
        "评分最高组默认评分越高权重越大，方向翻转时跟着翻。信号相同的股票按代码先后排名，权重不同；"
        f"评估期可买入的股票月份里，同一建仓日两个信号出现并列的共{data_facts['信号并列']}处。",
        "- 剔除分歧最高组按信号加权时，k为剔除后留下的只数，约为可买入只数的80%。",
        "- 每个建仓日的目标权重按收盘价一次调到位，上期持仓按持有期涨跌漂移后与目标权重的差计算买卖和成本，"
        "与等权版本使用同一个backtest.run_portfolio，不另设权重偏离的调仓阈值。",
        "- 按信号加权的组合没有对应的按信号加权股票池，与等权股票池比较，“相对对应股票池”和“相对等权版本”的参照"
        "分别是等权股票池和同一组合的等权版本。",
        "- 校正族：ADR 0008的“成本和统计”定为季度和月度各自对三个单信号组合做校正，“加权方式对照”一节说统计方法不变，"
        "没有另说加权后怎么分族。本次按主会话的说明，每种加权方式的三个组合为一族，与等权版本的族同样大小，"
        "没有把四种加权方式的十二个组合放在一起校正，所以各加权方式之间的多重比较没有校正。"
        "等权的三个组合也作为一族报告，与`results/single_signal/`的单信号组合族相同，用来核对。",
        "- 只对相对对应股票池的逐期收益差做t检验和校正；相对等权版本和相对中证800只报年化超额和信息比率。",
        "",
    ]
    (WEIGHT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")

# ---- 分歧度量对照（ADR 0008“分歧度量对照”一节） ----

MEASURE_DIR = OUT_DIR / "measures"
MEASURES = {"dv_neu": "主口径", "dr_neu": "辅助一", "df_neu": "辅助二"}
MEASURE_PORTFOLIOS = ["分歧最低组", "剔除分歧最高组"]


def main_measures():
    """分歧最低组和剔除分歧最高组把评级分歧换成辅助一、辅助二各做一遍，等权，与等权股票池比较，结果写到MEASURE_DIR。"""
    MEASURE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_common()
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    print("个股月度收益", flush=True)
    monthly, calendar = stock_monthly_returns(df["code"].unique())
    signals = {sig: "positive" for sig in MEASURES}   # 三种分歧度量都是平均秩IC为正时翻转

    perf, diffs, dirs, by_period = [], [], [], []
    for freq in FREQS:
        print(freq, flush=True)
        k, _, evals, dates, lags, bench, flips, dir_tab = freq_setup(df, freq, monthly, calendar, bench_m, signals)
        dirs.append(dir_tab)
        weights = {POOL: pool_weights(evals)}
        for name in MEASURE_PORTFOLIOS:
            rule = PORTFOLIOS[name][1]
            for sig, m in MEASURES.items():
                weights[f"{name}，{m}"] = signal_weights(evals, sig, rule, flips[sig])
        for cost_mult, label in [(1.0, "主口径"), (2.0, "成本加倍")]:
            runs = {name: run_weights(w, evals, cost_mult) for name, w in weights.items()}
            nets = {name: r["port"].set_index("month_end")["net"] for name, r in runs.items()}
            pool_net = nets[POOL]
            for name, r in runs.items():
                if not r["port"]["month_end"].reset_index(drop=True).equals(pd.Series(dates)):
                    raise ValueError(f"{freq}{name}的建仓日与股票池不一致")
                group, _, m = name.partition("，")
                perf.append({"频率": freq, "成本": label, "组合": group, "分歧度量": m or "—",
                             **perf_row(r["port"], pool_net, bench, k)})
            for name in MEASURE_PORTFOLIOS:
                fam = diff_rows({m: nets[f"{name}，{m}"] for m in MEASURES.values()}, pool_net, freq, lags, name)
                fam = fam.rename(columns={"组合": "分歧度量"}).assign(组合=name)
                if label == "成本加倍" and lags is not None:
                    fam = fam.drop(columns="RW_p值")   # Romano–Wolf只对主口径做
                diffs.append(fam.assign(成本=label))
            if label == "主口径":
                by_period.append(pd.DataFrame({"频率": freq, "建仓日": dates, "中证800全收益": bench.to_numpy(),
                                               **{n: x.to_numpy() for n, x in nets.items()}}))

    perf, diffs = pd.DataFrame(perf), pd.concat(diffs, ignore_index=True)
    dirs, by_period = pd.concat(dirs, ignore_index=True), pd.concat(by_period, ignore_index=True)
    repro = main_measure_check(perf, diffs)
    perf.to_csv(MEASURE_DIR / "performance.csv", index=False)
    diffs.to_csv(MEASURE_DIR / "vs_pool.csv", index=False)
    dirs.to_csv(MEASURE_DIR / "directions.csv", index=False)
    by_period.to_csv(MEASURE_DIR / "returns_by_period.csv", index=False)
    write_measures_summary(perf, diffs, dirs, repro)
    print(f"结果写到{MEASURE_DIR}")


def main_measure_check(perf: pd.DataFrame, diffs: pd.DataFrame) -> pd.DataFrame:
    """主口径度量的两个组合和等权股票池，应与results/single_signal/下已提交的结果完全一致。"""
    old_p, old_d = pd.read_csv(OUT_DIR / "performance.csv"), pd.read_csv(OUT_DIR / "vs_pool.csv")
    new_p = perf[perf["分歧度量"].isin(["主口径", "—"])]
    m = new_p.merge(old_p, on=["频率", "成本", "组合"], suffixes=("", "_已提交"))
    new_d = diffs[diffs["分歧度量"] == "主口径"]
    md = new_d.merge(old_d[old_d["族"] == "单信号组合"], on=["频率", "成本", "组合"], suffixes=("", "_已提交"))
    if len(m) != len(new_p) or len(md) != len(new_d):
        raise ValueError("主口径度量在已提交结果里找不到对应的行")
    t = md.dropna(subset=["NW_t值"])
    out = pd.DataFrame([
        {"项目": "扣费后年化收益", "行数": len(m), "最大差": float((m["年化收益"] - m["年化收益_已提交"]).abs().max())},
        {"项目": "每期收益差均值", "行数": len(md),
         "最大差": float((md["每期收益差均值"] - md["每期收益差均值_已提交"]).abs().max())},
        {"项目": "NW t值", "行数": len(t), "最大差": float((t["NW_t值"] - t["NW_t值_已提交"]).abs().max())}])
    if (out["最大差"] > 1e-9).any():
        raise ValueError(f"主口径度量与已提交结果不一致：\n{out}")
    return out


def write_measures_summary(perf, diffs, dirs, repro):
    q_p = perf[(perf["频率"] == "季度") & (perf["成本"] == "主口径")].set_index(["组合", "分歧度量"])
    q_d = diffs[(diffs["频率"] == "季度") & (diffs["成本"] == "主口径")].set_index(["组合", "分歧度量"])
    n_q = int(q_p.loc[(POOL, "—"), "期数"])
    head = [f"- {name}：" + "；".join(
        f"{m}相对股票池年化超额{100 * q_p.loc[(name, m), '相对股票池年化超额']:.2f}%，t值{q_d.loc[(name, m), 'NW_t值']:.2f}，"
        f"校正p值{fmt_p(q_d.loc[(name, m), 'RW_p值'])}" for m in MEASURES.values()) + "。" for name in MEASURE_PORTFOLIOS]
    main_d = diffs[diffs["成本"] == "主口径"]
    sig = {f: [f"{r.组合}的{r.分歧度量}" for r in main_d[main_d["频率"] == f].itertuples() if r.RW_p值 < 0.05]
           for f in TESTED}

    sections = []
    for freq in FREQS:
        for label in ["主口径", "成本加倍"]:
            p = perf[(perf["频率"] == freq) & (perf["成本"] == label)]
            d = diffs[(diffs["频率"] == freq) & (diffs["成本"] == label)]
            # diff_view按“族、组合”取列：族就是组合名，把分歧度量放进“组合”列显示，显示后再把列名换回来
            d = diff_view(d.drop(columns="组合").rename(columns={"分歧度量": "组合"}))
            sections += [f"### {freq}，{label}", "", "扣费后绩效：", "", to_markdown(perf_view(p), 2), "",
                         "相对等权股票池的逐期收益差（同一组合的三种度量为一族）：", "",
                         to_markdown(d.rename(columns={"族": "组合", "组合": "分歧度量"}), 3), ""]
    dir_sections = []
    for freq in FREQS:
        t = dirs[dirs["频率"] == freq].drop(columns="频率")
        n_flip = {m: int((t[f"{SIGNAL_NAMES[s]}方向"] == "买高").sum()) for s, m in MEASURES.items()}
        dir_sections += [f"### {freq}", "",
                         f"{len(t)}个建仓日中，方向翻转为买高的次数：" + "，".join(f"{m}{n}次" for m, n in n_flip.items())
                         + "。", "", to_markdown(t, 4), ""]

    lines = [
        "# 第二轮加做：分歧度量对照",
        "",
        "由`code/run_single_signal.py --measures`生成，规则见`docs/adr/0008-single-signal-portfolios-against-equal-weight-pool.md`"
        "的“分歧度量对照”一节。这是看过结果后加做的，结论写成“补充分析显示”。分歧最低组和剔除分歧最高组把评级分歧的"
        "主口径换成ADR 0006的辅助一（去口径偏差）和辅助二（单因子模型）各做一遍，都用行业规模中性值，等权；"
        "选股、方向规则、频率、评估期、成本和统计方法与`results/single_signal/`相同。",
        "",
        "## 主要结果：季度建仓",
        "",
        f"季度建仓{n_q}次（{EVAL_FROM}起），扣费后，与等权股票池比较；每种频率下同一组合的三种度量为一族做Romano–Wolf校正。",
        "",
        *head,
        "",
        "- 校正后在5%水平显著的：" + "；".join(f"{f}{'、'.join(v) if v else '没有'}" for f, v in sig.items()) + "。",
        "",
        "## 各频率的组合表现",
        "",
        "扣费后收益，口径同`results/single_signal/summary.md`。逐期收益差的t值用Newey-West标准误，p值为正态近似的双侧p值；"
        "RW_p值只对主口径的季度和月度做。年度只作描述。",
        "",
        *sections,
        "## 每个建仓日选出的方向",
        "",
        "每种度量各用自己的行业规模中性值与持有期收益的历史平均秩IC决定方向，默认买低，平均秩IC为正时改为买高。",
        "",
        *dir_sections,
        "## 主口径与已提交结果的核对",
        "",
        "本次重算的主口径度量和等权股票池，与`results/single_signal/`下已提交的结果比较：",
        "",
        to_markdown(repro, 6),
        "",
        "## ADR没有写到、由本次运行拍板的细节",
        "",
        "- 辅助一和辅助二取`esg_measures.parquet`的div_resid和div_fm，与主口径一样在每个月末的共同有效样本内对行业哑变量和"
        "对数流通市值回归取残差（factor_tests.neutralize）。辅助一本身已对每家机构的百分位去掉行业和规模影响，"
        "这里再中性化一次，是为了三种度量的处理一致。",
        "- 三种度量都按分歧的规则定方向：默认买低，平均秩IC为正时翻转；秩IC各用各的度量。",
        "- 共同有效样本按主口径定义（in_common），三种度量用同一批股票；共同有效样本里三种度量都没有缺失。",
        "- 主口径度量的两个组合也放进各自的族里一起校正，所以它们的RW_p值与`results/single_signal/`里三个单信号组合一族的"
        "不同；单独p值和t值相同。",
        "- 只做主口径成本下的Romano–Wolf校正；成本加倍只报均值和t值。",
        "",
    ]
    (MEASURE_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ---- 组合的风险指标（ADR 0008“组合的风险指标”一节） ----

RISK_DIR = OUT_DIR / "risk"
RISK_PCT = ["年化波动率", "下行波动率", "相对中证800跟踪误差", "相对对应股票池跟踪误差", "最大回撤", "最差一期收益"]


def measure_label(name: str) -> str:
    """风险表里的分歧度量一列：按评级分歧主口径选股的组合记为主口径，评分最高组、股票池和Ridge记为短横线。"""
    return "主口径" if name in PORTFOLIOS and PORTFOLIOS[name][0] == "dv_neu" else "—"


def risk_sources() -> list[tuple[str, pd.DataFrame, dict]]:
    """读已提交的逐期扣费后收益（主口径成本），返回[(来源, 表, {列名: (组合, 加权方式, 分歧度量, 对应股票池列)})]。

    等权的组合、股票池和Ridge取自results/single_signal/；按信号、市值、风险加权的取自weighting/；
    辅助一、辅助二的取自measures/。重复的等权列只取一次。
    """
    files = {"等权": OUT_DIR, "加权方式": WEIGHT_DIR, "分歧度量": MEASURE_DIR}
    out = []
    for src, d in files.items():
        path = d / "returns_by_period.csv"
        if not path.exists():
            raise FileNotFoundError(f"缺{path}，先运行对应的run_single_signal.py选项")
        t = pd.read_csv(path, parse_dates=["建仓日"])
        cols = {}
        for c in t.columns:
            if c in ("频率", "建仓日", "中证800全收益"):
                continue
            if src == "等权":
                pool_col = None if c == POOL else POOL
                cols[c] = (c, "等权", measure_label(c), pool_col)
            elif src == "加权方式":
                name, _, wn = c.partition("，")
                w = {v: key for key, v in WEIGHTING_NAMES.items()}[wn]
                if w == "equal":
                    continue
                is_pool = name in POOL_NAMES.values()
                pool_col = None if is_pool else f"{POOL_NAMES[POOL_FOR[w]]}，{WEIGHTING_NAMES[POOL_FOR[w]]}"
                cols[c] = (name, wn, measure_label(name), pool_col)
            else:
                name, _, m = c.partition("，")
                if c == POOL or m == "主口径":
                    continue
                cols[c] = (name, "等权", m, POOL)
        out.append((src, t, cols))
    return out


def main_risk():
    """各频率、各加权方式的各组合和股票池、分歧度量对照的组合和Ridge三类信息集的风险指标，写到RISK_DIR。"""
    RISK_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for src, t, cols in risk_sources():
        for freq, g in t.groupby("频率", sort=False):
            k = 12 // FREQS[freq][2]
            g = g.set_index("建仓日")
            for c, (name, wn, m, pool_col) in cols.items():
                net = g[c].dropna()
                if net.empty:   # Ridge没有年度
                    continue
                if len(net) != len(g):
                    raise ValueError(f"{src}{freq}{c}缺部分建仓日的收益")
                rows.append({"频率": freq, "来源": src, "组合": name, "加权方式": wn, "分歧度量": m,
                             "对应股票池": "—" if pool_col is None else pool_col.partition("，")[0], "期数": len(net),
                             **risk_metrics(net, g["中证800全收益"], None if pool_col is None else g[pool_col], k)})
    risk = pd.DataFrame(rows)
    order = {f: i for i, f in enumerate(FREQS)}
    risk = risk.sort_values("频率", key=lambda x: x.map(order), kind="stable").reset_index(drop=True)
    risk.to_csv(RISK_DIR / "risk.csv", index=False)
    write_risk_summary(risk)
    print(f"结果写到{RISK_DIR}")


def write_risk_summary(risk: pd.DataFrame):
    def view(t):
        t = t.copy()
        for c in RISK_PCT:
            t[c] = t[c] * 100
        t = t.drop(columns=["频率", "来源"]).astype(object).where(t.drop(columns=["频率", "来源"]).notna(), "—")
        return t.rename(columns={c: f"{c}(%)" for c in RISK_PCT})

    q = risk[risk["频率"] == "季度"].set_index(["组合", "加权方式", "分歧度量"])
    pools = [f"- {p}：年化波动率{100 * q.loc[(p, w, '—'), '年化波动率']:.2f}%，下行波动率{100 * q.loc[(p, w, '—'), '下行波动率']:.2f}%，"
             f"贝塔{q.loc[(p, w, '—'), '贝塔']:.2f}，相对中证800跟踪误差{100 * q.loc[(p, w, '—'), '相对中证800跟踪误差']:.2f}%，"
             f"最大回撤{100 * q.loc[(p, w, '—'), '最大回撤']:.2f}%，最差一季{100 * q.loc[(p, w, '—'), '最差一期收益']:.2f}%。"
             for p, w in [(POOL_NAMES[k], WEIGHTING_NAMES[k]) for k in POOL_NAMES]]
    ridge_freqs = [f for f in FREQS if risk.loc[risk["频率"] == f, "组合"].str.startswith("Ridge").any()]
    sections = []
    for freq in FREQS:
        t = risk[risk["频率"] == freq]
        sections += [f"### {freq}", "", f"每年{12 // FREQS[freq][2]}期，共{int(t['期数'].iloc[0])}期。", "",
                     to_markdown(view(t), 2), ""]
    lines = [
        "# 第二轮：组合的风险指标",
        "",
        "由`code/run_single_signal.py --risk`生成，规则见`docs/adr/0008-single-signal-portfolios-against-equal-weight-pool.md`"
        "的“组合的风险指标”一节。这是对已有组合的描述，不做检验。逐期收益取自`results/single_signal/`、`weighting/`和"
        "`measures/`下已提交的`returns_by_period.csv`，都是主口径成本下扣费后的收益。",
        "",
        "## 季度建仓的三种股票池",
        "",
        *pools,
        "",
        "## 各频率的风险指标",
        "",
        "年化波动率为逐期收益的样本标准差乘每年期数的平方根；下行波动率为各期收益中低于0的部分（高于0的记为0）的均方根，"
        "同样年化；贝塔为逐期收益对中证800全收益指数持有期收益回归的斜率；跟踪误差为逐期收益差的样本标准差，年化；"
        "最大回撤按建仓日净值计，起点为1；最差一期为逐期收益的最小值。“对应股票池”：等权组合、按信号加权的组合和Ridge"
        "对应等权股票池，按市值和按风险加权的组合对应同样加权的股票池，股票池自己记为短横线。",
        "",
        *sections,
        "## ADR没有写到、由本次运行拍板的细节",
        "",
        "- 只报主口径成本下的逐期收益；成本加倍的逐期收益没有保存，不报。",
        "- 回撤和收益都按建仓日的期末净值计，期内的回撤看不到，季度和年度的最大回撤因此偏小。",
        "- 分歧度量对照的组合也一并报告（来源为“分歧度量”），主口径度量的组合与等权来源相同，不重复列出。",
        f"- Ridge三类信息集来自实验四、六的重跑，有{'、'.join(ridge_freqs)}两种频率。" if len(ridge_freqs) == 2 else
        f"- Ridge三类信息集来自实验四、六的重跑，频率为{'、'.join(ridge_freqs)}。",
        "",
    ]
    (RISK_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    ENTRIES = {"--weighting": main_weighting, "--measures": main_measures, "--risk": main_risk}
    args = sys.argv[1:]
    if len(args) > 1 or (args and args[0] not in ENTRIES):
        sys.exit(f"用法：run_single_signal.py [{' | '.join(ENTRIES)}]，不带参数时运行等权的第二轮")
    (ENTRIES[args[0]] if args else main)()
