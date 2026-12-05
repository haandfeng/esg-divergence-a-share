"""看过结果后加做：在本文数据上复现崔誉洪（2024）的方案，规则见docs/adr/0020-replicate-cui-2024.md。

1. 股票池：第二轮的共同有效样本（run_single_signal.load_common），2019年1月至2025年12月，买入时剔除月末涨停。
2. 因子：ESG分歧候选36个（6个截面、六家各5个时序），传统因子候选16个；每月缩尾、标准化、行业规模中性化、
   再标准化（cui.preprocess）。
3. 筛选：按|IR|和相关性贪心选入，ESG分歧因子选5个（相关系数上限0.8），多因子模型选10个（上限0.7）。
   全样本筛选用2019年1月至2025年12月全部月份的秩IC；只用过去数据时，每个月末只用此前各月的秩IC。
4. 组合：每月取得分前100只等权，评估2021年1月至2025年12月；成本同ADR 0007，另报成本加倍。
5. 随机森林：每3个月用此前12个月训练，与含ESG模型的前100只取交集。
6. 统计：相对等权股票池的月均收益差，NW滞后3阶，只用过去数据的五个组合一族做Romano–Wolf校正；三组配对比较。

输出：results/cui_replication/下的CSV和summary.md
运行：uv run python code/run_cui_replication.py（先运行build_panel.py、build_ratings.py和fetch_dividends.py）
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import run_single_signal as ss
from agency_pct import agency_percentiles
from backtest import RF_ANNUAL, performance
from common import PROCESSED, RAW, ROOT
from cui import (CS_FACTORS, RF_GRID, TS_KINDS, composite, cross_sectional_factors, cv_precision, daily_factors,
                 dividend_yield, greedy_select, ir_table, monthly_rank_ic, preprocess, report_yoy, rf_model,
                 time_series_factors, top_n, yoy_asof)
from esg_signals import romano_wolf
from factor_tests import nw_mean_t
from run_factor_tests import to_markdown
from single_signal import pool_weights

OUT_DIR = ROOT / "results" / "cui_replication"
EVAL_FROM, LAST = pd.Period("2021-01", "M"), pd.Period("2025-12", "M")
TOP = 100
N_ESG, MAX_CORR_ESG = 5, 0.8
N_MULTI, MAX_CORR_MULTI = 10, 0.7
ESG_MIN = 3                 # ESG合成因子至少要有3个成分有值
HIS_IR_ESG, HIS_IR_TRAD = 0.4, 0.3   # 他的IR阈值，只用来列出哪些因子超过，不用于筛选
RF_TRAIN, RF_STEP = 12, 3   # 随机森林用此前12个月训练，每3个月重训
NW_LAGS = 3
RW_REPS, RW_SEED = 10000, 0
AGENCIES = ["hz", "wind", "sd", "ml", "bbg", "ftse"]
ESG_CANDIDATES = CS_FACTORS + [f"{a}_{k}" for a in AGENCIES for k in TS_KINDS]
# 传统因子：他的因子名 → 面板里的列名或本脚本算出的列名
TRAD = {"liq_turn_avg": "turn_20d", "liq_turn_std": "liq_turn_std", "liq_vstd": "liq_vstd",
        "corr_price_turn": "corr_price_turn", "corr_ret_turn": "corr_ret_turn", "vol_highlow_std": "vol_highlow_std",
        "candle_up_shadow": "candle_up_shadow", "candle_down_shadow": "candle_down_shadow",
        "mmt_normal_M": "rev_1m", "mmt_normal_A": "mom_12_1", "mmt_avg_M": "mmt_avg_M", "ep_mrq": "ep",
        "dp_ttm": "dp_ttm", "npr_yoy_mrq": "npr_yoy_mrq", "roe_yoy_mrq": "roe_yoy_mrq", "op_yoy_mrq": "np_growth"}
TRAD_CANDIDATES = list(TRAD)
PORTS = ["ESG分歧合成因子", "ESG表现因子", "不含ESG模型", "含ESG模型", "随机森林筛选"]
VERSIONS = {"oos": "只用过去数据", "full": "全样本筛选"}


# ---------- 数据 ----------

def build_dataset() -> pd.DataFrame:
    base = ss.load_common()
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet",
                            columns=["month_end", "code", "turn_20d", "rev_1m", "mom_12_1", "ep", "np_growth"])
    df = base.merge(panel, on=["month_end", "code"], how="left", validate="1:1")
    months = pd.DatetimeIndex(sorted(df["month_end"].unique()))

    print("ESG分歧因子", flush=True)
    pit = pd.read_parquet(PROCESSED / "ratings_pit.parquet")
    pit = pit[pit["variant"] == "main"]
    pct = agency_percentiles(pit, df[["month_end", "code"]])
    pct = pct.assign(score=pct["pct"] * 100)
    if set(pct["agency"]) != set(AGENCIES):
        raise ValueError(f"机构与预期不同：{sorted(set(pct['agency']))}")
    cs = cross_sectional_factors(pct)
    chk = df[["month_end", "code", "esg_level"]].merge(cs, on=["month_end", "code"], validate="1:1")
    if len(chk) != len(df) or (chk["esg_level"] * 100 - chk["esg_mean"]).abs().max() > 1e-9:
        raise ValueError("esg_mean与主口径ESG评分水平不一致")
    ts = time_series_factors(pct, months)
    df = df.merge(cs, on=["month_end", "code"], how="left").merge(ts, on=["month_end", "code"], how="left")

    print("量价因子", flush=True)
    codes = sorted(df["code"].unique())
    daily = pd.read_parquet(PROCESSED / "daily.parquet", filters=[("code", "in", codes)])
    calendar = pd.DatetimeIndex(sorted(pd.read_parquet(PROCESSED / "monthly_panel.parquet",
                                                       columns=["month_end"])["month_end"].unique()))
    parts = [daily_factors(g, calendar).assign(code=c).reset_index() for c, g in daily.groupby("code", sort=False)]
    df = df.merge(pd.concat(parts, ignore_index=True), on=["month_end", "code"], how="left")

    print("股息率和财报同比", flush=True)
    closes = daily[["date", "code", "close"]].sort_values("date")
    closes = pd.concat([g.set_index("date")["close"].reindex(calendar, method="ffill").rename("close")
                        .rename_axis("month_end").reset_index().assign(code=c)
                        for c, g in closes.groupby("code", sort=False)], ignore_index=True)
    closes = df[["month_end", "code"]].merge(closes, on=["month_end", "code"], how="left")
    files = sorted((RAW / "baostock" / "dividends").glob("*.parquet"))
    missing = set(codes) - {f.stem for f in files}
    if missing:
        raise ValueError(f"有{len(missing)}只股票还没有分红数据，先运行fetch_dividends.py")
    divs = pd.concat([pd.read_parquet(f) for f in files if f.stem in set(codes)], ignore_index=True)
    df = df.merge(dividend_yield(divs, closes), on=["month_end", "code"], how="left")
    profit = pd.concat([pd.read_parquet(RAW / "baostock" / "financials" / "profit" / f"{c}.parquet") for c in codes
                        if (RAW / "baostock" / "financials" / "profit" / f"{c}.parquet").exists()],
                       ignore_index=True)
    df = df.merge(yoy_asof(df[["month_end", "code"]], report_yoy(profit)), on=["month_end", "code"], how="left")

    raw_cols = ESG_CANDIDATES + list(dict.fromkeys(TRAD.values()))
    coverage = df[raw_cols].notna().mean().rename("有值比例")
    print("预处理", flush=True)
    out = df[["month_end", "code", "can_buy", "industry", "ln_mcap", "ret_next"]].copy()
    for c in ESG_CANDIDATES:
        out[c] = preprocess(df, c)
    for name, col in TRAD.items():
        out[name] = preprocess(df, col)
    out.attrs["coverage"] = coverage
    return out


# ---------- 筛选 ----------

def corr_cube(df: pd.DataFrame, cols: list[str]) -> dict:
    """{月末: 当月截面相关矩阵}。"""
    return {m: g[cols].corr() for m, g in df.groupby("month_end")}


def select(ic: pd.DataFrame, cube: dict, months) -> dict:
    """用这些月份的秩IC和平均相关矩阵做一次筛选，返回各模型的因子和方向。"""
    stats = ir_table(ic.loc[months])
    # 各月相关矩阵忽略缺失后平均；两个因子从没同时有值的视为不相关
    stack = np.stack([cube[m].to_numpy() for m in months])
    with np.errstate(invalid="ignore"):
        corr = pd.DataFrame(np.nanmean(stack, axis=0), index=cube[months[0]].index,
                            columns=cube[months[0]].columns).fillna(0.0)
    signs = np.sign(stats["IC均值"]).replace(0, 1)
    esg = greedy_select(stats.loc[ESG_CANDIDATES, "IR"], corr, N_ESG, MAX_CORR_ESG)
    trad = greedy_select(stats.loc[TRAD_CANDIDATES, "IR"], corr, N_MULTI, MAX_CORR_MULTI)
    multi = greedy_select(stats.loc[TRAD_CANDIDATES + esg, "IR"], corr, N_MULTI, MAX_CORR_MULTI)
    return {"esg": esg, "trad": trad, "multi": multi, "signs": signs, "stats": stats}


def scores_for(df: pd.DataFrame, sel: dict) -> pd.DataFrame:
    s = sel["signs"]
    return pd.DataFrame({"ESG分歧合成因子": composite(df, sel["esg"], s, min_count=ESG_MIN),
                         "ESG表现因子": df["esg_mean"] * s["esg_mean"],
                         "不含ESG模型": composite(df, sel["trad"], s),
                         "含ESG模型": composite(df, sel["multi"], s)}, index=df.index)


def all_scores(df: pd.DataFrame, ic: pd.DataFrame, cube: dict, version: str) -> tuple[pd.DataFrame, dict]:
    """每个月末四个组合的得分。全样本筛选用一次筛选；只用过去数据时每月重选，用此前各月的秩IC。"""
    ic_months = ic.index[ic.notna().any(axis=1)]
    period = df["month_end"].dt.to_period("M")
    eval_months = sorted(df.loc[(period >= EVAL_FROM) & (period <= LAST), "month_end"].unique())
    if version == "full":
        sel = select(ic, cube, ic_months)
        sels = {m: sel for m in eval_months}
    else:
        sels = {m: select(ic, cube, [x for x in ic_months if x < m]) for m in eval_months}
    parts = []
    for m in eval_months:
        g = df[df["month_end"] == m]
        parts.append(pd.concat([g[["month_end", "code", "can_buy", "ret_next"]], scores_for(g, sels[m])], axis=1))
    return pd.concat(parts), sels


# ---------- 随机森林 ----------

def rf_signals(df: pd.DataFrame, sels: dict, version: str,
               train_months: int | None = RF_TRAIN) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每个月末随机森林预测“下月高于平均”的股票。返回(month_end, code, rf)和每个训练窗口的参数表。

    train_months为训练用的此前月数，None表示此前全部月份（ADR 0022）。
    """
    months = sorted(sels)
    all_months = sorted(df["month_end"].unique())
    starts = months[::RF_STEP]
    lab = df.assign(y=(df["ret_next"] > df.groupby("month_end")["ret_next"].transform("mean")).astype(int))
    windows = []
    for t in starts:
        feats = sels[t]["multi"]
        prior = [m for m in all_months if m < t]
        prior = prior[-train_months:] if train_months else prior
        train = lab[lab["month_end"].isin(prior) & lab["ret_next"].notna()]
        X = train[feats].mul(sels[t]["signs"][feats], axis=1).fillna(0.0).to_numpy()
        grid = [{**p, "max_features": min(p["max_features"], len(feats) - 1)} for p in RF_GRID]
        grid = [dict(k) for k in {tuple(sorted(p.items())) for p in grid}]
        grid.sort(key=lambda p: (p["max_depth"], p["ccp_alpha"], p["max_features"]))
        prec = [cv_precision(X, train["y"].to_numpy(), train["month_end"].to_numpy(), p) for p in grid]
        windows.append({"t": t, "feats": feats, "X": X, "y": train["y"].to_numpy(), "grid": grid, "prec": prec})
        print(f"  随机森林{VERSIONS[version]} {t:%Y-%m}，训练{len(prior)}个月{len(train)}行", flush=True)
    if version == "full":
        # 照他的做法：选全部窗口平均精确率最高的一组参数，所有窗口统一使用
        keys = [tuple(sorted(p.items())) for p in windows[0]["grid"]]
        mean_prec = {k: np.mean([w["prec"][[tuple(sorted(p.items())) for p in w["grid"]].index(k)]
                                 for w in windows]) for k in keys}
        best_all = dict(max(keys, key=lambda k: mean_prec[k]))
    rows, params = [], []
    for i, w in enumerate(windows):
        best = best_all if version == "full" else w["grid"][int(np.argmax(w["prec"]))]
        model = rf_model(best).fit(w["X"], w["y"])
        pred_months = months[i * RF_STEP:(i + 1) * RF_STEP]
        for m in pred_months:
            g = df[df["month_end"] == m]
            Xp = g[w["feats"]].mul(sels[w["t"]]["signs"][w["feats"]], axis=1).fillna(0.0).to_numpy()
            rows.append(pd.DataFrame({"month_end": m, "code": g["code"].to_numpy(), "rf": model.predict(Xp)}))
        params.append({"训练窗口起点": f"{w['t']:%Y-%m}", **best,
                       "窗口内平均精确率": w["prec"][w["grid"].index(best)] if best in w["grid"] else np.nan})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(params)


def rf_weights(scores: pd.DataFrame, rf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    top = top_n(scores, "含ESG模型", TOP)
    both = top.merge(rf, on=["month_end", "code"], how="left")
    keep = both[both["rf"] == 1]
    empty = sorted(set(top["month_end"]) - set(keep["month_end"]))
    keep = pd.concat([keep, both[both["month_end"].isin(empty)]])
    w = keep.assign(weight=1 / keep.groupby("month_end")["code"].transform("size"))[["month_end", "code", "weight"]]
    counts = keep.groupby("month_end").size().rename("持股只数").reset_index()
    counts["交集为空"] = counts["month_end"].isin(empty)
    return w, counts


# ---------- 回测和统计 ----------

def his_metrics(port: pd.DataFrame, benches: dict) -> dict:
    net = port.set_index("month_end")["net"]
    p = performance(port, benches["中证800价格指数"])
    row = {"月数": len(net), "总收益": float((1 + net).prod() - 1), "年化收益": p["年化收益"],
           "年化波动率": p["年化波动率"], "最大回撤": p["最大回撤"], "夏普比率": p["夏普比率"],
           "月均单边换手率": p["月均单边换手率"]}
    for name, b in benches.items():
        row[f"相对{name}年化超额"] = performance(port, b)["年化超额收益"]
    return row


def diff_test(a: pd.Series, b: pd.Series) -> dict:
    d = a - b.reindex(a.index)
    mean, t = nw_mean_t(d, lags=NW_LAGS)
    return {"月数": len(d), "月均收益差": mean, "为正月数": int((d > 0).sum()), "NW_t值": t,
            "单独p值": float(2 * norm.sf(abs(t)))}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    coverage = df.attrs["coverage"]
    cands = ESG_CANDIDATES + TRAD_CANDIDATES
    print("秩IC和相关矩阵", flush=True)
    ic = monthly_rank_ic(df, cands)
    cube = corr_cube(df, cands)

    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")
    sample = df.assign(ret_h=df["ret_next"])
    period = sample["month_end"].dt.to_period("M")
    evals = sample[(period >= EVAL_FROM) & (period <= LAST)]
    if evals["ret_h"].isna().any():
        raise ValueError("评估期有股票缺下月收益")
    pool = ss.run_weights(pool_weights(evals), evals)["port"]
    pool_net = pool.set_index("month_end")["net"]
    benches = {"中证800价格指数": bench_m["bench_price_ret_next"], "中证800全收益指数": bench_m["bench_ret_next"],
               "等权股票池": pool_net}

    perf, perf2x, diffs, pairs, chosen, rf_params, rf_counts, nets_all = [], [], [], [], [], [], [], {}
    perf.append({"筛选": "—", "组合": "等权股票池", **his_metrics(pool, benches)})
    for v, vname in VERSIONS.items():
        print(f"筛选：{vname}", flush=True)
        scores, sels = all_scores(df, ic, cube, v)
        rf, params = rf_signals(df, sels, v)
        rw, counts = rf_weights(scores, rf)
        rf_params.append(params.assign(筛选=vname))
        rf_counts.append(counts.assign(筛选=vname))
        weights = {p: top_n(scores, p, TOP) for p in PORTS[:4]}
        weights["随机森林筛选"] = rw
        nets = {}
        for p, w in weights.items():
            run = ss.run_weights(w, evals)
            if not run["port"]["month_end"].reset_index(drop=True).equals(pool["month_end"].reset_index(drop=True)):
                raise ValueError(f"{vname}{p}的调仓月与股票池不一致")
            nets[p] = run["port"].set_index("month_end")["net"]
            perf.append({"筛选": vname, "组合": p, **his_metrics(run["port"], benches)})
            run2 = ss.run_weights(w, evals, cost_mult=2.0)
            pool2 = ss.run_weights(pool_weights(evals), evals, cost_mult=2.0)["port"].set_index("month_end")["net"]
            perf2x.append({"筛选": vname, "组合": p,
                           **his_metrics(run2["port"], {**benches, "等权股票池": pool2})})
            diffs.append({"筛选": vname, "组合": p, **diff_test(nets[p], pool_net)})
        nets_all[v] = nets
        for a, b in [("含ESG模型", "不含ESG模型"), ("ESG分歧合成因子", "ESG表现因子"), ("随机森林筛选", "含ESG模型")]:
            pairs.append({"筛选": vname, "比较": f"{a}减{b}", **diff_test(nets[a], nets[b])})
        for m, s in sels.items():
            if v == "full" and m != min(sels):
                continue
            chosen.append({"筛选": vname, "月末": f"{m:%Y-%m}", "ESG分歧合成因子": "、".join(s["esg"]),
                           "不含ESG模型": "、".join(s["trad"]), "含ESG模型": "、".join(s["multi"])})
    diffs = pd.DataFrame(diffs)
    oos = diffs["筛选"] == VERSIONS["oos"]
    rwp = romano_wolf(pd.DataFrame(nets_all["oos"]).sub(pool_net, axis=0), lags=NW_LAGS, reps=RW_REPS,
                      seed=RW_SEED).set_index("序列")["RW_p值"]
    diffs["RW_p值"] = np.where(oos, diffs["组合"].map(rwp), np.nan)

    full_stats = ir_table(ic[ic.notna().any(axis=1)]).loc[cands]
    full_stats["类别"] = ["ESG分歧" if c in ESG_CANDIDATES else "传统" for c in cands]
    full_stats["他的阈值"] = np.where(full_stats["类别"] == "ESG分歧", HIS_IR_ESG, HIS_IR_TRAD)
    full_stats["超过他的阈值"] = full_stats["IR"].abs() > full_stats["他的阈值"]
    full_stats = full_stats.rename_axis("因子").reset_index()
    tables = {"performance.csv": pd.DataFrame(perf), "performance_cost2x.csv": pd.DataFrame(perf2x),
              "vs_pool.csv": diffs, "pairs.csv": pd.DataFrame(pairs), "selected_factors.csv": pd.DataFrame(chosen),
              "factor_ir_full.csv": full_stats, "rf_params.csv": pd.concat(rf_params, ignore_index=True),
              "rf_counts.csv": pd.concat(rf_counts, ignore_index=True),
              "coverage.csv": coverage.rename_axis("列").reset_index()}
    for f, t in tables.items():
        t.to_csv(OUT_DIR / f, index=False)
    pd.DataFrame({f"{VERSIONS[v]}_{p}": n for v, ns in nets_all.items() for p, n in ns.items()}).assign(
        等权股票池=pool_net).to_csv(OUT_DIR / "monthly_net.csv")
    write_summary(df, tables)
    print(f"结果写到{OUT_DIR}")


def pct_cols(t: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    t = t.copy()
    for c in cols:
        t[c] = t[c] * 100
    return t.rename(columns={c: f"{c}(%)" for c in cols})


def verdict(pairs: pd.DataFrame) -> str:
    r = pairs[(pairs["筛选"] == VERSIONS["oos"]) & (pairs["比较"] == "含ESG模型减不含ESG模型")].iloc[0]
    nums = f"（月均{r['月均收益差'] * 100:.3f}个百分点，t值{r['NW_t值']:.2f}，p值{r['单独p值']:.3f}）"
    if r["单独p值"] <= 0.05 and r["月均收益差"] > 0:
        return f"补充分析显示，按崔誉洪（2024）的方案，加入ESG分歧因子后多因子组合的收益显著提高{nums}。"
    if r["单独p值"] <= 0.05:
        return (f"补充分析没有发现，按崔誉洪（2024）的方案，加入ESG分歧因子后多因子组合的收益显著提高；"
                f"相反，加入后收益显著降低{nums}。")
    return f"补充分析没有发现，按崔誉洪（2024）的方案，加入ESG分歧因子后多因子组合的收益显著提高{nums}。"


def write_summary(df: pd.DataFrame, t: dict):
    pc = ["总收益", "年化收益", "年化波动率", "最大回撤", "月均单边换手率", "相对中证800价格指数年化超额",
          "相对中证800全收益指数年化超额", "相对等权股票池年化超额"]
    perf = pct_cols(t["performance.csv"], pc)
    perf2 = pct_cols(t["performance_cost2x.csv"], pc)
    dv = pct_cols(t["vs_pool.csv"], ["月均收益差"])
    pr = pct_cols(t["pairs.csv"], ["月均收益差"])
    ir = t["factor_ir_full.csv"]
    rfc = t["rf_counts.csv"]
    rfc_s = rfc.groupby("筛选").agg(月数=("持股只数", "size"), 最少=("持股只数", "min"), 平均=("持股只数", "mean"),
                                   最多=("持股只数", "max"), 交集为空的月数=("交集为空", "sum")).reset_index()
    months = df["month_end"].dt.to_period("M")
    lines = [
        "# 在本文数据上复现崔誉洪（2024）的方案",
        "",
        "由`code/run_cui_replication.py`生成，做法见`docs/adr/0020-replicate-cui-2024.md`。这是看过结果后加做的，"
        "结论写成“补充分析显示”，以只用过去数据的版本为准；全样本筛选是照他的做法用整个样本期挑因子，属于前视对照。",
        "",
        f"股票池为共同有效样本，{months.min()}至{months.max()}共{months.nunique()}个月末、{len(df)}个股票月份；"
        f"组合评估{EVAL_FROM}至{LAST}，每月取前{TOP}只等权，扣费后。",
        "",
        "## 判断",
        "",
        f"- {verdict(t['pairs.csv'])}",
        "",
        "## 他的五项指标和相对三个基准的超额",
        "",
        f"夏普比率的无风险利率{RF_ANNUAL:.1%}；最大回撤按月末净值。",
        "",
        to_markdown(perf, 2),
        "",
        "## 相对等权股票池的月均收益差",
        "",
        f"NW滞后{NW_LAGS}阶；只用过去数据的五个组合一族做Romano–Wolf校正，全样本筛选不做校正。",
        "",
        to_markdown(dv, 3),
        "",
        "## 配对比较",
        "",
        "对应他的表3-21（含ESG减不含ESG）、表3-17与表3-18（合成因子减表现因子）、表4-6（随机森林减含ESG模型）。",
        "",
        to_markdown(pr, 3),
        "",
        "## 成本加倍",
        "",
        to_markdown(perf2, 2),
        "",
        "## 选入的因子",
        "",
        "全样本筛选只有一组；只用过去数据每月重选，下表列出各月的结果。",
        "",
        to_markdown(t["selected_factors.csv"], 2),
        "",
        "## 全样本的月度秩IC和IR",
        "",
        f"IR为月度秩IC均值除以标准差。他的阈值（ESG分歧{HIS_IR_ESG}、传统{HIS_IR_TRAD}）基于交易日IC，与月度IR不在同一尺度，"
        "这里只列出是否超过。",
        "",
        to_markdown(ir, 4),
        "",
        "## 随机森林",
        "",
        to_markdown(rfc_s, 1),
        "",
        to_markdown(t["rf_params.csv"].assign(ccp_alpha=t["rf_params.csv"]["ccp_alpha"].map("{:.0e}".format)), 4),
        "",
        "## 原始因子的有值比例",
        "",
        to_markdown(t["coverage.csv"], 3),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
