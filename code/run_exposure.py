"""选股组合的行业和风格暴露：超额收益中有多少来自行业配置、行业内选股、交易成本和基准近似误差，
组合在规模、价值等风格上偏向哪边，超额收益能否由基准收益、规模因子和价值因子解释。

做法在.scratch/midterm/issues/24-exposure-analysis.md中跑结果之前写定，只做这一组设定：
- 对象：主口径的9个选股组合，持仓取自results/backtest/{ew,ridge,xgb}_holdings.csv，样本外期47个月。
- 近似基准：拿不到中证800的成分权重，用当月全部历史成分（含金融、ST和停牌股）按流通市值加权近似。
  它与中证800全收益指数的差额，在分解里单列为基准近似误差。
- 每月：超额收益（扣费后收益减中证800全收益指数）= 行业配置 + 行业内选股 + 交易成本 + 基准近似误差。
  行业配置 = Σ（组合行业权重 − 基准行业权重）× 基准该行业收益；
  行业内选股 = Σ 组合行业权重 ×（组合该行业收益 − 基准该行业收益）；
  两项之和等于组合毛收益减近似基准收益。交易成本 = 扣费后收益 − 毛收益。
  行业为面板的industry列，即证监会分类，制造业细分到两位代码，其他行业用门类。
- 风格暴露：5个变量在当月全部历史成分中的排名百分位，组合按持仓权重、基准按流通市值加权平均，报告两者之差。
- 风格回归：超额收益 = a + c × 基准收益 + s × 规模因子 + h × 价值因子 + 残差，系数的t值为滞后3阶的
  Newey-West调整。规模因子是研究样本中对数流通市值最低30%减最高30%的等权下月收益，价值因子是BP最高30%
  减最低30%的等权下月收益。截距称风格回归截距，不称Alpha。
时点：权重、行业和风格变量都取调仓日当时的值，收益为调仓日到下一个调仓日。持仓的下月收益缺失时按0计，
与回测一致；重算的组合毛收益先与results/backtest/的结果核对，一致才往下算。

输出：results/exposure/下的CSV和summary.md。
运行：uv run python code/run_exposure.py（先运行build_panel.py和run_backtest.py）
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import PROCESSED, RAW, ROOT
from factor_tests import NW_LAGS, nw_mean_t
from run_backtest import MODELS
from run_backtest import OUT_DIR as BACKTEST_DIR
from run_factor_tests import to_markdown

OUT_DIR = ROOT / "results" / "exposure"
STYLES = {"ln_mcap": "规模", "bp": "价值", "mom_12_1": "12-1月动量", "vol_20d": "20日波动率", "turn_20d": "20日换手率"}
LEG = 0.3            # 风格因子多空两端各取的比例
TOP_SHOWN = 3        # 每个组合列出超配、低配最多的行业数
TOLERANCE = 1e-10    # 重算毛收益与回测结果允许的差异
# 证监会行业分类（2012年版）的门类名称；制造业的两位代码名称从原始行业文件读出
LETTER_NAMES = {"A": "农、林、牧、渔业", "B": "采矿业", "C": "制造业", "D": "电力、热力、燃气及水生产和供应业",
                "E": "建筑业", "F": "批发和零售业", "G": "交通运输、仓储和邮政业", "H": "住宿和餐饮业",
                "I": "信息传输、软件和信息技术服务业", "J": "金融业", "K": "房地产业", "L": "租赁和商务服务业",
                "M": "科学研究和技术服务业", "N": "水利、环境和公共设施管理业", "O": "居民服务、修理和其他服务业",
                "P": "教育", "Q": "卫生和社会工作", "R": "文化、体育和娱乐业", "S": "综合"}


# ---------- 每个调仓日的计算 ----------

def benchmark_weights(month: pd.DataFrame) -> pd.Series:
    """一个调仓日全部历史成分的流通市值权重，以code为索引，合计为1。流通市值缺失的股票不计入。"""
    cap = np.exp(month.set_index("code")["ln_mcap"]).dropna()
    return cap / cap.sum()


def industry_attribution(port: pd.Series, bench: pd.Series, industry: pd.Series, ret: pd.Series) -> dict:
    """一个调仓日的行业分解。port、bench是以code为索引、各自合计为1的权重；industry、ret以code为索引，
    覆盖两者的全部股票，ret缺失按0计。

    返回组合毛收益gross、近似基准收益approx、行业配置allocation、行业内选股selection、
    行业偏离度deviation（各行业权重差的绝对值之和的一半）和各行业的权重差active。
    组合没有持仓的行业，权重为0，组合行业收益不进入结果；基准没有权重的行业，基准行业收益取组合的行业收益。
    两种情况下都有：allocation + selection = gross − approx。
    """
    r = ret.fillna(0.0)
    ind_p, ind_b = industry.reindex(port.index), industry.reindex(bench.index)
    if ind_p.isna().any() or ind_b.isna().any():
        raise ValueError("有股票缺行业，无法做行业分解")
    rp_stock, rb_stock = port * r.reindex(port.index).fillna(0.0), bench * r.reindex(bench.index).fillna(0.0)
    wp, wb = port.groupby(ind_p).sum(), bench.groupby(ind_b).sum()
    rp, rb = rp_stock.groupby(ind_p).sum() / wp, rb_stock.groupby(ind_b).sum() / wb
    inds = wp.index.union(wb.index)
    wp, wb = wp.reindex(inds, fill_value=0.0), wb.reindex(inds, fill_value=0.0)
    rp = rp.reindex(inds).fillna(0.0)
    rb = rb.reindex(inds).fillna(rp)
    active = wp - wb
    return {"gross": float(rp_stock.sum()), "approx": float(rb_stock.sum()),
            "allocation": float((active * rb).sum()), "selection": float((wp * (rp - rb)).sum()),
            "deviation": float(active.abs().sum() / 2), "active": active}


def style_exposure(port: pd.Series, bench: pd.Series, pct: pd.DataFrame) -> pd.DataFrame:
    """组合和基准在各风格变量上的加权平均排名百分位，以变量名为索引，列为组合、基准和差。

    pct以code为索引。某只股票某个变量缺失时，这个变量上不计入它，其余股票的权重重新归一。
    """
    rows = {}
    for col in pct.columns:
        x = pct[col].dropna()
        p, b = port.reindex(x.index).dropna(), bench.reindex(x.index).dropna()
        rows[col] = {"组合": float((p * x[p.index]).sum() / p.sum()), "基准": float((b * x[b.index]).sum() / b.sum())}
    out = pd.DataFrame(rows).T
    out["差"] = out["组合"] - out["基准"]
    return out


def long_short(month: pd.DataFrame, col: str, leg: float = LEG, high_minus_low: bool = True) -> float:
    """一个调仓日按col排序，最高leg减最低leg的等权下月收益；high_minus_low为False时取最低减最高。

    两端各取floor(股票数 × leg)只，col或下月收益缺失的股票不参与。
    """
    g = month[[col, "ret_next"]].dropna().sort_values(col, kind="mergesort")
    n = int(np.floor(len(g) * leg))
    low, high = g["ret_next"].iloc[:n].mean(), g["ret_next"].iloc[-n:].mean()
    return float(high - low if high_minus_low else low - high)


def style_regression(y: pd.Series, x: pd.DataFrame, lags: int = NW_LAGS) -> dict:
    """y对x加截距的OLS，系数的t值为Newey-West调整。返回截距、各系数、对应t值和R²。"""
    res = sm.OLS(y.to_numpy(float), sm.add_constant(x.to_numpy(float))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    names = ["截距", *x.columns]
    out = {n: float(v) for n, v in zip(names, res.params)}
    out.update({f"{n}_t": float(v) for n, v in zip(names, res.tvalues)})
    out["R2"] = float(res.rsquared)
    return out


# ---------- 读数据 ----------

def industry_names() -> dict:
    """行业代码到名称：门类用LETTER_NAMES，制造业两位代码从原始行业文件里解析。"""
    names = {k: f"{k}{v}" for k, v in LETTER_NAMES.items()}
    for path in sorted((RAW / "baostock" / "industry").glob("*.csv")):
        text = pd.read_csv(path, dtype=str, usecols=["industry"], encoding="utf-8-sig")["industry"].dropna()
        m = text.str.extract(r"^(C\d{2})(.+)$").dropna()
        names.update(dict(zip(m[0], m[0] + m[1])))
    return names


def load_backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    """9个组合的持仓和月度收益，加上模型列，month_end为日期。"""
    hold, mon = [], []
    for model, prefix in MODELS.items():
        hold.append(pd.read_csv(BACKTEST_DIR / f"{prefix}_holdings.csv", dtype={"code": str}).assign(模型=model))
        mon.append(pd.read_csv(BACKTEST_DIR / f"{prefix}_monthly.csv").assign(模型=model))
    hold, mon = pd.concat(hold, ignore_index=True), pd.concat(mon, ignore_index=True)
    for df in (hold, mon):
        df["month_end"] = pd.to_datetime(df["month_end"])
    return hold, mon


# ---------- 主流程 ----------

def compute(panel: pd.DataFrame, bench_ret: pd.Series, hold: pd.DataFrame, mon: pd.DataFrame) -> dict:
    """逐月计算近似基准、风格因子、各组合的行业分解和风格暴露。"""
    months = sorted(mon["month_end"].unique())
    bench_rows, factor_rows, decomp_rows, active_rows, style_rows = [], [], [], [], []
    for m in months:
        cons = panel[panel["month_end"] == m]
        wb = benchmark_weights(cons)
        idx = cons.set_index("code")
        ind, ret = idx["industry"], idx["ret_next"]
        pct = idx[list(STYLES)].rank(pct=True)
        approx = float((wb * ret.reindex(wb.index).fillna(0.0)).sum())
        fin = float(wb[ind.reindex(wb.index) == "J"].sum())
        bench_rows.append({"month_end": m, "近似基准": approx, "中证800全收益": float(bench_ret[m]),
                           "金融业基准权重": fin, "成分股数": len(cons), "计入权重的股数": len(wb)})
        sample = cons[cons["sample"]]
        factor_rows.append({"month_end": m, "规模因子": long_short(sample, "ln_mcap", high_minus_low=False),
                            "价值因子": long_short(sample, "bp")})
        for (model, s), g in hold[hold["month_end"] == m].groupby(["模型", "信息集"], sort=False):
            port = g.set_index("code")["weight"]
            att = industry_attribution(port, wb, ind, ret)
            decomp_rows.append({"month_end": m, "模型": model, "信息集": s, "毛收益": att["gross"], "近似基准": approx,
                                "行业配置": att["allocation"], "行业内选股": att["selection"],
                                "行业偏离度": att["deviation"]})
            active_rows.append(att["active"].rename("权重差").rename_axis("行业").reset_index()
                               .assign(month_end=m, 模型=model, 信息集=s))
            st = style_exposure(port, wb, pct)
            style_rows.append(st.rename_axis("变量").reset_index().assign(month_end=m, 模型=model, 信息集=s))
    bench = pd.DataFrame(bench_rows).set_index("month_end")
    decomp = pd.DataFrame(decomp_rows).merge(mon[["month_end", "模型", "信息集", "gross", "cost", "net"]],
                                             on=["month_end", "模型", "信息集"], how="left", validate="1:1")
    gap = (decomp["毛收益"] - decomp["gross"]).abs().max()
    if not gap <= TOLERANCE:
        raise RuntimeError(f"重算的组合毛收益与回测结果不一致，最大差{gap:.2e}")
    decomp["中证800全收益"] = decomp["month_end"].map(bench["中证800全收益"])
    decomp["超额收益"] = decomp["net"] - decomp["中证800全收益"]
    decomp["交易成本"] = decomp["net"] - decomp["gross"]
    decomp["基准近似误差"] = decomp["近似基准"] - decomp["中证800全收益"]
    parts = decomp[["行业配置", "行业内选股", "交易成本", "基准近似误差"]].sum(axis=1)
    if not (parts - decomp["超额收益"]).abs().max() <= TOLERANCE:
        raise RuntimeError("超额收益分解不成立")
    return {"bench": bench, "factors": pd.DataFrame(factor_rows).set_index("month_end"), "decomp": decomp,
            "active": pd.concat(active_rows, ignore_index=True), "style": pd.concat(style_rows, ignore_index=True),
            "gross_gap": float(gap)}


def summarize(r: dict, names: dict) -> dict:
    """把逐月结果汇总成各组合一行的表。收益类以百分比表示。"""
    bench, factors, decomp = r["bench"], r["factors"], r["decomp"]
    diff = bench["近似基准"] - bench["中证800全收益"]
    bench_check = pd.DataFrame([{
        "月数": len(bench), "月度相关系数": bench["近似基准"].corr(bench["中证800全收益"]),
        "月均差(%)": diff.mean() * 100, "年化跟踪误差(%)": diff.std() * np.sqrt(12) * 100,
        "金融业基准权重均值(%)": bench["金融业基准权重"].mean() * 100,
        "计入权重的股数最少": int(bench["计入权重的股数"].min())}])

    rows = []
    for (model, s), g in decomp.groupby(["模型", "信息集"], sort=False):
        row = {"模型": model, "信息集": s, "行业偏离度(%)": g["行业偏离度"].mean() * 100}
        for col in ["超额收益", "行业配置", "行业内选股", "交易成本", "基准近似误差"]:
            row[f"{col}(%)"] = g[col].mean() * 100
        for col in ["行业配置", "行业内选股"]:
            row[f"{col}NW_t值"] = nw_mean_t(g[col])[1]
        rows.append(row)
    decomp_table = pd.DataFrame(rows)

    act = r["active"].groupby(["模型", "信息集", "行业"], sort=False)["权重差"].mean().reset_index()
    act["行业名称"] = act["行业"].map(names).fillna(act["行业"])
    top_rows = []
    for (model, s), g in act.groupby(["模型", "信息集"], sort=False):
        over, under = g.nlargest(TOP_SHOWN, "权重差"), g.nsmallest(TOP_SHOWN, "权重差")
        top_rows.append({"模型": model, "信息集": s,
                         "超配最多": "；".join(f"{x.行业名称}（{x.权重差 * 100:+.1f}）" for x in over.itertuples()),
                         "低配最多": "；".join(f"{x.行业名称}（{x.权重差 * 100:+.1f}）" for x in under.itertuples())})

    st = r["style"].groupby(["模型", "信息集", "变量"], sort=False)[["组合", "基准", "差"]].mean().reset_index()
    style_table = st.pivot_table(index=["模型", "信息集"], columns="变量", values="差", sort=False)[list(STYLES)]
    style_table = style_table.rename(columns=STYLES).reset_index()
    bench_style = st.groupby("变量")["基准"].mean().reindex(list(STYLES)).rename(index=STYLES)

    reg_rows = []
    x = factors.assign(基准收益=bench["中证800全收益"])[["基准收益", "规模因子", "价值因子"]]
    for (model, s), g in decomp.groupby(["模型", "信息集"], sort=False):
        y = g.set_index("month_end")["超额收益"].reindex(x.index)
        res = style_regression(y, x)
        reg_rows.append({"模型": model, "信息集": s, "截距(%)": res["截距"] * 100, "截距NW_t值": res["截距_t"],
                         "基准收益系数": res["基准收益"], "基准收益NW_t值": res["基准收益_t"],
                         "规模因子系数": res["规模因子"], "规模因子NW_t值": res["规模因子_t"],
                         "价值因子系数": res["价值因子"], "价值因子NW_t值": res["价值因子_t"], "R2": res["R2"]})
    factor_table = pd.DataFrame([{"因子": c, "月均收益(%)": nw_mean_t(factors[c])[0] * 100,
                                  "NW_t值": nw_mean_t(factors[c])[1]} for c in factors.columns])
    return {"bench_check": bench_check, "decomp": decomp_table, "top": pd.DataFrame(top_rows),
            "style": style_table, "bench_style": bench_style, "regression": pd.DataFrame(reg_rows),
            "factor_table": factor_table, "industry_active": act}


def write_summary(r: dict, t: dict) -> str:
    bc = t["bench_check"].iloc[0]
    d, reg, sty = t["decomp"], t["regression"], t["style"]
    n_months, n_ports = int(bc["月数"]), len(d)

    def rng(df, col, digits):
        return f"{df[col].min():.{digits}f}至{df[col].max():.{digits}f}"

    lines = [
        "# 选股组合的行业和风格暴露", "",
        f"本文件由`code/run_exposure.py`生成。对象是主口径的{n_ports}个选股组合，样本外期{n_months}个月。"
        "做法在`.scratch/midterm/issues/24-exposure-analysis.md`中先于结果写定，只做这一组设定。", "",
        "**解读边界。**行业分解和风格回归只说明超额收益与行业配置、规模和价值这几类差异的关联，不是因果分解。"
        f"风格回归的截距不等于独立Alpha，这里的{len(STYLES)}个风格变量也都是模型的输入，组合在它们上有偏向是选股规则的结果。", "",
        "## 近似基准的核对", "",
        f"拿不到中证800的成分权重，用当月全部历史成分按流通市值加权近似，流通市值由收盘价和由成交量除以换手率倒推的"
        f"流通股数算出。{n_months}个月里，近似基准与中证800全收益指数的月度收益相关系数为{bc['月度相关系数']:.4f}，"
        f"月均差为{bc['月均差(%)']:.3f}%，年化跟踪误差为{bc['年化跟踪误差(%)']:.2f}%。这一差额在下面的分解里单列为"
        f"基准近似误差。金融业在近似基准中的权重月均为{bc['金融业基准权重均值(%)']:.1f}%，研究样本剔除了金融业，"
        "选股组合在金融业的权重为0。", "",
        to_markdown(t["bench_check"], 4), "",
        "## 行业暴露和超额收益分解", "",
        "每月：超额收益 = 行业配置 + 行业内选股 + 交易成本 + 基准近似误差，下表为各项的月均值（%），"
        f"逐月精确成立。重算的组合毛收益与`results/backtest/`的最大差为{r['gross_gap']:.1e}。行业偏离度是组合与近似基准"
        "各行业权重差的绝对值之和的一半，可理解为要调整多少比例的组合，行业分布才与基准相同。", "",
        f"{n_ports}个组合的行业偏离度月均为{rng(d, '行业偏离度(%)', 1)}%；行业配置月均为{rng(d, '行业配置(%)', 3)}%，"
        f"NW t值为{rng(d, '行业配置NW_t值', 2)}；行业内选股月均为{rng(d, '行业内选股(%)', 3)}%，"
        f"NW t值为{rng(d, '行业内选股NW_t值', 2)}。", "",
        to_markdown(d, 3), "",
        "各组合月均超配和低配最多的行业，括号内为月均权重差（百分点）：", "",
        to_markdown(t["top"]), "",
        "## 风格暴露", "",
        "每月把各变量在全部历史成分中换成排名百分位，组合按持仓权重、近似基准按流通市值加权平均，下表为两者之差的"
        "月均值，正值表示组合偏向该变量取值高的股票。规模指对数流通市值，价值指账面市值比BP。近似基准在各变量上的"
        "平均排名百分位为："
        + "、".join(f"{k}{v:.3f}" for k, v in t["bench_style"].items()) + "。", "",
        to_markdown(sty, 3), "",
        "## 风格回归", "",
        f"每个组合用{n_months}个月做一次OLS：超额收益 = 截距 + 基准收益系数 × 中证800全收益指数收益 + "
        "规模因子系数 × 规模因子收益 + 价值因子系数 × 价值因子收益 + 残差。规模因子为研究样本中对数流通市值最低"
        f"{LEG:.0%}减最高{LEG:.0%}的等权下月收益，价值因子为BP最高{LEG:.0%}减最低{LEG:.0%}的等权下月收益。t值为滞后"
        f"{NW_LAGS}阶的Newey-West调整。截距为月度百分比。", "",
        f"截距在{rng(reg, '截距(%)', 3)}%之间，NW t值为{rng(reg, '截距NW_t值', 2)}；规模因子系数为"
        f"{rng(reg, '规模因子系数', 2)}，NW t值为{rng(reg, '规模因子NW_t值', 2)}；价值因子系数为"
        f"{rng(reg, '价值因子系数', 2)}，NW t值为{rng(reg, '价值因子NW_t值', 2)}；R²为{rng(reg, 'R2', 2)}。", "",
        to_markdown(reg, 3), "",
        "两个风格因子本身在样本外期的表现：", "",
        to_markdown(t["factor_table"], 3), "",
        "## 需要说明的局限", "",
        "- 近似基准不是中证800的真实权重，按流通市值加权，与中证800的实际加权方式不同；限售股解禁时流通市值会"
        "跳升（见`docs/research-limitations.md`）。近似误差单列，不影响分解是否成立，但行业配置和行业内选股的大小"
        "依赖近似基准的行业权重。",
        f"- 行业分解和风格回归都只有{n_months}个月，t值的功效有限。",
        "- 风格回归只放了基准收益、规模和价值，换手率、动量等其他风格没有放进回归；截距不能理解为扣除了全部风格后的收益。",
    ]
    return "\n".join(lines) + "\n"


def main():
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    bench_ret = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    hold, mon = load_backtest()
    r = compute(panel, bench_ret, hold, mon)
    t = summarize(r, industry_names())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r["bench"].to_csv(OUT_DIR / "benchmark_check_monthly.csv")
    r["factors"].to_csv(OUT_DIR / "style_factors_monthly.csv")
    r["decomp"].to_csv(OUT_DIR / "decomposition_monthly.csv", index=False)
    for name in ["bench_check", "decomp", "top", "style", "regression", "factor_table", "industry_active"]:
        t[name].to_csv(OUT_DIR / f"{name}.csv", index=False)
    t["bench_style"].rename("基准平均排名百分位").to_csv(OUT_DIR / "bench_style.csv")
    text = write_summary(r, t)
    (OUT_DIR / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
