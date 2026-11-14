"""生成第5章的表格正文，写到results/chapter5_stats/chapter_tables.md，供贴进第5章_初稿.md。

数据含义：全部取自results/backtest/、results/robustness/、results/exposure/和results/shap/下已有的CSV，
不重跑实验。每张表的数字按固定位数四舍五入：收益、波动率、回撤、换手率、权重以百分比表示，保留两位；
夏普比率、信息比率、t值保留两位；秩IC均值、IC为正占比保留三位；增量检验的月均收益差保留三位；
行业分解的月均收益保留三位、行业偏离度保留一位，风格暴露保留三位，风格回归的截距保留三位、系数和R²保留两位；
SHAP值保留五位，SHAP占比保留一位，评级分歧排名与SHAP的秩相关保留三位。
运行：uv run python results/chapter5_stats/make_chapter5_tables.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BT = ROOT / "results" / "backtest"
RB = ROOT / "results" / "robustness"
SH = ROOT / "results" / "shap"
EX = ROOT / "results" / "exposure"
MODELS = {"等权打分": "ew", "Ridge": "ridge", "XGBoost": "xgb"}
SETS = ["基准信息集", "评分信息集", "分歧信息集"]
SPECS = ["主口径", "四家口径", "5月起用", "成本加倍"]


def load_backtest() -> dict:
    """各模型各信息集的结果，合并成带模型列的表。"""
    out = {}
    for key in ["metrics", "ic", "quintiles", "unsellable", "incremental", "monthly", "holdings"]:
        parts = [pd.read_csv(BT / f"{p}_{key}.csv").assign(模型=m) for m, p in MODELS.items()]
        out[key] = pd.concat(parts, ignore_index=True)
    return out


def md(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def f(x, d):
    return f"{x:.{d}f}"


def table_ic_quintile(bt: dict, summary_ic: pd.DataFrame, summary_q: pd.DataFrame) -> str:
    rows = []
    for m in MODELS:
        for s in SETS:
            i = summary_ic[(summary_ic["模型"] == m) & (summary_ic["信息集"] == s)].iloc[0]
            q = summary_q[(summary_q["模型"] == m) & (summary_q["信息集"] == s)].iloc[0]
            rows.append([m, s, f(i["IC均值"], 3), f(i["NW_t值"], 2), f(i["IC为正占比"], 3),
                         f(q["高减低(%)"], 2), f(q["高减低NW_t值"], 2)])
    return md(["模型", "信息集", "秩IC均值", "秩IC的NW t值", "秩IC为正占比", "五分组高减低月均收益(%)", "高减低NW t值"], rows)


def table_metrics(m: pd.DataFrame) -> str:
    rows = []
    for model in MODELS:
        for s in SETS:
            r = m[(m["模型"] == model) & (m["信息集"] == s)].iloc[0]
            rows.append([model, s, f(r["年化收益"] * 100, 2), f(r["年化波动率"] * 100, 2), f(r["夏普比率"], 2),
                         f(r["最大回撤"] * 100, 2), f(r["年化超额收益"] * 100, 2), f(r["信息比率"], 2),
                         f(r["月均单边换手率"] * 100, 2)])
    return md(["模型", "信息集", "年化收益(%)", "年化波动率(%)", "夏普比率", "最大回撤(%)", "年化超额收益(%)",
               "信息比率", "月均单边换手率(%)"], rows)


def table_incremental(inc: pd.DataFrame) -> str:
    rows = [[r["模型"], r["比较"], f(r["月均收益差"] * 100, 3), f(r["NW_t值"], 2)] for _, r in inc.iterrows()]
    return md(["模型", "比较", "月均收益差(%)", "NW t值"], rows)


def stuck_totals(un: pd.DataFrame) -> pd.DataFrame:
    """每个调仓日的卖不出明细汇总成各模型、信息集的全期合计，口径同run_backtest.py的unsellable_table。"""
    rows = []
    for (model, s), g in un.groupby(["模型", "信息集"], sort=False):
        rows.append({"模型": model, "信息集": s, "应卖出次数": int(g["n_sell"].sum()),
                     "停牌卖不出": int(g["n_suspended"].sum()), "跌停卖不出": int(g["n_limit_down"].sum()),
                     "月均": g["stuck_weight"].mean() * 100, "最高": g["stuck_weight"].max() * 100,
                     "占比": g["stuck_weight"].sum() / g["sell_weight"].sum() * 100})
    return pd.DataFrame(rows)


def table_stuck(un: pd.DataFrame) -> str:
    t = stuck_totals(un)
    rows = [[r["模型"], r["信息集"], str(r["应卖出次数"]), str(r["停牌卖不出"]), str(r["跌停卖不出"]),
             f(r["月均"], 2), f(r["最高"], 2), f(r["占比"], 2)] for _, r in t.iterrows()]
    return md(["模型", "信息集", "应卖出次数", "停牌卖不出", "跌停卖不出", "卖不出权重月均(%)",
               "卖不出权重单月最高(%)", "卖不出占应卖权重(%)"], rows)


def table_sample(sc: pd.DataFrame) -> str:
    keep = sc[sc["期间"].isin(["2020", "样本外期2022-01至2025-11", "全期"])]
    rows = [[r["口径"], r["期间"], str(r["主口径"]), str(r["该口径"]), str(r["共有"]), f(r["保留比例(%)"], 1), str(r["新增"])]
            for _, r in keep.iterrows()]
    return md(["口径", "期间", "主口径", "该口径", "共有", "保留比例(%)", "新增"], rows)


def table_rob_metrics(m: pd.DataFrame) -> str:
    rows = []
    for spec in SPECS:
        g = m[m["口径"] == spec]
        cells = [spec]
        for col, scale, d in [("年化收益", 100, 2), ("年化超额收益", 100, 2), ("信息比率", 1, 2), ("夏普比率", 1, 2),
                              ("最大回撤", 100, 2)]:
            cells.append(f"{f(g[col].min() * scale, d)}至{f(g[col].max() * scale, d)}")
        cells.append(str(int((g["年化超额收益"] < 0).sum())))
        rows.append(cells)
    return md(["口径", "年化收益(%)", "年化超额收益(%)", "信息比率", "夏普比率", "最大回撤(%)", "年化超额收益为负的组合数"], rows)


def table_rob_incremental(inc: pd.DataFrame) -> str:
    rows = []
    for model in MODELS:
        for comp in ["评分信息集减基准信息集", "分歧信息集减评分信息集"]:
            cells = [model, comp]
            for spec in SPECS:
                r = inc[(inc["口径"] == spec) & (inc["模型"] == model) & (inc["比较"] == comp)].iloc[0]
                cells.append(f"{f(r['月均收益差'] * 100, 3)}（{f(r['NW_t值'], 2)}）")
            rows.append(cells)
    return md(["模型", "比较", *SPECS], rows)


PRELIM = ROOT / "results" / "backtest_8factor_prelim"


def load_prelim_incremental() -> pd.DataFrame:
    """八因子初步结果的增量检验，加上模型列。"""
    return pd.concat([pd.read_csv(PRELIM / f"{p}_incremental.csv").assign(模型=m) for m, p in MODELS.items()],
                     ignore_index=True)


def table_prelim(inc8: pd.DataFrame, inc11: pd.DataFrame) -> str:
    rows = []
    for model in MODELS:
        for comp in ["评分信息集减基准信息集", "分歧信息集减评分信息集"]:
            a = inc8[(inc8["模型"] == model) & (inc8["比较"] == comp)].iloc[0]
            b = inc11[(inc11["模型"] == model) & (inc11["比较"] == comp)].iloc[0]
            rows.append([model, comp, f(a["月均收益差"] * 100, 3), f(a["NW_t值"], 2),
                         f(b["月均收益差"] * 100, 3), f(b["NW_t值"], 2)])
    return md(["模型", "比较", "八因子月均收益差(%)", "八因子NW t值", "十一因子月均收益差(%)", "十一因子NW t值"], rows)


def table_shap_importance(imp: pd.DataFrame) -> str:
    rows = [[str(int(r["排名"])), r["因子"], f(r["平均绝对SHAP"], 5), f(r["占比(%)"], 1), f(r["种子最小"], 5),
             f(r["种子最大"], 5)] for _, r in imp.sort_values("排名").iterrows()]
    return md(["排名", "因子", "平均绝对SHAP", "占比(%)", "单个种子最小", "单个种子最大"], rows)


SHAP_WINDOWS = ["合计", "2022", "2023", "2024", "2025"]
SHAP_BIN_NAMES = {1: "第1组（分歧最低）", 5: "第5组（分歧最高）"}


def load_shap_direction() -> tuple[pd.DataFrame, pd.DataFrame]:
    """评级分歧各分组的SHAP均值和各窗口的方向汇总，重训年份统一读成文字，与“合计”同列。"""
    bins = pd.read_csv(SH / "esg_div_bins.csv", dtype={"重训年份": str})
    direction = pd.read_csv(SH / "esg_div_direction.csv", dtype={"重训年份": str}).set_index("重训年份")
    return bins, direction


def table_shap_bins(bins: pd.DataFrame, direction: pd.DataFrame) -> str:
    b = bins.pivot(index="分组", columns="重训年份", values="SHAP均值")
    rows = [[SHAP_BIN_NAMES.get(g, f"第{g}组")] + [f(b.loc[g, w], 5) for w in SHAP_WINDOWS] for g in b.index]
    rows.append(["排名与SHAP的秩相关"] + [f(direction.loc[w, "排名与SHAP的秩相关"], 3) for w in SHAP_WINDOWS])
    rows.append(["股票月份数"] + [str(int(direction.loc[w, "样本数"])) for w in SHAP_WINDOWS])
    return md(["评级分歧排名分组", "合计", *[f"{w}年窗口" for w in SHAP_WINDOWS[1:]]], rows)


def build_tables() -> dict:
    bt = load_backtest()
    ic_sum = pd.read_csv(ROOT / "results" / "backtest" / "ic_summary.csv") if (BT / "ic_summary.csv").exists() else None
    return bt, ic_sum


def ic_and_quintile_summary(bt: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """由逐月CSV按run_backtest.py的口径重新汇总秩IC和五分组高减低，用与程序相同的函数。"""
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    from factor_tests import ic_summary, nw_mean_t

    ic_rows, q_rows = [], []
    for (m, s), g in bt["ic"].groupby(["模型", "信息集"], sort=False):
        ic_rows.append({"模型": m, "信息集": s, **ic_summary(g.set_index("month_end")["ic"])})
    for (m, s), g in bt["quintiles"].groupby(["模型", "信息集"], sort=False):
        mean, t = nw_mean_t(g["高减低"])
        q_rows.append({"模型": m, "信息集": s, "高减低(%)": mean * 100, "高减低NW_t值": t,
                       **{f"第{k}组(%)": g[str(k)].mean() * 100 for k in range(1, 6)}})
    return pd.DataFrame(ic_rows), pd.DataFrame(q_rows)


def with_t(x, t, d):
    return f"{f(x, d)}（{f(t, 2)}）"


def table_decomposition(dc: pd.DataFrame) -> str:
    rows = [[r["模型"], r["信息集"], f(r["行业偏离度(%)"], 1), f(r["超额收益(%)"], 3),
             with_t(r["行业配置(%)"], r["行业配置NW_t值"], 3), with_t(r["行业内选股(%)"], r["行业内选股NW_t值"], 3),
             f(r["交易成本(%)"], 3), f(r["基准近似误差(%)"], 3)] for _, r in dc.iterrows()]
    return md(["模型", "信息集", "行业偏离度(%)", "超额收益(%)", "行业配置(%)", "行业内选股(%)", "交易成本(%)",
               "基准近似误差(%)"], rows)


EX_STYLES = ["规模", "价值", "12-1月动量", "20日波动率", "20日换手率"]


def table_style(st: pd.DataFrame) -> str:
    rows = [[r["模型"], r["信息集"], *(f(r[c], 3) for c in EX_STYLES)] for _, r in st.iterrows()]
    return md(["模型", "信息集", *EX_STYLES], rows)


def table_regression(rg: pd.DataFrame) -> str:
    rows = [[r["模型"], r["信息集"], with_t(r["截距(%)"], r["截距NW_t值"], 3),
             with_t(r["基准收益系数"], r["基准收益NW_t值"], 2), with_t(r["规模因子系数"], r["规模因子NW_t值"], 2),
             with_t(r["价值因子系数"], r["价值因子NW_t值"], 2), f(r["R2"], 2)] for _, r in rg.iterrows()]
    return md(["模型", "信息集", "截距(%)", "基准收益系数", "规模因子系数", "价值因子系数", "R²"], rows)


def all_tables() -> dict:
    bt = load_backtest()
    ic, q = ic_and_quintile_summary(bt)
    rob = {k: pd.read_csv(RB / f"{k}.csv") for k in ["metrics", "incremental", "sample_change"]}
    inc = bt["incremental"][["模型", "比较", "月均收益差", "NW_t值"]]
    return {
        "表5-1 样本外秩IC和五分组高减低": table_ic_quintile(bt, ic, q),
        "表5-2 扣费后绩效": table_metrics(bt["metrics"]),
        "表5-3 信息集增量检验": table_incremental(inc),
        "表5-4 卖不出的持仓": table_stuck(bt["unsellable"]),
        "表5-5 稳健性检验的共同有效样本": table_sample(rob["sample_change"]),
        "表5-6 稳健性检验的绩效范围": table_rob_metrics(rob["metrics"]),
        "表5-7 稳健性检验的增量检验": table_rob_incremental(rob["incremental"]),
        "表5-8 八因子与十一因子的增量检验": table_prelim(load_prelim_incremental(), inc),
        "表5-9 超额收益的行业分解": table_decomposition(pd.read_csv(EX / "decomp.csv")),
        "表5-10 组合相对基准的风格暴露": table_style(pd.read_csv(EX / "style.csv")),
        "表5-11 风格回归": table_regression(pd.read_csv(EX / "regression.csv")),
        "表5-12 各因子的平均绝对SHAP": table_shap_importance(pd.read_csv(SH / "importance.csv")),
        "表5-13 评级分歧各分组的SHAP均值": table_shap_bins(*load_shap_direction()),
    }


def main():
    out = "\n\n".join(f"{name}\n\n{table}" for name, table in all_tables().items()) + "\n"
    (ROOT / "results" / "chapter5_stats" / "chapter_tables.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
