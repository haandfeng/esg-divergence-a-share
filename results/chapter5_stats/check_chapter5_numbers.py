"""核对第5章_初稿.md里的数字是否与结果文件一致。

数据含义：表格由make_chapter5_tables.py从results/backtest/和results/robustness/的CSV生成，这里逐行核对
表格是否原样出现在正文里；正文里手写的数字、区间和差值，由本文件从同样的CSV重新算出，连同前后文一起核对，
免得裸数字在别处碰巧出现而误过；SENTENCES里是各句的模板，{名称}取自values()算出的数值。
正文改动，或结果文件重跑之后，都要运行一次。任何一项对不上，打印出来并以非零状态退出。
表述的措辞是否合适不在核对范围，由审查者判断。
运行：uv run python results/chapter5_stats/check_chapter5_numbers.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "results" / "chapter5_stats"
sys.path.insert(0, str(HERE))
import make_chapter5_tables as T  # noqa: E402

BT, RB = T.BT, T.RB


def rng(x, d, scale=1.0):
    """区间两端的文字，按d位小数四舍五入。"""
    return f"{x.min() * scale:.{d}f}", f"{x.max() * scale:.{d}f}"


def values() -> dict:
    """正文里手写数字的取值，全部由CSV算出。"""
    bt = T.load_backtest()
    m, mon = bt["metrics"], bt["monthly"]
    ic, q = T.ic_and_quintile_summary(bt)
    inc = bt["incremental"]
    st = T.stuck_totals(bt["unsellable"])
    rm = pd.read_csv(RB / "metrics.csv")
    ri = pd.read_csv(RB / "incremental.csv")
    ric = pd.read_csv(RB / "ic.csv")
    rs = pd.read_csv(RB / "sample_change.csv")
    tune = pd.read_csv(BT / "tuning.csv")
    bench = pd.read_parquet(ROOT / "data" / "processed" / "benchmark_monthly.parquet").set_index("month_end")["bench_ret_next"]
    months = pd.DatetimeIndex(sorted(mon["month_end"].unique()))
    months = pd.to_datetime(months)
    b = bench.reindex(months)
    v = {}

    def put(prefix, x, d, scale=1.0):
        v[prefix + "_MIN"], v[prefix + "_MAX"] = rng(x, d, scale)

    bs = (ROOT / "results" / "backtest" / "summary.md").read_text(encoding="utf-8")
    v["OOS_MIN"], v["OOS_MAX"] = re.search(r"每月(\d+)至(\d+)只股票", bs).groups()
    rbs = (RB / "summary.md").read_text(encoding="utf-8")
    v["MAY_MIN"], v["MAY_MAX"] = re.search(r"\| 5月起用 \| 47 \| (\d+) \| (\d+) \|", rbs).groups()
    put("HOLD", mon["n_holdings"], 0)
    put("IC", ic["IC均值"], 3)
    put("ICT", ic["NW_t值"], 2)
    put("POS", ic["IC为正占比"], 3)
    spread = ic.groupby("模型")["IC均值"].agg(lambda s: s.max() - s.min()).max()
    v["IC_SPREAD"] = f"{spread:.3f}"
    put("Q", q["高减低(%)"], 2)
    put("QT", q["高减低NW_t值"], 2)
    v["Q_TOP_N"] = str(int((q[[f"第{k}组(%)" for k in range(1, 6)]].values.argmax(axis=1) == 4).sum()))
    sel = tune[tune["选中"].astype(bool)]
    put("VAL_R", sel[sel["模型"] == "Ridge"]["验证期平均秩IC"], 3)
    put("VAL_X", sel[sel["模型"] == "XGBoost"]["验证期平均秩IC"], 3)
    v["BENCH_ANN"] = f"{m['基准年化收益'].iloc[0] * 100:.2f}"
    v["BENCH_VOL"] = f"{b.std() * np.sqrt(12) * 100:.2f}"
    put("ANN", m["年化收益"], 2, 100)
    put("EXC", m["年化超额收益"], 2, 100)
    put("IR", m["信息比率"], 2)
    put("SH", m["夏普比率"], 2)
    put("MDD", m["最大回撤"], 2, 100)
    put("VOL", m["年化波动率"], 2, 100)
    nav = mon.assign(_r=1 + mon["net"]).groupby(["模型", "信息集"])["_r"].prod()
    put("NAV", nav, 2)
    v["NAV_BENCH"] = f"{(1 + b).prod():.2f}"
    x, o = m[m["模型"] == "XGBoost"], m[m["模型"] != "XGBoost"]
    put("XGB_ANN", x["年化收益"], 2, 100)
    put("OTH_ANN", o["年化收益"], 2, 100)
    put("XGB_TO", x["月均单边换手率"], 2, 100)
    put("OTH_TO", o["月均单边换手率"], 2, 100)
    cost = mon.groupby(["模型", "信息集"])["cost"].mean() * 100
    put("XGB_COST", cost.loc["XGBoost"], 3)
    put("OTH_COST", cost.drop("XGBoost", level=0), 3)

    def ann(df, model, spec=None):
        g = df[df["模型"] == model]
        if spec:
            g = g[g["口径"] == spec]
        return [f"{g[g['信息集'] == s]['年化收益'].iloc[0] * 100:.2f}" for s in T.SETS]

    for k, a in zip("ABC", ann(m, "等权打分")):
        v["EW_" + k] = a
    for pre, spec in [("EWM", "5月起用"), ("EWC", "成本加倍"), ("EW4", "四家口径")]:
        for k, a in zip("ABC", ann(rm, "等权打分", spec)):
            v[f"{pre}_{k}"] = a
    put("INC_T", inc["NW_t值"], 2)
    put("INC_D", inc["月均收益差"], 3, 100)

    def one(model, comp, col, d, scale=1.0):
        r = inc[(inc["模型"] == model) & (inc["比较"] == comp)].iloc[0]
        return f"{r[col] * scale:.{d}f}"

    comp_d, comp_s = "分歧信息集减评分信息集", "评分信息集减基准信息集"
    v["EW_D"], v["EW_T"] = one("等权打分", comp_d, "月均收益差", 3, 100), one("等权打分", comp_d, "NW_t值", 2)
    v["RI_D"], v["XG_D"] = one("Ridge", comp_d, "月均收益差", 3, 100), one("XGBoost", comp_d, "月均收益差", 3, 100)
    s = inc[inc["比较"] == comp_s]
    put("S_D", s["月均收益差"], 3, 100)
    put("S_T", s["NW_t值"], 2)
    put("SELL", st["应卖出次数"], 0)
    put("SUSP", st["停牌卖不出"], 0)
    put("LD", st["跌停卖不出"], 0)
    put("STK_PCT", st["占比"], 2)
    put("STK_AVG", st["月均"], 2)
    put("STK_MAX", st["最高"], 2)

    def samp(spec, period):
        return rs[(rs["口径"] == spec) & (rs["期间"] == period)].iloc[0]

    oos = "样本外期2022-01至2025-11"
    v["S4_OOS"], v["S4_2020"] = (f"{samp('四家口径', p)['保留比例(%)']:.1f}" for p in (oos, "2020"))
    v["SM_OOS"], v["SM_2020"] = (f"{samp('5月起用', p)['保留比例(%)']:.1f}" for p in (oos, "2020"))
    v["SM_NEW"] = str(int(samp("5月起用", oos)["新增"]))
    r4 = rm[rm["口径"] == "四家口径"]
    put("R4_EXC", r4["年化超额收益"], 2, 100)
    may = rm[(rm["口径"] == "5月起用") & (rm["模型"] == "XGBoost")].set_index("信息集")["年化超额收益"] * 100
    v["MAY_X1"], v["MAY_X2"] = f"{may['基准信息集']:.2f}", f"{may['评分信息集']:.2f}"
    put("C2_X", rm[(rm["口径"] == "成本加倍") & (rm["模型"] == "XGBoost")]["年化超额收益"], 2, 100)
    put("I4", ric[ric["口径"] == "四家口径"]["IC均值"], 3)
    put("IM", ric[ric["口径"] == "5月起用"]["IC均值"], 3)
    put("IT", ric[ric["口径"].isin(["四家口径", "5月起用"])]["NW_t值"], 2)
    put("A_T", ri["NW_t值"], 2)
    v["POS_N"] = str(int((ri["月均收益差"] > 0).sum()))
    v["NEG_N"] = str(int((ri["月均收益差"] < 0).sum()))
    dd = ri[ri["比较"] == comp_d]
    v["POS_D"], v["NEG_D"] = str(int((dd["月均收益差"] > 0).sum())), str(int((dd["月均收益差"] < 0).sum()))
    f4 = dd[dd["口径"] == "四家口径"]
    put("F4", f4["月均收益差"], 3, 100)
    put("F4T", f4["NW_t值"], 2)
    p8 = T.load_prelim_incremental()
    k8 = p8[(p8["模型"] == "XGBoost") & (p8["比较"] == comp_s)].iloc[0]
    v["P8_D"], v["P8_T"] = f"{k8['月均收益差'] * 100:.3f}", f"{k8['NW_t值']:.2f}"
    v["P11_D"], v["P11_T"] = one("XGBoost", comp_s, "月均收益差", 3, 100), one("XGBoost", comp_s, "NW_t值", 2)
    rest = p8[~((p8["模型"] == "XGBoost") & (p8["比较"] == comp_s))]
    put("P8R_T", rest["NW_t值"], 2)
    put("P8D_T", p8[p8["比较"] == comp_d]["NW_t值"], 2)
    put("P11D_T", inc[inc["比较"] == comp_d]["NW_t值"], 2)
    prelim_summary = (ROOT / "results" / "backtest_8factor_prelim" / "summary.md").read_text(encoding="utf-8")
    v["P8_NMIN"], v["P8_NMAX"] = re.search(r"每月(\d+)至(\d+)只股票", prelim_summary).groups()
    v["XG_T"] = one("XGBoost", comp_d, "NW_t值", 2)
    v.update(shap_values())
    v.update(exposure_values())
    return v


def load_exposure() -> dict:
    ex = T.EX
    return {"bc": pd.read_csv(ex / "bench_check.csv").iloc[0], "dc": pd.read_csv(ex / "decomp.csv"),
            "st": pd.read_csv(ex / "style.csv"), "rg": pd.read_csv(ex / "regression.csv"),
            "ft": pd.read_csv(ex / "factor_table.csv").set_index("因子"),
            "bs": pd.read_csv(ex / "bench_style.csv", index_col=0).iloc[:, 0],
            "act": pd.read_csv(ex / "industry_active.csv")}


def exposure_values() -> dict:
    """5.8节的数字，取自results/exposure/。"""
    e = load_exposure()
    bc, dc, st, rg, ft, bs, act = (e[k] for k in ["bc", "dc", "st", "rg", "ft", "bs", "act"])
    v = {"EX_CORR": f"{bc['月度相关系数']:.4f}", "EX_DIFF": f"{bc['月均差(%)']:.3f}",
         "EX_TE": f"{bc['年化跟踪误差(%)']:.2f}", "EX_FIN": f"{bc['金融业基准权重均值(%)']:.1f}"}

    def put(prefix, x, d, scale=1.0):
        v[prefix + "_MIN"], v[prefix + "_MAX"] = rng(x, d, scale)

    put("DEV", dc["行业偏离度(%)"], 1)
    put("ALLOC", dc["行业配置(%)"], 3)
    put("ALLOC_T", dc["行业配置NW_t值"], 2)
    put("SEL", dc["行业内选股(%)"], 3)
    put("SEL_T", dc["行业内选股NW_t值"], 2)
    put("COST", dc["交易成本(%)"], 3)
    put("XEXC", dc[dc["模型"] == "XGBoost"]["超额收益(%)"], 3)
    v["EX_ERR"] = f"{dc['基准近似误差(%)'].iloc[0]:.3f}"
    put("G", act[act["行业"] == "G"]["权重差"], 1, 100)
    put("C15", act[act["行业"] == "C15"]["权重差"], 1, 100)
    v["J_ACT"] = f"{-act[act['行业'] == 'J']['权重差'].iloc[0] * 100:.1f}"
    put("SZ", st["规模"], 3)
    put("VAL", st["价值"], 3)
    put("VOLX", st["20日波动率"], 3)
    put("MOMX", st["12-1月动量"], 3)
    put("TURN_R", st[st["模型"] == "Ridge"]["20日换手率"], 3)
    for i, name in enumerate(["规模", "价值", "12-1月动量", "20日波动率", "20日换手率"]):
        v[f"BS{i}"] = f"{bs[name]:.3f}"
    v["DEV_GAP"] = f"{dc.groupby('模型')['行业偏离度(%)'].agg(lambda s: s.max() - s.min()).max():.1f}"
    styles = ["规模", "价值", "12-1月动量", "20日波动率", "20日换手率"]
    v["STY_GAP"] = f"{st.groupby('模型')[styles].agg(lambda s: s.max() - s.min()).max().max():.3f}"
    put("HC", rg["价值因子系数"], 2)
    put("HT", rg["价值因子NW_t值"], 2)
    put("SC", rg["规模因子系数"], 2)
    put("ST", rg["规模因子NW_t值"], 2)
    put("CC", rg["基准收益系数"], 2)
    put("BETA", 1 + rg["基准收益系数"], 2)
    put("R2", rg["R2"], 2)
    put("A", rg["截距(%)"], 3)
    put("AT", rg["截距NW_t值"], 2)
    v["HML_M"], v["HML_T"] = f"{ft.loc['价值因子', '月均收益(%)']:.3f}", f"{ft.loc['价值因子', 'NW_t值']:.2f}"
    v["SMB_M"], v["SMB_T"] = f"{ft.loc['规模因子', '月均收益(%)']:.3f}", f"{ft.loc['规模因子', 'NW_t值']:.2f}"
    x = st[st["模型"] == "XGBoost"]
    put("XVAL", x["价值"], 3)
    put("XHC", rg[rg["模型"] == "XGBoost"]["价值因子系数"], 2)
    return v


def shap_values() -> dict:
    """5.8节的数字，取自results/shap/。"""
    sh = load_shap()
    imp, yr, d, b, inter, corr, add = (sh[k] for k in ["imp", "yr", "dir", "bins", "inter", "corr", "add"])
    v = {}
    shap_summary = (T.SH / "summary.md").read_text(encoding="utf-8")
    v["SH_SD"] = re.search(r"月内标准差平均为([\d.]+)", shap_summary).group(1)
    v["SH_N"] = str(int(d.loc["合计", "样本数"]))
    v["SH_BASE_MIN"], v["SH_BASE_MAX"] = rng(add["基准值"], 4)
    for key, name in [("TOP", "20日换手率"), ("SIZE", "对数流通市值"), ("MOM", "12-1月动量"), ("DIV", "评级分歧"),
                      ("LVL", "ESG评分水平")]:
        v[f"{key}_SHAP"] = f"{imp.loc[name, '平均绝对SHAP']:.5f}"
        v[f"{key}_PCT"] = f"{imp.loc[name, '占比(%)']:.1f}"
        v[f"{key}_RANK"] = str(int(imp.loc[name, "排名"]))
    v["DIV_SEED_MAX"] = f"{imp.loc['评级分歧', '种子最大']:.5f}"
    yd = yr[yr["因子"] == "评级分歧"].set_index("重训年份")
    yl = yr[yr["因子"] == "ESG评分水平"].set_index("重训年份")
    v["DIV_R22"], v["DIV_P22"] = str(int(yd.loc[2022, "排名"])), f"{yd.loc[2022, '占比(%)']:.1f}"
    v["DIV_P_MIN"], v["DIV_P_MAX"] = rng(yd.loc[2023:2025, "占比(%)"], 1)
    for y in [2022, 2023, 2024, 2025]:
        v[f"LVL_R{y % 100}"] = str(int(yl.loc[y, "排名"]))
    bt = b[b["重训年份"] == "合计"].set_index("分组")["SHAP均值"]
    v["B1"], v["B5"] = f"{bt[1]:.5f}", f"{bt[5]:.5f}"
    v["BMID_MIN"], v["BMID_MAX"] = rng(bt.loc[2:4], 5)
    v["B_ABSMAX"] = f"{bt.abs().max():.5f}"
    for w in ["合计", "2022", "2023", "2024", "2025"]:
        v[f"RC_{w}"] = f"{d.loc[w, '排名与SHAP的秩相关']:.3f}"
    by = b.set_index(["重训年份", "分组"])["SHAP均值"]
    v["B22_1"], v["B22_4"], v["B25_1"] = (f"{by[k]:.5f}" for k in [("2022", 1), ("2022", 4), ("2025", 1)])
    main = imp.loc["评级分歧", "主效应平均绝对值"]
    v["DIV_MAIN"] = f"{main:.5f}"
    v["DIV_MAIN_PCT"] = f"{main / imp.loc['评级分歧', '平均绝对SHAP'] * 100:.0f}"
    ranked = inter.sort_values("平均绝对交互", ascending=False).reset_index(drop=True)
    v["N_PAIRS"] = str(len(ranked))
    with_div = ranked[(ranked["因子A"] == "评级分歧") | (ranked["因子B"] == "评级分歧")]
    top = with_div.iloc[0]
    v["INT_TOP_PARTNER"] = top["因子A"] if top["因子B"] == "评级分歧" else top["因子B"]
    v["INT_TOP"], v["INT_TOP_RANK"] = f"{top['平均绝对交互']:.5f}", str(int(with_div.index[0]) + 1)
    v["INT_TOP_PCT"] = f"{top['平均绝对交互'] / main * 100:.0f}"
    lv = with_div[(with_div["因子A"] == "ESG评分水平") | (with_div["因子B"] == "ESG评分水平")]
    v["INT_LVL"], v["INT_LVL_RANK"] = f"{lv.iloc[0]['平均绝对交互']:.5f}", str(int(lv.index[0]) + 1)
    v["INT_MAX"] = f"{ranked.iloc[0]['平均绝对交互']:.5f}"
    c = corr["评级分歧"].drop("评级分歧")
    v["CORR_MAX"], v["CORR_MAX_NAME"] = f"{c.abs().max():.3f}", c.abs().idxmax()
    v["CORR_LVL"] = f"{c['ESG评分水平']:.3f}"
    for key, (a, bb) in {"C_VT": ("20日波动率", "20日换手率"), "C_EPROE": ("盈利收益率EP", "ROE"),
                         "C_GROW": ("营收增长", "净利润增长")}.items():
        v[key] = f"{corr.loc[a, bb]:.2f}"
    return v


def load_shap() -> dict:
    sh = T.SH
    bins, direction = T.load_shap_direction()
    return {"imp": pd.read_csv(sh / "importance.csv").set_index("因子"),
            "yr": pd.read_csv(sh / "importance_by_year.csv"),
            "dir": direction, "bins": bins,
            "inter": pd.read_csv(sh / "interactions.csv"),
            "corr": pd.read_csv(sh / "feature_correlations.csv", index_col=0),
            "add": pd.read_csv(sh / "additivity.csv"),
            "rep": pd.read_csv(sh / "reproduction.csv")}


# 正文各句的模板。{名称}取自values()，其余是手写的数字，原样核对。
SENTENCES = [
    "样本外期为2022年1月至2025年11月的调仓月，共47个月，每月共同有效样本为{OOS_MIN}至{OOS_MAX}只股票。",
    "剔除涨停后，每月持股{HOLD_MIN}至{HOLD_MAX}只，持股最少的是2024年9月30日，当月有140只股票月末涨停。",
    "样本外秩IC的均值在{IC_MIN}至{IC_MAX}之间，月度秩IC为正的月份占{POS_MIN}至{POS_MAX}。",
    "NW t值在{ICT_MIN}至{ICT_MAX}之间，9个组合中有8个超过2，只有Ridge的基准信息集为1.92。",
    "同一模型的三个信息集，秩IC均值相差不超过{IC_SPREAD}，评分信息集和分歧信息集没有带来可见的预测排序改善。",
    "五分组高减低的月均收益在{Q_MIN}%至{Q_MAX}%之间，NW t值在{QT_MIN}至{QT_MAX}之间，没有一个组合显著。",
    "9个组合中，第5组月均收益最高的只有{Q_TOP_N}个，其余组合的最高收益出现在第2组或第3组，五组收益没有单调上升的形状。",
    "选中的组合在验证期的平均秩IC全部为负，Ridge为{VAL_R_MIN}至{VAL_R_MAX}，XGBoost为{VAL_X_MIN}至{VAL_X_MAX}，选中的又都落在网格的边缘，Ridge为最小的正则化强度0.1，XGBoost为最深的树、最多的棵数和最小的叶子样本。",
    "基准在同一样本外期的年化收益为{BENCH_ANN}%，年化波动率为{BENCH_VOL}%。",
    "9个组合扣费后的年化收益在{ANN_MIN}%至{ANN_MAX}%之间，年化超额收益全部为正，在{EXC_MIN}%至{EXC_MAX}%之间。",
    "信息比率在{IR_MIN}至{IR_MAX}之间，夏普比率在{SH_MIN}至{SH_MAX}之间，最大回撤在{MDD_MIN}%至{MDD_MAX}%之间。",
    "9个组合的年化波动率在{VOL_MIN}%至{VOL_MAX}%之间，低于基准。",
    "47个月后，9个组合的累计净值在{NAV_MIN}至{NAV_MAX}之间，基准为{NAV_BENCH}。",
    "从模型看，XGBoost的年化收益在三个信息集下都最低，为{XGB_ANN_MIN}%至{XGB_ANN_MAX}%，等权打分和Ridge在{OTH_ANN_MIN}%至{OTH_ANN_MAX}%之间。",
    "XGBoost的月均单边换手率为{XGB_TO_MIN}%至{XGB_TO_MAX}%，高于等权打分和Ridge的{OTH_TO_MIN}%至{OTH_TO_MAX}%，月均交易成本率也较高，XGBoost为{XGB_COST_MIN}%至{XGB_COST_MAX}%，等权打分和Ridge为{OTH_COST_MIN}%至{OTH_COST_MAX}%。",
    "等权打分为{EW_A}%、{EW_B}%和{EW_C}%，随着加入评分水平和评级分歧逐步上升；Ridge和XGBoost则是评分信息集最高，分歧信息集低于评分信息集。",
    "6个比较的NW t值在{INC_T_MIN}至{INC_T_MAX}之间，没有一个达到2，月均收益差在{INC_D_MIN}%至{INC_D_MAX}%之间。",
    "等权打分为正，月均收益差为{EW_D}%，t值为{EW_T}，是6个比较中最接近显著的一个，但仍未达到2；Ridge和XGBoost为负，分别为{RI_D}%和{XG_D}%。",
    "评分信息集相对基准信息集的点估计在三个模型下都为正，为{S_D_MIN}%至{S_D_MAX}%，t值在{S_T_MIN}至{S_T_MAX}之间，同样不显著。",
    "各组合47个月内应卖出{SELL_MIN}至{SELL_MAX}次，其中停牌卖不出{SUSP_MIN}至{SUSP_MAX}次，跌停卖不出{LD_MIN}至{LD_MAX}次。",
    "卖不出的权重占应卖权重的{STK_PCT_MIN}%至{STK_PCT_MAX}%，月均占组合的{STK_AVG_MIN}%至{STK_AVG_MAX}%，单月最高为{STK_MAX_MIN}%至{STK_MAX_MAX}%。",
    "样本外期保留{S4_OOS}%，几乎没有变化，缩减主要出现在训练期：2020年只保留{S4_2020}%，这是因为盟浪2019年度评级的覆盖较少，2020年的调仓用的正是这一年度的评级。",
    "5月起用的1至4月改用上一年度的评级，样本不是子集，样本外期保留{SM_OOS}%，另有{SM_NEW}个股票月份是新增的。",
    "2020年的前4个月在晚用口径下没有三家评级齐全的股票，保留比例为{SM_2020}%。",
    "样本外期每月的共同有效样本，四家口径与主口径同为{OOS_MIN}至{OOS_MAX}只，5月起用为{MAY_MIN}至{MAY_MAX}只。",
    "四家口径下，年化超额收益全部为正，在{R4_EXC_MIN}%至{R4_EXC_MAX}%之间，低于主口径的上限。",
    "5月起用下有2个组合的年化超额收益为负，是XGBoost的基准信息集和评分信息集，分别为{MAY_X1}%和{MAY_X2}%。",
    "成本加倍下，3个XGBoost组合的年化超额收益都为负，为{C2_X_MIN}%至{C2_X_MAX}%，等权打分和Ridge的6个组合仍为正。",
    "主口径中，等权打分的年化收益随信息集由{EW_A}%升到{EW_C}%，这一排列在5月起用和成本加倍下依然成立，分别为{EWM_A}%、{EWM_B}%、{EWM_C}%和{EWC_A}%、{EWC_B}%、{EWC_C}%。",
    "但四家口径下顺序相反，基准信息集、评分信息集、分歧信息集依次为{EW4_A}%、{EW4_B}%和{EW4_C}%。",
    "四家口径的秩IC均值为{I4_MIN}至{I4_MAX}，5月起用为{IM_MIN}至{IM_MAX}，NW t值在两种口径下都在{IT_MIN}至{IT_MAX}之间。",
    "4种口径共24个增量比较，NW t值在{A_T_MIN}至{A_T_MAX}之间，没有一个达到2。",
    "月均收益差的符号，24个中有{POS_N}个为正，12个为负，没有稳定的方向。",
    "分歧信息集相对评分信息集的12个比较中，{POS_D}个为正，{NEG_D}个为负：5月起用下三个模型全部为正，四家口径下三个模型全部为负，主口径和成本加倍下只有等权打分为正。",
    "四家口径下，分歧信息集相对评分信息集的月均收益差为{F4_MIN}%至{F4_MAX}%，t值为{F4T_MIN}至{F4T_MAX}，方向与主口径的等权打分结果相反。",
    "各口径的训练月份也不同：5月起用首次训练只有20个月，四家口径2020年的样本只保留{S4_2020}%。",
    "第一，预测得分的样本外秩IC为正，均值在{IC_MIN}至{IC_MAX}之间，但五分组高减低不显著，最高分组的月均收益也没有明显高于其他组，排序能力在最高分组上体现得不清晰。",
    "第二，扣费后9个组合的年化收益均高于中证800全收益指数，年化超额收益为{EXC_MIN}%至{EXC_MAX}%，但信息比率最高只有{IR_MAX}，本章没有对超额收益本身做显著性检验；成本加倍后XGBoost的3个组合年化超额收益转为负。",
    "改动前的结果保留在`results/backtest_8factor_prelim/`，这里一并报告。两次对照的样本外期、组合规则、成本和训练方案相同，加入因子使共同有效样本每月的股票数由{P8_NMIN}至{P8_NMAX}只变为{OOS_MIN}至{OOS_MAX}只。",
    "八因子时，XGBoost的评分信息集减基准信息集的月均收益差为{P8_D}%，NW t值为{P8_T}，超过2，是12个比较中唯一达到这一水平的；其余5个比较的NW t值在{P8R_T_MIN}至{P8R_T_MAX}之间。",
    "加入三个因子后，同一比较的月均收益差降为{P11_D}%，t值为{P11_T}，不再显著。",
    "分歧信息集相对评分信息集的比较在两套结果下都不显著，t值在八因子时为{P8D_T_MIN}至{P8D_T_MAX}，在十一因子时为{P11D_T_MIN}至{P11D_T_MAX}。",
    # 5.8节：行业和风格暴露
    "47个月里，近似基准与中证800全收益指数的月度收益相关系数为{EX_CORR}，但月均收益高出{EX_DIFF}%，年化跟踪误差为{EX_TE}%。",
    "金融业在近似基准中的权重月均为{EX_FIN}%。",
    "9个组合的行业偏离度月均为{DEV_MIN}%至{DEV_MAX}%，接近一半的组合与基准的行业分布不同。",
    "组合在金融业的权重为0，比近似基准低{J_ACT}个百分点。",
    "9个组合超配最多的都是交通运输、仓储和邮政业，超配{G_MIN}至{G_MAX}个百分点；酒、饮料和精制茶制造业在9个组合中都低配",
    "行业配置的月均值在{ALLOC_MIN}%至{ALLOC_MAX}%之间，9个组合都为负，NW t值在{ALLOC_T_MIN}至{ALLOC_T_MAX}之间，都不显著。",
    "行业内选股的月均值在{SEL_MIN}%至{SEL_MAX}%之间，9个组合都为正，NW t值在{SEL_T_MIN}至{SEL_T_MAX}之间，其中等权打分的基准信息集和分歧信息集、Ridge的基准信息集超过2。",
    "交易成本的月均值在{COST_MIN}%至{COST_MAX}%之间，基准近似误差为{EX_ERR}%。",
    "XGBoost三个组合的月均超额收益为{XEXC_MIN}%至{XEXC_MAX}%，都小于这一项，所以它们相对近似基准的扣费后月均收益为负。",
    "近似基准的平均排名百分位依次为{BS0}、{BS1}、{BS2}、{BS3}和{BS4}。",
    "9个组合的规模暴露在{SZ_MIN}至{SZ_MAX}之间，偏向小市值，这主要来自等权持有：近似基准按流通市值加权，规模排名百分位平均为{BS0}，而从全部成分股中随机等权选取的组合平均约为0.5。",
    "价值暴露在{VAL_MIN}至{VAL_MAX}之间，都偏向高账面市值比的股票；20日波动率的暴露在{VOLX_MIN}至{VOLX_MAX}之间，都偏向低波动的股票。",
    "动量的暴露在{MOMX_MIN}至{MOMX_MAX}之间，接近0；换手率只有Ridge的3个组合偏向低换手，为{TURN_R_MIN}至{TURN_R_MAX}。",
    "同一模型内三个信息集的行业偏离度最多相差{DEV_GAP}个百分点，5个风格暴露最多相差{STY_GAP}。",
    "价值因子系数在{HC_MIN}至{HC_MAX}之间，NW t值在{HT_MIN}至{HT_MAX}之间，9个组合都显著为正。",
    "规模因子系数在{SC_MIN}至{SC_MAX}之间，NW t值在{ST_MIN}至{ST_MAX}之间，都不显著。",
    "基准收益系数在{CC_MIN}至{CC_MAX}之间，都显著为负，即在控制规模因子和价值因子之后，组合对基准的敏感度约为{BETA_MIN}至{BETA_MAX}，",
    "R²在{R2_MIN}至{R2_MAX}之间，",
    "风格回归截距在{A_MIN}%至{A_MAX}%之间，NW t值在{AT_MIN}至{AT_MAX}之间，9个组合都不显著。",
    "样本外期内，价值因子的月均收益为{HML_M}%，NW t值为{HML_T}；规模因子为{SMB_M}%，NW t值为{SMB_T}。",
    "XGBoost三个组合的价值暴露为{XVAL_MIN}至{XVAL_MAX}，价值因子系数为{XHC_MIN}至{XHC_MAX}，都低于等权打分和Ridge，交易成本也更高",
    "按流通市值加权的近似基准每月比中证800全收益指数高{EX_ERR}%，这一差额的来源无法区分",
    # 5.9节：SHAP
    "各窗口的基准值在{SH_BASE_MIN}至{SH_BASE_MAX}之间，接近排名百分位的中点。",
    "4个窗口合计解释{SH_N}个股票月份，每个股票月份由它所属窗口的模型解释。",
    "作为大小的参照，样本外各月预测得分的截面标准差平均为{SH_SD}。",
    "20日换手率的平均绝对SHAP最大，为{TOP_SHAP}，占13个因子合计的{TOP_PCT}%；其后是对数流通市值和12-1月动量，分别占{SIZE_PCT}%和{MOM_PCT}%。",
    "评级分歧最小，为{DIV_SHAP}，占{DIV_PCT}%，在13个因子中排最后；ESG评分水平为{LVL_SHAP}，占{LVL_PCT}%，排第{LVL_RANK}。",
    "注：平均绝对SHAP为样本外期{SH_N}个股票月份上SHAP值绝对值的平均",
    "评级分歧在5个种子模型中的平均绝对SHAP最大为{DIV_SEED_MAX}，仍低于其他12个因子各自在5个种子中的最小值",
    "分窗口看，评级分歧在2022年窗口排第{DIV_R22}，占{DIV_P22}%，在2023年至2025年的窗口都排第13，占{DIV_P_MIN}%至{DIV_P_MAX}%。",
    "ESG评分水平在4个窗口依次排第{LVL_R22}、{LVL_R23}、{LVL_R24}和{LVL_R25}。",
    "合计看，第1组和第5组的SHAP均值为正，分别为{B1}和{B5}，第2至4组为负，在{BMID_MIN}至{BMID_MAX}之间，两头高、中间低，不随评级分歧单调变化，排名与SHAP值的秩相关只有{RC_合计}。",
    "各组均值的绝对值最大为{B_ABSMAX}，不到预测得分截面标准差{SH_SD}的十分之一。",
    "分窗口看，排名与SHAP值的秩相关依次为{RC_2022}、{RC_2023}、{RC_2024}和{RC_2025}，2022年窗口为负，之后3个窗口为正。",
    "2022年窗口第1组为{B22_1}，第4组为{B22_4}，起伏最大；2025年窗口第1组为{B25_1}，接近0。",
    "颜色为与评级分歧交互最强的{INT_TOP_PARTNER}的排名百分位",
    "评级分歧的主效应平均绝对值为{DIV_MAIN}，相当于它平均绝对SHAP的{DIV_MAIN_PCT}%，模型对评级分歧的使用以单独起作用为主。",
    "与评级分歧交互最强的是{INT_TOP_PARTNER}，平均绝对交互为{INT_TOP}，在全部{N_PAIRS}个因子对中排第{INT_TOP_RANK}，为评级分歧主效应的{INT_TOP_PCT}%；与ESG评分水平的交互为{INT_LVL}，排第{INT_LVL_RANK}。",
    "全部因子对中交互最强的是账面市值比BP与近1月收益，为{INT_MAX}。",
    "月度平均的绝对值最大为{CORR_MAX}，出现在{CORR_MAX_NAME}，与ESG评分水平为{CORR_LVL}。",
    "20日波动率与20日换手率为{C_VT}，盈利收益率EP与ROE为{C_EPROE}，营收增长与净利润增长为{C_GROW}，",
    "同一时期，XGBoost上分歧信息集相对评分信息集的月均收益差为{XG_D}%，NW t值为{XG_T}。",
]


def main() -> int:
    text = (ROOT / "第5章_初稿.md").read_text(encoding="utf-8")
    v = values()
    bt = T.load_backtest()
    m, mon, inc = bt["metrics"], bt["monthly"], bt["incremental"]
    ic, q = T.ic_and_quintile_summary(bt)
    rm = pd.read_csv(RB / "metrics.csv")
    ri = pd.read_csv(RB / "incremental.csv")
    ric = pd.read_csv(RB / "ic.csv")
    problems = []

    def assert_that(ok, what):
        if not ok:
            problems.append(f"关系不成立：{what}")

    # 表格：逐行核对
    for name, table in T.all_tables().items():
        if name.split()[0] not in text:
            problems.append(f"正文里没有{name.split()[0]}")
        for line in table.splitlines():
            if line not in text:
                problems.append(f"{name}的这一行在正文里找不到：{line}")
    # 手写数字的句子
    for s in SENTENCES:
        sentence = s.format(**v)
        if sentence not in text:
            problems.append(f"正文里找不到：{sentence}")
    leftover = re.findall(r"@@\w+@@", text)
    assert_that(not leftover, f"正文里还有未替换的占位符{leftover}")

    # 文字里的判断
    assert_that(len(m) == 9 and (m["月数"] == 47).all(), "9个组合、47个月")
    assert_that((m["年化超额收益"] > 0).all(), "9个组合的年化超额收益全为正")
    assert_that((m["年化波动率"] < float(v["BENCH_VOL"]) / 100).all(), "9个组合的年化波动率低于基准")
    assert_that(int((ic["NW_t值"] >= 2).sum()) == 8 and ic.loc[ic["NW_t值"] < 2, "模型"].tolist() == ["Ridge"]
                and ic.loc[ic["NW_t值"] < 2, "信息集"].tolist() == ["基准信息集"], "秩IC的NW t值8个超过2，只有Ridge基准信息集例外")
    assert_that((q["高减低NW_t值"].abs() < 2).all(), "五分组高减低都不显著")
    quint = q[[f"第{k}组(%)" for k in range(1, 6)]]
    assert_that(set(quint.values.argmax(axis=1) + 1) <= {2, 3, 5}, "最高收益的分组为第2、3或5组")
    assert_that(set((quint.values.argmax(axis=1) + 1)[quint.values.argmax(axis=1) != 4]) <= {2, 3}, "其余组合最高在第2或第3组")
    assert_that(ic.groupby("模型")["ICIR"].mean().idxmax() == "XGBoost" and ic.groupby("模型")["IC均值"].mean().idxmax() == "XGBoost",
                "XGBoost的秩IC均值和ICIR最高")
    assert_that((m[m["模型"] == "XGBoost"]["年化收益"].max() < m[m["模型"] != "XGBoost"]["年化收益"].min()), "XGBoost年化收益在各信息集都最低")
    assert_that(m[m["模型"] == "XGBoost"]["月均单边换手率"].min() > m[m["模型"] != "XGBoost"]["月均单边换手率"].max(), "XGBoost换手率最高")
    assert_that(m.loc[m["信息比率"].idxmax(), ["模型", "信息集"]].tolist() == ["等权打分", "分歧信息集"], "信息比率最高的是等权打分分歧信息集")
    ew = m[m["模型"] == "等权打分"].set_index("信息集")["年化收益"]
    assert_that(ew["基准信息集"] < ew["评分信息集"] < ew["分歧信息集"], "等权打分年化收益随信息集上升")
    for model in ["Ridge", "XGBoost"]:
        g = m[m["模型"] == model].set_index("信息集")["年化收益"]
        assert_that(g["评分信息集"] == g.max() and g["分歧信息集"] < g["评分信息集"], f"{model}评分信息集最高、分歧低于评分")
    assert_that(int((inc["NW_t值"].abs() >= 2).sum()) == 0 and len(inc) == 6, "6个增量比较都不显著")
    assert_that(inc["NW_t值"].idxmax() == 1 and v["EW_T"] == "1.52", "最接近显著的是等权打分的分歧减评分")
    s = inc[inc["比较"] == "评分信息集减基准信息集"]
    assert_that((s["月均收益差"] > 0).all(), "评分减基准三个模型都为正")
    d = inc[inc["比较"] == "分歧信息集减评分信息集"].set_index("模型")["月均收益差"]
    assert_that(d["等权打分"] > 0 and d["Ridge"] < 0 and d["XGBoost"] < 0, "分歧减评分：等权为正，Ridge和XGBoost为负")
    # 稳健性
    for spec, n_neg in [("主口径", 0), ("四家口径", 0), ("5月起用", 2), ("成本加倍", 3)]:
        assert_that(int((rm[rm["口径"] == spec]["年化超额收益"] < 0).sum()) == n_neg, f"{spec}年化超额收益为负的组合数为{n_neg}")
    neg = rm[(rm["年化超额收益"] < 0) & (rm["口径"] == "成本加倍")]
    assert_that(set(neg["模型"]) == {"XGBoost"}, "成本加倍下为负的都是XGBoost")
    neg = rm[(rm["年化超额收益"] < 0) & (rm["口径"] == "5月起用")]
    assert_that(set(neg["模型"]) == {"XGBoost"} and set(neg["信息集"]) == {"基准信息集", "评分信息集"}, "5月起用下为负的是XGBoost的基准、评分信息集")
    assert_that(int((ri["NW_t值"].abs() >= 2).sum()) == 0 and len(ri) == 24, "24个增量比较都不显著")
    assert_that(v["POS_N"] == "12" and v["NEG_N"] == "12", "24个比较中12正12负")
    pv = ri.pivot_table(index=["模型", "比较"], columns="口径", values="月均收益差")
    dsub = pv.xs("分歧信息集减评分信息集", level="比较")
    assert_that((dsub["5月起用"] > 0).all() and (dsub["四家口径"] < 0).all(), "分歧减评分：5月起用三个全正，四家口径三个全负")
    assert_that((dsub["主口径"] > 0).sum() == 1 and (dsub["成本加倍"] > 0).sum() == 1 and dsub.loc["等权打分", "主口径"] > 0
                and dsub.loc["等权打分", "成本加倍"] > 0, "分歧减评分：主口径和成本加倍只有等权为正")
    ssub = pv.xs("评分信息集减基准信息集", level="比较")
    assert_that((ssub["四家口径"] < 0).all() and (ssub["主口径"] > 0).all() and (ssub["成本加倍"] > 0).all(), "评分减基准：四家全负，主口径和成本加倍全正")
    for spec, ordered in [("5月起用", True), ("成本加倍", True), ("主口径", True), ("四家口径", False)]:
        g = rm[(rm["口径"] == spec) & (rm["模型"] == "等权打分")].set_index("信息集")["年化收益"]
        up = g["基准信息集"] < g["评分信息集"] < g["分歧信息集"]
        down = g["基准信息集"] > g["评分信息集"] > g["分歧信息集"]
        assert_that(up if ordered else down, f"等权打分在{spec}下年化收益顺序")
    assert_that((ric[ric["口径"].isin(["四家口径", "5月起用"])]["NW_t值"] > 2).all(), "两种口径下秩IC的NW t值都大于2")
    # 日期规则：印花税减半的日期、持股最少的月份
    assert_that("2023年8月28日" in text and "0.1%" in text and "0.05%" in text, "印花税日期和税率出现在正文")
    assert_that(len(pd.to_datetime(mon["month_end"]).unique()) == 47, "样本外调仓月47个")
    first = mon.sort_values("month_end").groupby(["模型", "信息集"]).head(1)
    assert_that((first["turnover"] - 1).abs().max() < 1e-9, "首月换手率为100%")
    low = mon.loc[mon["n_holdings"].idxmin(), "month_end"]
    assert_that(str(low)[:10] == "2024-09-30" and mon["n_holdings"].min() == 73, "持股最少是2024-09-30的73只")
    summary = (ROOT / "results" / "backtest" / "summary.md").read_text(encoding="utf-8")
    assert_that("当月共同有效样本中有140只月末涨停" in summary, "2024-09-30有140只月末涨停")
    tune = pd.read_csv(BT / "tuning.csv")
    sel = tune[tune["选中"].astype(bool)]
    assert_that((sel[sel["模型"] == "Ridge"]["alpha"] == 0.1).all() and (sel[sel["模型"] == "Ridge"]["alpha"] == tune["alpha"].min()).all(),
                "Ridge选中最小的正则化强度0.1")
    sx = sel[sel["模型"] == "XGBoost"]
    assert_that((sx["max_depth"] == tune["max_depth"].max()).all() and (sx["n_estimators"] == tune["n_estimators"].max()).all()
                and (sx["min_child_weight"] == tune["min_child_weight"].min()).all(), "XGBoost选中最深、最多棵数、最小叶子样本")
    assert_that((sel["验证期平均秩IC"] < 0).all() and (sel["验证月数"] == 6).all(), "选中组合的验证期秩IC全为负，验证期6个月")
    p8 = T.load_prelim_incremental()
    allp = pd.concat([p8.assign(因子="八"), inc.assign(因子="十一")])
    assert_that(int((allp["NW_t值"].abs() >= 2).sum()) == 1, "两套增量检验共12个比较，只有一个NW t值超过2")
    assert_that(p8.loc[p8["NW_t值"].abs() >= 2, ["模型", "比较"]].values.tolist() == [["XGBoost", "评分信息集减基准信息集"]],
                "八因子下显著的是XGBoost的评分信息集减基准信息集")
    assert_that((p8["月数"] == 47).all() and len(p8) == 6, "八因子增量检验6个比较、47个月")
    assert_that("results/backtest_8factor_prelim/" in text, "正文注明八因子结果的位置")
    sc = pd.read_csv(RB / "sample_change.csv")
    assert_that(set(sc["口径"]) == {"四家口径", "5月起用"}, "样本变化表只含两种口径")
    # 5.8节：行业和风格暴露
    e = load_exposure()
    dc, st, rg, act = e["dc"], e["st"], e["rg"], e["act"]
    parts = dc[["行业配置(%)", "行业内选股(%)", "交易成本(%)", "基准近似误差(%)"]].sum(axis=1)
    assert_that((parts - dc["超额收益(%)"]).abs().max() < 1e-9, "表5-9的超额收益等于其后四列之和")
    assert_that(len(dc) == 9 and (dc["行业配置(%)"] < 0).all() and (dc["行业配置NW_t值"].abs() < 2).all(), "行业配置都为负且不显著")
    assert_that((dc["行业内选股(%)"] > 0).all(), "行业内选股都为正")
    big = dc[dc["行业内选股NW_t值"] >= 2][["模型", "信息集"]].values.tolist()
    assert_that(big == [["等权打分", "基准信息集"], ["等权打分", "分歧信息集"], ["Ridge", "基准信息集"]], "行业内选股t值超过2的三个组合")
    assert_that(dc["基准近似误差(%)"].nunique() == 1, "各组合的基准近似误差相同")
    xe = dc[dc["模型"] == "XGBoost"]["超额收益(%)"]
    assert_that((xe < dc["基准近似误差(%)"].iloc[0]).all(), "XGBoost的月均超额收益都小于基准近似误差")
    mean_act = act.copy()
    top = mean_act.loc[mean_act.groupby(["模型", "信息集"])["权重差"].idxmax(), "行业"]
    assert_that(set(top) == {"G"}, "9个组合超配最多的都是交通运输业")
    low = mean_act.loc[mean_act.groupby(["模型", "信息集"])["权重差"].idxmin(), "行业"]
    assert_that(set(low) == {"J"}, "9个组合低配最多的都是金融业")
    c15 = act[act["行业"] == "C15"]["权重差"]
    assert_that(len(c15) == 9 and (c15 < 0).all(), "9个组合都低配酒饮料")
    assert_that((st["规模"] < 0).all() and (st["价值"] > 0).all() and (st["20日波动率"] < 0).all(), "风格偏向：小市值、价值、低波动")
    others_turn = st[st["模型"] != "Ridge"]["20日换手率"]
    assert_that(others_turn.abs().max() < 0.03, "Ridge以外组合的换手率暴露接近0")
    assert_that((st[st["模型"] == "Ridge"]["20日换手率"] < 0).all(), "Ridge的3个组合偏向低换手")
    assert_that(int(e["bc"]["月数"]) == 47 and len(dc) == len(st) == len(rg) == 9
                and list(st.columns[2:]) == T.EX_STYLES and len(T.EX_STYLES) == 5,
                "暴露分析为9个组合、47个月、5个风格变量，与正文写的个数一致")
    assert_that((rg["价值因子NW_t值"] >= 2).all() and (rg["规模因子NW_t值"].abs() < 2).all()
                and (rg["基准收益NW_t值"] <= -2).all() and (rg["截距NW_t值"].abs() < 2).all(), "风格回归各系数的显著性")
    xg, og = rg[rg["模型"] == "XGBoost"], rg[rg["模型"] != "XGBoost"]
    xs, os_ = st[st["模型"] == "XGBoost"], st[st["模型"] != "XGBoost"]
    assert_that(xg["价值因子系数"].max() < og["价值因子系数"].min() and xs["价值"].max() < os_["价值"].min(),
                "XGBoost的价值暴露和价值因子系数都低于另两个模型")
    xc, oc = dc[dc["模型"] == "XGBoost"]["交易成本(%)"], dc[dc["模型"] != "XGBoost"]["交易成本(%)"]
    assert_that(xc.max() < oc.min(), "XGBoost的交易成本更高（成本为负值，绝对值更大）")
    # 5.9节：SHAP
    sh = load_shap()
    imp, yr, d, b, inter, corr, add, rep = (sh[k] for k in ["imp", "yr", "dir", "bins", "inter", "corr", "add", "rep"])
    assert_that((rep["最大绝对差"] == 0).all() and len(rep) == 5, "重新训练与正式对照的5项核对最大绝对差都为0")
    assert_that((add["与预测得分的最大绝对差"] < 1e-6).all() and len(add) == 4, "可加性核对：4个窗口的最大绝对差都不到0.000001")
    assert_that(len(imp) == 13 and imp.loc["评级分歧", "排名"] == 13, "13个因子，评级分歧排最后")
    top4 = imp.sort_values("排名").index[:4].tolist()
    assert_that(top4 == ["20日换手率", "对数流通市值", "12-1月动量", "近1月收益"], "前4位是换手率、市值、动量、近1月收益")
    assert_that(imp.loc["评级分歧", "种子最大"] < imp.drop("评级分歧")["种子最小"].min(), "评级分歧的种子最大值低于其他因子的种子最小值")
    yd = yr[yr["因子"] == "评级分歧"].set_index("重训年份")["排名"]
    yl = yr[yr["因子"] == "ESG评分水平"].set_index("重训年份")["排名"]
    assert_that((yd.loc[2023:2025] == 13).all() and (yl >= 10).all() and (yd.drop(2022) >= 10).all(),
                "除2022年的评级分歧外，两个ESG变量在各窗口排第10至13位")
    bt = b[b["重训年份"] == "合计"].set_index("分组")["SHAP均值"]
    assert_that(bt[1] > 0 and bt[5] > 0 and (bt.loc[2:4] < 0).all(), "合计：第1、5组为正，第2至4组为负")
    assert_that(bt.abs().max() < float(v["SH_SD"]) / 10, "各组均值的绝对值不到截面标准差的十分之一")
    rc = d["排名与SHAP的秩相关"]
    assert_that(rc["2022"] < 0 and (rc[["2023", "2024", "2025"]] > 0).all(), "秩相关2022年为负，之后3个窗口为正")
    by_window = b[b["重训年份"] != "合计"].groupby("重训年份")["SHAP均值"].agg(lambda s: s.max() - s.min())
    assert_that(by_window.idxmax() == "2022", "2022年窗口五组的起伏最大")
    assert_that(int(d.loc["合计", "样本数"]) == int(d.drop("合计")["样本数"].sum()), "合计股票月份数等于各窗口之和")
    assert_that(len(inter) == 78, "78个因子对")
    ranked = inter.sort_values("平均绝对交互", ascending=False)
    first = ranked.iloc[0]
    assert_that({first["因子A"], first["因子B"]} == {"账面市值比BP", "近1月收益"}, "交互最强的是BP与近1月收益")
    with_div = ranked[(ranked["因子A"] == "评级分歧") | (ranked["因子B"] == "评级分歧")]
    assert_that((with_div["平均绝对交互"] < imp.loc["评级分歧", "主效应平均绝对值"]).all(), "评级分歧的交互都弱于它的主效应")
    c = corr["评级分歧"].drop("评级分歧")
    others = corr.drop(index="评级分歧", columns="评级分歧")
    pairs = others.where(np.triu(np.ones(others.shape, dtype=bool), k=1)).stack().sort_values(ascending=False)
    assert_that(set(pairs.index[:3]) == {("20日波动率", "20日换手率"), ("盈利收益率EP", "ROE"), ("营收增长", "净利润增长")},
                "其他因子之间相关最强的3对")
    assert_that(c.abs().max() < 0.1, "评级分歧与其他因子的截面相关都很小")
    assert_that("results/shap/importance.png" in text and "results/shap/dependence_esg_div.png" in text, "图5-2、5-3的路径")

    if problems:
        print(f"共{len(problems)}处对不上：")
        print("\n".join(problems))
        return 1
    print(f"核对通过：{len(SENTENCES)}句模板、{sum(len(t.splitlines()) for t in T.all_tables().values())}行表格和各项关系都与结果文件一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
