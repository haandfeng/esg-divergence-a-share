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
    return v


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

    if problems:
        print(f"共{len(problems)}处对不上：")
        print("\n".join(problems))
        return 1
    print(f"核对通过：{len(SENTENCES)}句模板、{sum(len(t.splitlines()) for t in T.all_tables().values())}行表格和各项关系都与结果文件一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
