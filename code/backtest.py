"""样本外回测用到的计算：截面排名、等权打分、扩展窗口训练、选股、组合收益和绩效指标。

规则为旧数据阶段ADR 0003的设定（旧数据阶段，该ADR已删除，原文见git提交91dfe1a），新设计见docs/adr/0007-quarterly-rebalancing-and-experiments.md。供run_backtest.py调用，也便于单元测试。
时点约定与factors.py相同：调仓日t为月末最后一个交易日，按t的收盘价调仓，ret_next是t到下一个
调仓日的收益。
"""
import numpy as np
import pandas as pd

from factor_tests import NW_LAGS, monthly_ic, nw_mean_t

RF_ANNUAL = 0.015   # 一年期定期存款基准利率，2015年10月起未调整


def rank_pct(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """每个调仓日把各列在截面内换成0到1的排名百分位，并列取平均名次。只用同一月份的数据。"""
    return df.groupby("month_end")[cols].rank(pct=True)


def fit_equal_weight(train: pd.DataFrame, features: list[str], label: str = "ret_next") -> pd.Series:
    """等权打分的"训练"：按训练期内每个因子的平均月度秩IC定方向，IC为负取-1，否则取1。"""
    mean_ic = {f: monthly_ic(train, f, label=label, min_obs=1).mean() for f in features}
    undefined = [f for f, ic in mean_ic.items() if pd.isna(ic)]
    if undefined:
        raise ValueError(f"训练期内这些因子算不出IC，无法判断方向：{undefined}")
    return pd.Series({f: -1 if ic < 0 else 1 for f, ic in mean_ic.items()})


def predict_equal_weight(directions: pd.Series, df: pd.DataFrame) -> pd.Series:
    """预测得分：各因子排名百分位按方向调整后的平均值，方向为负的因子取1减排名。

    df里的因子必须已经换成截面排名百分位。
    """
    adjusted = [df[f] if d > 0 else 1 - df[f] for f, d in directions.items()]
    return pd.concat(adjusted, axis=1).mean(axis=1)


def walk_forward(df: pd.DataFrame, features: list[str], fit, predict, first_test, last_test,
                 label: str = "ret_next") -> tuple[pd.DataFrame, pd.DataFrame]:
    """扩展窗口：每年1月末的调仓日重新训练，训练集为此前全部有标签的调仓月，预测当年各月。

    上一年12月的标签是1月的收益，1月末已经实现，所以可以放进1月末的训练。
    first_test、last_test是样本外期的首末月份，例如"2022-01"，按月份比较，不受月末交易日早于自然月末的影响。
    fit(train, features)返回模型，predict(model, test)返回与test同索引的预测得分。
    返回两张表：样本外每个股票月份的预测得分（month_end、code、score），以及每次训练用了哪些月份。
    """
    first_test, last_test = pd.Period(first_test, "M"), pd.Period(last_test, "M")
    month = df["month_end"].dt.to_period("M")
    scores, windows = [], []
    for year in range(first_test.year, last_test.year + 1):
        train = df[(df["month_end"] < pd.Timestamp(year, 1, 1)) & df[label].notna()]
        test = df[(df["month_end"].dt.year == year) & (month >= first_test) & (month <= last_test)]
        if test.empty:
            continue
        model = fit(train, features)
        scores.append(test[["month_end", "code"]].assign(score=predict(model, test)))
        windows.append({"year": year, "train_first": train["month_end"].min(), "train_last": train["month_end"].max(),
                        "train_months": train["month_end"].nunique(), "train_rows": len(train), "model": model})
    return pd.concat(scores, ignore_index=True), pd.DataFrame(windows)


def select_portfolio(scores: pd.DataFrame, frac: float = 0.2) -> pd.DataFrame:
    """每个调仓日在可买入的股票（can_buy为真，即剔除月末涨停）中买入预测得分前frac，等权持有。

    入选只数为可买入只数乘frac后四舍五入，至少1只；得分相同时按代码排序，保证结果可复现。
    返回month_end、code、weight三列。
    """
    picks = []
    for m, g in scores[scores["can_buy"]].groupby("month_end"):
        n = max(1, round(frac * len(g)))
        top = g.sort_values(["score", "code"], ascending=[False, True]).head(n)
        picks.append(pd.DataFrame({"month_end": m, "code": top["code"].to_numpy(), "weight": 1 / n}))
    return pd.concat(picks, ignore_index=True)


COMMISSION = 0.0015                       # 佣金和冲击成本合计，单边
STAMP_BEFORE, STAMP_AFTER = 0.001, 0.0005  # 卖出印花税
STAMP_CUT = pd.Timestamp("2023-08-28")     # 印花税减半的日期


def rebalance_trades(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """每个调仓日每只股票调仓前后的权重，按收盘价调仓。

    weights：month_end、code、weight，每月目标权重合计为1。returns：month_end、code、ret_next。
    before是上月目标权重经过一个月涨跌漂移后的权重，target是本月目标权重，两者都为0的股票不出现。
    ret_next是这只股票当月到下月的收益，原样保留缺失；计算漂移时缺失按0计。
    """
    ret = returns.set_index(["month_end", "code"])["ret_next"]
    held = pd.Series(dtype=float)
    parts = []
    for m, g in weights.groupby("month_end", sort=True):
        target = g.set_index("code")["weight"]
        codes = target.index.union(held.index)
        r = pd.Series(ret.reindex(pd.MultiIndex.from_product([[m], codes])).to_numpy(), index=codes)
        parts.append(pd.DataFrame({"month_end": m, "code": codes,
                                   "before": held.reindex(codes, fill_value=0.0).to_numpy(),
                                   "target": target.reindex(codes, fill_value=0.0).to_numpy(),
                                   "ret_next": r.to_numpy()}))
        r = r.reindex(target.index).fillna(0.0)
        gross = float((target * r).sum())
        held = target * (1 + r) / (1 + gross)
    return pd.concat(parts, ignore_index=True)


def run_portfolio(weights: pd.DataFrame, returns: pd.DataFrame, commission: float = COMMISSION,
                  stamp_before: float = STAMP_BEFORE, stamp_after: float = STAMP_AFTER,
                  stamp_cut=STAMP_CUT) -> pd.DataFrame:
    """按月调仓的纯多头组合：每个调仓日按收盘价调到目标权重，持有到下一个调仓日。

    输入同rebalance_trades。调仓前的权重是上月目标权重经过一个月涨跌漂移后的结果。买入付commission，
    卖出另付印花税，调仓日早于stamp_cut时税率为stamp_before，否则为stamp_after。卖出一律按收盘价成交。
    换手率为单边口径，即买入金额占组合的比例，首月建仓为100%；期末不清仓。
    扣费后收益 = (1 − 当月成本) × (1 + 毛收益) − 1。持仓缺下月收益的按0计，个数记在missing_ret。
    """
    stamp_cut = pd.Timestamp(stamp_cut)
    rows = []
    for m, g in rebalance_trades(weights, returns).groupby("month_end", sort=True):
        diff = g["target"] - g["before"]
        buy, sell = diff.clip(lower=0).sum(), (-diff).clip(lower=0).sum()
        stamp = stamp_before if m < stamp_cut else stamp_after
        cost = buy * commission + sell * (commission + stamp)
        hold = g[g["target"] > 0]
        gross = float((hold["target"] * hold["ret_next"].fillna(0.0)).sum())
        rows.append({"month_end": m, "gross": gross, "cost": cost, "net": (1 - cost) * (1 + gross) - 1,
                     "turnover": buy, "n_holdings": len(hold), "missing_ret": int(hold["ret_next"].isna().sum())})
    return pd.DataFrame(rows)


def unsellable(trades: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """调仓日应卖出、但当天停牌或收盘跌停而实际卖不出的持仓。

    trades：rebalance_trades的输出，调仓前权重高于目标权重的就是应卖出，包括清仓和减仓。
    status：month_end、code、traded、limit_down，是调仓日的交易状态；没有这一行的视为当天没有行情，
    与停牌同样处理。回测本身仍按收盘价卖出，这里只统计这样做忽略了多少卖不出的仓位。
    返回每个调仓日一行：应卖出只数n_sell，其中停牌n_suspended、跌停n_limit_down，
    卖不出的应卖权重stuck_weight，以及全部应卖权重sell_weight。
    """
    sells = trades[trades["before"] > trades["target"] + 1e-12].merge(
        status[["month_end", "code", "traded", "limit_down"]], on=["month_end", "code"], how="left")
    suspended = ~sells["traded"].astype("boolean").fillna(False).astype(bool)
    limit_down = sells["limit_down"].astype("boolean").fillna(False).astype(bool) & ~suspended
    amount = sells["before"] - sells["target"]
    out = pd.DataFrame({"month_end": sells["month_end"], "n_sell": 1, "n_suspended": suspended.astype(int),
                        "n_limit_down": limit_down.astype(int), "stuck_weight": amount.where(suspended | limit_down, 0.0),
                        "sell_weight": amount})
    out = out.groupby("month_end").sum()
    months_all = pd.Index(sorted(trades["month_end"].unique()), name="month_end")
    return out.reindex(months_all, fill_value=0).reset_index()


def paired_difference(a: pd.Series, b: pd.Series, lags: int = NW_LAGS) -> dict:
    """两个组合月度收益之差a − b的均值和Newey-West t值，a、b以month_end为索引，必须覆盖相同月份。"""
    if not a.index.sort_values().equals(b.index.sort_values()):
        raise ValueError("两个组合的月份不一致，不能逐月相减")
    mean, t = nw_mean_t(a - b, lags=lags)
    return {"月数": len(a), "月均收益差": mean, "NW_t值": t}


def performance(port: pd.DataFrame, bench: pd.Series, rf_annual: float = RF_ANNUAL) -> dict:
    """扣费后绩效。port：month_end、net、turnover；bench：以month_end为索引的基准下月收益。

    年化收益按几何平均；年化波动率为月收益标准差乘√12；夏普比率为月收益减月度无风险利率后的
    均值除以标准差再乘√12，月度无风险利率由rf_annual折算；最大回撤按月末净值计，起点净值为1；
    年化超额收益为组合与基准年化收益之差；信息比率为月度超额收益的均值除以标准差再乘√12。
    """
    r = port.set_index("month_end")["net"]
    b = bench.reindex(r.index)
    if b.isna().any():
        raise ValueError(f"基准缺少这些月份的收益：{list(b.index[b.isna()].strftime('%Y-%m-%d'))}")
    n = len(r)

    def annual(x):
        return float((1 + x).prod() ** (12 / n) - 1)

    rf = (1 + rf_annual) ** (1 / 12) - 1
    wealth = (1 + r).cumprod()
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth.to_numpy()]))[1:]
    excess = r - b
    return {
        "月数": n,
        "年化收益": annual(r),
        "年化波动率": float(r.std() * np.sqrt(12)),
        "夏普比率": float((r - rf).mean() / r.std() * np.sqrt(12)),
        "最大回撤": float((1 - wealth.to_numpy() / peak).max()),
        "基准年化收益": annual(b),
        "年化超额收益": annual(r) - annual(b),
        "信息比率": float(excess.mean() / excess.std() * np.sqrt(12)),
        "月均单边换手率": float(port["turnover"].mean()),
    }


# 数字范围：(指标, 取自哪张表, 列名, 换成显示单位的倍数, 显示位数)。
# metrics、incremental里的收益是小数，乘100后以百分比显示；quintiles、stuck里已经是百分比。
RANGE_ITEMS = [
    ("年化收益(%)", "metrics", "年化收益", 100, 2),
    ("年化超额收益(%)", "metrics", "年化超额收益", 100, 2),
    ("信息比率", "metrics", "信息比率", 1, 2),
    ("夏普比率", "metrics", "夏普比率", 1, 2),
    ("最大回撤(%)", "metrics", "最大回撤", 100, 2),
    ("秩IC均值", "ic", "IC均值", 1, 3),
    ("秩IC的NW_t值", "ic", "NW_t值", 1, 2),
    ("增量检验的NW_t值", "incremental", "NW_t值", 1, 2),
    ("增量检验月均收益差(%)", "incremental", "月均收益差", 100, 3),
    ("五分组高减低月均收益(%)", "quintiles", "高减低(%)", 1, 2),
    ("五分组高减低的NW_t值", "quintiles", "高减低NW_t值", 1, 2),
    ("卖不出权重月均(%)", "stuck", "卖不出权重月均(%)", 1, 2),
    ("卖不出权重单月最高(%)", "stuck", "卖不出权重单月最高(%)", 1, 2),
    ("卖不出占应卖权重(%)", "stuck", "卖不出占应卖权重(%)", 1, 2),
]


def value_range(table: pd.DataFrame, column: str, keys: list[str], scale: float = 1.0) -> dict:
    """一列数值的最小值、最大值，以及取到它们的组合（keys各列的取值用“，”连接）。

    多个组合同时取到最小值或最大值时都列出，用“；”隔开。数值已乘scale。表为空或有缺失值时报错，
    不输出nan（例如stuck里没有年份为“合计”的行）。
    """
    values = table[column].astype(float) * scale
    if values.empty or values.isna().any():
        raise ValueError(f"{column}没有数据或含缺失值，算不出范围（表有{len(table)}行）")
    out = {}
    for name, extreme in [("最小值", values.min()), ("最大值", values.max())]:
        rows = table[values == extreme]
        out[name] = float(extreme)
        out[f"{name}出自"] = "；".join("，".join(str(v) for v in r) for r in rows[keys].itertuples(index=False))
    return out


def summary_ranges(metrics: pd.DataFrame, ic: pd.DataFrame | None = None, incremental: pd.DataFrame | None = None,
                   quintiles: pd.DataFrame | None = None, stuck: pd.DataFrame | None = None) -> pd.DataFrame:
    """从已有结果表算出主要数字的范围，交接文档和论文直接取这里的数。

    参数就是run_backtest.py里write_summary用到的几张表：metrics（performance的输出，加模型、信息集），
    ic（模型、信息集、ic_summary的输出），incremental（模型、比较、paired_difference的输出），
    quintiles（quintile_table的输出）和stuck（unsellable_table的输出，只取年份为“合计”的行）。
    没有传入的表对应的项不报告，例如成本加倍只重算绩效和增量检验。
    每项一行：最小值、最大值和取到它们的组合；月均单边换手率按模型分开，在各信息集之间取范围。
    """
    tables = {"metrics": (metrics, ["模型", "信息集"])}
    for name, table, keys in [("ic", ic, ["模型", "信息集"]), ("incremental", incremental, ["模型", "比较"]),
                              ("quintiles", quintiles, ["模型", "信息集"]),
                              ("stuck", None if stuck is None else stuck[stuck["年份"] == "合计"], ["模型", "信息集"])]:
        if table is not None:
            tables[name] = (table, keys)

    def item_rows(source):
        for label, src, column, scale, digits in RANGE_ITEMS:
            if src == source and src in tables:
                table, keys = tables[src]
                yield {"指标": label, **value_range(table, column, keys, scale), "位数": digits}

    rows = list(item_rows("metrics"))
    for model in metrics["模型"].unique():
        part = metrics[metrics["模型"] == model]
        rows.append({"指标": f"月均单边换手率(%)，{model}", **value_range(part, "月均单边换手率", ["信息集"], 100),
                     "位数": 2})
    for source in ["ic", "incremental", "quintiles", "stuck"]:
        rows.extend(item_rows(source))
    return pd.DataFrame(rows)


def ranges_table(ranges: pd.DataFrame) -> pd.DataFrame:
    """把summary_ranges的结果转成可直接写进summary.md的表：数值按各项的位数转成文字，去掉位数列。"""
    out = ranges.drop(columns="位数").astype({"最小值": object, "最大值": object})
    for col in ["最小值", "最大值"]:
        out[col] = [f"{v:.{d}f}" for v, d in zip(ranges[col], ranges["位数"])]
    return out
