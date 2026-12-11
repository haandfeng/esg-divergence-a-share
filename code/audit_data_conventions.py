"""核对当前主样本的评级刻度、缺失、复权收益和可得时间；不改输入或回测。

运行：.venv/bin/python code/audit_data_conventions.py
输出：results/data_conventions_audit/。评级的机械滞后核对不等于历史公开日已核实。
"""
import json

import numpy as np
import pandas as pd

from build_panel import FACTORS, load_reports
from build_ratings import (AGENCIES, FIRST_LIVE_ASSUMED, GRADE_SCALES, MIN_AGENCIES,
                           SUFFIX, VARIANTS, XC1, first_live, load_ratings)
from common import PROCESSED, RAW, ROOT
from factors import report_asof, stock_monthly

OUT = ROOT / "results" / "data_conventions_audit"
KEY = ["month_end", "code"]
FORMULA_TOL = 1e-5  # pctChg的原始小数位数有限，允许舍入误差
SOURCES = {
    "复权算法": "https://www.baostock.com/helpdocs/pdf/BaoStock%E5%A4%8D%E6%9D%83%E5%9B%A0%E5%AD%90%E7%AE%80%E4%BB%8B.pdf",
    "华证FAQ": "https://www.chindices.com/esg-faq.html",
    "凯赛午后停牌公告": "https://epaper.stcn.com/con/202306/26/content_2498558.html",
}


def mismatches(actual, expected, tol=1e-12):
    """计数值差异，同时检查缺失位置，避免把NaN和0误当成相同。"""
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    if a.shape != b.shape:
        raise ValueError("比较数组的形状不一致")
    return int((~np.isclose(a, b, atol=tol, rtol=0, equal_nan=True)).sum())


def daily_return_anomalies(daily):
    """列出有价格时pctChg与close/preclose不一致的记录，不自动决定哪个字段正确。"""
    d = daily.sort_values(["code", "date"]).copy()
    d["formula_ret"] = d["close"] / d["preclose"] - 1
    d["absolute_difference"] = (d["ret"] - d["formula_ret"]).abs()
    d["first_observation"] = ~d["code"].duplicated()
    cols = ["code", "date", "close", "preclose", "ret", "formula_ret",
            "absolute_difference", "tradestatus", "first_observation"]
    return d.loc[d["absolute_difference"] > FORMULA_TOL, cols].reset_index(drop=True)


def independent_measures(pit, pool):
    """独立重算主度量：缺评级保持NaN；只在至少三家评级的样本内做各机构截面排名。"""
    idx = pd.MultiIndex.from_frame(pool[KEY])
    wide = pit.pivot(index=KEY, columns="agency", values="score").reindex(idx)
    count = wide.notna().sum(axis=1)
    common = count >= MIN_AGENCIES
    valid = wide.loc[common]
    ranks = valid.groupby(level="month_end").rank(method="average")
    denominators = valid.notna().groupby(level="month_end").transform("sum")
    pct = (ranks - 0.5) / denominators
    out = pd.DataFrame({"n_agencies": count, "in_common": common}, index=idx)
    out["esg_level"] = pct.mean(axis=1)
    out["div_sd"] = pct.std(axis=1, ddof=1)
    return out.reset_index()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet")
    measures = pd.read_parquet(PROCESSED / "esg_measures.parquet")
    pit = pd.read_parquet(PROCESSED / "ratings_pit.parquet")
    daily = pd.read_parquet(PROCESSED / "daily.parquet")
    raw, cleaning = load_ratings()
    checks, facts = [], {"cleaning": cleaning, "sources": SOURCES}

    def check(name, bad, detail=""):
        checks.append({"检查项": name, "状态": "通过" if int(bad) == 0 else "异常",
                       "异常数": int(bad), "说明": detail})

    for name, df, keys in [("日线", daily, ["date", "code"]), ("月度面板", panel, KEY),
                           ("评级度量", measures, KEY),
                           ("时点评级", pit, ["variant", *KEY, "agency"])]:
        check(f"{name}主键唯一", df.duplicated(keys).sum())

    # 刻度及原始记录的去重处理。
    grade_rows = []
    for agency, path, col in [
        ("sd", XC1 / "商道融绿ESG" / "商道融绿ESG评级数据整理.dta", "商道融绿ESG评级"),
        ("ml", XC1 / "盟浪ESG" / "盟浪ESG.xlsx", "盟浪ESG评级"),
    ]:
        frame = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_stata(path)
        labels = frame[col].astype(str).str.strip()
        allowed = set(GRADE_SCALES[agency]) | {"0", "", "nan", "None", "<NA>"}
        check(f"{agency}无未识别的非空等级", (~labels.isin(allowed)).sum())
        grade_rows.extend({"机构": agency, "原始等级": label, "条数": int(n)}
                          for label, n in labels.value_counts(dropna=False).items())
    pd.DataFrame(grade_rows).to_csv(OUT / "grade_values.csv", index=False)
    facts["cleaned_scores"] = raw.groupby("agency")["score"].agg(["size", "min", "max"]).to_dict("index")

    # 从原始评级查回每一个已保存的时点值，检查四个已登记时点口径。
    raw = raw.assign(period_end=raw["period_end"].astype(str)).rename(columns={"score": "raw_score"})
    saved = pit.merge(raw, on=["agency", "code", "period_end"], how="left", validate="many_to_one")
    check("时点评级可查回原始有效记录", saved["raw_score"].isna().sum())
    check("时点评级得分与原始记录一致", mismatches(saved["score"], saved["raw_score"]))
    pool = panel.loc[panel["sample"] & panel["month_end"].between("2019-01-01", "2025-12-31")].copy()
    variant_rows = []
    for variant, rules in VARIANTS.items():
        p = pit[pit["variant"] == variant].copy()
        period = pd.PeriodIndex(p["period_end"], freq="M")
        used = pd.PeriodIndex(p["available_month"], freq="M")
        decision = pd.DatetimeIndex(p["month_end"]).to_period("M")
        check(f"{variant}未早于登记的起用月份", (used > decision).sum())
        bad_lag = bad_first = bad_latest = 0
        for agency, g in p.groupby("agency"):
            loc = p.index.get_indexer(g.index)
            lag = rules["lag"].get(agency, {"hz": 3, "wind": 1, "sd": 1, "ml": 1, "bbg": 7, "ftse": 7}[agency])
            bad_lag += int(((period[loc] + lag) != used[loc]).sum())
            bad_first += int((period[loc] < first_live(agency, variant)).sum())
            possible = sorted(pd.Period(x, "M") for x in raw.loc[raw["agency"] == agency, "period_end"].unique()
                              if pd.Period(x, "M") >= first_live(agency, variant))
            for month, at_month in g.groupby("month_end"):
                eligible = [x for x in possible if x + lag <= month.to_period("M")]
                if not eligible:
                    bad_latest += len(at_month)
                else:
                    bad_latest += int((at_month["period_end"] != str(eligible[-1])).sum())
        check(f"{variant}起用月份符合登记滞后", bad_lag)
        check(f"{variant}未使用登记起点以前的回算年份", bad_first)
        check(f"{variant}使用机构最新可得期次", bad_latest)
        expected = independent_measures(p, pool)
        suffix = SUFFIX[variant]
        got = measures[KEY + [c + suffix for c in ["n_agencies", "in_common", "esg_level", "div_sd"]]]
        got = got.rename(columns={c + suffix: c for c in ["n_agencies", "in_common", "esg_level", "div_sd"]})
        joined = expected.merge(got, on=KEY, how="outer", suffixes=("_expected", "_saved"),
                                validate="one_to_one", indicator=True)
        check(f"{variant}度量股票月份完整", (joined["_merge"] != "both").sum())
        for col in ["n_agencies", "in_common", "esg_level", "div_sd"]:
            check(f"{variant}独立复算{col}", mismatches(joined[col + "_saved"], joined[col + "_expected"]))
        variant_rows.append({"口径": variant, "评级行数": len(p),
                             "共同有效股票月份": int(expected["in_common"].sum())})
    pd.DataFrame(variant_rows).to_csv(OUT / "variant_checks.csv", index=False)

    # 缺失和统一样本：不以未来收益是否存在定义sample。
    check("sample只由当时行业、ST和交易状态决定", mismatches(
        panel["sample"], ~panel["is_financial"] & ~panel["is_st"] & panel["traded"]))
    joined = pool.merge(measures, on=KEY, validate="one_to_one")
    common = joined[joined["in_common"]].copy()
    complete = common[FACTORS].notna().all(axis=1)
    facts["sample"] = {"panel_rows": len(panel), "research_rows_2019_2025": len(pool),
                       "common_rows": len(common), "factor_complete_rows": int(complete.sum()),
                       "factor_missing_rows": int((~complete).sum())}
    missing = pd.DataFrame({"变量": FACTORS, "缺失股票月份": common[FACTORS].isna().sum().to_numpy(),
                            "缺失比例": common[FACTORS].isna().mean().to_numpy()})
    missing.to_csv(OUT / "factor_missing.csv", index=False)
    yearly = common.assign(年份=common["month_end"].dt.year, 完整=complete).groupby("年份").agg(
        共同有效股票月份=("code", "size"), 因子完整股票月份=("完整", "sum"))
    yearly.to_csv(OUT / "sample_by_year.csv")
    check("共同有效样本月度标签完整", common["ret_next"].isna().sum())
    quarter = common[common["month_end"].dt.month.isin([1, 4, 7, 10])]
    check("共同有效样本季度标签完整", quarter["ret_3m"].isna().sum())
    check("共同有效样本传统因子无无穷值", np.isinf(common[FACTORS].to_numpy(float)).sum())

    # 财报实际原始pubDate与面板asof的对应，不只检查加工后的日期大小。
    reports = load_reports([RAW / "baostock"])
    expected = report_asof(panel, reports)
    fin = panel.merge(expected, on=KEY, suffixes=("_saved", "_expected"), validate="one_to_one")
    for col in ["report_period", "report_avail_date"]:
        a, b = fin[col + "_saved"], fin[col + "_expected"]
        check(f"财报{col}复算一致", (~(a.eq(b) | (a.isna() & b.isna()))).sum())
    for col in ["rev_growth", "np_growth", "debt_ratio"]:
        check(f"财报{col}复算一致", mismatches(fin[col + "_saved"], fin[col + "_expected"]))
    check("财报公告日严格早于建仓日", (panel["report_avail_date"] >= panel["month_end"]).sum())
    for name in ["profit", "balance"]:
        frames = [pd.read_parquet(f) for f in (RAW / "baostock" / "financials" / name).glob("*.parquet")]
        table = pd.concat(frames, ignore_index=True)
        pub, period = pd.to_datetime(table["pubDate"]), pd.to_datetime(table["statDate"])
        check(f"{name}原始公告日期无缺失或早于报告期", (pub.isna() | (pub <= period)).sum())

    # 价格与收益。半日停牌仍有收益，不能把tradestatus=0一律强制改成0。
    check("正常交易日无缺失收益", ((daily["tradestatus"] == 1) & daily["ret"].isna()).sum())
    check("有交易的日期无缺失或非正价格", ((daily["tradestatus"] == 1) & (
        daily[["close", "preclose"]].isna().any(axis=1) | (daily[["close", "preclose"]] <= 0).any(axis=1))).sum())
    anomalies = daily_return_anomalies(daily)
    anomalies.to_csv(OUT / "daily_return_anomalies.csv", index=False)
    half_day = daily.loc[(daily["tradestatus"] == 0) & (daily["ret"].fillna(0).abs() > 1e-8)]
    half_day.to_csv(OUT / "suspension_with_return.csv", index=False)
    facts["daily"] = {"rows": len(daily), "stocks": int(daily["code"].nunique()),
                      "missing_return": int(daily["ret"].isna().sum()),
                      "formula_anomalies": len(anomalies), "suspension_with_return": len(half_day)}
    changes = []
    calendar = pd.DatetimeIndex(sorted(panel["month_end"].unique()))
    fields = ["ret_next", "ret_3m", "rev_1m", "mom_12_1", "vol_20d", "turn_20d"]
    # 仅作影响诊断：把异常涨跌幅替换为价格公式重算，不覆盖任何行情或面板。
    for code, issues in anomalies.groupby("code"):
        stock = daily[daily["code"] == code].copy()
        alternative = stock.copy()
        mask = alternative["date"].isin(issues["date"])
        alternative.loc[mask, "ret"] = alternative.loc[mask, "close"] / alternative.loc[mask, "preclose"] - 1
        a, b = stock_monthly(stock, calendar), stock_monthly(alternative, calendar)
        included = panel.loc[(panel["code"] == code) & panel["month_end"].between("2019-01-01", "2025-12-31"), "month_end"]
        for col in fields:
            bad = mismatches(a.reindex(included)[col], b.reindex(included)[col])
            changes.append({"code": code, "变量": col, "当前面板股票月份": len(included), "变化数": bad})
    impact = pd.DataFrame(changes)
    impact.to_csv(OUT / "daily_anomaly_impact.csv", index=False)
    check("异常涨跌幅替换未影响当前研究期的价格因子和标签", impact["变化数"].sum(),
          "诊断替换仅在内存中执行；未修改数据。")
    facts["unverified_first_live"] = [a for a in AGENCIES if FIRST_LIVE_ASSUMED[a]]
    table = pd.DataFrame(checks)
    table.to_csv(OUT / "checks.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(facts, ensure_ascii=False, indent=2))
    if (table["状态"] == "异常").any():
        raise RuntimeError("发现未通过的核对项，详见checks.csv；未修改输入。")


if __name__ == "__main__":
    run()
