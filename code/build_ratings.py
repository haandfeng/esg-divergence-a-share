"""整理六家机构的ESG评级，生成每个月末当时可得的评级，并计算ESG评分水平和三种评级分歧度量。

数据来自作者购买的第三方整理数据，原样存于data/raw/xc1_esg/ESG合集/，来源见data/数据来源记录.md。
机构与刻度：
- 有连续得分的用得分：华证综合得分（季度）、Wind综合得分、彭博ESG得分、富时罗素ESG得分。
- 只有等级的换成从低到高的序数：商道融绿、盟浪。
- 同一股票同一期有两条评级的，取值相同保留一条，取值不同全部删掉。这类重复来自代码对应错误，
  例如富时把远东股份记在视觉中国的代码000681下。

可得日（研究设计见.scratch/midterm/issues/27-experiment-redesign.md“选定的设计”）：
- 每期评级记一个期末月份：华证为评级日期所在月，年度评级第t年记为t年12月。
- 华证第L期从L之后第三个月末起用；Wind、商道融绿、盟浪第t年从t+1年1月末起用；
  彭博、富时从t+1年7月末起用。LAG_MONTHS是期末月份到起用月份相差的月数。
- 每家机构只用正式实时发布以后的评级，起点见FIRST_LIVE。商道融绿等级记为“0”的51条是2025年新上市股票
  还没有评级的占位，当缺失处理。
- 每个月末，每家机构取当时最新可得的一期；股票在这一期没有评级就视为没有，不沿用更早一期。
- 三个时点变体（VARIANTS）：华证期末后第二个月末起用；年度评级推迟一个季度；包含Wind和富时发布前回算的年份。

度量，每个月末在共同有效样本内计算。共同有效样本是研究样本（monthly_panel的sample，即中证800
成分股剔除金融、ST和月末停牌）中当时至少有MIN_AGENCIES家机构可得评级的股票：
- 主口径：每家机构的得分在共同有效样本内换成排名百分位(名次−0.5)/n，并列取平均名次。
  esg_level为一只股票各家百分位的均值，div_sd为样本标准差（除以k−1）。
- 辅助一div_resid：每家的百分位先对行业哑变量（证监会行业）和对数流通市值做截面回归，
  用残差算各家之间的样本标准差。
- 辅助二，单因子模型：z为百分位的逆正态变换；由z的两两相关矩阵的第一主成分得载荷λ，ψ=1−λ²；
  共识esg_consensus_fm=Σ(λ/ψ)z/Σ(λ²/ψ)，分歧div_fm=√(Σ(z−λ×共识)²/ψ÷k)，k为该股票有评级的机构数。

输出：
- data/processed/ratings_pit.parquet：variant、month_end、code、agency、period_end（所用一期的期末月份）、
  available_month（这一期起用的月份）、score（原始得分或序数）。只含当月中证800成分股。
- data/processed/esg_measures.parquet：每个月末每只研究样本股票一行。主口径列无后缀，
  变体列加后缀_hz2m、_lag1q、_backfill：n_agencies、in_common、esg_level、div_sd、div_resid、
  esg_consensus_fm、div_fm。
- data/processed/ratings_summary.md：各机构每年覆盖数、每月共同有效样本数、度量之间的相关、
  与淘宝分歧包的秩相关。
运行：uv run python code/build_ratings.py（先运行build_panel.py）

补充样本（--long，ADR 0014）：读monthly_panel_long.parquet，从2015年1月末起算，可得日规则和度量不变，
输出ratings_pit_long.parquet、esg_measures_long.parquet、ratings_summary_long.md，主样本的文件不变。
运行：uv run python code/build_ratings.py --long（先运行build_panel.py --long）
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from common import PROCESSED, RAW, to_ns, write_parquet
from factors import to_bs_code
from long_sample import LONG_FIRST
from run_factor_tests import to_markdown

XC1 = RAW / "xc1_esg" / "ESG合集"
TAOBAO = RAW / "taobao_esg_div" / "esg分歧及分项分歧最终数据09-24年.dta"

AGENCIES = ["hz", "wind", "sd", "ml", "bbg", "ftse"]
AGENCY_NAMES = {"hz": "华证", "wind": "Wind", "sd": "商道融绿", "ml": "盟浪", "bbg": "彭博", "ftse": "富时"}

# 期末月份到起用月份相差的月数
LAG_MONTHS = {"hz": 3, "wind": 1, "sd": 1, "ml": 1, "bbg": 7, "ftse": 7}
ANNUAL = ["wind", "sd", "ml", "bbg", "ftse"]

# 各机构第一期正式实时发布的评级（期末月份），依据见docs/data-notes.md“购买的ESG评级数据”一节。
# - Wind 2021年6月正式发布，第一条可用的是2021年评级，2022年1月末起用（Wind官方FAQ）；2018至2020年是发布前回算。
# - 富时2019年12月23日才新增约800只A股（LSEG新闻稿），第一条可用的是2019年评级，2020年7月末起用；
#   2018年评级只有31条，不用。
# - 华证、商道融绿、盟浪、彭博的实时发布年份没查到，按数据起始期处理，是假设。
FIRST_LIVE = {
    "hz": pd.Period("2009-01", "M"),
    "wind": pd.Period("2021-12", "M"),
    "sd": pd.Period("2015-12", "M"),
    "ml": pd.Period("2014-12", "M"),
    "bbg": pd.Period("2006-12", "M"),
    "ftse": pd.Period("2019-12", "M"),
}
FIRST_LIVE_ASSUMED = {"hz": True, "wind": False, "sd": True, "ml": True, "bbg": True, "ftse": False}

# 时点变体：对LAG_MONTHS和FIRST_LIVE的改动
VARIANTS = {
    "main": {"lag": {}, "first_live": {}},
    "hz2m": {"lag": {"hz": 2}, "first_live": {}},
    "lag1q": {"lag": {a: LAG_MONTHS[a] + 3 for a in ANNUAL}, "first_live": {}},
    # 含回算年份：Wind和富时从数据起始的2018年评级起，照年度规则起用
    "backfill": {"lag": {}, "first_live": {"wind": pd.Period("2018-12", "M"), "ftse": pd.Period("2018-12", "M")}},
}
SUFFIX = {"main": "", "hz2m": "_hz2m", "lag1q": "_lag1q", "backfill": "_backfill"}

MIN_AGENCIES = 3
FIRST_MONTH, LAST_MONTH = pd.Period("2019-01", "M"), pd.Period("2025-12", "M")
MEASURES = ["n_agencies", "in_common", "esg_level", "div_sd", "div_resid", "esg_consensus_fm", "div_fm"]

# 只有等级的机构，等级从低到高排列，序数为位置加1
GRADE_SCALES = {
    "sd": ["D", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"],
    "ml": ["D", "C", "CC", "CCC", "B-", "B", "B+", "BB-", "BB", "BB+",
           "BBB-", "BBB", "BBB+", "A-", "A", "A+", "AA-", "AA", "AA+", "AAA"],
}
# ψ=1−λ²的下限，防止载荷接近1时权重发散
PSI_FLOOR = 0.05


# ---------- 原始数据 ----------

def grade_to_ordinal(grades: pd.Series, agency: str) -> pd.Series:
    """把等级换成序数；空值、"0"和不在等级表里的取值为缺失。"""
    order = {g: i + 1 for i, g in enumerate(GRADE_SCALES[agency])}
    return grades.astype(str).str.strip().map(order).astype(float)


def stock_code(stkcd: pd.Series) -> pd.Series:
    """数字股票代码转BaoStock格式；北交所、B股等为缺失。"""
    return to_bs_code(stkcd.astype("int64").astype(str))


def dedupe_ratings(r: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """同一机构、股票、期次有多条时：取值都相同保留一条，否则全删。返回结果和删掉的行数。"""
    key = ["agency", "code", "period_end"]
    r = r.drop_duplicates(key + ["score"])
    conflict = r.duplicated(key, keep=False)
    return r[~conflict].reset_index(drop=True), int(conflict.sum())


def annual(df: pd.DataFrame, agency: str, code_col: str, year_col: str, score: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"agency": agency, "code": stock_code(df[code_col]),
                         "period_end": pd.PeriodIndex([pd.Period(f"{y}-12", "M") for y in df[year_col]]),
                         "score": score.astype(float).to_numpy()})


def load_ratings() -> tuple[pd.DataFrame, dict]:
    """读六家机构的评级，返回agency、code、period_end、score，以及各类删掉的行数。"""
    hz = pd.read_stata(XC1 / "华证ESG" / "华证ESG季度.dta")
    wind = pd.read_stata(XC1 / "Wind ESG" / "WindESG评级2018-2025年.dta")
    sd = pd.read_stata(XC1 / "商道融绿ESG" / "商道融绿ESG评级数据整理.dta")
    ml = pd.read_excel(XC1 / "盟浪ESG" / "盟浪ESG.xlsx")
    bbg = pd.read_stata(XC1 / "彭博ESG" / "彭博ESG数据.dta")
    ftse = pd.read_stata(XC1 / "富时罗素ESG" / "富时罗素ESG.dta")
    frames = [
        pd.DataFrame({"agency": "hz", "code": stock_code(hz["stkcd"]),
                      "period_end": pd.PeriodIndex(hz["评级日期"], freq="M"), "score": hz["综合得分"]}),
        annual(wind, "wind", "stkcd", "year", wind["WindESG综合得分"]),
        annual(sd, "sd", "stkcd", "year", grade_to_ordinal(sd["商道融绿ESG评级"], "sd")),
        annual(ml, "ml", "证券代码", "年份", grade_to_ordinal(ml["盟浪ESG评级"], "ml")),
        annual(bbg, "bbg", "stkcd", "year", bbg["ESG得分"]),
        annual(ftse, "ftse", "stkcd", "year", ftse["富时罗素ESG得分"]),
    ]
    r = pd.concat(frames, ignore_index=True)
    stats = {"缺得分或等级无效": r["score"].isna().groupby(r["agency"]).sum().to_dict(),
             "非沪深A股代码": r["code"].isna().groupby(r["agency"]).sum().to_dict()}
    r = r.dropna(subset=["code", "score"])
    r, stats["同期重复且取值不同"] = dedupe_ratings(r)
    return r, stats


# ---------- 可得日和最新可得评级 ----------

def variant_rules(variant: str | dict) -> dict:
    """variant为VARIANTS里的名字，或同样格式的{"lag": {...}, "first_live": {...}}（ADR 0015等加做用）。"""
    return VARIANTS[variant] if isinstance(variant, str) else variant


def available_month(agency: str, period_end: pd.Period, variant: str | dict = "main") -> pd.Period:
    """一期评级起用的月份。"""
    lag = variant_rules(variant)["lag"].get(agency, LAG_MONTHS[agency])
    return period_end + lag


def first_live(agency: str, variant: str | dict) -> pd.Period:
    return variant_rules(variant)["first_live"].get(agency, FIRST_LIVE[agency])


def latest_available(ratings: pd.DataFrame, months, variant: str | dict = "main") -> pd.DataFrame:
    """每个月末、每家机构当时最新可得的一期评级。

    ratings：agency、code、period_end、score。months：月份（Period）列表。
    variant：VARIANTS里的名字，或对LAG_MONTHS、FIRST_LIVE改动的字典，见variant_rules。
    返回month、agency、code、period_end、available_month、score。
    """
    out = []
    for agency, g in ratings.groupby("agency"):
        periods = sorted(p for p in g["period_end"].unique() if p >= first_live(agency, variant))
        if not periods:
            continue
        avail = {p: available_month(agency, p, variant) for p in periods}
        chosen = {}
        for m in months:
            usable = [p for p in periods if avail[p] <= m]
            if usable:
                chosen[m] = usable[-1]
        if not chosen:
            continue
        pick = pd.DataFrame({"month": list(chosen), "period_end": list(chosen.values())})
        part = pick.merge(g, on="period_end")
        part["available_month"] = part["period_end"].map(avail)
        out.append(part)
    cols = ["month", "agency", "code", "period_end", "available_month", "score"]
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.concat(out, ignore_index=True)[cols]


# ---------- 度量 ----------

def percentile_rank(s: pd.Series) -> pd.Series:
    """截面排名百分位(名次−0.5)/n，并列取平均名次，取值在(0,1)内，可做逆正态变换。"""
    return (s.rank(method="average") - 0.5) / s.notna().sum()


def residualize(y: pd.Series, industry: pd.Series, ln_mcap: pd.Series) -> pd.Series:
    """y对行业哑变量和对数市值做最小二乘回归的残差；有缺失的行残差为缺失。"""
    ok = y.notna() & industry.notna() & ln_mcap.notna()
    out = pd.Series(np.nan, index=y.index)
    if ok.sum() == 0:
        return out
    X = pd.get_dummies(industry[ok], dtype=float)  # 每个行业一列，不另加常数项
    X["ln_mcap"] = ln_mcap[ok]
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y[ok].to_numpy(dtype=float), rcond=None)
    out[ok] = y[ok].to_numpy() - X.to_numpy() @ beta
    return out


def one_factor_loadings(corr: np.ndarray) -> np.ndarray:
    """相关矩阵第一主成分的载荷λ=特征向量×√特征值，方向取载荷之和为正。"""
    values, vectors = np.linalg.eigh(corr)
    lam = vectors[:, -1] * np.sqrt(values[-1])
    return lam if lam.sum() >= 0 else -lam


def factor_scores(z: pd.DataFrame, lam: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """单因子模型下的共识和分歧，只对每只股票有评级的机构求和。z：股票×机构。"""
    psi = np.maximum(1 - lam ** 2, PSI_FLOOR)
    has = z.notna().to_numpy()
    zz = z.fillna(0).to_numpy()
    num = (zz * (lam / psi)).sum(axis=1)
    den = (has * (lam ** 2 / psi)).sum(axis=1)
    consensus = num / den
    resid = (zz - lam * consensus[:, None]) * has
    disagreement = np.sqrt((resid ** 2 / psi).sum(axis=1) / has.sum(axis=1))
    return pd.Series(consensus, index=z.index), pd.Series(disagreement, index=z.index)


def z_correlation(pct: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """百分位做逆正态变换得z，返回z和各机构z的两两相关矩阵。

    每对只用两家都有评级的股票；算不出的相关记为0，对角线为1。
    """
    z = pct.apply(norm.ppf)
    corr = z.corr().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(corr, 1.0)
    return z, corr


def month_measures(scores: pd.DataFrame, cov: pd.DataFrame, min_agencies: int) -> pd.DataFrame:
    """一个月末的度量。scores：股票×机构的原始得分；cov：同一索引的industry、ln_mcap。"""
    n = scores.notna().sum(axis=1)
    out = pd.DataFrame({"n_agencies": n, "in_common": n >= min_agencies}, index=scores.index)
    common = scores[out["in_common"]]
    if common.empty:  # 补充样本时点变体的早期月份可能整月不足MIN_AGENCIES家
        return out.reindex(columns=MEASURES)
    pct = common.apply(percentile_rank)
    out["esg_level"] = pct.mean(axis=1)
    out["div_sd"] = pct.std(axis=1, ddof=1)

    resid = pct.apply(lambda col: residualize(col, cov.loc[pct.index, "industry"], cov.loc[pct.index, "ln_mcap"]))
    out["div_resid"] = resid.std(axis=1, ddof=1).where(resid.notna().sum(axis=1) >= min_agencies)

    z, corr = z_correlation(pct)
    consensus, disagreement = factor_scores(z, one_factor_loadings(corr))
    out["esg_consensus_fm"] = consensus
    out["div_fm"] = disagreement
    return out


def compute_measures(pit: pd.DataFrame, pool: pd.DataFrame, min_agencies: int = MIN_AGENCIES) -> pd.DataFrame:
    """每个月末在共同有效样本内计算度量。

    pit：month、agency、code、score；pool：month、code、industry、ln_mcap，即研究样本。
    返回pool的month、code加MEASURES各列；不在共同有效样本内的股票度量为缺失。
    """
    wide = (pit.merge(pool[["month", "code"]], on=["month", "code"])
            .pivot_table(index=["month", "code"], columns="agency", values="score"))
    cov = pool.set_index(["month", "code"])[["industry", "ln_mcap"]]
    parts = []
    for month, g in wide.groupby(level="month"):
        g = g.droplevel("month").dropna(axis=1, how="all")
        m = month_measures(g, cov.loc[month].reindex(g.index), min_agencies)
        m.insert(0, "month", month)
        parts.append(m.reset_index())
    measures = pd.concat(parts, ignore_index=True)
    out = pool[["month", "code"]].merge(measures, on=["month", "code"], how="left")
    out["n_agencies"] = out["n_agencies"].fillna(0).astype(int)
    out["in_common"] = out["in_common"].astype("boolean").fillna(False).astype(bool)
    return out


# ---------- 核对 ----------

def coverage_tables(pit: pd.DataFrame, measures: pd.DataFrame) -> list[str]:
    lines = ["## 各机构每年1月末可得评级的研究样本股票数（主口径）", ""]
    jan = pit[(pit["variant"] == "main") & (pit["in_pool"]) & (pit["month"].dt.month == 1)]
    tab = jan.groupby([jan["month"].dt.year, "agency"]).size().unstack().reindex(columns=AGENCIES)
    tab.columns = [AGENCY_NAMES[a] for a in tab.columns]
    tab.insert(0, "研究样本", measures[measures["month"].dt.month == 1].groupby(
        measures["month"].dt.year).size())
    lines += [to_markdown(tab.fillna(0).astype(int).rename_axis("年份").reset_index()), ""]
    lines += ["## 每月共同有效样本数", ""]
    cnt = pd.DataFrame({v: measures.groupby("month")[f"in_common{SUFFIX[v]}"].sum() for v in VARIANTS})
    by_year = cnt.groupby(cnt.index.year).agg(["min", "max"])
    by_year.columns = [f"{v}_{s}" for v, s in by_year.columns]
    lines += [to_markdown(by_year.rename_axis("年份").reset_index()), ""]
    return lines


def correlation_lines(measures: pd.DataFrame) -> list[str]:
    lines = []
    for v in VARIANTS:
        cols = [f"{c}{SUFFIX[v]}" for c in ["esg_level", "div_sd", "div_resid", "div_fm", "esg_consensus_fm"]]
        monthly = [g[cols].corr(method="spearman") for _, g in measures[measures[f"in_common{SUFFIX[v]}"]]
                   .groupby("month")]
        avg = sum(monthly) / len(monthly)
        avg.index = avg.columns = ["评分水平", "标准差", "残差标准差", "单因子分歧", "单因子共识"]
        lines += [f"## 度量之间截面秩相关的月度平均（{v}）", "", to_markdown(avg.rename_axis("").reset_index()), ""]
    return lines


def taobao_lines(measures: pd.DataFrame) -> list[str]:
    """淘宝包第t年的分歧与主口径t+1年1月末的标准差分歧的截面秩相关。"""
    t = pd.read_stata(TAOBAO)
    t["code"] = stock_code(t["股票代码"])
    jan = measures[measures["in_common"] & (measures["month"].dt.month == 1)].copy()
    jan["年份"] = jan["month"].dt.year - 1
    # 用淘宝包里除CNRDS外五家缩放到1至10的得分，只对有值的机构、至少MIN_AGENCIES家时重算标准差
    scaled = t[["华证综合得分_10", "WindESG综合得分_10", "商道融绿ESG得分_10", "彭博ESG_10", "富时罗素ESG得分_10"]]
    t["五家重算"] = scaled.std(axis=1, ddof=1).where(scaled.notna().sum(axis=1) >= MIN_AGENCIES)
    m = jan.merge(t, on=["code", "年份"])
    cols = ["ESGdif6", "ESGdif5", "ESGdif4", "ESG_uncertainty", "五家重算"]
    rows = {y: {c: g["div_sd"].corr(g[c], method="spearman") for c in cols} | {"股票数": len(g)}
            for y, g in m.groupby("年份")}
    tab = pd.DataFrame(rows).T
    tab.index.name = "淘宝包年份"
    return ["## 与淘宝分歧包的截面秩相关", "",
            "淘宝包第t年的分歧变量与本脚本t+1年1月末的div_sd（主口径，共同有效样本）。",
            "淘宝包含CNRDS、不含盟浪，缺评级填0，口径不同，只用来核对方向和量级。",
            "五家重算：淘宝包华证、Wind、商道融绿、彭博、富时缩放后得分的标准差，不填0、不含CNRDS。", "",
            to_markdown(tab.reset_index()), ""]


# ---------- 主程序 ----------

def main():
    parser = argparse.ArgumentParser(description="整理评级并计算度量")
    parser.add_argument("--long", action="store_true", help="补充样本：从2015年1月末起，输出文件名加_long")
    args = parser.parse_args()
    suffix = "_long" if args.long else ""
    first_month = LONG_FIRST if args.long else FIRST_MONTH

    ratings, stats = load_ratings()
    print("读入评级：", ratings.groupby("agency").size().to_dict())
    print("剔除：", stats)

    panel = pd.read_parquet(PROCESSED / f"monthly_panel{suffix}.parquet",
                            columns=["month_end", "code", "sample", "industry", "ln_mcap"])
    panel["month"] = panel["month_end"].dt.to_period("M")
    panel = panel[(panel["month"] >= first_month) & (panel["month"] <= LAST_MONTH)]
    months = sorted(panel["month"].unique())
    month_end = panel.drop_duplicates("month").set_index("month")["month_end"]
    pool = panel[panel["sample"]].reset_index(drop=True)

    pits, measures = [], pool[["month", "code"]].copy()
    for v in VARIANTS:
        pit = latest_available(ratings, months, v)
        pit = pit.merge(panel[["month", "code", "sample"]], on=["month", "code"])  # 只留当月成分股
        m = compute_measures(pit.drop(columns="sample"), pool)
        measures = measures.merge(m.rename(columns={c: f"{c}{SUFFIX[v]}" for c in MEASURES}),
                                  on=["month", "code"], how="left")
        pits.append(pit.rename(columns={"sample": "in_pool"}).assign(variant=v))
        print(f"{v}：每月共同有效样本{m.groupby('month')['in_common'].sum().min()}至"
              f"{m.groupby('month')['in_common'].sum().max()}只")

    pit = pd.concat(pits, ignore_index=True)
    pit["month_end"] = to_ns(pit["month"].map(month_end))
    measures.insert(0, "month_end", to_ns(measures["month"].map(month_end)))

    pit_out = pit.assign(period_end=pit["period_end"].astype(str),
                         available_month=pit["available_month"].astype(str))
    write_parquet(pit_out[["variant", "month_end", "code", "agency", "period_end", "available_month", "score"]],
                  PROCESSED / f"ratings_pit{suffix}.parquet", index=False)
    write_parquet(measures.drop(columns="month"), PROCESSED / f"esg_measures{suffix}.parquet", index=False)

    pit["month"] = pit["month_end"]
    measures["month"] = measures["month_end"]
    assumed = [AGENCY_NAMES[a] for a, flag in FIRST_LIVE_ASSUMED.items() if flag]
    lines = ["# 评级整理核对", "",
             f"样本期{first_month}至{LAST_MONTH}，共同有效样本要求至少{MIN_AGENCIES}家机构有评级。",
             f"实时发布起点按数据起始期假设的机构：{'、'.join(assumed)}。",
             f"读入时剔除：{stats}", ""]
    lines += coverage_tables(pit, measures) + correlation_lines(measures) + taobao_lines(measures)
    (PROCESSED / f"ratings_summary{suffix}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
