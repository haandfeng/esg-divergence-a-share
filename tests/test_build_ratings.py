"""build_ratings.py的单元测试：可得日、最新可得评级的选取和三种分歧度量，预期值都是手算的。"""
import numpy as np
import pandas as pd
import pytest

from build_ratings import (VARIANTS, available_month, compute_measures, dedupe_ratings, factor_scores,
                           grade_to_ordinal, latest_available, one_factor_loadings, percentile_rank,
                           residualize, stock_code, z_correlation)


def P(s):
    return pd.Period(s, "M")


# ---------- 可得日 ----------

@pytest.mark.parametrize("agency, period_end, variant, expected", [
    # 华证评级日期为L：主口径L之后第三个月末起用，变体第二个月末
    ("hz", "2024-07", "main", "2024-10"),
    ("hz", "2024-07", "hz2m", "2024-09"),
    ("hz", "2024-10", "main", "2025-01"),
    # 年度评级第t年记为t年12月：Wind、商道融绿、盟浪t+1年1月末，推迟一个季度为4月末
    ("wind", "2021-12", "main", "2022-01"),
    ("sd", "2021-12", "lag1q", "2022-04"),
    ("ml", "2021-12", "hz2m", "2022-01"),
    # 彭博、富时t+1年7月末，推迟一个季度为10月末
    ("bbg", "2023-12", "main", "2024-07"),
    ("ftse", "2023-12", "lag1q", "2024-10"),
    # 推迟一个季度只针对年度评级，华证不变
    ("hz", "2024-07", "lag1q", "2024-10"),
])
def test_available_month(agency, period_end, variant, expected):
    assert available_month(agency, P(period_end), variant) == P(expected)


# ---------- 最新可得评级 ----------

def ratings(rows):
    return pd.DataFrame(rows, columns=["agency", "code", "period_end", "score"]).assign(
        period_end=lambda d: d["period_end"].map(P))


def test_latest_available_picks_latest_period_usable_at_month():
    r = ratings([
        ("hz", "sh.600000", "2018-07", 70.0),
        ("hz", "sh.600000", "2018-10", 71.0),
        ("hz", "sh.600000", "2019-01", 72.0),
        ("hz", "sz.000001", "2018-07", 60.0),  # 只在2018-07那期有评级
    ])
    out = latest_available(r, [P("2019-01"), P("2019-03"), P("2019-04")], "main").set_index(["month", "code"])
    # 2019年1月末：2018-10期1月末起用，2019-01期要到4月末
    assert out.loc[(P("2019-01"), "sh.600000"), "score"] == 71.0
    assert out.loc[(P("2019-03"), "sh.600000"), "period_end"] == P("2018-10")
    assert out.loc[(P("2019-04"), "sh.600000"), "score"] == 72.0
    # 每家机构取最新可得的一期：sz.000001在2018-10期没有评级，不沿用2018-07期的旧评级
    assert (P("2019-01"), "sz.000001") not in out.index
    # 变体：第二个月末起用，2019年3月末已能用2019-01期
    hz2m = latest_available(r, [P("2019-03")], "hz2m").set_index("code")
    assert hz2m.loc["sh.600000", "score"] == 72.0


def test_latest_available_respects_live_start_and_backfill_variant():
    r = ratings([
        ("wind", "sh.600000", "2020-12", 5.0),
        ("wind", "sh.600000", "2021-12", 6.0),
    ])
    months = [P("2021-06"), P("2022-01")]
    main = latest_available(r, months, "main").set_index("month")
    # Wind 2021年6月才正式发布，2020年评级是回算的，主口径不用；2021年评级2022年1月末起用
    assert P("2021-06") not in main.index
    assert main.loc[P("2022-01"), "score"] == 6.0
    backfill = latest_available(r, months, "backfill").set_index("month")
    assert backfill.loc[P("2021-06"), "score"] == 5.0


def test_ftse_starts_with_2019_rating_and_backfill_includes_2018():
    r = ratings([
        ("ftse", "sh.600000", "2018-12", 1.0),
        ("ftse", "sh.600000", "2019-12", 2.0),
    ])
    months = [P("2019-07"), P("2020-06"), P("2020-07")]
    # 富时2019年12月才新增约800只A股：2018年评级不用，2019年评级照年度规则2020年7月末起用
    main = latest_available(r, months, "main").set_index("month")
    assert list(main.index) == [P("2020-07")] and main.loc[P("2020-07"), "score"] == 2.0
    # 含回算年份的变体：2018年评级也照年度规则2019年7月末起用
    backfill = latest_available(r, months, "backfill").set_index("month")
    assert backfill.loc[P("2019-07"), "score"] == 1.0 and backfill.loc[P("2020-06"), "score"] == 1.0


def test_variants_listed():
    assert set(VARIANTS) == {"main", "hz2m", "lag1q", "backfill"}


# ---------- 原始数据整理 ----------

def test_grade_to_ordinal():
    sd = pd.Series(["C", "B-", "A", "0", ""])
    # 商道融绿从低到高：D、C-、C、C+、B-、B、B+、A-、A、A+；"0"和空值不是等级
    assert grade_to_ordinal(sd, "sd").tolist()[:3] == [3, 5, 9]
    assert grade_to_ordinal(sd, "sd").iloc[3:].isna().all()
    # 完整映射表逐项断言，漏掉或错插一个等级都会失败
    sd_all = ["D", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]
    assert grade_to_ordinal(pd.Series(sd_all), "sd").tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    # 盟浪从低到高20级：D=1、C=2、CC=3、CCC=4、B-=5、B=6、B+=7、BB-=8、BB=9、BB+=10、
    # BBB-=11、BBB=12、BBB+=13、A-=14、A=15、A+=16、AA-=17、AA=18、AA+=19、AAA=20
    ml_expected = {"D": 1, "C": 2, "CC": 3, "CCC": 4, "B-": 5, "B": 6, "B+": 7, "BB-": 8, "BB": 9, "BB+": 10,
                   "BBB-": 11, "BBB": 12, "BBB+": 13, "A-": 14, "A": 15, "A+": 16, "AA-": 17, "AA": 18,
                   "AA+": 19, "AAA": 20}
    grades = pd.Series(list(ml_expected))
    assert dict(zip(grades, grade_to_ordinal(grades, "ml"))) == ml_expected


def test_stock_code():
    assert stock_code(pd.Series([1, 600000, 300750.0, 688981, 830799])).tolist()[:4] == [
        "sz.000001", "sh.600000", "sz.300750", "sh.688981"]
    assert pd.isna(stock_code(pd.Series([830799])).iloc[0])


def test_dedupe_keeps_identical_duplicates_and_drops_conflicting_ones():
    r = pd.DataFrame({"agency": "ftse", "code": ["a", "a", "b", "b", "c"],
                      "period_end": [P("2019-12")] * 5, "score": [1.5, 2.0, 1.0, 1.0, 3.0]})
    out, dropped = dedupe_ratings(r)
    assert out.set_index("code")["score"].to_dict() == {"b": 1.0, "c": 3.0}
    assert dropped == 2


# ---------- 度量 ----------

def test_percentile_rank_uses_midpoint_and_average_ties():
    # 名次1.5、1.5、3、4，(名次−0.5)/4
    assert percentile_rank(pd.Series([5, 5, 7, 8])).tolist() == [0.25, 0.25, 0.625, 0.875]


def test_residualize_removes_industry_and_size():
    # 两个行业，y=行业截距+0.1×市值，X行业截距0.3、Y行业0.8：控制行业和市值后残差为0。
    # 两个截距都不为0：回归漏掉一个行业又没有常数项（get_dummies加drop_first=True）时，
    # 被漏掉的X行业截距被压成0，残差不为0，测试失败
    y = pd.Series([0.4, 0.5, 0.9, 1.0])
    ind = pd.Series(["X", "X", "Y", "Y"])
    mcap = pd.Series([1.0, 2.0, 1.0, 2.0])
    assert np.allclose(residualize(y, ind, mcap), 0)
    # 只有一个行业时就是带截距的一元回归：y=.425,.925,.675,1.175，x=1..4，ȳ=0.8，
    # 斜率=Σ(x−2.5)(y−0.8)/Σ(x−2.5)²=1.0/5=0.2，截距0.8−0.2×2.5=0.3，残差=−.075,.225,−.225,.075。
    # 截距0.3不为0：没有行业哑变量也没有常数项时，过原点回归的残差不同，测试失败
    res = residualize(pd.Series([.425, .925, .675, 1.175]), pd.Series(["X"] * 4), pd.Series([1.0, 2, 3, 4]))
    assert np.allclose(res, [-.075, .225, -.225, .075])


def test_one_factor_loadings():
    # 等相关r=0.5：第一特征值1+2r=2，特征向量(1,1,1)/√3，载荷√(2/3)
    eq = np.array([[1, .5, .5], [.5, 1, .5], [.5, .5, 1]])
    assert np.allclose(one_factor_loadings(eq), np.sqrt(2 / 3))
    # 前两家相关0.6、第三家与它们无关：第一特征值1.6，向量(1,1,0)/√2，载荷√0.8、√0.8、0
    block = np.array([[1, .6, 0], [.6, 1, 0], [0, 0, 1]])
    assert np.allclose(one_factor_loadings(block), [np.sqrt(.8), np.sqrt(.8), 0])


def test_factor_scores_hand_calculated():
    lam = np.array([.8, .6, .5])  # ψ=1−λ²=.36、.64、.75
    z = pd.DataFrame([[1.0, 0.5, -0.5], [1.0, np.nan, 0.5]])
    consensus, disagreement = factor_scores(z, lam)
    # 第一只：Σ(λ/ψ)z=.8/.36−... = 2.357639，Σλ²/ψ=.64/.36+.36/.64+.25/.75=2.673611，共识=97/110
    # 残差z−λc=.294545、−.029091、−.940909，Σ残差²/ψ=1.422750，除以3开方=0.688653
    assert consensus.iloc[0] == pytest.approx(97 / 110)
    assert disagreement.iloc[0] == pytest.approx(0.688653, abs=1e-6)
    # 第二只缺第二家，只对有评级的两家求和：Σ(λ/ψ)z=2.222222+0.333333=2.555556，
    # Σλ²/ψ=1.777778+0.333333=2.111111，共识=23/19；Σ残差²/ψ除以2开方=0.0936586
    assert consensus.iloc[1] == pytest.approx(23 / 19)
    assert disagreement.iloc[1] == pytest.approx(0.0936586, abs=1e-6)


def example_month():
    """一个月末5只股票、3家机构；e只有两家评级，不进共同有效样本。"""
    pit = []
    for code, a, b, c in [("a", 10, 1, 5), ("b", 20, 3, 5), ("c", 30, 2, 7), ("d", 40, 4, 8), ("e", 50, 0, None)]:
        for agency, s in [("hz", a), ("wind", b), ("sd", c)]:
            if s is not None:
                pit.append((P("2022-01"), agency, code, float(s)))
    pit = pd.DataFrame(pit, columns=["month", "agency", "code", "score"])
    pool = pd.DataFrame({"month": P("2022-01"), "code": list("abcde"), "industry": "X",
                         "ln_mcap": [1.0, 2.0, 3.0, 4.0, 5.0]})
    return pit, pool


def test_measures_within_common_sample_hand_calculated():
    pit, pool = example_month()
    m = compute_measures(pit, pool, min_agencies=3).set_index("code")
    assert m["n_agencies"].to_dict() == {"a": 3, "b": 3, "c": 3, "d": 3, "e": 2}
    assert m["in_common"].to_dict() == {"a": True, "b": True, "c": True, "d": True, "e": False}
    # 只在a至d四只里排名（e的Wind得分0最低，若参与排名会改变百分位）：
    # hz .125,.375,.625,.875；wind（1,3,2,4）.125,.625,.375,.875；sd（5,5,7,8）.25,.25,.625,.875
    assert m.loc["a", "esg_level"] == pytest.approx((.125 + .125 + .25) / 3)
    assert m.loc["b", "esg_level"] == pytest.approx((.375 + .625 + .25) / 3)
    assert m.loc["d", "esg_level"] == pytest.approx(.875)
    # 样本标准差，除以k−1：a的偏差−1/24、−1/24、2/24，平方和1/96，除以2开方=1/√192
    assert m.loc["a", "div_sd"] == pytest.approx(1 / np.sqrt(192))
    # b的偏差−1/24、5/24、−4/24，平方和42/576，除以2开方=√21/24
    assert m.loc["b", "div_sd"] == pytest.approx(np.sqrt(21) / 24)
    assert m.loc["d", "div_sd"] == pytest.approx(0)
    assert np.isnan(m.loc["e", "esg_level"]) and np.isnan(m.loc["e", "div_sd"])
    # 辅助一：同一行业，各家百分位对市值1..4回归的残差
    # hz完全线性，残差0；wind残差−.075,.225,−.225,.075；sd斜率1.125/5=.225，残差.0875,−.1375,.0125,.0375
    a_res = np.array([0, -.075, .0875])
    assert m.loc["a", "div_resid"] == pytest.approx(np.std(a_res, ddof=1))
    d_res = np.array([0, .075, .0375])
    assert m.loc["d", "div_resid"] == pytest.approx(np.std(d_res, ddof=1))
    # 辅助二：只要求在共同有效样本内有值
    assert m.loc[list("abcd"), ["esg_consensus_fm", "div_fm"]].notna().all().all()
    assert m.loc["e", ["esg_consensus_fm", "div_fm"]].isna().all()


def test_single_factor_measures_end_to_end_hand_calculated():
    """3只股票、3家机构，从原始得分算到辅助二的共识和分歧。

    百分位(名次−0.5)/3：A得分10、20、30，名次1、2、3，百分位1/6、1/2、5/6；
    B得分1、1、2，名次1.5、1.5、3，百分位1/3、1/3、5/6；C得分2、1、3，名次2、1、3，百分位1/2、1/6、5/6。
    逆正态：Φ⁻¹(5/6)=a=0.967422，Φ⁻¹(1/3)=−0.430727，Φ⁻¹(1/2)=0，
    zA=(−a,0,a)，zB=(−.430727,−.430727,a)，zC=(0,−a,a)。
    相关：去均值后zA∝(−1,0,1)，zB∝(−1,−1,2)，zC∝(0,−1,1)，
    corr(A,B)=3/√12=√3/2，corr(A,C)=1/2，corr(B,C)=3/√12=√3/2。
    第一主成分：特征值2.5，载荷λ=(√3/2,1,√3/2)（验证：R·λ=2.5λ，Σλ²=2.5）。
    ψ=1−λ²=(.25,0,.25)，B的ψ取下限PSI_FLOOR=0.05。
    λ/ψ=(3.464102,20,3.464102)，Σλ²/ψ=3+20+3=26。
    第1只：Σ(λ/ψ)z=3.464102×(−a)+20×(−.430727)=−11.965793，共识=−0.460223；
      残差z−λc=−.568857、.029495、.398565，Σ残差²/ψ=1.947207，除以3开方=0.805648。
    第2只与第1只对称，共识和分歧相同。
    第3只：Σ(λ/ψ)z=(3.464102×2+20)×a=26.050925，共识=1.001959；
      残差.099700、−.034537、.099700，除以3开方=0.185631。
    """
    pit = []
    for code, a, b, c in [("s1", 10, 1, 2), ("s2", 20, 1, 1), ("s3", 30, 2, 3)]:
        pit += [(P("2022-01"), "hz", code, float(a)), (P("2022-01"), "wind", code, float(b)),
                (P("2022-01"), "sd", code, float(c))]
    pit = pd.DataFrame(pit, columns=["month", "agency", "code", "score"])
    pool = pd.DataFrame({"month": P("2022-01"), "code": ["s1", "s2", "s3"], "industry": "X",
                         "ln_mcap": [1.0, 2.0, 4.0]})
    m = compute_measures(pit, pool, min_agencies=3).set_index("code")
    assert m.loc["s1", "esg_consensus_fm"] == pytest.approx(-0.460223, abs=1e-6)
    assert m.loc["s2", "esg_consensus_fm"] == pytest.approx(-0.460223, abs=1e-6)
    assert m.loc["s3", "esg_consensus_fm"] == pytest.approx(1.001959, abs=1e-6)
    assert m.loc["s1", "div_fm"] == pytest.approx(0.805648, abs=1e-6)
    assert m.loc["s2", "div_fm"] == pytest.approx(0.805648, abs=1e-6)
    assert m.loc["s3", "div_fm"] == pytest.approx(0.185631, abs=1e-6)


def test_z_correlation_uses_inverse_normal_not_percentiles():
    """4只股票时z和百分位的相关不同，用来区分两种算法（3只股票时两者恰好相同）。

    百分位(名次−0.5)/4=1/8、3/8、5/8、7/8，z=−c、−d、d、c，c=Φ⁻¹(7/8)=1.150349，d=Φ⁻¹(5/8)=0.318639。
    A名次1、2、3、4，B名次2、1、3、4：Σz_A z_B=2cd+c²+d²，Σz²=2c²+2d²，相关=2.157926/2.849668=0.757255。
    若误用百分位：去均值后(−3,−1,1,3)与(−1,−3,1,3)，相关16/20=0.8。
    """
    pct = pd.DataFrame({"A": [1, 3, 5, 7], "B": [3, 1, 5, 7]}) / 8
    z, corr = z_correlation(pct)
    assert z.loc[3, "A"] == pytest.approx(1.150349, abs=1e-6)
    assert corr[0, 1] == pytest.approx(0.757255, abs=1e-6)
    assert corr[0, 0] == corr[1, 1] == 1.0
