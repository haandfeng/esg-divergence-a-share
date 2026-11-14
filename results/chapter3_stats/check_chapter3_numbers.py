"""核对第3章_初稿.md 3.5节正文里的数字是否与结果文件一致。

数据含义：表格由make_chapter3_stats.py生成，不在这里核对；这里核对正文里手写的数字、区间、差值和占比，
数据取自本目录的CSV和results/factor_tests/下的CSV。正文改动，或结果文件重跑之后，都要运行一次。
任何一项对不上，打印出来并以非零状态退出。表述的措辞是否合适不在核对范围，由审查者判断。
运行：uv run python results/chapter3_stats/check_chapter3_numbers.py（先运行make_chapter3_stats.py）
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "results" / "chapter3_stats"
FT = ROOT / "results" / "factor_tests"
PAIRS = ["华证-Wind", "华证-商道融绿", "Wind-商道融绿"]


def main() -> int:
    text = (ROOT / "第3章_初稿.md").read_text(encoding="utf-8")
    n = pd.read_csv(HERE / "sample_by_year.csv")
    cov = pd.read_csv(HERE / "agency_coverage.csv")
    esg = pd.read_csv(HERE / "esg_by_year.csv")
    dist = pd.read_csv(HERE / "esg_distribution.csv").set_index("变量")
    persist = pd.read_csv(HERE / "div_persistence.csv")
    corr = pd.read_csv(HERE / "agency_corr.csv")
    key = pd.read_csv(HERE / "key_numbers.csv", dtype=str).set_index("名称")["数值"]
    ic = pd.read_csv(FT / "ic_summary.csv").set_index("因子")
    ic_year = pd.read_csv(FT / "ic_by_year.csv")
    quint = pd.read_csv(FT / "quintiles.csv").set_index("因子")
    fm = pd.read_csv(FT / "fama_macbeth.csv")
    rob = pd.read_csv(FT / "robustness.csv").set_index("口径")

    problems, claims = [], []

    def need(sentence: str):
        claims.append(sentence)
        if sentence not in text:
            problems.append(f"正文里找不到：{sentence}")

    def assert_that(ok: bool, what: str):
        if not ok:
            problems.append(f"关系不成立：{what}")

    # 样本量和参照值：连同前后文一起核对，免得裸数字在别处碰巧出现而误过
    need(f"{key['调仓日数']}个调仓日共{key['共同有效样本股票月份']}个，其中有下月收益的{key['有下月收益的调仓日数']}个调仓日"
         f"共{key['有下月收益的共同有效样本股票月份']}个")
    need(f"{key['单因子检验样本股票月份']}个股票月份，比共同有效样本多28个")
    need(f"模型3要求11个传统因子和行业都不缺失，使用{key['Fama-MacBeth模型3的样本']}个，比前两个模型少28个")
    need(f"模型1和模型2使用{key['Fama-MacBeth模型1和模型2的样本']}个股票月份")
    need(f"分别为{key['单因子检验样本股票月份']}个、{key['四家口径检验样本']}个和{key['晚用口径检验样本']}个")
    need(f"评级分歧的均值为{key['相互独立时评级分歧的均值']}")
    need(f"评分水平的标准差为{key['相互独立时ESG评分水平的标准差']}")
    need(f"标准差约为{key['单家机构百分位的标准差']}")
    assert_that(int(key["单因子检验样本股票月份"]) - int(key["有下月收益的共同有效样本股票月份"]) == 28, "两种样本相差28个")
    assert_that(key["Fama-MacBeth模型1和模型2的样本"] == key["单因子检验样本股票月份"], "模型1、2的样本等于单因子检验样本")
    assert_that(int(key["Fama-MacBeth模型1和模型2的样本"]) - int(key["Fama-MacBeth模型3的样本"]) == 28, "模型3比前两个模型少28个")

    # 3.5.1 样本规模和机构覆盖
    years, total = n[n["年份"] != "全期"].reset_index(drop=True), n.iloc[-1]
    common = years["共同有效样本"]
    need(f"每月{int(total['研究样本月最少'])}至{int(total['研究样本月最多'])}只，全期共{int(total['研究样本年内不同股票数'])}只")
    need(f"每月{int(total['共同有效样本月最少'])}至{int(total['共同有效样本月最多'])}只，月均{total['共同有效样本']:.1f}只，"
         f"占研究样本的{total['共同有效样本占研究样本(%)']:.1f}%")
    need(f"各年月均在{common.min():.1f}至{common.max():.1f}只之间")
    assert_that(common.idxmin() == len(common) - 1, "最后一年的共同有效样本最少")
    need(f"月均只有{years['四家口径'][0]:.1f}只，比主口径少{common[0] - years['四家口径'][0]:.1f}只")
    need(f"各年月均相差不超过{(common - years['四家口径'])[1:].max():.1f}只")
    late = (common - years["晚用口径"])[1:]
    need(f"少{late.min():.1f}至{late.max():.1f}只")
    for a in ["华证", "Wind", "商道融绿"]:
        need(f"{cov[a].min():.1f}至{cov[a].max():.1f}只")
        need(f"{cov[a + '覆盖率(%)'].min():.1f}%至{cov[a + '覆盖率(%)'].max():.1f}%")
    assert_that(all(cov["商道融绿"] < cov["Wind"]) and all(cov["Wind"] < cov["华证"]), "华证覆盖最广，商道融绿最少")
    assert_that((cov["商道融绿"].values - common.values).max() < 6, "共同有效样本与商道融绿的覆盖相差不超过6只")
    need(f"只覆盖{cov['盟浪'][0]:.1f}只，占{cov['盟浪覆盖率(%)'][0]:.1f}%")
    need(f"覆盖{cov['盟浪'][1:].min():.1f}至{cov['盟浪'][1:].max():.1f}只")

    # 3.5.2 分布
    level, div = dist.loc["ESG评分水平"], dist.loc["评级分歧"]
    need(f"全期标准差为{level['标准差']:.3f}，2020年为{esg['水平标准差'][0]:.3f}，2025年升到{esg['水平标准差'][5]:.3f}")
    assert_that(esg["水平标准差"][:6].is_monotonic_increasing, "ESG评分水平的标准差逐年上升")
    assert_that(0.49 < level["均值"] < 0.51, "ESG评分水平的均值约为0.50")
    need(f"全期均值为{div['均值']:.3f}，标准差{div['标准差']:.3f}，中位数{div['50%分位']:.3f}")
    need(f"最小值为{div['最小值']:.3f}，最大值为{div['最大值']:.3f}，5%和95%分位数分别为{div['5%分位']:.3f}和{div['95%分位']:.3f}")
    assert_that(div["均值"] > div["50%分位"], "评级分歧的均值高于中位数")
    ref = float(key["单家机构百分位的标准差"])
    assert_that(float(key["相互独立时ESG评分水平的标准差"]) < level["标准差"] < ref, "ESG评分水平的标准差介于两个参照值之间")
    assert_that(div["均值"] < float(key["相互独立时评级分歧的均值"]), "评级分歧的均值低于相互独立时的参照值")
    first3 = esg["分歧均值"][:3]
    need(f"为{first3.min():.3f}至{first3.max():.3f}，2023年起逐年下降，2025年为{esg['分歧均值'][5]:.3f}")
    assert_that(esg["分歧均值"][2:6].is_monotonic_decreasing, "2023年起评级分歧的均值逐年下降")
    year_corr = esg["分歧与水平的相关系数"][:6]
    need(f"年内均值在{year_corr.min():.3f}至{year_corr.max():.3f}之间")
    within = persist[persist["相邻月份"] == "其余相邻月份"].iloc[0]
    jan = persist[persist["相邻月份"] != "其余相邻月份"].iloc[0]
    need(f"平均为{within['平均秩相关']:.3f}，最小为{within['最小']:.3f}，共{int(within['月数'])}个月")
    need(f"平均只有{jan['平均秩相关']:.3f}，范围为{jan['最小']:.3f}至{jan['最大']:.3f}，共{int(jan['月数'])}个月")

    # 3.5.3 评级相关
    for i in (0, 5):
        need(f"{corr.iloc[i][PAIRS].min():.3f}至{corr.iloc[i][PAIRS].max():.3f}")
    need(f"由{corr.iloc[2]['华证-Wind']:.3f}升到{corr.iloc[3]['华证-Wind']:.3f}")
    assert_that(all(corr.iloc[i][PAIRS].idxmax() == "Wind-商道融绿" for i in range(5)), "2020至2024年1月Wind与商道融绿相关最高")
    assert_that(corr.iloc[5][PAIRS].idxmax() == "华证-Wind", "2025年1月华证与Wind相关最高")
    assert_that(all(corr.iloc[3][k] > corr.iloc[2][k] for k in PAIRS), "2023年1月三对相关系数都比上年高")

    # 3.5.4 单因子检验
    d, dn = ic.loc["评级分歧"], ic.loc["评级分歧（行业规模中性）"]
    lv, lvn = ic.loc["ESG评分水平"], ic.loc["ESG评分水平（行业规模中性）"]
    need(f"IC均值为{d['IC均值']:.3f}，Newey-West t值为{d['NW_t值']:.3f}，71个月中有{d['IC为正占比'] * 100:.1f}%为正")
    need(f"中性化后IC均值为{dn['IC均值']:.3f}，t值为{dn['NW_t值']:.3f}")
    need(f"IC均值为{lv['IC均值']:.3f}，t值{lv['NW_t值']:.3f}；中性化后为{lvn['IC均值']:.3f}，t值{lvn['NW_t值']:.3f}")
    big = ic[ic["NW_t值"].abs() > 2]
    assert_that(len(ic) == 15 and len(big) == 4, "表中15项里有4项t值绝对值超过2")
    assert_that(set(big.index) == {"ESG评分水平（行业规模中性）", "盈利收益率EP", "20日波动率", "20日换手率"}, "t值超过2的四项是正文列出的四项")
    need(f"IC均值在{big['IC均值'].min():.3f}至{big['IC均值'].max():.3f}之间")
    need(f"各年的普通t值在{ic_year['t值'].min():.3f}至{ic_year['t值'].max():.3f}之间")
    assert_that(ic_year["t值"].abs().max() < 2, "逐年t值绝对值都小于2")
    assert_that([v < 0 for v in ic_year["IC均值"]] == [True, True, False, True, False, False], "逐年IC的正负与正文一致")
    qd, qdn = quint.loc["评级分歧"], quint.loc["评级分歧（行业规模中性）"]
    ql, qln = quint.loc["ESG评分水平"], quint.loc["ESG评分水平（行业规模中性）"]
    need(f"为每月{qd['高减低(%)']:.3f}%，Newey-West t值为{qd['高减低NW_t值']:.3f}")
    need(f"中性化后为{qdn['高减低(%)']:.3f}%，t值为{qdn['高减低NW_t值']:.3f}")
    need(f"为{ql['高减低(%)']:.3f}%，t值为{ql['高减低NW_t值']:.3f}")
    need(f"中性化后为{qln['高减低(%)']:.3f}%，t值为{qln['高减低NW_t值']:.3f}")
    groups = pd.Series(qd[["第1组", "第2组", "第3组", "第4组", "第5组"]].astype(float).tolist())
    assert_that(not (groups.is_monotonic_increasing or groups.is_monotonic_decreasing), "评级分歧五组的收益不单调")
    f = fm[fm["变量"] == "评级分歧"].reset_index(drop=True)
    assert_that((f["系数均值(%)"] > 0).all(), "评级分歧的系数在三种设定下都为正")
    need(f"高{f['系数均值(%)'][0]:.3f}个百分点，t值为{f['NW_t值'][0]:.3f}")
    need(f"为{f['系数均值(%)'][1]:.3f}个百分点，t值为{f['NW_t值'][1]:.3f}")
    need(f"为{f['系数均值(%)'][2]:.3f}个百分点，t值为{f['NW_t值'][2]:.3f}")
    need(f"四家口径的IC均值为{rob.loc['四家口径', 'IC均值']:.3f}，t值为{rob.loc['四家口径', 'NW_t值']:.3f}")
    need(f"5月起用口径为{rob.loc['5月起用', 'IC均值']:.3f}，t值为{rob.loc['5月起用', 'NW_t值']:.3f}")
    assert_that(round(rob["IC均值"].abs().max(), 3) <= 0.005 and rob["月数"].tolist() == [71, 71, 67],
                "三种口径的IC均值（保留三位小数）绝对值不超过0.005，月数为71、71、67")

    print(f"核对{len(claims)}处正文数字，{len(problems)}处有问题。")
    for p in problems:
        print("-", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
