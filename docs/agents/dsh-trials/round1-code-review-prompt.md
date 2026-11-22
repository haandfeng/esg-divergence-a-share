你是代码审查者。不要调用任何工具，只依据下面贴出的内容作答。

【规范】
# 编码规范

审查提交前的diff时读这份文件。写稿、写代码、做回测时，也要守住后一部分的研究设计硬约束。能用程序检查的规则放进测试或提交前钩子，不写在这里，例如BaoStock查询写法由`tests/test_baostock_calls.py`检查。这里只记需要判断的规则。

## 编码规则

1. **统计量的测试断言手算的具体数值。** 在测试里写出手算过程，让预期值与代码里的公式不同源。例子：`tests/test_backtest.py`里月度收益差的Newey-West t值，预期值手算为8/√5。只断言符号或“大于0”的测试，换一个错误的公式也会通过。
2. **测试要在最可能的错误实现下失败。** 写完测试，想一个最容易犯的错误，确认测试会因此失败。例子：`tests/test_models.py`里调参，训练目标和打分目标写反时，验证期秩IC从−1变成+1，测试随之失败；用替身函数的测试查不出这种错误。
3. **日期按月份比较。** 月末交易日可能早于自然月末，样本外期、训练窗口、年份切分都转成`pd.Period(..., "M")`或比较年月，不用日期大小直接比较。
4. **结果文字由数据生成。** summary里的样本量、因子列表、月数和数字都取自代码里的变量。当前进度、“还没有某某因子”这类会过期的状态不写进脚本和生成的文字，写进`TODO.md`或交接文档。

## 研究设计的硬约束

细节见交接文档第三、四、八节。

- **时点对齐**：每个调仓日只用当时能拿到的信息。财务数据按公告日对齐，评级按实际可得日对齐，股票池用当期历史成分。数据库回溯修订过的评分，先核实能否用于历史回测。
- **用信息集对照检验增量**：基准信息集只含传统因子，评分信息集加入ESG评分水平，分歧信息集再加入评级分歧。三组用同一个共同有效样本、同一样本外期、同一组合规则和相同的调参预算。
- **只用训练期信息**：因子清洗、筛选、方向判断和参数选择都只依据训练期。训练、验证、测试按时间顺序，用滚动或扩展窗口。训练窗口、验证长度、持仓数量和成本参数在正式测试前定好。跨期标签重叠时，要处理训练与测试之间的信息交叉。
- **看样本外、扣费后的表现**：计入佣金、税费、停牌、涨跌停和实际可成交性。没落实融券可得性和成本时，多空组合只作研究性检验。市场基准优先用中证800指数。
- **SHAP只解释模型预测**：它不能证明增量、统计显著性或独立Alpha，也不能证明没有过拟合。相关特征之间的归因分配可能变化。增量结论靠样本外对照和消融实验。
- **结论边界**：结果是预测关联，不写成"评级分歧导致收益变化"。正向、负向、不显著都如实报告，不反复调整行业、时期和参数去找显著结果。
- **措辞边界**：没有系统检索记录支撑时，不写"首次""国内空白"。评级分歧不等于评分错误，也不等于漂绿。不断言ESG评分"不可靠"。不说树模型在所有金融数据上都优于深度学习，也不把使用XGBoost和SHAP当作方法创新。
- **完成状态要核实**：稿件里写成已完成的事项，要以实际文件和运行记录为准。有数据库订阅不等于已经拿到数据。

【要求】
这是实验论文的代码，不是生产系统。只列确有问题的地方：违反上面某一条规范，代码与文件开头说明的设计不一致，或明显的逻辑错误。风格、命名、注释和性能不在审查范围。
- 最多5条，按严重程度排序。没把握的不列。没有问题就写“未发现问题”。
- 每条写三项：位置（函数名和那一行代码）、问题（一两句）、违反的规则（写规范里的条目；没有对应条目的写“逻辑错误”）。

【代码】
```python
"""建季度调仓的评级面板，算评级分歧和三个信息集的秩IC。

设计：每年1、4、7、10月末调仓。华证评级的评级日期是期次标签，实际在期末后一到两个月公开，
所以第L期评级到L之后第三个月末才可用。Wind、商道融绿、盟浪第t年评级从t+1年1月末起用。
每个调仓日，在至少有3家评级的股票中把各家得分换成排名百分位，标准差为评级分歧，平均值为
ESG评分水平。组合持有到下一个调仓日，IC用持有期收益算。
"""
import pandas as pd


def huazheng_latest(hz: pd.DataFrame, rebal: pd.Timestamp) -> pd.DataFrame:
    """hz的列：code, rating_date, score。返回调仓日可用的最新一期华证评级。"""
    usable = hz[hz["rating_date"] <= rebal]
    latest = usable.sort_values("rating_date").groupby("code").tail(1)
    return latest.assign(agency="hz")[["code", "agency", "score"]]


def annual_latest(an: pd.DataFrame, rebal: pd.Timestamp) -> pd.DataFrame:
    """an的列：code, agency, year, score。第t年评级从t+1年1月末起用。"""
    usable = an[an["year"] + 1 <= pd.Period(rebal, "M").year]
    latest = usable.sort_values("year").groupby(["code", "agency"]).tail(1)
    return latest[["code", "agency", "score"]]


def build_panel(hz: pd.DataFrame, an: pd.DataFrame, rebal_dates) -> pd.DataFrame:
    parts = []
    for d in rebal_dates:
        r = pd.concat([huazheng_latest(hz, d), annual_latest(an, d)])
        r["month_end"] = d
        parts.append(r)
    panel = pd.concat(parts, ignore_index=True)
    panel["pct"] = panel.groupby("agency")["score"].rank(pct=True)
    g = panel.groupby(["month_end", "code"])["pct"]
    return pd.DataFrame({
        "esg_level": g.mean(),
        "esg_div": g.std(),
        "n_agency": g.count(),
    }).reset_index()


def rank_ic(df: pd.DataFrame, signal: str, ret_col: str) -> pd.Series:
    return df.groupby("month_end").apply(
        lambda x: x[signal].corr(x[ret_col], method="spearman"))


def compare_sets(esg: pd.DataFrame, scores: pd.DataFrame, ret: pd.DataFrame) -> dict:
    """scores的列：month_end, code, score_base, score_level, score_div，分别是三个信息集模型的打分。
    ret的列：month_end, code, ret_next_1m（下个月收益）, ret_hold（持有到下一个调仓日的收益）。"""
    df = scores.merge(ret, on=["month_end", "code"]).merge(
        esg, on=["month_end", "code"], how="left")
    common = df[df["n_agency"] >= 3].dropna(subset=["esg_div"])
    return {
        "基准信息集": rank_ic(df, "score_base", "ret_next_1m"),
        "评分信息集": rank_ic(common, "score_level", "ret_next_1m"),
        "分歧信息集": rank_ic(common, "score_div", "ret_next_1m"),
    }
```
