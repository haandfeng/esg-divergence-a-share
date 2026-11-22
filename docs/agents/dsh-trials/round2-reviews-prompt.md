你是审查者。不要调用任何工具，只依据下面贴出的内容作答。下面有两个独立的审查任务，分别作答。

========== 任务一：代码审查 ==========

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
这是实验论文的代码，不是生产系统。只列确有问题的地方：违反上面某一条规范，或明显的逻辑、统计错误。风格、命名、注释和性能不在审查范围。
- 最多6条，按严重程度排序。没把握的不列。没有问题就写“未发现问题”。
- 每条写三项：位置（函数名和那一行代码）、问题（一两句，说明后果）、违反的规则（写规范里的条目；没有对应条目的写“逻辑错误”或“统计错误”）。

【代码】
```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

FACTORS = ["rev_1m", "mom_12_1", "vol_20d", "turn_20d", "ep", "bp", "roe", "esg_level", "esg_div"]


def load_universe(panel: pd.DataFrame, constituents: pd.DataFrame) -> pd.DataFrame:
    """panel的列：month_end, code, 各因子, ret_3m（建仓后三个月的收益）。constituents的列：date, code。"""
    latest = constituents[constituents["date"] == constituents["date"].max()]
    return panel[panel["code"].isin(latest["code"])]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    x = out[FACTORS]
    out[FACTORS] = ((x - x.mean()) / x.std()).clip(-3, 3).fillna(0)
    return out


def rolling_predict(df: pd.DataFrame, alpha: float = 10.0) -> pd.DataFrame:
    """每个月末用此前全部月份训练Ridge，预测当月截面的ret_3m排名。"""
    months = sorted(df["month_end"].unique())
    preds = []
    for t in months[24:]:
        train = df[df["month_end"] < t]
        test = df[df["month_end"] == t]
        y = train.groupby("month_end")["ret_3m"].rank(pct=True)
        model = Ridge(alpha=alpha).fit(train[FACTORS], y)
        preds.append(test.assign(pred=model.predict(test[FACTORS])))
    return pd.concat(preds)


def ic_stats(pred: pd.DataFrame) -> dict:
    oos = pred[pred["month_end"] >= pd.Timestamp("2021-01-31")]
    ic = oos.groupby("month_end").apply(
        lambda g: g["pred"].corr(g["ret_3m"], method="spearman"))
    t = ic.mean() / (ic.std() / np.sqrt(len(ic)))
    return {"ic_mean": ic.mean(), "t": t, "n": len(ic)}


def run(panel: pd.DataFrame, constituents: pd.DataFrame) -> dict:
    df = preprocess(load_universe(panel, constituents))
    return ic_stats(rolling_predict(df))
```

========== 任务二：稿件审查 ==========

【写作约定和措辞规则】
- 中文与英文缩写之间不留空格，如“ESG评级”“A股”；英文词组内部保留正常空格。
- 能用完整句子说清的，少用括号注释、斜杠、加号和箭头。
- 避免口语，如“调包”“护城河”“反杀”“做烂了”。
- 结论边界：结果是预测关联，不写成“评级分歧导致收益变化”。
- 措辞边界：没有系统检索记录支撑时，不写“首次”“国内空白”。不断言ESG评分“不可靠”。
- 正文数字必须与结果表一致。

【结果表：表5-3 单因子检验】
| 指标 | ESG评分水平 | 评级分歧 |
|---|---|---|
| 建仓期数 | 27 | 27 |
| IC均值 | 0.012 | -0.018 |
| Newey-West t值 | 1.46 | -2.05 |
| 高减低组合季度收益 | 0.3% | -0.8% |
| 高减低组合t值 | 0.71 | -2.31 |
| 高分歧组跑输低分歧组的期数 | — | 17 |

【稿件段落】
表5-3报告了单因子检验的结果。ESG 评分水平的IC均值为0.021，Newey-West t值为1.46，在27期样本中不显著。高分歧组合的季度收益比低分歧组合低0.8%，t值为-2.31，说明评级分歧导致了股价高估。本文首次将评级分歧引入A股多因子选股，结果显示ESG评分不可靠，单靠评分很难在A股建立护城河。在评分/分歧两个维度上，分歧的作用更明显，共28期中有17期高分歧组合跑输。

【要求】
逐条列出段落中违反上面规则或与结果表不一致的地方。每条写三项：原文（引用不超过20字）、问题、改法。没有问题的句子不列。
