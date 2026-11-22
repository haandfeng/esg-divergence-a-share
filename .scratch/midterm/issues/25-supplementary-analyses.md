Status: resolved

# 25: 看到主结果后加做的两项补充分析

**TODO:** C7

**What to build:** 作者在看过主结果后提出两个问题：训练期长一些、测试期短一些，ESG的增量会不会更明显；剔除ESG评分最低的股票能不能降低组合风险。两项都作为事后补充分析，做法在运行前写进`docs/adr/0004-post-hoc-supplementary-analyses.md`，不替换ADR 0003的主结论。

**Blocked by:** 11

## 做法

见ADR 0004。脚本`code/run_supplementary.py`，结果在`results/supplementary/`，`summary.md`为汇总。`code/run_backtest.py`的`run_comparison`增加了`first_test`、`tune_train`、`tune_valid`三个参数，默认值是ADR 0003的设定；`evaluate`另外返回全部预测得分。主设定重跑后与`results/backtest/`一致。

## Comments

2026-11-21 完成，只记结论，数字见`results/supplementary/summary.md`：

- **样本外期起点。**扩展窗口每年重训，推后起点时训练数据本来就已包含此前全部月份，所以"训练集变多"在主设定里已经自动发生，推后起点只是少算前面的月份。截取和重新调参两组，ESG评分和评级分歧的增量都没有变得显著。唯一超过2的t值是起点2024-01截取组Ridge的分歧信息集减评分信息集，为−2.43，方向为负。2024年以后各组合都大幅跑输中证800全收益指数。
- **ESG负面剔除。**9个组合中年化波动率、下行波动率各有5个下降，幅度都很小。等权打分和XGBoost剔除后收益略升，Ridge三个信息集都略降，收益差都不显著。没有看到剔除低ESG股票稳定降低风险的证据。
- 稿件未改。是否写进第5章、写在哪里，由作者和导师决定。

2026-11-22 提交前按light-review审查（DSH连不上，交sonnet子代理），留下2条，作者尚未决定改不改。代码属于旧数据阶段，新设计不再沿用：
1. `tests/test_supplementary.py`的`test_months_from_compares_by_month`用的是自然月末2023-01-31，改成按日期比较也能通过；应换成早于自然月末的交易日，如2023-01-30（编码规则2、3）。
2. `code/run_supplementary.py`的`main`和`write_summary`把主设定的样本外起点写成字面量"2022-01"，没有取`run_backtest.FIRST_TEST`（编码规则4）。
