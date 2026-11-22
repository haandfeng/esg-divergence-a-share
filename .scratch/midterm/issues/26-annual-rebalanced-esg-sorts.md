Status: resolved

# 26: ESG单因子分组组合按年调仓

**TODO:** C8

**What to build:** 作者认为ESG评级一年才更新一次，每月调仓时选股的变化主要来自其他因子，ESG的作用被冲淡。新实验单独看ESG作为因子的作用：每年按ESG分五组，买入后持有12个月，同样的做法按月调仓作对照。方案经逐题讨论后在运行前写进`docs/adr/0005-annual-rebalanced-esg-sorts.md`。

**Blocked by:** 25

## 做法

见ADR 0005和`docs/experiment-log.md`实验三。脚本`code/run_annual_sort.py`，测试`tests/test_annual_sort.py`，结果在`results/annual_sort/`，`summary.md`为汇总。术语表新增分组组合、高减低、按年调仓、按月调仓、做法。

## Comments

2026-11-21 完成，结论记在`docs/experiment-log.md`实验三的结果一栏。下一步决定由作者看过结果后补在同一处。

2026-11-21 作者看过结果后追问了三处解释，核对脚本`results/annual_sort/check_explanations.py`，结果`results/annual_sort/checks.md`，结论补进实验记录的实验三和总体结论。DSH审查留下3条，作者尚未决定改不改：
1. `test_buy_and_hold_drifts_weights_and_trades_only_at_rebalance`的收益+10%和−10%互相抵消，漏掉归一化也能通过（编码规则2）。
2. `test_assign_groups_lowest_value_is_group_one`只有一个月份、数值不重复，去掉按月分组或并列处理也能通过（编码规则2）。
3. `spec_tables`对按月调仓的对照行也标了"显著"，与ADR 0005"按月只作对照"不一致。

