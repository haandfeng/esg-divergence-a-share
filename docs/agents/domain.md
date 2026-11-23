# 领域文档

技能在查看这个仓库时如何使用领域文档。仓库是单一领域：根目录一份`GLOSSARY.md`，决定记录在`docs/adr/`。

## 动手前先读

- 根目录的`GLOSSARY.md`。
- `docs/adr/`里与当前工作相关的ADR。
- 研究设计以ADR为准，实验过程以`docs/experiment-log.md`为准，进度和依赖以`TODO.md`为准。

## 文件结构

```
/
├── GLOSSARY.md
├── docs/adr/
│   ├── 0006-multi-agency-ratings-and-availability.md
│   ├── 0007-quarterly-rebalancing-and-experiments.md
│   ├── 0008-single-signal-portfolios-against-equal-weight-pool.md
│   └── 0009-divergence-and-subsequent-volatility.md
└── code/
```

## 照术语表用词

任务标题、测试名、函数说明、论文文字里提到研究概念时，用`GLOSSARY.md`里定义的词，不用它列在"避免"下的说法。

需要的概念还不在术语表里，说明要么是在造项目不用的词，要么术语表确实缺这一条。后一种情况记下来，交给`/domain-modeling`补上。

## 指出与ADR的冲突

产出和已有ADR矛盾时，要明确写出来，不要悄悄改掉原来的决定，例如：

> _与ADR 0007（卖出一律按收盘价成交）冲突，建议重新讨论，因为……_

ADR 0007的设计在看到样本外结果后再改，要在论文中说明原因并报告改动前的结果。ADR只写当前有效的决定，编号0001至0005已删除、不再复用，旧数据阶段的做法见`docs/experiment-log.md`和git历史。
