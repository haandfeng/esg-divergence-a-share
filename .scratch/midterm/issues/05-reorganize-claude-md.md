# 05: 重组CLAUDE.md

**TODO:** A4、A6

**What to build:** CLAUDE.md只保留每次工作都需要的项目约定。审查规则、数据事实和稿件版本的说明各放进专门的文件，需要时再读。

**Blocked by:** 01、02（两项都改CLAUDE.md，等它们完成后再重组，避免冲突）

**Status:** ready-for-agent

- [ ] "研究设计的硬约束"一节移到`CODING_STANDARDS.md`，供审查时读取
- [ ] 已核实的数据事实集中到`docs/data-notes.md`，例如BaoStock涨跌幅已含分红、市盈率在财报公告当天更新、东方财富停用的原因、ESG评级年度的含义、BaoStock的三个坑
- [ ] "文件与版本"一节移到`docs/drafts-status.md`，CLAUDE.md留一行：修改开题报告、文献综述或答辩材料前先读它
- [ ] 删掉CLAUDE.md里的进度句，进度只记在交接文档和TODO里
- [ ] 逐句删掉写不写模型都会照做的句子；保留Agent skills一节；04已完成的话，加一行指向钩子的启用方法
- [ ] 逐条核对原CLAUDE.md的每条约定，要么能在新位置找到，要么明确判断为可以删掉，并在提交说明里列出删掉的条目

可以用`mattpocock-skills:writing-for-agents`技能。
