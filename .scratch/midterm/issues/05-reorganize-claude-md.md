# 05: 重组CLAUDE.md

**TODO:** A4、A6

**What to build:** CLAUDE.md只保留每次工作都需要的项目约定。审查规则、数据事实和稿件版本的说明各放进专门的文件，需要时再读。

**Blocked by:** 01、02（两项都改CLAUDE.md，等它们完成后再重组，避免冲突）

**Status:** resolved

- [x] "研究设计的硬约束"一节移到`CODING_STANDARDS.md`，供审查时读取（2026-11-13该文件已建，现有4条判断类规则，把硬约束接在后面，并删掉文件末尾“目前仍在CLAUDE.md”那句）
- [x] 已核实的数据事实集中到`docs/data-notes.md`，例如BaoStock涨跌幅已含分红、市盈率在财报公告当天更新、东方财富停用的原因、ESG评级年度的含义、BaoStock的三个坑
- [x] "文件与版本"一节移到`docs/drafts-status.md`，CLAUDE.md留一行：修改开题报告、文献综述或答辩材料前先读它
- [x] 删掉CLAUDE.md里的进度句，进度只记在交接文档和TODO里（2026-11-13已做：项目概况里的进度快照换成指向`TODO.md`和`data_status.py`的一句）
- [x] 逐句删掉写不写模型都会照做的句子；保留Agent skills一节；04已完成的话，加一行指向钩子的启用方法
- [x] 逐条核对原CLAUDE.md的每条约定，要么能在新位置找到，要么明确判断为可以删掉，并在提交说明里列出删掉的条目

可以用`mattpocock-skills:writing-for-agents`技能。

2026-11-13复盘补充：`docs/research-limitations.md`已建，CLAUDE.md的“研究设计的硬约束”一节末尾加了一行指向它，重组时保留这个指针，不要把局限表挪进CLAUDE.md。

## Comments

2026-11-13完成，CLAUDE.md从141行减到56行。

- 硬约束八条原样移到`CODING_STANDARDS.md`的“研究设计的硬约束”一节，文件开头的说明和末尾那句已改；已知局限的指针保留在CLAUDE.md。
- 数据事实集中到`docs/data-notes.md`，除原CLAUDE.md里的几条外，补了任务文件和TODO里点名的涨跌幅含分红、市盈率公告当天更新、ESG评级只有年度，以及样本范围和BaoStock黑名单两条已核实的事实，每条注明出处。
- “文件与版本”整节、“读取文档”一节（读.docx的命令，仅改稿时用）和答辩PPT的写法，移到`docs/drafts-status.md`。
- CLAUDE.md“动手前读什么”一节列出各文件的指针，开头是触发条件；钩子的启用方法一行加在“环境与脚本”里。
- 删掉的条目和理由写在提交说明里。最大的一项是“研究方案”整节：每一条都在交接文档第四、五、十节、ADR 0002和0003、GLOSSARY或`docs/research-limitations.md`里有，CLAUDE.md留一句说明以ADR和交接文档第十二、十三节为准，第四、六节里2018至2024年的样本期已被ADR 0002取代。
- 没有改交接文档、`code/`、`results/`、`docs/research/`和任何稿件文件。
