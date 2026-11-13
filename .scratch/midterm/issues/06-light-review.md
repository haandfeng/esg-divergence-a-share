# 06: 提交前的简单审查

**TODO:** A5

**What to build:** 每次提交前，由一个子代理读暂存区的diff，对照`CODING_STANDARDS.md`列出少量确有问题的地方，由作者决定改不改。这是实验论文的代码，不是生产环境，审查从简。

**Blocked by:** 05（需要`CODING_STANDARDS.md`）

**Status:** ready-for-agent

- [ ] 做法写成项目技能，或在CLAUDE.md里写一行，参考 https://claude.dev/blog/solving-code-review-at-anthropic/ 搭一个简单版本
- [ ] 一次审查只用一个子代理，不做多角度、多核查员的流程；优先交给DSH运行，DSH用不了时用一个Claude子代理。diff按100行以内分块（代码和测试分开），每块直接贴进DSH的任务说明并告诉它不要调用工具，用`git diff -U1`缩短diff。只有分块后仍不能审的才用Claude子代理
- [ ] 每条问题写明位置、问题和违反的规则，条目控制在少量
- [ ] 在一次真实提交上试用，记下用量

## Comments

2026-11-13复盘记下的用量对比，供写做法时参考：任务08、09各用一个sonnet子代理审查，分别约9万和8万token，没有发现错误，其中一次撞上5小时用量上限，要恢复才能继续；DSH审查37行的diff用了28秒，找出一处真实缺口（翻页中途的黑名单没有按黑名单处理）。`CODING_STANDARDS.md`已建，审查时对照其中的规则，不必每次在提示里重写规则。
