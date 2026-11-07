# 06: 提交前的简单审查

**TODO:** A5

**What to build:** 每次提交前，由一个子代理读暂存区的diff，对照`CODING_STANDARDS.md`列出少量确有问题的地方，由作者决定改不改。这是实验论文的代码，不是生产环境，审查从简。

**Blocked by:** 05（需要`CODING_STANDARDS.md`）

**Status:** ready-for-agent

- [ ] 做法写成项目技能，或在CLAUDE.md里写一行，参考 https://claude.dev/blog/solving-code-review-at-anthropic/ 搭一个简单版本
- [ ] 一次审查只用一个子代理，不做多角度、多核查员的流程；优先交给DSH运行，DSH用不了时用一个Claude子代理
- [ ] 每条问题写明位置、问题和违反的规则，条目控制在少量
- [ ] 在一次真实提交上试用，记下用量
