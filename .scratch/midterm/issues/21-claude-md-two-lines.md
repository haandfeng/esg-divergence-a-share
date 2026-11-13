# 21: CLAUDE.md补两处说明

**TODO:** A8

**What to build:** 复盘发现CLAUDE.md缺两处只靠配置文件看不出来的约定。各补一句，不扩写。

**Blocked by:** 无

**Status:** ready-for-agent

- [ ] 第23至32行附近（说明脚本从项目根目录运行、`code/`下不能用`python -m`的地方），补一句：临时的分析脚本用`PYTHONPATH=code uv run python <脚本>`运行，才能`from common import ...`；系统的`python3`没有pandas。这条命令已在任务11里验证可用
- [ ] 第35行讲提交前钩子的那句，补上：钩子只放行带路径的提交，写法是`git commit -m "说明" -- <路径>`，新文件先`git add`；裸提交会被拒绝，手动提交全部暂存内容设`ALLOW_BARE_COMMIT=1`。多个会话共用同一个暂存区，这是为了防止别的会话的文件被一起提交。具体行为以`.githooks/pre-commit`开头的说明为准，CLAUDE.md只写要点
- [ ] 改完后CLAUDE.md的行数增加不超过3行，并用`mattpocock-skills:writing-for-agents`检查有没有写不写模型都会照做的句子

## Comments

来源：任务11的复盘（2026-11-13）。提交钩子的改动是`098210c`，它在CLAUDE.md重组（任务05，`dcc7fef`）之后才加，所以第35行没有写。
