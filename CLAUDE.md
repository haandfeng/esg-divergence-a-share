# CLAUDE.md

## 项目概况

这是一篇金融专业硕士学位论文的工作目录，不是软件项目。目录是git仓库，2026-12-05起推送到GitHub的公开仓库`haandfeng/esg-divergence-a-share`，推送后任何人都能看到，推送前先经作者同意。`data/raw/`、`data/processed/`和`文献/`都不进git。作者决定公开全部原始数据，包括购买的评级合集和iFinD数据：2026-12-05的`data/raw/`打包成Release`data-2026-12-05`的附件，只去掉淘宝数据包里附带的他人论文，见`data/数据来源记录.md`最后一条。之后新取的原始数据要公开，另发一个Release。知网下载的文献不公开。

- 题目：《融合ESG评级分歧的A股多因子选股策略研究》，量化投资策略类论文。作者黄媛媛，华南理工大学经济与金融学院，导师徐枫。
- 中期考核在2026年12月中旬，目标是11月底前完成主要实证。进度看`TODO.md`和`uv run python code/data_status.py`，这里不记。
- 作者的首要目标是写出经得起盲审和答辩的论文，创新要明确、适度。作者编程没有障碍，但还在学习多因子选股的研究流程，涉及研究方法时先解释必要的概念和前提。控制模型数量和工作量，优先保证数据可靠、比较公平、结果可复现。

## 动手前读什么

- `论文研究交接文档.md`：研究问题、已定主线、可调整的设计、已知问题。做研究设计、写作或数据工作前先读。方案或进度有实质变化时，同步更新它和它的更新日期。研究方案以`docs/adr/`为准；交接文档第十四节记2026-11-22起用新评级数据的重新设计，第十二、十三节和第四、六节的样本与口径属于旧数据阶段。
- `docs/experiment-log.md`：每次实验的做法、结果和累计做法数。运行实验前写做法，运行后补结果。
- `TODO.md`：接下来的工作和依赖关系。开始新工作前先看，做完一项就勾掉。
- `GLOSSARY.md`：写作和命名时照它用词。`docs/adr/`：难以撤回、需要说明理由的研究设计决定，改动相关设计前读。
- `docs/data-notes.md`：已核实的数据事实和BaoStock的坑。写取数或加工代码、解释数据口径前读。
- `CODING_STANDARDS.md`：编码规则和研究设计的硬约束（时点对齐、信息集对照、结论和措辞边界等）。审查提交前的diff时读，写稿、写代码、做回测时也要守住。
- `docs/research-limitations.md`：已知局限。写第5章、结论和答辩材料时逐条核对。
- `docs/drafts-status.md`：开题报告、文献综述、答辩材料的版本状态。修改它们前先读。

## 环境与脚本

Python环境用uv管理，从项目根目录运行，如`uv run python code/data_status.py`。接手时先运行它，看各类原始数据取到多少、日志最后几行和有没有取数进程在运行。

脚本按以下顺序运行，每个脚本开头写明数据含义、时点处理和输出位置：

1. 取数：`fetch_constituents.py`、`fetch_index.py`、`fetch_prices.py`、`fetch_industry.py`、`fetch_financials_bs.py`（约10小时，可中断续取）。往前补到2014年的数据由`fetch_ext2014.py`取，写在`data/raw/baostock_ext2014/`，约8小时。复现崔誉洪（2024）用的现金分红由`fetch_dividends.py`取，约80分钟。
2. 加工：`build_daily.py`、`build_panel.py`、`build_ratings.py`。
3. 实验：新数据阶段每个实验对应的脚本、参数和结果目录，见`docs/experiment-log.md`开头的对照表。每个结果目录都有可直接阅读的`summary.md`。`run_factor_tests.py`、`run_backtest.py`等其余`run_*.py`属于旧数据阶段，只在复现旧结果时用。

- `code/`里不要放`__init__.py`，也不要用`python -m`运行：标准库有同名的`code`模块。脚本之间用`from common import ...`引用，pytest通过`pyproject.toml`的`pythonpath`找到它们。临时的分析脚本用`PYTHONPATH=code uv run python <脚本>`运行才能这样引用；系统的`python3`没有pandas。
- `data/raw/`放外部取得的原始数据，取得后不再修改，覆盖其中的文件前先留一份副本；`data/processed/`由脚本生成。每次取数都在`data/数据来源记录.md`里追加一条。
- 行情、成分、行业和财务数据来自BaoStock，ESG评级来自作者购买的评级合集，见`docs/adr/0006-multi-agency-ratings-and-availability.md`。
- 多个会话共用这个目录和同一个暂存区。钩子只放行带路径的提交：`git commit -m "说明" -- <路径>`，新文件先`git add`；裸提交会被拒绝，确实要提交全部暂存内容时设`ALLOW_BARE_COMMIT=1`。这次提交改了`.py`、`pyproject.toml`或`uv.lock`时，钩子把要提交的那一版代码和测试导出到临时目录再跑测试，别的会话写到一半的文件不影响它。同一个文件同一时间只让一个会话改。启用方法见`.githooks/pre-commit`开头的说明。
- 提交涉及代码、测试或稿件时，先按`.claude/skills/light-review/SKILL.md`做一次简单审查：只用一个审查子代理，只列少量确有问题的地方，由作者决定改不改。不交DSH，除非作者明确要求。

## 文档随时保持最新

这是作者定的规则。每次写完文档、代码或做完实验，结束这项工作之前，检查受影响的文档有没有过时：CLAUDE.md、交接文档、`TODO.md`、任务文件、ADR、`GLOSSARY.md`、`docs/`下的说明、技能和记忆。过时的内容在同一项工作里改写或删除，不追加“补记”，旧版本由git保存。改不了的，例如要等任务42重写的初稿，在文件开头的写作说明里写明哪些内容已过时、由哪个任务处理。会话之间的交接文档放在`docs/handoff/`，不放系统临时目录。

## 写作约定

- 中文与英文缩写之间不留空格，如"ESG评级""A股""SHAP分析"；英文词组内部保留正常空格。
- 能用完整句子说清的，少用括号注释、斜杠、加号和箭头。
- 避免口语，如"调包""护城河""反杀""做烂了"。
- 标题直接表达内容，不用"正文"这类泛化标题，也不为形式把标题拆得过细。

## Agent skills

### Issue tracker

任务以markdown文件存在`.scratch/`下，每个任务一个文件。见`docs/agents/issue-tracker.md`。

### Triage labels

沿用默认的五个状态标签，写在任务文件的`Status:`行里。见`docs/agents/triage-labels.md`。

### Domain docs

单一领域：根目录`GLOSSARY.md`加`docs/adr/`。见`docs/agents/domain.md`。
