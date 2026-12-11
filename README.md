# 融合ESG评级分歧的A股多因子选股策略研究

金融专业硕士学位论文的研究代码、实验结果和研究文档。论文检验ESG评级分歧，即不同评级机构对同一家公司ESG评分的不一致程度，能否在传统因子和ESG评分之外为A股选股提供额外信息。样本为中证800成分股，评级来自华证、Wind、商道融绿、盟浪、彭博、富时六家机构，2019年1月至2025年12月。

## 从哪里看起

- `论文初稿_纯文本.md`：2026-12-09完整初稿，含双语摘要、六章正文和36项参考文献，普通文本可直接粘贴到Word。正文统一使用`results/thesis_draft_20261209/`的证券身份纠错版复算结果。第2章已对照旧综述修订，书目和实际核读范围见[文献核查记录](docs/research/literature-review-citation-audit-2026-12-09.md)。
- `results/`：每个实验一个目录，目录下的`summary.md`可以直接读。各实验对应的脚本和结果目录，见`docs/experiment-log.md`开头的对照表。
- `论文研究交接文档.md`：研究问题、主线和进展的总说明。
- `docs/adr/`：研究设计的各项决定和理由。
- `GLOSSARY.md`：论文和代码里的术语。
- `code/`：取数、加工和实验脚本，每个脚本开头写明数据含义、时点处理和输出位置。`tests/`是对应的测试。

单独的第3至5章旧稿和`results/`中的部分目录属于历史阶段；当前完整稿以`论文初稿_纯文本.md`为准，数值来源见`results/thesis_draft_20261209/summary.md`。

## 数据

原始数据不在git仓库里，打包成[Release页面](https://github.com/haandfeng/esg-divergence-a-share/releases/tag/data-2026-12-05)的附件`esg-divergence-raw-data-2026-12-05.zip`（486MB）。在项目根目录解压，得到的就是`data/raw/`。行情、指数成分、行业和财务数据来自BaoStock，也可以用`code/fetch_*.py`重新取得；ESG评级来自作者购买的第三方评级合集、同花顺iFinD和Mendeley Data上CC BY 4.0的论文复制数据包。购买的数据包里附带的几篇他人论文没有放进压缩包。附件大小、SHA-256、来源和口径见Release说明、`data/数据来源记录.md`和`docs/data-notes.md`。

`data/processed/`由脚本生成，不在仓库和压缩包里。解压后依次运行三个加工脚本，再运行`docs/experiment-log.md`开头对照表里的实验脚本：

```bash
uv run python code/build_daily.py
uv run python code/build_panel.py
uv run python code/build_ratings.py
```

## 运行环境

Python环境用[uv](https://docs.astral.sh/uv/)管理。在项目根目录运行：

```bash
uv sync
uv run pytest
```

脚本用`uv run python code/<脚本名>.py`运行，不要用`python -m`，因为标准库里有同名的`code`模块。
