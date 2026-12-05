# 融合ESG评级分歧的A股多因子选股策略研究

金融专业硕士学位论文的研究代码、实验结果和研究文档。论文检验ESG评级分歧，即不同评级机构对同一家公司ESG评分的不一致程度，能否在传统因子和ESG评分之外为A股选股提供额外信息。样本为中证800成分股，评级来自华证、Wind、商道融绿、盟浪、彭博、富时六家机构，2019年1月至2025年12月。

## 从哪里看起

- `results/`：每个实验一个目录，目录下的`summary.md`可以直接读。各实验对应的脚本和结果目录，见`docs/experiment-log.md`开头的对照表。
- `论文研究交接文档.md`：研究问题、主线和进展的总说明。
- `docs/adr/`：研究设计的各项决定和理由。
- `GLOSSARY.md`：论文和代码里的术语。
- `code/`：取数、加工和实验脚本，每个脚本开头写明数据含义、时点处理和输出位置。`tests/`是对应的测试。

第3至5章初稿和`results/`中的部分目录属于旧数据阶段，以`docs/experiment-log.md`记录的新数据阶段实验为准。

## 数据

行情、指数成分、行业和财务数据来自BaoStock，可以用`code/fetch_*.py`重新取得。ESG评级来自作者购买的评级合集和同花顺iFinD，不能公开，所以`data/raw/`和`data/processed/`都不在仓库里，实验脚本无法直接重跑。数据来源和口径见`data/数据来源记录.md`和`docs/data-notes.md`。

## 运行环境

Python环境用[uv](https://docs.astral.sh/uv/)管理。在项目根目录运行：

```bash
uv sync
uv run pytest
```

脚本用`uv run python code/<脚本名>.py`运行，不要用`python -m`，因为标准库里有同名的`code`模块。
