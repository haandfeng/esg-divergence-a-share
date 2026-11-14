"""核对第4章_初稿.md里手写的数字是否与代码常量和结果文件一致。

数据含义：代码常量取自code/models.py、code/run_backtest.py、code/dataset.py，超参数和因子方向取自
results/backtest/下的tuning.csv和ew_directions.csv，样本量和缺失率由月度面板按dataset.py的规则现算。
正文改动，或代码、结果重跑之后，都要运行一次。任何一项对不上，打印出来并以非零状态退出。
运行：uv run python results/chapter4_stats/check_chapter4_numbers.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

import pandas as pd  # noqa: E402

from build_panel import FACTORS  # noqa: E402
from dataset import MAX_MISSING, available_factors, common_sample, load_months  # noqa: E402
from models import RIDGE_GRID, SEEDS, TUNE_TRAIN, TUNE_VALID, XGB_FIXED, XGB_GRID  # noqa: E402
from run_backtest import FIRST_TEST, INFO_SETS, LAST_TEST  # noqa: E402

BT = ROOT / "results" / "backtest"


def months(a, b):
    return len(pd.period_range(a, b, freq="M"))


def minus(x: float) -> str:
    return f"{x:.3f}".replace("-", "−")


def main() -> int:
    text = (ROOT / "第4章_初稿.md").read_text(encoding="utf-8")
    problems = []

    def need(s):
        if s not in text:
            problems.append(f"正文里找不到：{s}")

    def ok(cond, what):
        if not cond:
            problems.append(f"关系不成立：{what}")

    # 因子个数和缺失率规则
    ok(len(FACTORS) == 11, "传统因子11个")
    ok(MAX_MISSING == 0.30, "缺失率阈值30%")
    df = load_months()
    d = df[df["ok"]]
    ok(available_factors(d) == FACTORS, "11个因子全部纳入")
    miss = d[FACTORS].isna().mean() * 100
    ok(miss.max() < 30, "缺失率都低于30%")
    ok(round(miss["rev_growth"], 2) == 0.06 and round(miss["np_growth"], 2) == 0.06, "营收和净利润增长缺失率0.06%")
    ok(round(miss["debt_ratio"], 2) == 0.01, "资产负债率缺失率0.01%")
    ok(int((miss.round(2) == 0).sum()) == 8, "8个因子没有缺失")
    need("共13个变量")
    need("缺失率不超过30%")
    need("缺失率为0.06%，资产负债率为0.01%，其余8个因子没有缺失")
    ok({k: len(v) for k, v in INFO_SETS.items()} == {"基准信息集": 0, "评分信息集": 1, "分歧信息集": 2},
       "信息集依次加0、1、2个变量")

    # 共同有效样本
    sample = common_sample(df, FACTORS + ["esg_level", "esg_div"])
    per = sample.groupby("month_end").size()
    need(f"72个调仓日共{len(sample)}个股票月份，每月{per.min()}至{per.max()}只")
    ok(sample["month_end"].nunique() == 72, "72个调仓日")

    # 样本外期
    ok((FIRST_TEST, LAST_TEST) == ("2022-01", "2025-11"), "样本外期2022-01至2025-11")
    ok(months(FIRST_TEST, LAST_TEST) == 47, "47个月")
    need("共47个调仓月")
    need("2022年1月至2025年11月")

    # 训练、验证
    ok(TUNE_TRAIN == ("2020-01", "2021-06") and TUNE_VALID == ("2021-07", "2021-12"), "调参的训练和验证期")
    ok(months(*TUNE_TRAIN) == 18 and months(*TUNE_VALID) == 6, "训练18个月、验证6个月")
    need("2020年1月至2021年6月共18个调仓月训练，2021年7月至12月共6个调仓月验证")
    need("2020年1月至2021年12月共24个调仓月")
    ok(months("2020-01", "2021-12") == 24, "首次训练24个月")

    # 表4-3
    dirs = pd.read_csv(BT / "ew_directions.csv")
    base = dirs[dirs["信息集"] == "基准信息集"].reset_index(drop=True)
    ok(list(base["重训年份"]) == [2022, 2023, 2024, 2025], "重训年份")
    for r in base.itertuples():
        first, last = r.训练期.split("至")
        n = months(first, last)
        ok(n == r.训练月数 and first == "2020-01" and last == f"{r.重训年份 - 1}-12", f"{r.重训年份}训练期")
        need(f"| {r.重训年份} | {r.训练期} | {r.训练月数} |")
    ok([12, 12, 12, 11] == [12, 12, 12, months("2025-01", LAST_TEST)], "预测月数")
    need("2025-01至2025-11 | 11 |")

    # 因子方向
    cols = [c for c in dirs.columns if c not in ("信息集", "重训年份", "训练期", "训练月数", "ESG评分水平", "评级分歧")]
    ok(len(cols) == 11, "方向表有11个传统因子")
    const = [c for c in cols if base[c].nunique() == 1]
    ok(len(const) == 7, "7个传统因子方向不变")
    ok(sorted(set(cols) - set(const)) == sorted(["ROE", "营收增长", "资产负债率", "近1月收益"]), "方向变化的4个因子")
    div = dirs[dirs["信息集"] == "分歧信息集"]
    ok(set(div["评级分歧"]) == {-1.0} and set(div["ESG评分水平"]) == {1.0}, "评级分歧方向-1、评分水平+1")
    need("11个传统因子中有7个的方向在四次重训里不变，ROE、营收增长、资产负债率和近1月收益")

    # 种子和固定超参数
    ok(SEEDS == [0, 1, 2, 3, 4], "5个种子0至4")
    need("0至4共5个固定种子")
    ok((XGB_FIXED["learning_rate"], XGB_FIXED["subsample"], XGB_FIXED["colsample_bytree"]) == (0.05, 0.8, 0.8),
       "固定超参数")
    need("学习率0.05，每棵树的行抽样比例0.8，列抽样比例0.8")

    # 网格
    ok([g["alpha"] for g in RIDGE_GRID] == [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], "Ridge网格")
    need("0.1、1、10、100、1000、10000 | 6 |")
    ok(len(XGB_GRID) == 8, "XGBoost网格8组")
    ok(sorted({g["max_depth"] for g in XGB_GRID}) == [2, 4] and sorted({g["n_estimators"] for g in XGB_GRID}) == [100, 300]
       and sorted({g["min_child_weight"] for g in XGB_GRID}) == [50, 200], "XGBoost候选值")
    need("| XGBoost | 树的最大深度 | 2、4 | 8 |")
    need("| XGBoost | 树的棵数 | 100、300 | |")
    need("| XGBoost | 叶子节点最小样本权重 | 50、200 | |")

    # 表4-5
    tun = pd.read_csv(BT / "tuning.csv")
    for (m, s), g in tun.groupby(["模型", "信息集"], sort=False):
        sel = g[g["选中"]]
        ok(len(sel) == 1, f"{m}{s}只选中一组")
        r = sel.iloc[0]
        ic = g["验证期平均秩IC"]
        ok(r["验证期平均秩IC"] == ic.max(), f"{m}{s}选中的是网格内最高")
        ok((ic <= 0).all(), f"{m}{s}验证期秩IC全部不大于0")
        ok((g["验证月数"] == 6).all(), f"{m}{s}验证6个月")
        if m == "Ridge":
            ok(r["alpha"] == 0.1, f"{m}{s}选中alpha=0.1")
            pick = "正则化强度0.1"
        else:
            ok((r["max_depth"], r["n_estimators"], r["min_child_weight"]) == (4, 300, 50), f"{m}{s}选中值")
            pick = "深度4，棵数300，最小样本权重50"
        need(f"| {m} | {s} | {pick} | {minus(ic.max())} | {minus(ic.min())} |")

    if problems:
        print("以下几项对不上：")
        print("\n".join(problems))
        return 1
    print("第4章的数字全部核对通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
