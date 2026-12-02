"""补充样本（ADR 0014）与主样本的重叠期核对：文件名加_long的加工结果，在主样本文件覆盖的月份内要与主样本一致。

- 比较的文件：日线、月度面板、中证800月度收益、时点评级、评级度量，各自从主样本文件的第一个月起逐值比较，
  按键对齐，两边都缺失算相同（long_sample.compare_overlap）。
- 评级、评级度量和基准收益要求完全相同。日线和月度面板允许1e-10以内的浮点差：补充样本的累计收益从更早开始连乘，
  末位舍入不同。月度面板的listed_days不比较，日线从2015年起算会更大，没有分析用到它。
- 日线只比较主样本里有的股票：补充样本多出2015至2017年才在中证800里的股票，它们在主样本没有日线，
  多出的股票数写进结果。其余文件只在一边出现的行一律算不一致。

输出：打印每个文件的结论，写results/long_overlap/summary.md和各文件的逐列表；有不一致时退出码为1。
运行：uv run python code/check_long_overlap.py（先运行三个加工脚本的--long）
"""
import sys

import pandas as pd

from common import PROCESSED, ROOT
from long_sample import compare_overlap, overlap_failures
from run_factor_tests import to_markdown

OUT_DIR = ROOT / "results" / "long_overlap"
FLOAT_TOL = 1e-10
# 文件名、键、月份列、允许的浮点差、不比较的列、是否只比较主样本里有的股票
CHECKS = [
    ("daily", ["date", "code"], "date", FLOAT_TOL, [], True),
    ("monthly_panel", ["month_end", "code"], "month_end", FLOAT_TOL, ["listed_days"], False),
    ("benchmark_monthly", ["month_end"], "month_end", 0.0, [], False),
    ("ratings_pit", ["variant", "month_end", "code", "agency"], "month_end", 0.0, [], False),
    ("esg_measures", ["month_end", "code"], "month_end", 0.0, [], False),
]


def rules_text(checks) -> str:
    """CHECKS里每个文件的比较规则，写成summary里的说明。"""
    parts = []
    for name, _, _, tol, ignore, main_codes_only in checks:
        rule = f"允许{tol:.0e}以内的浮点差" if tol > 0 else "要求完全相同"
        if ignore:
            rule += "，不比较" + "、".join(ignore)
        if main_codes_only:
            rule += "，只比较主样本里有的股票"
        parts.append(f"{name}{rule}")
    return "；".join(parts) + "。"


def check_file(name, keys, month_col, tol, ignore, main_codes_only):
    old = pd.read_parquet(PROCESSED / f"{name}.parquet")
    new = pd.read_parquet(PROCESSED / f"{name}_long.parquet")
    start = str(old[month_col].min().to_period("M"))
    extra = 0
    if main_codes_only:
        main_codes = set(old["code"])
        extra = len(set(new["code"]) - main_codes)
        new = new[new["code"].isin(main_codes)]
    table = compare_overlap(new, old, keys, start, month_col=month_col)
    bad = overlap_failures(table, tol, ignore)
    return start, table, bad, extra


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# 补充样本与主样本的重叠期核对", "",
             "由`code/check_long_overlap.py`生成，规则见脚本开头和`docs/adr/0014-supplementary-sample-from-2015.md`。", "",
             "| 文件 | 起始月 | 共同行数 | 只在一边的行数 | 补充样本多出的股票 | 最大绝对差 | 结论 |",
             "|---|---|---|---|---|---|---|"]
    failed = []
    for name, keys, month_col, tol, ignore, main_codes_only in CHECKS:
        start, table, bad, extra = check_file(name, keys, month_col, tol, ignore, main_codes_only)
        table.to_csv(OUT_DIR / f"{name}.csv", index=False)
        gap = table.loc[~table["列"].isin(ignore), "最大绝对差"].max()
        verdict = "一致" if not bad else "不一致：" + "、".join(bad)
        if bad:
            failed.append(name)
        lines.append(f"| {name} | {start} | {table.attrs['共同行数']} | {table.attrs['只在一边的行数']} | "
                     f"{extra if main_codes_only else '不适用'} | {gap:.2e} | {verdict} |")
        print(f"{name}（{start}起）：{verdict}", flush=True)
    lines += ["", rules_text(CHECKS), ""]
    for name, *_ in CHECKS:
        lines += [f"## {name}", "", to_markdown(pd.read_csv(OUT_DIR / f"{name}.csv"), 3), ""]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"结果写到{OUT_DIR}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
