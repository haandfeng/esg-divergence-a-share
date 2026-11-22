"""列出取数进行到哪一步：各类原始数据已取得多少、应有多少，日志的最后几行，有没有取数进程在运行。

只读不写，几秒内结束。接手项目或开新会话时先运行它。
应有的数量由历史成分名单推出：日行情和季度财报每只成分股一个文件，行业每个调仓月一个文件。

运行：uv run python code/data_status.py
"""
import subprocess
from datetime import datetime

import pandas as pd

from common import END_DATE, PROCESSED, RAW, ROOT
from esg import FILES

BS = RAW / "baostock"
ESG_DIR = RAW / "mendeley_krnfm86389" / "Replication_Package" / "Data"
LOG_DIR = ROOT / "logs"
LOG_TAIL = 3


def count_files(folder, suffix: str) -> int:
    return len(list(folder.glob(f"*{suffix}"))) if folder.exists() else 0


def mtime(path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


def raw_rows() -> list[tuple[str, str, str]]:
    """返回（数据、已取得、应有）三列的行。"""
    cons_path = BS / "constituents.csv"
    if not cons_path.exists():
        return [("历史成分", "缺失", "先运行fetch_constituents.py")]
    cons = pd.read_csv(cons_path, usecols=["month_end", "code"], dtype=str)
    n_codes, n_months = cons["code"].nunique(), cons["month_end"].nunique()
    rows = [
        ("历史成分", f"{n_months}个月末，{cons['month_end'].min()}至{cons['month_end'].max()}", "—"),
        ("日行情", str(len({f.stem for d in ("daily", "daily_ext_20260131") for f in (BS / d).glob("*.parquet")})),
         str(n_codes)),
        ("行业", str(count_files(BS / "industry", ".csv")), str(n_months)),
        ("季度财报：利润表", str(count_files(BS / "financials" / "profit", ".parquet")), str(n_codes)),
        ("季度财报：资产负债表", str(count_files(BS / "financials" / "balance", ".parquet")), str(n_codes)),
    ]
    for name, path, date_col in [("中证800价格指数", BS / "index_000906.parquet", "date"),
                                 ("中证800全收益指数", RAW / "csindex" / "H00906.csv", "日期")]:
        if not path.exists():
            rows.append((name, "缺失", "1个文件"))
            continue
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, encoding="utf-8-sig")
        rows.append((name, f"至{pd.to_datetime(df[date_col]).max():%Y-%m-%d}", f"至{END_DATE}前最后一个交易日"))
    found = [fname for fname, _ in FILES.values() if (ESG_DIR / fname).exists()]
    rows.append(("ESG年度评级", f"{len(found)}家机构的文件", f"{len(FILES)}家"))
    return rows


def processed_lines() -> list[str]:
    files = sorted(PROCESSED.glob("*.parquet")) if PROCESSED.exists() else []
    return [f"- {p.name}：{mtime(p)}生成" for p in files] or ["- 还没有生成任何文件"]


def log_lines() -> list[str]:
    logs = sorted(LOG_DIR.glob("*.log")) if LOG_DIR.exists() else []
    if not logs:
        return ["- 没有日志"]
    out = []
    for p in logs:
        tail = p.read_text(encoding="utf-8", errors="replace").splitlines()[-LOG_TAIL:]
        out.append(f"- {p.name}（最后修改{mtime(p)}）")
        out += [f"    {line}" for line in tail]
    return out


def process_lines() -> list[str]:
    res = subprocess.run(["pgrep", "-fl", r"code/fetch_[a-z_]*\.py"], capture_output=True, text=True)
    procs = [line for line in res.stdout.splitlines() if line.strip()]
    return [f"- {line}" for line in procs] or ["- 没有取数进程在运行"]


def main():
    print("## 原始数据\n")
    print("| 数据 | 已取得 | 应有 |\n|---|---|---|")
    for name, got, expected in raw_rows():
        print(f"| {name} | {got} | {expected} |")
    for title, lines in [("加工后的数据", processed_lines()), ("日志", log_lines()),
                         ("取数进程", process_lines())]:
        print(f"\n## {title}\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
