"""生成月度ESG指标：评级分歧和ESG评分水平，三种口径各一组。

- 主口径：华证、Wind、商道融绿三家，第t年评级从t+1年1月末起使用。列名esg_level、esg_div。
- 四家口径：再加盟浪，起用时间同主口径。列名带后缀_4。
- 晚用口径：三家，第t年评级从t+1年5月末起使用。列名带后缀_may。
各口径的共同有效样本分别用ok、ok_4、ok_may标记。

输入：data/raw/mendeley_krnfm86389/Replication_Package/Data/下的ssi、wind、syntao、susallwave四个文件，
以及data/processed/monthly_panel.parquet里的研究样本。
输出：data/processed/esg_monthly.parquet
运行：uv run python code/build_esg.py（先运行build_panel.py）
只想看已有结果的汇总、不重建：uv run python code/build_esg.py --summary-only
"""
import argparse

import pandas as pd

from common import PROCESSED, RAW, write_parquet
from esg import AGENCY_NAMES, MAIN_AGENCIES, ROBUST_AGENCIES, divergence, load_ratings

DATA_DIR = RAW / "mendeley_krnfm86389" / "Replication_Package" / "Data"
SPECS = {"": (MAIN_AGENCIES, 1), "_4": (ROBUST_AGENCIES, 1), "_may": (MAIN_AGENCIES, 5)}


def main():
    parser = argparse.ArgumentParser(description="生成月度ESG指标")
    parser.add_argument("--summary-only", action="store_true", help="只打印已有esg_monthly.parquet的汇总，不重建")
    args = parser.parse_args()
    if args.summary_only:
        summarize(pd.read_parquet(PROCESSED / "esg_monthly.parquet"))
        return

    ratings = load_ratings(DATA_DIR)
    panel = pd.read_parquet(PROCESSED / "monthly_panel.parquet", columns=["month_end", "code", "sample"])
    keys = panel.loc[panel["sample"], ["month_end", "code"]]

    out = keys.copy()
    for suffix, (agencies, first_month) in SPECS.items():
        d = divergence(keys, ratings, agencies, first_month)
        cols = {"rating_year": f"rating_year{suffix}", "esg_level": f"esg_level{suffix}",
                "esg_div": f"esg_div{suffix}"}
        if suffix == "":
            cols.update({f"score_{a}": f"score_{a}" for a in agencies})
        out = out.merge(d[["month_end", "code", *cols]].rename(columns=cols),
                        on=["month_end", "code"], how="left")
        out[f"ok{suffix}"] = out[f"esg_div{suffix}"].notna()

    path = PROCESSED / "esg_monthly.parquet"
    write_parquet(out, path, index=False)
    summarize(out)
    print(f"已写入{path}")


def summarize(out: pd.DataFrame):
    """按年份打印评级齐全的研究样本的规模、分歧的分布，以及各机构评级之间的秩相关。"""
    out = out.assign(year=out["month_end"].dt.year)
    by_year = pd.DataFrame({
        "研究样本行数": out.groupby("year").size(),
        "主口径": out.groupby("year")["ok"].sum(),
        "四家口径": out.groupby("year")["ok_4"].sum(),
        "5月起用": out.groupby("year")["ok_may"].sum(),
        "分歧均值": out.groupby("year")["esg_div"].mean().round(3),
        "分歧标准差": out.groupby("year")["esg_div"].std().round(3),
        "分歧与水平相关": out[out["ok"]].groupby("year")[["esg_div", "esg_level"]]
        .apply(lambda g: g.corr().iloc[0, 1]).round(3),
    })
    print(by_year.to_string())

    print("\n主口径各机构评级的秩相关（每年1月末截面，Spearman）：")
    jan = out[out["ok"] & (out["month_end"].dt.month == 1)]
    names = [AGENCY_NAMES[a] for a in MAIN_AGENCIES]
    rows = {}
    for year, g in jan.groupby("year"):
        corr = g[[f"score_{a}" for a in MAIN_AGENCIES]].corr(method="spearman")
        corr.index = corr.columns = names
        rows[year] = {f"{a}-{b}": round(corr.loc[a, b], 3)
                      for i, a in enumerate(names) for b in names[i + 1:]}
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
