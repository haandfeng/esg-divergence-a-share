"""看过结果后加做：崔誉洪（2024）方案的复现里，挑因子和随机森林用更长的历史是否更好，规则见
docs/adr/0022-cui-training-length.md。

1. 数据、因子、预处理、筛选规则、组合和成本同run_cui_replication.py只用过去数据的版本（ADR 0020）。
2. 评估期固定为2023年3月至2025年12月共34个月。每个月末挑因子用的秩IC有三种窗口：最近24个月、
   最近36个月、此前全部月份（扩展，即ADR 0020的做法）；每种做ESG分歧合成因子、不含ESG模型、含ESG模型。
3. 随机森林用扩展窗口挑出的因子，训练窗口为此前12个月或此前全部月份，从2023年3月起每3个月重训。
4. 统计：月均收益差，NW滞后3阶；主要判断为含ESG模型扩展窗口减最近24个月、扩展窗口下含ESG减不含ESG。
5. 核对：扩展窗口各月选出的因子与results/cui_replication/selected_factors.csv同月一致。

输出：results/cui_window/下的CSV和summary.md
运行：uv run python -W ignore code/run_cui_window.py（先运行build_panel.py、build_ratings.py和fetch_dividends.py）
"""
import pandas as pd

import run_cui_replication as cr
import run_single_signal as ss
from common import PROCESSED, ROOT
from cui import top_n
from run_factor_tests import to_markdown
from single_signal import pool_weights

OUT_DIR = ROOT / "results" / "cui_window"
EVAL_FROM, LAST = pd.Period("2023-03", "M"), cr.LAST
WINDOWS = {"最近24个月": 24, "最近36个月": 36, "此前全部月份": None}
LONG, SHORT = "此前全部月份", "最近24个月"
RF_WINDOWS = {"随机森林（此前12个月）": 12, "随机森林（此前全部月份）": None}
PORTS = ["ESG分歧合成因子", "不含ESG模型", "含ESG模型"]
OOS = cr.VERSIONS["oos"]


def window_sels(ic: pd.DataFrame, cube: dict, eval_months: list, n: int | None) -> dict:
    """每个月末用此前n个月（None为此前全部月份）的秩IC挑一次因子。"""
    ic_months = ic.index[ic.notna().any(axis=1)]
    out = {}
    for m in eval_months:
        prior = [x for x in ic_months if x < m]
        out[m] = cr.select(ic, cube, prior[-n:] if n else prior)
    return out


def window_scores(df: pd.DataFrame, sels: dict) -> pd.DataFrame:
    parts = []
    for m, sel in sels.items():
        g = df[df["month_end"] == m]
        parts.append(pd.concat([g[["month_end", "code", "can_buy", "ret_next"]], cr.scores_for(g, sel)], axis=1))
    return pd.concat(parts)


def check_against_adr0020(sels: dict):
    """扩展窗口的选择应与ADR 0020只用过去数据的版本同月相同。"""
    old = pd.read_csv(ROOT / "results" / "cui_replication" / "selected_factors.csv")
    old = old[old["筛选"] == OOS].set_index("月末")
    for m, s in sels.items():
        row = old.loc[f"{m:%Y-%m}"]
        for key, col in [("esg", "ESG分歧合成因子"), ("trad", "不含ESG模型"), ("multi", "含ESG模型")]:
            if "、".join(s[key]) != row[col]:
                raise ValueError(f"{m:%Y-%m}{col}的选择与ADR 0020不同")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = cr.build_dataset()
    cands = cr.ESG_CANDIDATES + cr.TRAD_CANDIDATES
    print("秩IC和相关矩阵", flush=True)
    ic = cr.monthly_rank_ic(df, cands)
    cube = cr.corr_cube(df, cands)

    period = df["month_end"].dt.to_period("M")
    evals = df[(period >= EVAL_FROM) & (period <= LAST)].assign(ret_h=lambda x: x["ret_next"])
    if evals["ret_h"].isna().any():
        raise ValueError("评估期有股票缺下月收益")
    eval_months = sorted(evals["month_end"].unique())
    bench_m = pd.read_parquet(PROCESSED / "benchmark_monthly.parquet").set_index("month_end")
    pool = ss.run_weights(pool_weights(evals), evals)["port"]
    pool_net = pool.set_index("month_end")["net"]
    benches = {"中证800价格指数": bench_m["bench_price_ret_next"], "中证800全收益指数": bench_m["bench_ret_next"],
               "等权股票池": pool_net}

    perf = [{"窗口": "—", "组合": "等权股票池", **cr.his_metrics(pool, benches)}]
    nets, chosen, diffs = {}, [], []

    def add(window: str, port: str, w: pd.DataFrame):
        run = ss.run_weights(w, evals)["port"]
        if not run["month_end"].reset_index(drop=True).equals(pool["month_end"].reset_index(drop=True)):
            raise ValueError(f"{window}{port}的调仓月与股票池不一致")
        nets[(window, port)] = run.set_index("month_end")["net"]
        perf.append({"窗口": window, "组合": port, **cr.his_metrics(run, benches)})
        diffs.append({"窗口": window, "组合": port, **cr.diff_test(nets[(window, port)], pool_net)})

    sels_long = None
    for wname, n in WINDOWS.items():
        print(f"挑因子：{wname}", flush=True)
        sels = window_sels(ic, cube, eval_months, n)
        if n is None:
            check_against_adr0020(sels)
            sels_long = sels
        scores = window_scores(df, sels)
        for p in PORTS:
            add(wname, p, top_n(scores, p, cr.TOP))
        for m, s in sels.items():
            chosen.append({"窗口": wname, "月末": f"{m:%Y-%m}", "ESG分歧合成因子": "、".join(s["esg"]),
                           "不含ESG模型": "、".join(s["trad"]), "含ESG模型": "、".join(s["multi"])})
        if n is None:
            scores_long = scores

    rf_params, rf_counts = [], []
    for rname, n in RF_WINDOWS.items():
        print(rname, flush=True)
        rf, params = cr.rf_signals(df, sels_long, "oos", train_months=n)
        rw, counts = cr.rf_weights(scores_long, rf)
        rf_params.append(params.assign(训练=rname))
        rf_counts.append(counts.assign(训练=rname))
        add(LONG, rname, rw)

    pairs = []
    for w in WINDOWS:
        pairs.append({"比较": f"{w}：含ESG模型减不含ESG模型",
                      **cr.diff_test(nets[(w, "含ESG模型")], nets[(w, "不含ESG模型")])})
    for p in PORTS:
        pairs.append({"比较": f"{p}：{LONG}减{SHORT}", **cr.diff_test(nets[(LONG, p)], nets[(SHORT, p)])})
        pairs.append({"比较": f"{p}：{LONG}减最近36个月", **cr.diff_test(nets[(LONG, p)], nets[("最近36个月", p)])})
    r12, rall = RF_WINDOWS
    pairs.append({"比较": f"{rall}减{r12}", **cr.diff_test(nets[(LONG, rall)], nets[(LONG, r12)])})
    pairs.append({"比较": f"{rall}减含ESG模型", **cr.diff_test(nets[(LONG, rall)], nets[(LONG, "含ESG模型")])})

    tables = {"performance.csv": pd.DataFrame(perf), "vs_pool.csv": pd.DataFrame(diffs),
              "pairs.csv": pd.DataFrame(pairs), "selected_factors.csv": pd.DataFrame(chosen),
              "rf_params.csv": pd.concat(rf_params, ignore_index=True),
              "rf_counts.csv": pd.concat(rf_counts, ignore_index=True)}
    for f, t in tables.items():
        t.to_csv(OUT_DIR / f, index=False)
    pd.DataFrame({f"{w}_{p}": s for (w, p), s in nets.items()}).assign(等权股票池=pool_net).to_csv(
        OUT_DIR / "monthly_net.csv")
    write_summary(tables)
    print(f"结果写到{OUT_DIR}")


def verdicts(pairs: pd.DataFrame) -> list[str]:
    p = pairs.set_index("比较")
    out = []
    r = p.loc[f"含ESG模型：{LONG}减{SHORT}"]
    nums = f"（月均{r['月均收益差'] * 100:.3f}个百分点，t值{r['NW_t值']:.2f}，p值{r['单独p值']:.3f}）"
    if r["单独p值"] <= 0.05 and r["月均收益差"] > 0:
        out.append(f"补充分析显示，挑因子用的历史更长，含ESG模型的收益显著提高{nums}。")
    else:
        out.append(f"补充分析没有发现，挑因子用的历史更长，含ESG模型的收益显著提高{nums}。")
    out.append(cr.verdict(pd.DataFrame([{**p.loc[f"{LONG}：含ESG模型减不含ESG模型"].to_dict(),
                                         "筛选": OOS, "比较": "含ESG模型减不含ESG模型"}]))
               .replace("按崔誉洪（2024）的方案", f"按崔誉洪（2024）的方案、挑因子用{LONG}"))
    return out


def write_summary(t: dict):
    pct = ["总收益", "年化收益", "年化波动率", "最大回撤", "月均单边换手率", "相对中证800价格指数年化超额",
           "相对中证800全收益指数年化超额", "相对等权股票池年化超额"]
    perf = cr.pct_cols(t["performance.csv"], pct)
    vs = cr.pct_cols(t["vs_pool.csv"], ["月均收益差"])
    pairs = cr.pct_cols(t["pairs.csv"], ["月均收益差"])
    sel = t["selected_factors.csv"]
    first_last = sel[sel["月末"].isin([sel["月末"].min(), sel["月末"].max()])]
    esg_count = (sel.assign(f=sel["ESG分歧合成因子"].str.split("、")).explode("f")
                 .groupby(["窗口", "f"]).size().rename("入选月数").reset_index().rename(columns={"f": "因子"})
                 .sort_values(["窗口", "入选月数"], ascending=[True, False]).groupby("窗口").head(6))
    rfc = t["rf_counts.csv"].groupby("训练")["持股只数"].agg(["min", "mean", "max"]).round(1).reset_index()
    rfp = t["rf_params.csv"].assign(ccp_alpha=t["rf_params.csv"]["ccp_alpha"].map("{:.0e}".format))
    lines = [
        "# 崔誉洪方案复现里挑因子和随机森林的历史长度",
        "",
        "由`code/run_cui_window.py`生成，做法见`docs/adr/0022-cui-training-length.md`。这是看过结果后加做的，"
        f"结论写成“补充分析显示”。只用过去数据；评估期{EVAL_FROM.year}年{EVAL_FROM.month}月至{LAST.year}年"
        f"{LAST.month}月共{int(t['performance.csv']['月数'].iloc[0])}个月，每月前{cr.TOP}只等权，扣费后。"
        "扩展窗口各月选出的因子与`results/cui_replication/`同月一致。",
        "",
        "## 判断",
        "",
        *[f"- {v}" for v in verdicts(t["pairs.csv"])],
        "",
        "## 各组合",
        "",
        "夏普比率的无风险利率1.5%；最大回撤按月末净值。",
        "",
        to_markdown(perf, 2),
        "",
        "## 相对等权股票池的月均收益差",
        "",
        "NW滞后3阶，每项单独检验。",
        "",
        to_markdown(vs, 3),
        "",
        "## 配对比较",
        "",
        to_markdown(pairs, 3),
        "",
        "## 选入的因子",
        "",
        "评估期第一个月和最后一个月；全部月份见`selected_factors.csv`。",
        "",
        to_markdown(first_last, 0),
        "",
        "ESG分歧合成因子里入选月数最多的6个：",
        "",
        to_markdown(esg_count, 0),
        "",
        "## 随机森林",
        "",
        to_markdown(rfc, 1),
        "",
        to_markdown(rfp, 4),
        "",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
