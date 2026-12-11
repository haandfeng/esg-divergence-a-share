"""ADR 0025三种固定训练/集成对照。原论文不改，完整结果另存。

DYLD_LIBRARY_PATH=.venv/libomp/lib .venv/bin/python -u code/run_training_variants.py
"""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

import run_infoset as q
import run_single_signal as ss
from build_panel import FACTORS
from build_thesis_draft_results import core_sample
from common import ROOT
from industry_infosets import METHODS, difference_stats, prediction_weights
from infoset import build_features, date_ic, ic_difference, quarterly_bench
from run_model_adaptation import correct
from single_signal import pool_weights
from training_variants import fit_predict_temporal, rank_ensemble

OUT = ROOT / "results/training_variants_20261210"
PREVIOUS = ROOT / "results/model_adaptation_20261210"
SOURCE = ROOT / "data/processed/identity_correction"
KEY = ["month_end", "code"]
NAMES = {"reference": "最近8季度Ridge", "adaptive": "逐期调参滚动Ridge",
         "dense": "月度训练季度目标Ridge", "ensemble": "固定50:50排名集成"}
NEW = ["adaptive", "dense", "ensemble"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(m):
    (OUT / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n")


def make_summary(perf, ic_summary, reproductions):
    lines = ["# 动态验证、月度训练及固定集成的追加对照", "", "2026-12-10。按ADR 0025预定的三种做法执行，历史样本已查看，属于追加探索。原论文和既有结果不覆盖。", "",
             "原纠错数据、评级可得日、三个信息集、季度目标、20期评价和两套成本保持一致。月度训练的标签在内外层都满足信号月+3不晚于预测月。", "",
             "## 全部主成本结果", "", "| 构建 | 方法 | 传统年化净收益 | 加评分 | 再加分歧 | 分歧减评分 | 分歧平均IC | 分歧最大回撤 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    one = perf[perf['成本倍数'] == 1]
    for method in METHODS.values():
        for name in NAMES.values():
            p = one[(one['模型']==name)&(one['构建方式']==method)].set_index('信息集')
            a,b,c = [p.loc[x] for x in q.INFO_SETS]
            ci = ic_summary[(ic_summary['模型']==name)&(ic_summary['信息集']=='分歧信息集')].iloc[0]['平均IC']
            lines.append(f"| {method} | {name} | {100*a['年化收益']:.3f}% | {100*b['年化收益']:.3f}% | {100*c['年化收益']:.3f}% | {100*(c['年化收益']-b['年化收益']):+.3f}个百分点 | {ci:.5f} | {100*c['最大回撤']:.2f}% |")
    lines += ["", "## 文件和范围", "", "`performance.csv`包含全部48行，原/加倍成本均保留；`returns.csv`含960行逐期收益；`ic.csv`含240行逐期IC。原滚动Ridge是引用预测并复算持仓的基准，没有重复计为新策略。", "",
              "`validation_folds.csv`保存每个外层预测下的验证季度、alpha、内层训练范围和IC；`training_windows.csv`保存最终训练范围。固定集成的两个预测来源见manifest和代码，不使用未来收益选择混合权重。", "",
              f"原滚动Ridge的{len(reproductions)}项IC/收益复现通过。`return_comparisons.csv`按12项收益比较统一校正，`ic_comparisons.csv`按6项IC比较统一校正，全部保存t、p及相应区间。只处理本轮定义的比较，不能消除此前探索的选择影响。", "",
              "全部三种做法完成后停止本轮，不按结果追加长度、权重、模型或年份。正文可以围绕确定的主方案精简，完整研究记录仍保留；最终主方案的三信息集和关键对照不能按好坏删行。", "",
              "方法实现参考时间顺序验证与间隔的官方说明：[TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)。本项目按完整月份自定义分割，额外检查三个月标签成熟，不直接按股票行随机分割。", ""]
    (OUT/'summary.md').write_text('\n'.join(lines))


def main():
    if (OUT/'manifest.json').exists():
        raise RuntimeError('已有运行记录，不自动覆盖')
    (OUT/'scores').mkdir(parents=True,exist_ok=True)
    (OUT/'code_snapshot').mkdir(exist_ok=True)
    code = ['training_variants.py','run_training_variants.py','models.py','infoset.py',
            'run_model_adaptation.py','model_adaptation.py','backtest.py','single_signal.py',
            'industry_infosets.py','run_infoset.py','run_single_signal.py','build_thesis_draft_results.py',
            'factor_tests.py','esg_signals.py']
    files = [SOURCE/'monthly_panel.parquet', SOURCE/'esg_measures.parquet',
             ROOT/'data/processed/benchmark_monthly.parquet', PREVIOUS/'performance.csv',
             PREVIOUS/'ic_summary.csv', ROOT/'docs/adr/0025-temporal-validation-and-ensemble.md']
    for name in code:
        p=ROOT/'code'/name; files.append(p); shutil.copy2(p,OUT/'code_snapshot'/name)
    for name in q.INFO_SETS:
        for model in ['rolling8','xgb']:
            files.append(PREVIOUS/'scores'/f'{model}_{name}.parquet')
    shutil.copy2(ROOT/'docs/adr/0025-temporal-validation-and-ensemble.md',OUT/'design_before_run.md')
    manifest = {'date':'2026-12-10','status':'running','additional_approaches':3,
                'cumulative_approaches':39,'methods':NAMES,'completed':[],
                'hashes':{str(p.relative_to(ROOT)):sha(p) for p in files},
                'note':'已看过历史结果后的追加探索，不是独立验证'}
    write_manifest(manifest)
    panel=pd.read_parquet(SOURCE/'monthly_panel.parquet')
    measures=pd.read_parquet(SOURCE/'esg_measures.parquet')
    sample=core_sample(panel,measures)
    quarter=build_features(sample,FACTORS,level='lv_raw',div='dv_raw')
    quarter_dates=pd.DatetimeIndex(sorted(sample['month_end'].unique()))
    dates=quarter_dates[8:];assert len(dates)==20
    full=panel.merge(measures,on=KEY,validate='1:1')
    full=full[full['sample']&full['month_end'].between('2019-01-01','2025-12-31')]
    monthly_sample=q.common_sample(full)
    monthly=build_features(monthly_sample,FACTORS,level='lv_raw',div='dv_raw')
    feature_cols=FACTORS+q.INFO_SETS['分歧信息集']
    a=quarter.sort_values(KEY);b=monthly[monthly['month_end'].isin(quarter_dates)].sort_values(KEY)
    assert a[KEY].reset_index(drop=True).equals(b[KEY].reset_index(drop=True))
    assert np.allclose(a[feature_cols],b[feature_cols])
    evaluation=sample[sample['month_end'].isin(dates)].assign(ret_h=lambda x:x['ret_3m'])
    bench_m=pd.read_parquet(ROOT/'data/processed/benchmark_monthly.parquet').set_index('month_end')['bench_ret_next']
    bench=quarterly_bench(bench_m,dates)
    pools={(method,cost):ss.run_weights(pool_weights(evaluation,weighting='equal' if method=='original' else 'mcap'),evaluation,cost)['port'].set_index('month_end')['net']
           for method in METHODS for cost in [1.,2.]}
    old_perf=pd.read_csv(PREVIOUS/'performance.csv');old_ic=pd.read_csv(PREVIOUS/'ic_summary.csv')
    performance,returns,ic_rows,train_rows,folds,coefs,repro=[],[],[],[],[],[],[]
    nets,ics={},{}
    for model,label in NAMES.items():
        for name in q.INFO_SETS:
            print(f'开始：{label}，{name}',flush=True)
            if model in ['reference','ensemble']:
                first=pd.read_parquet(PREVIOUS/'scores'/f'rolling8_{name}.parquet')
                if model=='reference':scores=first[KEY+['score']]
                else:
                    second=pd.read_parquet(PREVIOUS/'scores'/f'xgb_{name}.parquet')
                    scores=rank_ensemble(first,second)
            else:
                features=FACTORS+q.INFO_SETS[name]; cache={};parts=[]
                data=monthly if model=='dense' else quarter
                for d in dates:
                    s,metadata,trace,weights=fit_predict_temporal(data,d,features,quarter_dates,model=='dense',cache)
                    parts.append(s)
                    train_rows.append({'模型':label,'信息集':name,**metadata})
                    folds.extend({'模型':label,'信息集':name,**row} for row in trace)
                    coefs.extend({'模型':label,'信息集':name,'预测日':d,'特征':f,'系数':float(v)} for f,v in weights.items())
                scores=pd.concat(parts,ignore_index=True)
            scores=scores.merge(sample[KEY+['can_buy','ret_3m','industry','ln_mcap']],on=KEY,validate='1:1')
            assert pd.DatetimeIndex(sorted(scores['month_end'].unique())).equals(dates)
            assert len(scores)==len(evaluation) and np.isfinite(scores['score']).all()
            scores.to_parquet(OUT/'scores'/f'{model}_{name}.parquet',index=False)
            ic=date_ic(scores);ics[model,name]=ic
            ic_rows.append({'模型':label,'信息集':name,'平均IC':float(ic.mean()),'正IC期数':int((ic>0).sum()),'期数':20})
            if model=='reference':
                old=old_ic[(old_ic['模型']==label)&(old_ic['信息集']==name)].iloc[0]['平均IC']
                assert np.isclose(ic.mean(),old,atol=1e-12,rtol=0)
                repro.append({'项目':name+'IC','本次':ic.mean(),'原值':old})
            for method,method_name in METHODS.items():
                weights=prediction_weights(scores,method)
                assert np.allclose(weights.groupby('month_end')['weight'].sum(),1)
                for cost in [1.,2.]:
                    port=ss.run_weights(weights,evaluation,cost)['port']
                    nets[model,name,method,cost]=port.set_index('month_end')['net']
                    meta={'模型':label,'信息集':name,'构建方式':method_name,'成本倍数':cost}
                    row={**meta,**ss.perf_row(port,pools[method,cost],bench,4)}
                    performance.append(row);returns.append(port.assign(**meta))
                    if model=='reference':
                        old=old_perf[(old_perf['模型']==label)&(old_perf['信息集']==name)&(old_perf['构建方式']==method_name)&(old_perf['成本倍数']==cost)].iloc[0]['年化收益']
                        assert np.isclose(row['年化收益'],old,atol=1e-12,rtol=0)
                        repro.append({'项目':name+method_name+str(cost)+'CAGR','本次':row['年化收益'],'原值':old})
            for filename,table in [('performance',pd.DataFrame(performance)),('returns',pd.concat(returns,ignore_index=True)),
                                   ('ic_summary',pd.DataFrame(ic_rows)),('training_windows',pd.DataFrame(train_rows)),
                                   ('validation_folds',pd.DataFrame(folds)),('coefficients',pd.DataFrame(coefs))]:
                table.to_csv(OUT/f'{filename}.csv',index=False)
            manifest['completed'].append([model,name]);write_manifest(manifest)
            print(f'完成：平均IC {ic.mean():.5f}',flush=True)
    pd.concat([pd.DataFrame({'模型':NAMES[m],'信息集':n,'建仓日':s.index,'IC':s.to_numpy()}) for (m,n),s in ics.items()],ignore_index=True).to_csv(OUT/'ic.csv',index=False)
    ret_tests,ret_family,ic_tests,ic_family=[],{},[],{}
    for model in NEW:
        for comparison,reference,info in [('分歧减评分',model,'评分信息集'),('分歧减原滚动分歧','reference','分歧信息集')]:
            x,y=ics[model,'分歧信息集'],ics[reference,info];key=model+comparison
            ic_tests.append({'模型':NAMES[model],'比较':comparison,**ic_difference(x,y,2),'_key':key});ic_family[key]=x-y
            for method,method_name in METHODS.items():
                x,y=nets[model,'分歧信息集',method,1.],nets[reference,info,method,1.];key=model+comparison+method
                ret_tests.append({'模型':NAMES[model],'比较':comparison,'构建方式':method_name,**difference_stats(x,y,2),'_key':key});ret_family[key]=x-y
    assert len(ret_tests)==12 and len(ic_tests)==6
    correct(ret_tests,ret_family);correct(ic_tests,ic_family)
    pd.DataFrame(ret_tests).to_csv(OUT/'return_comparisons.csv',index=False)
    pd.DataFrame(ic_tests).to_csv(OUT/'ic_comparisons.csv',index=False)
    pd.DataFrame(repro).to_csv(OUT/'reproduction.csv',index=False)
    performance=pd.DataFrame(performance)
    assert len(performance)==48 and len(repro)==15
    make_summary(performance,pd.DataFrame(ic_rows),repro)
    manifest.update(status='complete',performance_rows=48,quarterly_evaluation_dates=20,
                    ic_rows=240,returns_rows=960,reproduction_checks=15)
    write_manifest(manifest)
    print(f'完整结果写入：{OUT}',flush=True)


if __name__=='__main__':main()
