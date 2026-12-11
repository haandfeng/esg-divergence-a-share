import numpy as np
import pandas as pd
import pytest

from infoset import LABEL
from training_variants import eligible_training, fit_predict_temporal, rank_ensemble, validation_quarters


def sample(dates):
    return pd.DataFrame([{"month_end": d, "code": str(i), "a": i/4, LABEL: i/4}
                         for d in dates for i in range(5)])


def test_maturity_uses_calendar_months_and_excludes_two_unrealized_months():
    dates = pd.date_range("2019-01-31", "2021-01-31", freq="ME")
    data = sample(dates)
    used = eligible_training(data, pd.Timestamp("2021-01-29"), dense=True)
    # 2020-10月信号的3个月标签到2021-01月末实现，11/12月尚未实现。
    assert used["month_end"].max() == pd.Timestamp("2020-10-31")
    assert used["month_end"].nunique() == 22
    assert not used["month_end"].isin(pd.to_datetime(["2020-11-30", "2020-12-31"])).any()


def test_windows_are_eight_quarters_or_twentyfour_months():
    monthly = sample(pd.date_range("2016-01-31", "2021-01-31", freq="ME"))
    q = monthly[monthly['month_end'].dt.month.isin([1,4,7,10])]
    assert eligible_training(monthly, pd.Timestamp('2021-01-31'), True)['month_end'].nunique() == 24
    assert eligible_training(q, pd.Timestamp('2021-01-31'), False)['month_end'].nunique() == 8


def test_validation_dates_have_mature_labels_and_four_earlier_training_quarters():
    dates = pd.date_range('2019-01-31', periods=16, freq='3ME')
    first = validation_quarters(dates, dates[8])
    assert first == list(dates[4:8])
    next_dates = validation_quarters(dates, dates[9])
    assert next_dates == list(dates[5:9])
    with pytest.raises(ValueError):
        validation_quarters(dates, dates[6])


@pytest.mark.parametrize('dense', [False, True])
def test_nested_validation_does_not_read_unmatured_labels(dense):
    monthly_dates = pd.date_range('2019-01-31', '2021-12-31', freq='ME')
    quarter_dates = monthly_dates[monthly_dates.month.isin([1,4,7,10])]
    data = sample(monthly_dates if dense else quarter_dates)
    when = pd.Timestamp('2021-01-31')
    result, meta, trace, _ = fit_predict_temporal(data, when, ['a'], quarter_dates, dense,
                                                 grid=[{'alpha': 1.}, {'alpha': 10.}])
    assert meta['alpha'] == 1  # 两候选预测均与标签同序，按固定网格次序取第一个。
    for row in trace:
        assert pd.Period(row['训练末日'],'M') + 3 <= pd.Period(row['验证日'],'M')
        assert pd.Period(row['验证日'],'M') + 3 <= pd.Period(when,'M')
    changed = data.copy()
    changed.loc[changed['month_end'].dt.to_period('M') + 3 > when.to_period('M'), LABEL] = -1000
    again = fit_predict_temporal(changed, when, ['a'], quarter_dates, dense,
                                 grid=[{'alpha': 1.}, {'alpha': 10.}])[0]
    assert result['score'].tolist() == pytest.approx(again['score'].tolist())


def test_ensemble_ranks_each_date_and_aligns_keys_before_equal_weighting():
    a = pd.DataFrame({'month_end': pd.to_datetime(['2020-01-31']*3+['2020-04-30']*3),
                      'code':['a','b','c']*2, 'score':[10,20,30,1000,2000,3000]})
    b = a.copy(); b['score'] = [30,20,10,100,200,300]
    b = b.sample(frac=1, random_state=2)
    result = rank_ensemble(a,b)
    # 第一期反序模型平均后全为2/3；第二期同序为1/3,2/3,1。
    assert result['score'].tolist() == pytest.approx([2/3]*3+[1/3,2/3,1])
    with pytest.raises(ValueError): rank_ensemble(a,b.iloc[:-1])
    with pytest.raises(ValueError): rank_ensemble(pd.concat([a,a.iloc[:1]]),b)


def test_validation_cache_does_not_change_predictions_or_trace():
    dates = pd.date_range('2019-01-31', periods=12, freq='3ME')
    data = sample(dates); cache={}
    a = fit_predict_temporal(data, dates[8], ['a'], dates, cache=cache, grid=[{'alpha':1}])
    b = fit_predict_temporal(data, dates[8], ['a'], dates, cache=cache, grid=[{'alpha':1}])
    assert len(cache)==4
    assert a[0]['score'].tolist()==pytest.approx(b[0]['score'].tolist())
    assert a[1]==b[1] and a[2]==b[2]
