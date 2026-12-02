# 补充样本与主样本的重叠期核对

由`code/check_long_overlap.py`生成，规则见脚本开头和`docs/adr/0014-supplementary-sample-from-2015.md`。

| 文件 | 起始月 | 共同行数 | 只在一边的行数 | 补充样本多出的股票 | 最大绝对差 | 结论 |
|---|---|---|---|---|---|---|
| daily | 2016-01 | 2991842 | 0 | 176 | 0.00e+00 | 一致 |
| monthly_panel | 2017-12 | 78399 | 0 | 不适用 | 1.69e-14 | 一致 |
| benchmark_monthly | 2017-12 | 98 | 0 | 不适用 | 0.00e+00 | 一致 |
| ratings_pit | 2019-01 | 1344806 | 0 | 不适用 | 0.00e+00 | 一致 |
| esg_measures | 2019-01 | 59482 | 0 | 不适用 | 0.00e+00 | 一致 |

daily允许1e-10以内的浮点差，只比较主样本里有的股票；monthly_panel允许1e-10以内的浮点差，不比较listed_days；benchmark_monthly要求完全相同；ratings_pit要求完全相同；esg_measures要求完全相同。

## daily

| 列 | 最大绝对差 | 不同的行数 | 一边缺失的行数 |
|---|---|---|---|
| open | 0.000 | 0 | 0 |
| high | 0.000 | 0 | 0 |
| low | 0.000 | 0 | 0 |
| close | 0.000 | 0 | 0 |
| preclose | 0.000 | 0 | 0 |
| volume | 0.000 | 0 | 0 |
| amount | 0.000 | 0 | 0 |
| turn | 0.000 | 0 | 0 |
| pe_ttm | 0.000 | 0 | 0 |
| pb_mrq | 0.000 | 0 | 0 |
| ps_ttm | 0.000 | 0 | 0 |
| pcf_ttm | 0.000 | 0 | 0 |
| tradestatus | 0.000 | 0 | 0 |
| is_st | 0.000 | 0 | 0 |
| ret | 0.000 | 0 | 0 |

## monthly_panel

| 列 | 最大绝对差 | 不同的行数 | 一边缺失的行数 |
|---|---|---|---|
| name | nan | 0 | 0 |
| index_name | nan | 0 | 0 |
| rev_1m | 0.000 | 42274 | 0 |
| mom_12_1 | 0.000 | 50256 | 0 |
| ret_next | 0.000 | 41947 | 0 |
| ret_m1 | 0.000 | 41947 | 0 |
| ret_m2 | 0.000 | 41634 | 0 |
| ret_m3 | 0.000 | 41338 | 0 |
| ret_m4 | 0.000 | 41016 | 0 |
| ret_m5 | 0.000 | 40664 | 0 |
| ret_m6 | 0.000 | 40353 | 0 |
| ret_3m | 0.000 | 46024 | 0 |
| vol_20d | 0.000 | 50782 | 0 |
| turn_20d | 0.000 | 1783 | 0 |
| ln_mcap | 0.000 | 0 | 0 |
| ep | 0.000 | 0 | 0 |
| bp | 0.000 | 0 | 0 |
| roe | 0.000 | 0 | 0 |
| traded | nan | 0 | 0 |
| is_st | nan | 0 | 0 |
| limit_up | nan | 0 | 0 |
| limit_down | nan | 0 | 0 |
| listed_days | 732.000 | 54063 | 0 |
| report_period | nan | 0 | 0 |
| report_avail_date | nan | 0 | 0 |
| rev_growth | 0.000 | 0 | 0 |
| np_growth | 0.000 | 0 | 0 |
| debt_ratio | 0.000 | 0 | 0 |
| ind_letter | nan | 0 | 0 |
| industry | nan | 0 | 0 |
| is_financial | nan | 0 | 0 |
| sample | nan | 0 | 0 |
| has_label | nan | 0 | 0 |
| can_buy | nan | 0 | 0 |

## benchmark_monthly

| 列 | 最大绝对差 | 不同的行数 | 一边缺失的行数 |
|---|---|---|---|
| bench_ret_next | 0.000 | 0 | 0 |
| bench_price_ret_next | 0.000 | 0 | 0 |

## ratings_pit

| 列 | 最大绝对差 | 不同的行数 | 一边缺失的行数 |
|---|---|---|---|
| period_end | nan | 0 | 0 |
| available_month | nan | 0 | 0 |
| score | 0.000 | 0 | 0 |

## esg_measures

| 列 | 最大绝对差 | 不同的行数 | 一边缺失的行数 |
|---|---|---|---|
| n_agencies | 0.000 | 0 | 0 |
| in_common | nan | 0 | 0 |
| esg_level | 0.000 | 0 | 0 |
| div_sd | 0.000 | 0 | 0 |
| div_resid | 0.000 | 0 | 0 |
| esg_consensus_fm | 0.000 | 0 | 0 |
| div_fm | 0.000 | 0 | 0 |
| n_agencies_hz2m | 0.000 | 0 | 0 |
| in_common_hz2m | nan | 0 | 0 |
| esg_level_hz2m | 0.000 | 0 | 0 |
| div_sd_hz2m | 0.000 | 0 | 0 |
| div_resid_hz2m | 0.000 | 0 | 0 |
| esg_consensus_fm_hz2m | 0.000 | 0 | 0 |
| div_fm_hz2m | 0.000 | 0 | 0 |
| n_agencies_lag1q | 0.000 | 0 | 0 |
| in_common_lag1q | nan | 0 | 0 |
| esg_level_lag1q | 0.000 | 0 | 0 |
| div_sd_lag1q | 0.000 | 0 | 0 |
| div_resid_lag1q | 0.000 | 0 | 0 |
| esg_consensus_fm_lag1q | 0.000 | 0 | 0 |
| div_fm_lag1q | 0.000 | 0 | 0 |
| n_agencies_backfill | 0.000 | 0 | 0 |
| in_common_backfill | nan | 0 | 0 |
| esg_level_backfill | 0.000 | 0 | 0 |
| div_sd_backfill | 0.000 | 0 | 0 |
| div_resid_backfill | 0.000 | 0 | 0 |
| esg_consensus_fm_backfill | 0.000 | 0 | 0 |
| div_fm_backfill | 0.000 | 0 | 0 |
