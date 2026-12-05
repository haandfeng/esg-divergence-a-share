# 在本文数据上复现崔誉洪（2024）的方案

由`code/run_cui_replication.py`生成，做法见`docs/adr/0020-replicate-cui-2024.md`。这是看过结果后加做的，结论写成“补充分析显示”，以只用过去数据的版本为准；全样本筛选是照他的做法用整个样本期挑因子，属于前视对照。

股票池为共同有效样本，2019-01至2025-12共84个月末、57364个股票月份；组合评估2021-01至2025-12，每月取前100只等权，扣费后。

## 判断

- 补充分析没有发现，按崔誉洪（2024）的方案，加入ESG分歧因子后多因子组合的收益显著提高；相反，加入后收益显著降低（月均-0.307个百分点，t值-1.96，p值0.049）。

## 他的五项指标和相对三个基准的超额

夏普比率的无风险利率1.5%；最大回撤按月末净值。

| 筛选 | 组合 | 月数 | 总收益(%) | 年化收益(%) | 年化波动率(%) | 最大回撤(%) | 夏普比率 | 月均单边换手率(%) | 相对中证800价格指数年化超额(%) | 相对中证800全收益指数年化超额(%) | 相对等权股票池年化超额(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| — | 等权股票池 | 60 | 34.47 | 6.10 | 19.89 | 30.94 | 0.32 | 7.86 | 6.66 | 4.36 | 0.00 |
| 只用过去数据 | ESG分歧合成因子 | 60 | 20.04 | 3.72 | 20.87 | 37.41 | 0.20 | 57.82 | 4.28 | 1.98 | -2.38 |
| 只用过去数据 | ESG表现因子 | 60 | 46.65 | 7.96 | 19.46 | 23.57 | 0.41 | 13.85 | 8.52 | 6.22 | 1.86 |
| 只用过去数据 | 不含ESG模型 | 60 | 27.23 | 4.93 | 17.26 | 21.70 | 0.28 | 64.22 | 5.50 | 3.19 | -1.17 |
| 只用过去数据 | 含ESG模型 | 60 | 4.71 | 0.92 | 18.61 | 31.77 | 0.06 | 59.82 | 1.49 | -0.82 | -5.18 |
| 只用过去数据 | 随机森林筛选 | 60 | -3.74 | -0.76 | 18.20 | 33.64 | -0.04 | 68.24 | -0.20 | -2.50 | -6.86 |
| 全样本筛选 | ESG分歧合成因子 | 60 | 41.17 | 7.14 | 20.33 | 30.38 | 0.36 | 40.68 | 7.70 | 5.40 | 1.04 |
| 全样本筛选 | ESG表现因子 | 60 | 46.65 | 7.96 | 19.46 | 23.57 | 0.41 | 13.85 | 8.52 | 6.22 | 1.86 |
| 全样本筛选 | 不含ESG模型 | 60 | 29.04 | 5.23 | 17.51 | 21.23 | 0.29 | 61.59 | 5.79 | 3.49 | -0.87 |
| 全样本筛选 | 含ESG模型 | 60 | 50.87 | 8.57 | 17.62 | 19.35 | 0.47 | 47.98 | 9.13 | 6.83 | 2.47 |
| 全样本筛选 | 随机森林筛选 | 60 | 38.70 | 6.76 | 17.31 | 19.71 | 0.37 | 61.59 | 7.32 | 5.02 | 0.66 |

## 相对等权股票池的月均收益差

NW滞后3阶；只用过去数据的五个组合一族做Romano–Wolf校正，全样本筛选不做校正。

| 筛选 | 组合 | 月数 | 月均收益差(%) | 为正月数 | NW_t值 | 单独p值 | RW_p值 |
|---|---|---|---|---|---|---|---|
| 只用过去数据 | ESG分歧合成因子 | 60 | -0.173 | 22 | -1.569 | 0.117 | 0.310 |
| 只用过去数据 | ESG表现因子 | 60 | 0.136 | 32 | 0.901 | 0.368 | 0.594 |
| 只用过去数据 | 不含ESG模型 | 60 | -0.131 | 28 | -0.562 | 0.574 | 0.609 |
| 只用过去数据 | 含ESG模型 | 60 | -0.438 | 22 | -2.517 | 0.012 | 0.064 |
| 只用过去数据 | 随机森林筛选 | 60 | -0.584 | 22 | -2.957 | 0.003 | 0.026 |
| 全样本筛选 | ESG分歧合成因子 | 60 | 0.088 | 29 | 0.773 | 0.439 | nan |
| 全样本筛选 | ESG表现因子 | 60 | 0.136 | 32 | 0.901 | 0.368 | nan |
| 全样本筛选 | 不含ESG模型 | 60 | -0.105 | 28 | -0.442 | 0.659 | nan |
| 全样本筛选 | 含ESG模型 | 60 | 0.157 | 32 | 0.708 | 0.479 | nan |
| 全样本筛选 | 随机森林筛选 | 60 | 0.012 | 31 | 0.057 | 0.955 | nan |

## 配对比较

对应他的表3-21（含ESG减不含ESG）、表3-17与表3-18（合成因子减表现因子）、表4-6（随机森林减含ESG模型）。

| 筛选 | 比较 | 月数 | 月均收益差(%) | 为正月数 | NW_t值 | 单独p值 |
|---|---|---|---|---|---|---|
| 只用过去数据 | 含ESG模型减不含ESG模型 | 60 | -0.307 | 24 | -1.964 | 0.049 |
| 只用过去数据 | ESG分歧合成因子减ESG表现因子 | 60 | -0.310 | 29 | -1.527 | 0.127 |
| 只用过去数据 | 随机森林筛选减含ESG模型 | 60 | -0.146 | 28 | -1.828 | 0.068 |
| 全样本筛选 | 含ESG模型减不含ESG模型 | 60 | 0.263 | 35 | 2.018 | 0.044 |
| 全样本筛选 | ESG分歧合成因子减ESG表现因子 | 60 | -0.048 | 29 | -0.326 | 0.745 |
| 全样本筛选 | 随机森林筛选减含ESG模型 | 60 | -0.145 | 21 | -1.964 | 0.050 |

## 成本加倍

| 筛选 | 组合 | 月数 | 总收益(%) | 年化收益(%) | 年化波动率(%) | 最大回撤(%) | 夏普比率 | 月均单边换手率(%) | 相对中证800价格指数年化超额(%) | 相对中证800全收益指数年化超额(%) | 相对等权股票池年化超额(%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 只用过去数据 | ESG分歧合成因子 | 60 | 5.39 | 1.06 | 20.81 | 41.22 | 0.08 | 57.82 | 1.62 | -0.69 | -4.72 |
| 只用过去数据 | ESG表现因子 | 60 | 42.45 | 7.33 | 19.43 | 23.89 | 0.38 | 13.85 | 7.89 | 5.59 | 1.56 |
| 只用过去数据 | 不含ESG模型 | 60 | 10.22 | 1.97 | 17.24 | 27.54 | 0.11 | 64.22 | 2.53 | 0.22 | -3.81 |
| 只用过去数据 | 含ESG模型 | 60 | -8.45 | -1.75 | 18.57 | 36.45 | -0.09 | 59.82 | -1.19 | -3.49 | -7.53 |
| 只用过去数据 | 随机森林筛选 | 60 | -17.42 | -3.76 | 18.15 | 38.72 | -0.21 | 68.24 | -3.19 | -5.50 | -9.53 |
| 全样本筛选 | ESG分歧合成因子 | 60 | 29.09 | 5.24 | 20.26 | 33.34 | 0.28 | 40.68 | 5.80 | 3.50 | -0.54 |
| 全样本筛选 | ESG表现因子 | 60 | 42.45 | 7.33 | 19.43 | 23.89 | 0.38 | 13.85 | 7.89 | 5.59 | 1.56 |
| 全样本筛选 | 不含ESG模型 | 60 | 12.51 | 2.39 | 17.48 | 27.02 | 0.13 | 61.59 | 2.95 | 0.64 | -3.39 |
| 全样本筛选 | 含ESG模型 | 60 | 35.71 | 6.30 | 17.58 | 21.49 | 0.35 | 47.98 | 6.86 | 4.55 | 0.52 |
| 全样本筛选 | 随机森林筛选 | 60 | 20.92 | 3.87 | 17.25 | 24.54 | 0.22 | 61.59 | 4.43 | 2.13 | -1.90 |

## 选入的因子

全样本筛选只有一组；只用过去数据每月重选，下表列出各月的结果。

| 筛选 | 月末 | ESG分歧合成因子 | 不含ESG模型 | 含ESG模型 |
|---|---|---|---|---|
| 只用过去数据 | 2021-01 | ftse_z、ftse_acc、hz_pct、ftse_std、hz_acc | op_yoy_mrq、corr_price_turn、mmt_normal_A、candle_down_shadow、corr_ret_turn、liq_turn_std、vol_highlow_std、mmt_normal_M、candle_up_shadow、liq_vstd | ftse_z、ftse_acc、hz_pct、ftse_std、op_yoy_mrq、corr_price_turn、hz_acc、mmt_normal_A、candle_down_shadow、corr_ret_turn |
| 只用过去数据 | 2021-02 | ftse_z、hz_pct、ftse_acc、ftse_stable、hz_acc | corr_price_turn、op_yoy_mrq、corr_ret_turn、mmt_normal_A、candle_down_shadow、mmt_normal_M、liq_turn_std、vol_highlow_std、ep_mrq、dp_ttm | ftse_z、hz_pct、ftse_acc、ftse_stable、hz_acc、corr_price_turn、op_yoy_mrq、corr_ret_turn、mmt_normal_A、candle_down_shadow |
| 只用过去数据 | 2021-03 | ftse_stable、hz_acc、ml_std、hz_pct、sd_acc | corr_price_turn、op_yoy_mrq、corr_ret_turn、liq_turn_std、vol_highlow_std、mmt_normal_M、mmt_normal_A、ep_mrq、dp_ttm、candle_down_shadow | ftse_stable、hz_acc、ml_std、hz_pct、corr_price_turn、op_yoy_mrq、sd_acc、corr_ret_turn、liq_turn_std、vol_highlow_std |
| 只用过去数据 | 2021-04 | ml_std、hz_pct、hz_acc、ftse_stable、sd_acc | corr_price_turn、op_yoy_mrq、corr_ret_turn、mmt_normal_A、liq_turn_std、mmt_normal_M、candle_down_shadow、vol_highlow_std、dp_ttm、ep_mrq | ml_std、hz_pct、corr_price_turn、hz_acc、ftse_stable、sd_acc、op_yoy_mrq、corr_ret_turn、mmt_normal_A、liq_turn_std |
| 只用过去数据 | 2021-05 | ml_std、hz_pct、hz_acc、ftse_z、sd_acc | corr_price_turn、op_yoy_mrq、corr_ret_turn、mmt_normal_A、mmt_normal_M、liq_turn_std、candle_down_shadow、vol_highlow_std、dp_ttm、liq_vstd | ml_std、hz_pct、hz_acc、corr_price_turn、ftse_z、op_yoy_mrq、sd_acc、corr_ret_turn、mmt_normal_A、mmt_normal_M |
| 只用过去数据 | 2021-06 | ml_std、hz_acc、ftse_z、hz_pct、sd_acc | corr_price_turn、op_yoy_mrq、mmt_normal_A、corr_ret_turn、liq_turn_std、mmt_normal_M、candle_down_shadow、liq_vstd、vol_highlow_std、dp_ttm | ml_std、hz_acc、ftse_z、hz_pct、corr_price_turn、op_yoy_mrq、sd_acc、mmt_normal_A、corr_ret_turn、liq_turn_std |
| 只用过去数据 | 2021-07 | ml_std、hz_pct、hz_acc、ftse_acc、sd_acc | op_yoy_mrq、corr_price_turn、mmt_normal_A、corr_ret_turn、liq_turn_std、candle_up_shadow、mmt_normal_M、vol_highlow_std、candle_down_shadow、liq_vstd | ml_std、op_yoy_mrq、hz_pct、hz_acc、corr_price_turn、ftse_acc、sd_acc、mmt_normal_A、corr_ret_turn、liq_turn_std |
| 只用过去数据 | 2021-08 | hz_pct、ml_std、hz_acc、ftse_acc、ftse_pct | op_yoy_mrq、corr_price_turn、mmt_normal_A、corr_ret_turn、liq_turn_std、candle_up_shadow、ep_mrq、vol_highlow_std、candle_down_shadow、liq_vstd | op_yoy_mrq、hz_pct、ml_std、hz_acc、ftse_acc、ftse_pct、corr_price_turn、mmt_normal_A、corr_ret_turn、liq_turn_std |
| 只用过去数据 | 2021-09 | ml_std、hz_pct、hz_acc、ftse_pct、ftse_acc | op_yoy_mrq、corr_price_turn、mmt_normal_A、corr_ret_turn、liq_turn_std、ep_mrq、liq_vstd、dp_ttm、vol_highlow_std、mmt_normal_M | ml_std、hz_pct、op_yoy_mrq、hz_acc、ftse_pct、ftse_acc、corr_price_turn、mmt_normal_A、corr_ret_turn、liq_turn_std |
| 只用过去数据 | 2021-10 | hz_pct、ml_std、ftse_acc、hz_acc、hz_stable | op_yoy_mrq、corr_price_turn、mmt_normal_A、corr_ret_turn、liq_turn_std、mmt_normal_M、candle_down_shadow、vol_highlow_std、liq_vstd、candle_up_shadow | hz_pct、ml_std、ftse_acc、hz_acc、hz_stable、op_yoy_mrq、corr_price_turn、mmt_normal_A、corr_ret_turn、liq_turn_std |
| 只用过去数据 | 2021-11 | hz_pct、hz_acc、ftse_acc、ml_std、hz_stable | corr_price_turn、op_yoy_mrq、corr_ret_turn、mmt_normal_A、liq_turn_std、mmt_normal_M、vol_highlow_std、candle_down_shadow、liq_vstd、candle_up_shadow | hz_pct、hz_acc、ftse_acc、ml_std、corr_price_turn、hz_stable、op_yoy_mrq、corr_ret_turn、mmt_normal_A、liq_turn_std |
| 只用过去数据 | 2021-12 | ftse_acc、hz_pct、ftse_pct、ml_std、hz_acc | corr_price_turn、op_yoy_mrq、corr_ret_turn、liq_turn_std、mmt_normal_M、vol_highlow_std、candle_down_shadow、mmt_normal_A、liq_vstd、dp_ttm | ftse_acc、hz_pct、ftse_pct、ml_std、hz_acc、corr_price_turn、op_yoy_mrq、corr_ret_turn、liq_turn_std、mmt_normal_M |
| 只用过去数据 | 2022-01 | ml_std、ftse_acc、ftse_pct、hz_stable、hz_pct | corr_price_turn、op_yoy_mrq、liq_turn_std、vol_highlow_std、candle_down_shadow、corr_ret_turn、dp_ttm、liq_vstd、mmt_normal_M、ep_mrq | ml_std、ftse_acc、ftse_pct、hz_stable、corr_price_turn、hz_pct、op_yoy_mrq、liq_turn_std、vol_highlow_std、candle_down_shadow |
| 只用过去数据 | 2022-02 | ftse_acc、ml_std、hz_stable、ftse_pct、hz_pct | corr_price_turn、op_yoy_mrq、liq_turn_std、vol_highlow_std、corr_ret_turn、candle_down_shadow、dp_ttm、mmt_normal_M、mmt_normal_A、ep_mrq | ftse_acc、ml_std、corr_price_turn、hz_stable、ftse_pct、op_yoy_mrq、hz_pct、liq_turn_std、vol_highlow_std、corr_ret_turn |
| 只用过去数据 | 2022-03 | ml_std、ftse_acc、hz_stable、hz_pct、ftse_pct | corr_price_turn、op_yoy_mrq、liq_turn_std、vol_highlow_std、dp_ttm、corr_ret_turn、ep_mrq、mmt_normal_A、mmt_normal_M、candle_down_shadow | ml_std、ftse_acc、corr_price_turn、hz_stable、hz_pct、ftse_pct、op_yoy_mrq、liq_turn_std、vol_highlow_std、dp_ttm |
| 只用过去数据 | 2022-04 | wind_pct、ml_std、hz_stable、ftse_acc、ftse_pct | corr_price_turn、op_yoy_mrq、liq_turn_std、dp_ttm、vol_highlow_std、ep_mrq、corr_ret_turn、candle_down_shadow、liq_vstd、mmt_normal_A | wind_pct、ml_std、corr_price_turn、hz_stable、ftse_acc、ftse_pct、op_yoy_mrq、liq_turn_std、dp_ttm、vol_highlow_std |
| 只用过去数据 | 2022-05 | ml_std、wind_acc、ftse_acc、hz_stable、wind_std | corr_price_turn、op_yoy_mrq、liq_turn_std、corr_ret_turn、vol_highlow_std、dp_ttm、liq_vstd、ep_mrq、candle_down_shadow、mmt_normal_M | ml_std、wind_acc、corr_price_turn、ftse_acc、hz_stable、wind_std、op_yoy_mrq、liq_turn_std、corr_ret_turn、vol_highlow_std |
| 只用过去数据 | 2022-06 | wind_acc、ml_std、ftse_acc、wind_std、wind_z | corr_price_turn、op_yoy_mrq、liq_turn_std、corr_ret_turn、vol_highlow_std、candle_down_shadow、mmt_normal_M、liq_vstd、dp_ttm、mmt_normal_A | wind_acc、ml_std、corr_price_turn、ftse_acc、wind_std、wind_z、op_yoy_mrq、liq_turn_std、corr_ret_turn、vol_highlow_std |
| 只用过去数据 | 2022-07 | wind_std、ml_std、wind_stable、ftse_acc、wind_z | corr_price_turn、op_yoy_mrq、liq_turn_std、corr_ret_turn、vol_highlow_std、candle_down_shadow、mmt_normal_M、liq_vstd、mmt_normal_A、dp_ttm | wind_std、ml_std、corr_price_turn、wind_stable、ftse_acc、wind_z、op_yoy_mrq、liq_turn_std、corr_ret_turn、vol_highlow_std |
| 只用过去数据 | 2022-08 | wind_std、ml_std、ftse_acc、wind_stable、ftse_z | corr_price_turn、liq_turn_std、corr_ret_turn、op_yoy_mrq、vol_highlow_std、candle_down_shadow、mmt_normal_M、liq_vstd、dp_ttm、mmt_normal_A | wind_std、ml_std、corr_price_turn、ftse_acc、wind_stable、ftse_z、liq_turn_std、corr_ret_turn、op_yoy_mrq、vol_highlow_std |
| 只用过去数据 | 2022-09 | wind_std、ml_std、wind_z、ftse_acc、wind_stable | corr_price_turn、liq_turn_std、corr_ret_turn、roe_yoy_mrq、liq_vstd、vol_highlow_std、candle_down_shadow、dp_ttm、mmt_normal_A、mmt_normal_M | wind_std、ml_std、wind_z、corr_price_turn、ftse_acc、wind_stable、liq_turn_std、corr_ret_turn、roe_yoy_mrq、liq_vstd |
| 只用过去数据 | 2022-10 | wind_z、wind_std、ml_std、ftse_acc、hz_stable | corr_price_turn、liq_turn_std、corr_ret_turn、liq_vstd、roe_yoy_mrq、vol_highlow_std、candle_down_shadow、dp_ttm、mmt_normal_M、mmt_normal_A | wind_z、wind_std、ml_std、corr_price_turn、ftse_acc、liq_turn_std、hz_stable、corr_ret_turn、liq_vstd、roe_yoy_mrq |
| 只用过去数据 | 2022-11 | ml_std、ftse_acc、wind_std、ftse_z、hz_stable | corr_price_turn、liq_turn_std、corr_ret_turn、liq_vstd、vol_highlow_std、mmt_normal_M、dp_ttm、roe_yoy_mrq、candle_down_shadow、mmt_normal_A | ml_std、corr_price_turn、ftse_acc、wind_std、liq_turn_std、ftse_z、hz_stable、corr_ret_turn、liq_vstd、vol_highlow_std |
| 只用过去数据 | 2022-12 | ml_std、ftse_acc、ftse_z、hz_stable、wind_std | corr_price_turn、liq_turn_std、corr_ret_turn、liq_vstd、vol_highlow_std、dp_ttm、candle_down_shadow、mmt_normal_M、roe_yoy_mrq、mmt_normal_A | corr_price_turn、ml_std、ftse_acc、ftse_z、liq_turn_std、hz_stable、wind_std、corr_ret_turn、liq_vstd、vol_highlow_std |
| 只用过去数据 | 2023-01 | ml_std、ftse_acc、ftse_z、wind_std、hz_stable | corr_price_turn、liq_turn_std、corr_ret_turn、vol_highlow_std、liq_vstd、mmt_normal_M、dp_ttm、candle_down_shadow、roe_yoy_mrq、ep_mrq | ml_std、corr_price_turn、ftse_acc、ftse_z、liq_turn_std、wind_std、hz_stable、corr_ret_turn、vol_highlow_std、liq_vstd |
| 只用过去数据 | 2023-02 | ml_std、wind_std、ftse_acc、ftse_z、hz_stable | corr_price_turn、liq_turn_std、vol_highlow_std、liq_vstd、corr_ret_turn、dp_ttm、mmt_normal_M、candle_down_shadow、ep_mrq、roe_yoy_mrq | ml_std、corr_price_turn、wind_std、ftse_acc、ftse_z、liq_turn_std、hz_stable、vol_highlow_std、liq_vstd、corr_ret_turn |
| 只用过去数据 | 2023-03 | ml_std、wind_std、hz_stable、ftse_acc、ftse_z | corr_price_turn、liq_turn_std、vol_highlow_std、liq_vstd、dp_ttm、corr_ret_turn、mmt_normal_M、candle_down_shadow、ep_mrq、roe_yoy_mrq | ml_std、wind_std、corr_price_turn、liq_turn_std、hz_stable、ftse_acc、ftse_z、vol_highlow_std、liq_vstd、dp_ttm |
| 只用过去数据 | 2023-04 | ml_std、wind_std、ftse_z、hz_stable、ftse_acc | liq_turn_std、corr_price_turn、liq_vstd、dp_ttm、vol_highlow_std、corr_ret_turn、ep_mrq、candle_down_shadow、mmt_normal_M、roe_yoy_mrq | ml_std、wind_std、liq_turn_std、ftse_z、corr_price_turn、hz_stable、ftse_acc、liq_vstd、dp_ttm、vol_highlow_std |
| 只用过去数据 | 2023-05 | ml_std、wind_std、ftse_z、ftse_acc、hz_stable | liq_turn_std、corr_price_turn、liq_vstd、dp_ttm、vol_highlow_std、corr_ret_turn、candle_down_shadow、ep_mrq、mmt_normal_M、roe_yoy_mrq | ml_std、wind_std、liq_turn_std、ftse_z、ftse_acc、hz_stable、corr_price_turn、liq_vstd、dp_ttm、vol_highlow_std |
| 只用过去数据 | 2023-06 | ml_std、wind_std、ftse_acc、ftse_z、hz_stable | liq_turn_std、corr_price_turn、liq_vstd、dp_ttm、vol_highlow_std、corr_ret_turn、ep_mrq、candle_down_shadow、mmt_avg_M、roe_yoy_mrq | ml_std、wind_std、ftse_acc、liq_turn_std、corr_price_turn、ftse_z、hz_stable、liq_vstd、dp_ttm、vol_highlow_std |
| 只用过去数据 | 2023-07 | ml_std、ftse_acc、ftse_z、hz_stable、wind_std | liq_turn_std、corr_price_turn、liq_vstd、vol_highlow_std、dp_ttm、corr_ret_turn、ep_mrq、candle_down_shadow、mmt_avg_M、roe_yoy_mrq | ml_std、liq_turn_std、corr_price_turn、ftse_acc、ftse_z、hz_stable、wind_std、liq_vstd、vol_highlow_std、dp_ttm |
| 只用过去数据 | 2023-08 | ml_std、ftse_z、ftse_acc、wind_std、hz_stable | liq_turn_std、corr_price_turn、liq_vstd、dp_ttm、vol_highlow_std、corr_ret_turn、candle_down_shadow、ep_mrq、mmt_avg_M、roe_yoy_mrq | ml_std、liq_turn_std、corr_price_turn、ftse_z、ftse_acc、wind_std、hz_stable、liq_vstd、dp_ttm、vol_highlow_std |
| 只用过去数据 | 2023-09 | wind_std、ml_std、hz_stable、ftse_z、ftse_acc | liq_turn_std、corr_price_turn、liq_vstd、dp_ttm、vol_highlow_std、corr_ret_turn、ep_mrq、candle_down_shadow、mmt_avg_M、mmt_normal_A | wind_std、liq_turn_std、ml_std、hz_stable、ftse_z、corr_price_turn、liq_vstd、dp_ttm、ftse_acc、vol_highlow_std |
| 只用过去数据 | 2023-10 | wind_std、ml_std、hz_stable、ftse_z、ftse_acc | liq_turn_std、liq_vstd、corr_price_turn、dp_ttm、vol_highlow_std、candle_down_shadow、corr_ret_turn、ep_mrq、mmt_avg_M、mmt_normal_A | wind_std、ml_std、liq_turn_std、hz_stable、liq_vstd、ftse_z、corr_price_turn、ftse_acc、dp_ttm、vol_highlow_std |
| 只用过去数据 | 2023-11 | wind_std、ml_std、hz_stable、ftse_acc、ftse_z | liq_turn_std、liq_vstd、corr_price_turn、vol_highlow_std、dp_ttm、corr_ret_turn、candle_down_shadow、ep_mrq、mmt_avg_M、mmt_normal_A | wind_std、liq_turn_std、ml_std、liq_vstd、hz_stable、corr_price_turn、vol_highlow_std、dp_ttm、ftse_acc、ftse_z |
| 只用过去数据 | 2023-12 | wind_std、ml_std、ftse_z、hz_stable、ftse_acc | liq_turn_std、liq_vstd、dp_ttm、corr_price_turn、vol_highlow_std、corr_ret_turn、candle_down_shadow、ep_mrq、mmt_avg_M、mmt_normal_A | liq_turn_std、wind_std、ml_std、liq_vstd、dp_ttm、ftse_z、corr_price_turn、hz_stable、ftse_acc、vol_highlow_std |
| 只用过去数据 | 2024-01 | ml_std、hz_stable、ftse_z、wind_std、ftse_acc | liq_turn_std、dp_ttm、corr_price_turn、liq_vstd、vol_highlow_std、candle_down_shadow、corr_ret_turn、ep_mrq、mmt_avg_M、mmt_normal_A | liq_turn_std、dp_ttm、ml_std、corr_price_turn、liq_vstd、vol_highlow_std、hz_stable、ftse_z、wind_std、ftse_acc |
| 只用过去数据 | 2024-02 | ml_std、hz_stable、ftse_z、wind_std、wind_z | liq_turn_std、dp_ttm、corr_price_turn、vol_highlow_std、liq_vstd、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_avg_M、mmt_normal_A | liq_turn_std、dp_ttm、ml_std、corr_price_turn、hz_stable、ftse_z、vol_highlow_std、liq_vstd、wind_std、wind_z |
| 只用过去数据 | 2024-03 | ftse_z、ml_std、hz_stable、wind_std、wind_z | liq_turn_std、dp_ttm、vol_highlow_std、corr_price_turn、liq_vstd、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_avg_M、mmt_normal_A | liq_turn_std、dp_ttm、vol_highlow_std、ftse_z、ml_std、corr_price_turn、hz_stable、wind_std、liq_vstd、wind_z |
| 只用过去数据 | 2024-04 | ftse_z、wind_std、ml_std、hz_stable、wind_z | liq_turn_std、dp_ttm、vol_highlow_std、corr_price_turn、liq_vstd、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_normal_A、mmt_avg_M | liq_turn_std、dp_ttm、ftse_z、vol_highlow_std、corr_price_turn、wind_std、liq_vstd、ml_std、hz_stable、wind_z |
| 只用过去数据 | 2024-05 | ftse_z、hz_stable、ml_std、wind_z、wind_std | liq_turn_std、dp_ttm、vol_highlow_std、corr_price_turn、liq_vstd、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_normal_A、mmt_avg_M | liq_turn_std、dp_ttm、vol_highlow_std、ftse_z、corr_price_turn、liq_vstd、hz_stable、ml_std、wind_z、wind_std |
| 只用过去数据 | 2024-06 | ftse_z、hz_stable、wind_z、wind_pct、ml_std | liq_turn_std、dp_ttm、vol_highlow_std、corr_price_turn、liq_vstd、ep_mrq、candle_down_shadow、corr_ret_turn、mmt_normal_A、roe_yoy_mrq | liq_turn_std、dp_ttm、vol_highlow_std、corr_price_turn、liq_vstd、ftse_z、hz_stable、wind_z、wind_pct、ml_std |
| 只用过去数据 | 2024-07 | hz_stable、wind_z、ftse_z、ml_std、wind_pct | liq_turn_std、vol_highlow_std、dp_ttm、corr_price_turn、liq_vstd、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_normal_A、roe_yoy_mrq | liq_turn_std、vol_highlow_std、dp_ttm、corr_price_turn、liq_vstd、hz_stable、wind_z、ftse_z、ml_std、wind_pct |
| 只用过去数据 | 2024-08 | wind_z、hz_stable、ftse_z、ml_std、ml_stable | liq_turn_std、vol_highlow_std、dp_ttm、corr_price_turn、liq_vstd、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_normal_A、roe_yoy_mrq | liq_turn_std、vol_highlow_std、dp_ttm、corr_price_turn、liq_vstd、wind_z、hz_stable、ftse_z、ml_std、ml_stable |
| 只用过去数据 | 2024-09 | hz_stable、wind_z、ml_std、ftse_z、ml_stable | liq_turn_std、vol_highlow_std、dp_ttm、corr_price_turn、liq_vstd、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_normal_A、mmt_avg_M | liq_turn_std、vol_highlow_std、dp_ttm、corr_price_turn、hz_stable、liq_vstd、wind_z、ml_std、ftse_z、ml_stable |
| 只用过去数据 | 2024-10 | hz_stable、wind_z、ml_std、ftse_z、wind_std | liq_turn_std、vol_highlow_std、dp_ttm、corr_price_turn、liq_vstd、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_avg_M、mmt_normal_A | liq_turn_std、vol_highlow_std、dp_ttm、hz_stable、corr_price_turn、liq_vstd、wind_z、ml_std、ftse_z、wind_std |
| 只用过去数据 | 2024-11 | wind_z、hz_stable、ml_std、wind_acc、ftse_z | liq_turn_std、vol_highlow_std、dp_ttm、liq_vstd、corr_price_turn、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_avg_M、mmt_normal_A | liq_turn_std、vol_highlow_std、dp_ttm、liq_vstd、wind_z、hz_stable、corr_price_turn、ml_std、wind_acc、ftse_z |
| 只用过去数据 | 2024-12 | hz_stable、wind_z、ml_std、ftse_acc、esg_std | liq_turn_std、vol_highlow_std、dp_ttm、liq_vstd、corr_price_turn、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_avg_M、mmt_normal_A | liq_turn_std、vol_highlow_std、dp_ttm、liq_vstd、corr_price_turn、hz_stable、wind_z、ml_std、ftse_acc、esg_std |
| 只用过去数据 | 2025-01 | hz_stable、ml_std、ftse_acc、ftse_z、wind_z | liq_turn_std、vol_highlow_std、dp_ttm、liq_vstd、corr_price_turn、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_normal_A、roe_yoy_mrq | liq_turn_std、vol_highlow_std、dp_ttm、liq_vstd、corr_price_turn、hz_stable、ml_std、ftse_acc、ftse_z、wind_z |
| 只用过去数据 | 2025-02 | hz_stable、ml_std、ftse_acc、ftse_z、esg_std | liq_turn_std、vol_highlow_std、liq_vstd、dp_ttm、corr_price_turn、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_avg_M、mmt_normal_A | liq_turn_std、vol_highlow_std、liq_vstd、dp_ttm、corr_price_turn、hz_stable、ml_std、ftse_acc、ftse_z、esg_std |
| 只用过去数据 | 2025-03 | ftse_acc、hz_stable、ml_std、wind_z、ftse_z | liq_turn_std、vol_highlow_std、liq_vstd、dp_ttm、corr_price_turn、ep_mrq、corr_ret_turn、candle_down_shadow、mmt_normal_M、mmt_normal_A | liq_turn_std、vol_highlow_std、liq_vstd、dp_ttm、corr_price_turn、ftse_acc、hz_stable、ml_std、wind_z、ftse_z |
| 只用过去数据 | 2025-04 | hz_stable、wind_acc、wind_z、ml_std、ftse_acc | liq_turn_std、vol_highlow_std、liq_vstd、corr_price_turn、dp_ttm、corr_ret_turn、ep_mrq、candle_down_shadow、mmt_normal_M、mmt_normal_A | liq_turn_std、vol_highlow_std、liq_vstd、corr_price_turn、dp_ttm、hz_stable、wind_acc、wind_z、ml_std、ftse_acc |
| 只用过去数据 | 2025-05 | hz_stable、wind_z、ftse_acc、ftse_z、ml_std | liq_turn_std、vol_highlow_std、liq_vstd、corr_price_turn、dp_ttm、corr_ret_turn、ep_mrq、candle_down_shadow、mmt_normal_M、mmt_normal_A | liq_turn_std、vol_highlow_std、liq_vstd、corr_price_turn、dp_ttm、hz_stable、wind_z、ftse_acc、ftse_z、ml_std |
| 只用过去数据 | 2025-06 | hz_stable、wind_z、ftse_z、ml_std、wind_acc | liq_turn_std、vol_highlow_std、liq_vstd、corr_price_turn、dp_ttm、corr_ret_turn、ep_mrq、mmt_normal_M、candle_down_shadow、mmt_normal_A | liq_turn_std、vol_highlow_std、liq_vstd、corr_price_turn、dp_ttm、hz_stable、wind_z、ftse_z、ml_std、corr_ret_turn |
| 只用过去数据 | 2025-07 | hz_stable、wind_z、ml_std、ftse_acc、ftse_z | liq_turn_std、vol_highlow_std、liq_vstd、corr_price_turn、dp_ttm、ep_mrq、corr_ret_turn、mmt_normal_M、candle_down_shadow、mmt_normal_A | liq_turn_std、vol_highlow_std、liq_vstd、corr_price_turn、dp_ttm、hz_stable、wind_z、ml_std、ftse_acc、ftse_z |
| 只用过去数据 | 2025-08 | hz_stable、wind_z、ml_std、ftse_acc、ftse_z | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、ep_mrq、corr_ret_turn、mmt_normal_M、mmt_normal_A、roe_yoy_mrq | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、hz_stable、dp_ttm、wind_z、ml_std、ftse_acc、ftse_z |
| 只用过去数据 | 2025-09 | hz_stable、wind_z、ml_std、ftse_acc、ftse_z | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、ep_mrq、corr_ret_turn、mmt_normal_M、roe_yoy_mrq、mmt_normal_A | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、hz_stable、dp_ttm、wind_z、ml_std、ftse_acc、ftse_z |
| 只用过去数据 | 2025-10 | hz_stable、ml_std、wind_z、ftse_acc、wind_acc | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、ep_mrq、corr_ret_turn、mmt_avg_M、candle_down_shadow、roe_yoy_mrq | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、hz_stable、dp_ttm、ml_std、wind_z、ftse_acc、wind_acc |
| 只用过去数据 | 2025-11 | hz_stable、ml_std、wind_z、wind_acc、ml_stable | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、ep_mrq、corr_ret_turn、mmt_avg_M、candle_down_shadow、roe_yoy_mrq | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、hz_stable、ml_std、wind_z、ep_mrq、wind_acc |
| 只用过去数据 | 2025-12 | hz_stable、ml_std、ftse_acc、wind_z、wind_std | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、ep_mrq、corr_ret_turn、mmt_normal_M、candle_down_shadow、roe_yoy_mrq | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、hz_stable、ml_std、ep_mrq、ftse_acc、wind_z |
| 全样本筛选 | 2021-01 | hz_stable、ml_std、wind_std、ftse_acc、esg_std | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、ep_mrq、corr_ret_turn、roe_yoy_mrq、mmt_avg_M、candle_down_shadow | liq_turn_std、vol_highlow_std、corr_price_turn、liq_vstd、dp_ttm、hz_stable、ml_std、ep_mrq、wind_std、ftse_acc |

## 全样本的月度秩IC和IR

IR为月度秩IC均值除以标准差。他的阈值（ESG分歧0.4、传统0.3）基于交易日IC，与月度IR不在同一尺度，这里只列出是否超过。

| 因子 | IC均值 | IC标准差 | 月数 | IR | 类别 | 他的阈值 | 超过他的阈值 |
|---|---|---|---|---|---|---|---|
| esg_mean | 0.0095 | 0.0631 | 84 | 0.1506 | ESG分歧 | 0.4000 | False |
| esg_max_min | -0.0055 | 0.0347 | 84 | -0.1574 | ESG分歧 | 0.4000 | False |
| esg_std | -0.0071 | 0.0348 | 84 | -0.2026 | ESG分歧 | 0.4000 | False |
| esg_skew | 0.0018 | 0.0396 | 84 | 0.0442 | ESG分歧 | 0.4000 | False |
| esg_max_min_mult_mean | 0.0007 | 0.0465 | 84 | 0.0158 | ESG分歧 | 0.4000 | False |
| esg_std_mult_mean | -0.0007 | 0.0447 | 84 | -0.0147 | ESG分歧 | 0.4000 | False |
| hz_pct | -0.0080 | 0.0449 | 73 | -0.1784 | ESG分歧 | 0.4000 | False |
| hz_acc | -0.0058 | 0.0408 | 80 | -0.1414 | ESG分歧 | 0.4000 | False |
| hz_std | -0.0041 | 0.0364 | 82 | -0.1117 | ESG分歧 | 0.4000 | False |
| hz_stable | 0.0128 | 0.0480 | 82 | 0.2666 | ESG分歧 | 0.4000 | False |
| hz_z | 0.0022 | 0.0437 | 81 | 0.0498 | ESG分歧 | 0.4000 | False |
| wind_pct | -0.0020 | 0.0464 | 36 | -0.0439 | ESG分歧 | 0.4000 | False |
| wind_acc | 0.0078 | 0.0402 | 42 | 0.1929 | ESG分歧 | 0.4000 | False |
| wind_std | 0.0065 | 0.0287 | 46 | 0.2266 | ESG分歧 | 0.4000 | False |
| wind_stable | -0.0051 | 0.0406 | 46 | -0.1262 | ESG分歧 | 0.4000 | False |
| wind_z | -0.0057 | 0.0348 | 45 | -0.1629 | ESG分歧 | 0.4000 | False |
| sd_pct | -0.0003 | 0.0450 | 69 | -0.0062 | ESG分歧 | 0.4000 | False |
| sd_acc | -0.0045 | 0.0464 | 77 | -0.0979 | ESG分歧 | 0.4000 | False |
| sd_std | -0.0001 | 0.0444 | 82 | -0.0033 | ESG分歧 | 0.4000 | False |
| sd_stable | 0.0007 | 0.0476 | 82 | 0.0153 | ESG分歧 | 0.4000 | False |
| sd_z | 0.0079 | 0.0423 | 81 | 0.1873 | ESG分歧 | 0.4000 | False |
| ml_pct | -0.0004 | 0.0553 | 66 | -0.0078 | ESG分歧 | 0.4000 | False |
| ml_acc | -0.0001 | 0.0595 | 76 | -0.0014 | ESG分歧 | 0.4000 | False |
| ml_std | -0.0116 | 0.0470 | 82 | -0.2481 | ESG分歧 | 0.4000 | False |
| ml_stable | 0.0126 | 0.0718 | 82 | 0.1760 | ESG分歧 | 0.4000 | False |
| ml_z | -0.0005 | 0.0514 | 81 | -0.0100 | ESG分歧 | 0.4000 | False |
| bbg_pct | -0.0013 | 0.0497 | 71 | -0.0271 | ESG分歧 | 0.4000 | False |
| bbg_acc | -0.0002 | 0.0554 | 78 | -0.0035 | ESG分歧 | 0.4000 | False |
| bbg_std | 0.0051 | 0.0380 | 82 | 0.1351 | ESG分歧 | 0.4000 | False |
| bbg_stable | 0.0043 | 0.0581 | 82 | 0.0736 | ESG分歧 | 0.4000 | False |
| bbg_z | -0.0021 | 0.0398 | 81 | -0.0530 | ESG分歧 | 0.4000 | False |
| ftse_pct | -0.0054 | 0.0595 | 47 | -0.0904 | ESG分歧 | 0.4000 | False |
| ftse_acc | -0.0123 | 0.0551 | 54 | -0.2238 | ESG分歧 | 0.4000 | False |
| ftse_std | 0.0006 | 0.0387 | 64 | 0.0162 | ESG分歧 | 0.4000 | False |
| ftse_stable | 0.0087 | 0.0608 | 64 | 0.1425 | ESG分歧 | 0.4000 | False |
| ftse_z | 0.0075 | 0.0469 | 63 | 0.1598 | ESG分歧 | 0.4000 | False |
| liq_turn_avg | -0.0402 | 0.1127 | 84 | -0.3569 | 传统 | 0.3000 | True |
| liq_turn_std | -0.0410 | 0.0980 | 84 | -0.4189 | 传统 | 0.3000 | True |
| liq_vstd | -0.0232 | 0.0789 | 84 | -0.2945 | 传统 | 0.3000 | False |
| corr_price_turn | -0.0232 | 0.0771 | 84 | -0.3011 | 传统 | 0.3000 | True |
| corr_ret_turn | -0.0162 | 0.0801 | 84 | -0.2019 | 传统 | 0.3000 | False |
| vol_highlow_std | -0.0456 | 0.1125 | 84 | -0.4056 | 传统 | 0.3000 | True |
| candle_up_shadow | 0.0010 | 0.0573 | 84 | 0.0182 | 传统 | 0.3000 | False |
| candle_down_shadow | 0.0114 | 0.0762 | 84 | 0.1494 | 传统 | 0.3000 | False |
| mmt_normal_M | -0.0165 | 0.1143 | 84 | -0.1445 | 传统 | 0.3000 | False |
| mmt_normal_A | 0.0206 | 0.1494 | 84 | 0.1382 | 传统 | 0.3000 | False |
| mmt_avg_M | -0.0168 | 0.1124 | 84 | -0.1497 | 传统 | 0.3000 | False |
| ep_mrq | 0.0270 | 0.1172 | 84 | 0.2300 | 传统 | 0.3000 | False |
| dp_ttm | 0.0292 | 0.1023 | 84 | 0.2859 | 传统 | 0.3000 | False |
| npr_yoy_mrq | 0.0089 | 0.0876 | 84 | 0.1011 | 传统 | 0.3000 | False |
| roe_yoy_mrq | 0.0145 | 0.0956 | 84 | 0.1517 | 传统 | 0.3000 | False |
| op_yoy_mrq | 0.0104 | 0.1026 | 84 | 0.1012 | 传统 | 0.3000 | False |

## 随机森林

| 筛选 | 月数 | 最少 | 平均 | 最多 | 交集为空的月数 |
|---|---|---|---|---|---|
| 全样本筛选 | 60 | 35 | 68.3 | 86 | 0 |
| 只用过去数据 | 60 | 50 | 73.2 | 98 | 0 |

| 训练窗口起点 | ccp_alpha | max_depth | max_features | 窗口内平均精确率 | 筛选 |
|---|---|---|---|---|---|
| 2021-01 | 1e-08 | 4 | 4 | 0.4460 | 只用过去数据 |
| 2021-04 | 1e-08 | 4 | 6 | 0.4415 | 只用过去数据 |
| 2021-07 | 1e-08 | 7 | 6 | 0.4272 | 只用过去数据 |
| 2021-10 | 1e-08 | 7 | 5 | 0.4287 | 只用过去数据 |
| 2022-01 | 1e-08 | 7 | 8 | 0.4371 | 只用过去数据 |
| 2022-04 | 1e-08 | 5 | 8 | 0.4402 | 只用过去数据 |
| 2022-07 | 1e-08 | 5 | 6 | 0.4667 | 只用过去数据 |
| 2022-10 | 1e-08 | 6 | 4 | 0.4735 | 只用过去数据 |
| 2023-01 | 1e-08 | 3 | 3 | 0.4770 | 只用过去数据 |
| 2023-04 | 1e-08 | 6 | 8 | 0.4560 | 只用过去数据 |
| 2023-07 | 1e-08 | 3 | 4 | 0.4810 | 只用过去数据 |
| 2023-10 | 1e-08 | 6 | 8 | 0.4854 | 只用过去数据 |
| 2024-01 | 1e-08 | 4 | 4 | 0.5164 | 只用过去数据 |
| 2024-04 | 1e-08 | 4 | 4 | 0.4957 | 只用过去数据 |
| 2024-07 | 1e-08 | 5 | 6 | 0.4905 | 只用过去数据 |
| 2024-10 | 1e-08 | 3 | 5 | 0.4569 | 只用过去数据 |
| 2025-01 | 1e-08 | 6 | 6 | 0.4441 | 只用过去数据 |
| 2025-04 | 1e-08 | 3 | 8 | 0.4472 | 只用过去数据 |
| 2025-07 | 1e-08 | 7 | 3 | 0.4245 | 只用过去数据 |
| 2025-10 | 1e-08 | 7 | 9 | 0.4144 | 只用过去数据 |
| 2021-01 | 1e-08 | 7 | 8 | 0.4282 | 全样本筛选 |
| 2021-04 | 1e-08 | 7 | 8 | 0.4200 | 全样本筛选 |
| 2021-07 | 1e-08 | 7 | 8 | 0.4165 | 全样本筛选 |
| 2021-10 | 1e-08 | 7 | 8 | 0.4192 | 全样本筛选 |
| 2022-01 | 1e-08 | 7 | 8 | 0.4267 | 全样本筛选 |
| 2022-04 | 1e-08 | 7 | 8 | 0.4385 | 全样本筛选 |
| 2022-07 | 1e-08 | 7 | 8 | 0.4492 | 全样本筛选 |
| 2022-10 | 1e-08 | 7 | 8 | 0.4473 | 全样本筛选 |
| 2023-01 | 1e-08 | 7 | 8 | 0.4556 | 全样本筛选 |
| 2023-04 | 1e-08 | 7 | 8 | 0.4475 | 全样本筛选 |
| 2023-07 | 1e-08 | 7 | 8 | 0.4660 | 全样本筛选 |
| 2023-10 | 1e-08 | 7 | 8 | 0.4769 | 全样本筛选 |
| 2024-01 | 1e-08 | 7 | 8 | 0.4976 | 全样本筛选 |
| 2024-04 | 1e-08 | 7 | 8 | 0.4867 | 全样本筛选 |
| 2024-07 | 1e-08 | 7 | 8 | 0.4825 | 全样本筛选 |
| 2024-10 | 1e-08 | 7 | 8 | 0.4446 | 全样本筛选 |
| 2025-01 | 1e-08 | 7 | 8 | 0.4380 | 全样本筛选 |
| 2025-04 | 1e-08 | 7 | 8 | 0.4418 | 全样本筛选 |
| 2025-07 | 1e-08 | 7 | 8 | 0.4098 | 全样本筛选 |
| 2025-10 | 1e-08 | 7 | 8 | 0.4026 | 全样本筛选 |

## 原始因子的有值比例

| 列 | 有值比例 |
|---|---|
| esg_mean | 1.000 |
| esg_max_min | 1.000 |
| esg_std | 1.000 |
| esg_skew | 1.000 |
| esg_max_min_mult_mean | 1.000 |
| esg_std_mult_mean | 1.000 |
| hz_pct | 0.976 |
| hz_acc | 0.953 |
| hz_std | 0.955 |
| hz_stable | 0.955 |
| hz_z | 0.933 |
| wind_pct | 0.570 |
| wind_acc | 0.552 |
| wind_std | 0.553 |
| wind_stable | 0.553 |
| wind_z | 0.534 |
| sd_pct | 0.960 |
| sd_acc | 0.937 |
| sd_std | 0.939 |
| sd_stable | 0.939 |
| sd_z | 0.915 |
| ml_pct | 0.873 |
| ml_acc | 0.853 |
| ml_std | 0.855 |
| ml_stable | 0.855 |
| ml_z | 0.835 |
| bbg_pct | 0.936 |
| bbg_acc | 0.915 |
| bbg_std | 0.917 |
| bbg_stable | 0.917 |
| bbg_z | 0.897 |
| ftse_pct | 0.589 |
| ftse_acc | 0.573 |
| ftse_std | 0.574 |
| ftse_stable | 0.574 |
| ftse_z | 0.551 |
| turn_20d | 1.000 |
| liq_turn_std | 1.000 |
| liq_vstd | 1.000 |
| corr_price_turn | 1.000 |
| corr_ret_turn | 1.000 |
| vol_highlow_std | 1.000 |
| candle_up_shadow | 1.000 |
| candle_down_shadow | 1.000 |
| rev_1m | 1.000 |
| mom_12_1 | 0.998 |
| mmt_avg_M | 1.000 |
| ep | 1.000 |
| dp_ttm | 1.000 |
| npr_yoy_mrq | 0.999 |
| roe_yoy_mrq | 0.998 |
| np_growth | 0.998 |
