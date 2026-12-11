# Direction results (71 jobs)

## L01 synth s0: merge rule x calibration for 1/3 tiers: recall@10 after exact rerank of L = 100 / 200 / 400 vs uniform 2-bit

| plan | rule | cal | L | r10_rerank100 | r100_in_list100 | r10_rerank200 | r100_in_list200 | r10_rerank400 | r100_in_list400 |
|---|---|---|---|---|---|---|---|---|---|
| uniform2 | score | none | 100 | 0.9928 | 0.7236 |  |  |  |  |
| 1/3@0.5 | score | none | 100 | 1.0000 | 0.8455 |  |  |  |  |
| 1/3@0.5 | z | none | 100 | 0.9974 | 0.4879 |  |  |  |  |
| 1/3@0.5 | rank | none | 100 | 0.9970 | 0.4927 |  |  |  |  |
| 1/3@0.5 | score | item_unbiased | 100 | 1.0000 | 0.8390 |  |  |  |  |
| 1/3@0.5 | z | item_unbiased | 100 | 0.9988 | 0.4891 |  |  |  |  |
| 1/3@0.5 | rank | item_unbiased | 100 | 0.9988 | 0.4929 |  |  |  |  |
| uniform2 | score | none | 200 |  |  | 0.9980 | 0.9141 |  |  |
| 1/3@0.5 | score | none | 200 |  |  | 1.0000 | 0.9880 |  |  |
| 1/3@0.5 | z | none | 200 |  |  | 1.0000 | 0.8573 |  |  |
| 1/3@0.5 | rank | none | 200 |  |  | 1.0000 | 0.8457 |  |  |
| 1/3@0.5 | score | item_unbiased | 200 |  |  | 1.0000 | 0.9858 |  |  |
| 1/3@0.5 | z | item_unbiased | 200 |  |  | 1.0000 | 0.8606 |  |  |
| 1/3@0.5 | rank | item_unbiased | 200 |  |  | 1.0000 | 0.8504 |  |  |
| uniform2 | score | none | 400 |  |  |  |  | 0.9990 | 0.9826 |
| 1/3@0.5 | score | none | 400 |  |  |  |  | 1.0000 | 0.9994 |
| 1/3@0.5 | z | none | 400 |  |  |  |  | 1.0000 | 0.9912 |
| 1/3@0.5 | rank | none | 400 |  |  |  |  | 1.0000 | 0.9881 |
| 1/3@0.5 | score | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.9992 |
| 1/3@0.5 | z | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.9919 |
| 1/3@0.5 | rank | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.9895 |

## L02 synth s0: quota merge: share of the candidate list given to the low tier (0.1 .. 0.9), L = 200, recall after rerank

| q_lo | r10_rerank200 | r100_in_list200 |
|---|---|---|
| 0.1000 | 1.0000 | 0.9817 |
| 0.2500 | 1.0000 | 0.9606 |
| 0.5000 | 1.0000 | 0.8457 |
| 0.7500 | 0.9970 | 0.4927 |
| 0.9000 | 0.9600 | 0.2000 |
| prop_mass=0.000 | 1.0000 | 0.9880 |

## L03 synth s0: plan chosen on Q_val for recall AFTER rerank (L = 100) vs for code-only recall: does the choice change?

| plan | cal | avgbits | r10_val | r10 | r100 | r1 | r10_rerank100 | r10_rerank100_val | summary | budget |
|---|---|---|---|---|---|---|---|---|---|---|
| (1, 3, 0.5) | none | 2.0000 | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 | 1.0000 |  |  |
| (1, 3, 0.5) | item_unbiased | 2.0000 | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 | 0.9999 |  |  |
| (1, 4, 0.3333333333333333) | none | 2.0000 | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 | 1.0000 |  |  |
| (1, 4, 0.3333333333333333) | item_unbiased | 2.0000 | 0.8760 | 0.8716 | 0.8740 | 0.8560 | 1.0000 | 1.0000 |  |  |
| (2, 3, 0.0) | none | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 | 0.9944 |  |  |
| (2, 3, 0.0) | item_unbiased | 2.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | 0.9950 |  |  |
| (1, 3, 0.25) | none | 1.5000 | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 | 1.0000 |  |  |
| (1, 3, 0.25) | item_unbiased | 1.5000 | 0.7905 | 0.7856 | 0.7931 | 0.7080 | 0.9998 | 0.9999 |  |  |
| (1, 2, 0.0) | none | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 | 0.8835 |  |  |
| (1, 2, 0.0) | item_unbiased | 1.0000 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 | 0.8832 |  |  |
| (1, 3, 0.25) | none |  |  | 0.7888 |  |  | 1.0000 |  | r10_val | 1.5000 |
| (1, 3, 0.5) | item_unbiased |  |  | 0.7936 |  |  | 1.0000 |  | r10_val | 2.0000 |
| (1, 3, 0.25) | none |  |  | 0.7888 |  |  | 1.0000 |  | r10_rerank100_val | 1.5000 |
| (1, 3, 0.5) | none |  |  | 0.7888 |  |  | 1.0000 |  | r10_rerank100_val | 2.0000 |

## L04 synth s0: floor on the low tier: 2/3 and 2/4 tiers (2.5 / 3 bits) vs uniform 3: does a 2-bit floor remove the rerank loss?

| plan | avgbits | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| (2, 3, 0.5) | 2.5000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| (2, 3, 0.5) | 2.5000 | item_unbiased | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 |
| (2, 4, 0.5) | 3.0000 | none | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |
| (2, 4, 0.5) | 3.0000 | item_unbiased | 0.8934 | 0.8902 | 0.9639 | 0.6800 | 0.9966 |
| (2, 3, 0.25) | 2.2500 | none | 0.8350 | 0.8270 | 0.9474 | 0.6240 | 0.9962 |
| (2, 3, 0.25) | 2.2500 | item_unbiased | 0.8872 | 0.8822 | 0.9517 | 0.7200 | 0.9992 |
| uniform2 | 2.0000 |  | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |
| uniform3 | 3.0000 |  | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |

## L05 synth s0: rerank depth needed for recall@10 >= 0.9 / 0.95 / 0.99 per configuration (uniform, tiers, calibrated tiers)

| config | r10_L10 | r10_L20 | r10_L50 | r10_L100 | r10_L200 | r10_L400 | r10_L800 | L_for_0.9 | L_for_0.95 | L_for_0.99 |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform2 | 0.8056 | 0.9268 | 0.9800 | 0.9930 | 0.9972 | 0.9988 | 0.9992 | 20 | 50 | 100 |
| tiers | 0.8270 | 0.9386 | 0.9886 | 0.9962 | 0.9986 | 0.9994 | 1.0000 | 20 | 50 | 100 |
| tiers_cal | 0.8822 | 0.9876 | 0.9976 | 0.9992 | 0.9998 | 1.0000 | 1.0000 | 20 | 20 | 50 |
| uniform1 | 0.7540 | 0.8990 | 0.9756 | 0.9914 | 0.9970 | 0.9988 | 0.9998 | 50 | 50 | 100 |

## L06 synth s0: low-tier score offset c x (tier noise x |q|) before the score merge, c chosen on Q_val after rerank (L = 100 / 200)

| L_lo | r10_rerank200 | r100_in_list200 |
|---|---|---|
| 20 | 1.0000 | 0.9817 |
| 50 | 1.0000 | 0.9606 |
| 100 | 1.0000 | 0.8457 |
| 150 | 0.9970 | 0.4927 |

## L07 synth s0: recall@100 of the candidate list (L = 100 / 1000) under tiers vs uniform: is the loss confined to the rerank boundary?

| config | L | r100_in_list | r10_in_list |
|---|---|---|---|
| uniform2 | 100 | 0.9237 | 0.9930 |
| uniform2 | 1000 | 0.9995 | 0.9996 |
| tiers | 100 | 0.9477 | 0.9962 |
| tiers | 1000 | 0.9997 | 1.0000 |
| tiers_cal | 100 | 0.9519 | 0.9992 |
| tiers_cal | 1000 | 0.9999 | 1.0000 |

## L08 synth s0: where do missed neighbours live: share of missed true top-10 (after rerank100) in the low tier vs its population share

constant: missed_total=0, missed_in_low_tier=0, low_tier_share_missed=0.0000, low_tier_share_true_top10=0.0000, low_tier_share_items=0.5000
| cal |
|---|
| none |
| item_unbiased |

## L09 synth s0: merge rule under a 3-tier plan 1/2/4 (5% / 85% / 10%): plain score vs calibrated vs z-score, after rerank 100

constant: avgbits=1.9500, r10_rerank100=1.0000
| cal | rule | r100_in_list100 |
|---|---|---|
| none | score | 0.8586 |
| none | z | 0.4471 |
| item_unbiased | score | 0.8341 |
| item_unbiased | z | 0.4476 |
| tier_unbiased | score | 0.8300 |
| tier_unbiased | z | 0.4471 |

## L10 synth s0: k-dependence of the tier effect: recall@1 / @10 / @50 / @100 (codes only and after rerank 200), tiers_cal vs uniform

constant: r1_rerank200=1.0000
| config | r1 | r10 | r50 | r100 | r10_rerank200 | r50_rerank200 | r100_rerank200 |
|---|---|---|---|---|---|---|---|
| uniform2 | 0.5840 | 0.8056 | 0.9069 | 0.9237 | 0.9972 | 0.9957 | 0.9930 |
| tiers_cal | 0.7200 | 0.8822 | 0.9413 | 0.9519 | 0.9998 | 0.9992 | 0.9982 |
| tiers | 0.6240 | 0.8270 | 0.9294 | 0.9477 | 0.9986 | 0.9974 | 0.9950 |

## N06 synth s0: leave-method-out: z = sigma_b / gap -> recall curve fitted on 3 methods predicts the 4th (isotonic fit)

| held_out | n_cfg | mae | max_err |
|---|---|---|---|
| iso_identity | 2 | 0.0173 | 0.0203 |
| joint_qaware | 8 | 0.0516 | 0.0858 |
| pca_qaware | 8 | 0.0083 | 0.0138 |
| rand | 8 | 0.1151 | 0.3154 |

## P01 synth s0: error-aware tiers: score = propensity x (1-bit error - 3-bit error) vs propensity alone vs error alone

constant: plan=(1, 3, 0.5)
| score | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| propensity | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| propensity | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| err_gain | none | 0.7967 | 0.7888 | 0.8441 | 0.6920 | 1.0000 |
| err_gain | item_unbiased | 0.7994 | 0.7932 | 0.8343 | 0.7120 | 1.0000 |
| prop_x_gain | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| prop_x_gain | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| prop_x_sqrtgain | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| prop_x_sqrtgain | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| propensity | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| propensity | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |
| err_gain | none | 0.8365 | 0.8310 | 0.9457 | 0.6460 | 0.9982 |
| err_gain | item_unbiased | 0.9089 | 0.9034 | 0.9501 | 0.8220 | 1.0000 |
| prop_x_gain | none | 0.8388 | 0.8358 | 0.9494 | 0.6440 | 0.9982 |
| prop_x_gain | item_unbiased | 0.9089 | 0.9042 | 0.9542 | 0.8220 | 1.0000 |
| prop_x_sqrtgain | none | 0.7928 | 0.7912 | 0.9116 | 0.5460 | 0.9946 |
| prop_x_sqrtgain | item_unbiased | 0.8587 | 0.8596 | 0.9180 | 0.7460 | 0.9982 |

## P02 synth s0: boundary-aware propensity: counts at ranks 5..50 (near the cut) vs top-100 counts vs top-10 counts

constant: plan=(1, 3, 0.5), cal=item_unbiased
| score | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|
| top100 | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| top10 | 0.7682 | 0.7628 | 0.7505 | 0.6880 | 0.9996 |
| ranks5_50 | 0.7974 | 0.7902 | 0.8133 | 0.7100 | 1.0000 |
| ranks5_50_plus_top10 | 0.7972 | 0.7902 | 0.8130 | 0.7100 | 1.0000 |

## P03 synth s0: four levels 1/2/3/4 by greedy marginal value (propensity x error reduction per bit) at 2 bits average vs two tiers

constant: avgbits=2.0000, cal=item_unbiased
| variant | share | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| greedy_1234 | [11811, 1575, 1417, 5197] | 0.8793 | 0.8746 | 0.8899 | 0.8560 | 1.0000 |
| (1, 3, 0.5) |  | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| (1, 2, 1.0) |  | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |

## P04 synth s0: graph-smoothed propensity: counts of items near the tier cut (30-70% quantile, 30k-query log) mixed with their item 10-NN mean

| cold_frac | smoothed_items | score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|---|
| 0.4000 | 8000 |  |  |  |  |  |  |  |  |
|  |  | smoothed_a0.25 | (1, 3, 0.5) | item_unbiased | 0.7357 | 0.7316 | 0.7035 | 0.6740 | 0.9986 |
|  |  | smoothed_a0.5 | (1, 3, 0.5) | item_unbiased | 0.7326 | 0.7284 | 0.6988 | 0.6700 | 0.9984 |
|  |  | smoothed_a1.0 | (1, 3, 0.5) | item_unbiased | 0.7326 | 0.7282 | 0.6986 | 0.6700 | 0.9984 |
|  |  | raw_30k | (1, 3, 0.5) | item_unbiased | 0.8002 | 0.7932 | 0.8352 | 0.7120 | 1.0000 |
|  |  | raw_90k | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |

## P05 synth s0: cold start: 20% of items 'inserted later' (excluded from propensity), scored by their item-kNN neighbours vs by zero

| score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | new_share_of_test_top10 |
|---|---|---|---|---|---|---|---|---|
| new_zero | (1, 3, 0.5) | item_unbiased | 0.6398 | 0.6334 | 0.7362 | 0.5200 | 0.9894 |  |
| new_knn | (1, 3, 0.5) | item_unbiased | 0.7998 | 0.7930 | 0.8333 | 0.7120 | 1.0000 |  |
| full_oracle_log | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |
|  |  |  |  |  |  |  |  | 0.1598 |

## P06 synth s0: fraction sweep at 2 bits average (lo/hi, f): (1,3,.5) (1,4,.33) (1,5,.25) (1,6,.2) (0,4,.5)* with calibration

| plan | cal | avgbits | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| (1, 3, 0.5) | none | 2.0000 | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| (1, 3, 0.5) | item_unbiased | 2.0000 | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| (1, 4, 0.3333333333333333) | none | 2.0000 | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |
| (1, 4, 0.3333333333333333) | item_unbiased | 2.0000 | 0.8760 | 0.8716 | 0.8740 | 0.8560 | 1.0000 |
| (1, 5, 0.25) | none | 2.0000 | 0.9300 | 0.9300 | 0.9481 | 0.9080 | 1.0000 |
| (1, 5, 0.25) | item_unbiased | 2.0000 | 0.9115 | 0.9132 | 0.8632 | 0.9060 | 1.0000 |
| (1, 6, 0.2) | none | 2.0000 | 0.9575 | 0.9562 | 0.9664 | 0.9460 | 1.0000 |
| (1, 6, 0.2) | item_unbiased | 2.0000 | 0.9196 | 0.9204 | 0.8308 | 0.9340 | 1.0000 |
| uniform2 | none | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |

## P07 synth s0: hybrid basis per tier: high tier joint_qaware, low tier iso 1-bit (different encoders), calibrated merge

| lo | hi | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso | joint | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| iso | joint | item_unbiased | 0.8857 | 0.8802 | 0.9351 | 0.7200 | 0.9992 |
| iso | joint | affine | 0.8350 | 0.8270 | 0.9475 | 0.6240 | 0.9962 |
| joint | iso | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| joint | iso | item_unbiased | 0.8013 | 0.7942 | 0.8502 | 0.7120 | 1.0000 |
| joint | iso | affine | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| joint | joint | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| joint | joint | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |
| joint | joint | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| iso | iso | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| iso | iso | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| iso | iso | affine | 0.7967 | 0.7888 | 0.8454 | 0.6920 | 1.0000 |

## P08 synth s0: low budgets with calibration: 1.25 / 1.5 bits via (1,2,f) and (1,3,f) vs uniform 1 and joint 1-bit

constant: cal=item_unbiased
| base | plan | avgbits | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso_identity | (1, 2, 0.25) | 1.2500 | 0.6529 | 0.6528 | 0.6957 | 0.5520 | 0.9922 |
| iso_identity | (1, 2, 0.5) | 1.5000 | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |
| iso_identity | (1, 3, 0.125) | 1.2500 | 0.7541 | 0.7500 | 0.7113 | 0.6920 | 0.9988 |
| iso_identity | (1, 3, 0.25) | 1.5000 | 0.7905 | 0.7856 | 0.7931 | 0.7080 | 0.9998 |
| iso_identity | uniform1 | 1.0000 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| joint_qaware | (1, 2, 0.25) | 1.2500 | 0.8709 | 0.8716 | 0.9276 | 0.7340 | 0.9980 |
| joint_qaware | (1, 2, 0.5) | 1.5000 | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |
| joint_qaware | (1, 3, 0.125) | 1.2500 | 0.8869 | 0.8818 | 0.9443 | 0.7200 | 0.9992 |
| joint_qaware | (1, 3, 0.25) | 1.5000 | 0.8872 | 0.8822 | 0.9508 | 0.7200 | 0.9992 |
| joint_qaware | uniform1 | 1.0000 | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |

## P09 synth s0: item norm x propensity (MIPS: large-norm items dominate top lists): score = p * |x|^a, a in {0, 1, 2}

| score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | norm_cv |
|---|---|---|---|---|---|---|---|---|
| p_x_norm^0 | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |
| p_x_norm^1 | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |
| p_x_norm^2 | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |
| norm_only | (1, 3, 0.5) | item_unbiased | 0.7993 | 0.7928 | 0.8342 | 0.7100 | 1.0000 |  |
|  |  |  |  |  |  |  |  | 0.2690 |

## P10 synth s0: oracle ceiling: tiers from test-query counts (label leak, upper bound) vs learn counts, with calibration

| score | oracle | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|
| test_oracle | 1 | (1, 3, 0.5) | item_unbiased | 0.7835 | 0.7834 | 0.7905 | 0.7100 | 0.9998 |
| test_oracle | 1 | (1, 2, 0.5) | item_unbiased | 0.6502 | 0.6516 | 0.6944 | 0.5540 | 0.9924 |
| learn | 0 | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| learn | 0 | (1, 2, 0.5) | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |
| uniform2 |  |  |  | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |

## Q01 synth s0: optimistic candidate generation: score + beta * |q'| * residual_norm_j / sqrt(d), beta in {-1, 0, .5, 1, 2}; rerank 100

| base | B | beta | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso_identity | 1 | -1.0000 | 0.3982 | 0.3906 | 0.4800 | 0.2160 | 0.8134 |
| iso_identity | 1 | 0.0000 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| iso_identity | 1 | 0.5000 | 0.4443 | 0.4274 | 0.5278 | 0.2740 | 0.8988 |
| iso_identity | 1 | 1.0000 | 0.4503 | 0.4340 | 0.5350 | 0.2820 | 0.9128 |
| iso_identity | 1 | 2.0000 | 0.4564 | 0.4402 | 0.5386 | 0.2960 | 0.9318 |
| joint_qaware | 1 | -1.0000 | 0.8072 | 0.8024 | 0.8777 | 0.6880 | 0.9908 |
| joint_qaware | 1 | 0.0000 | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |
| joint_qaware | 1 | 0.5000 | 0.8324 | 0.8286 | 0.8824 | 0.6980 | 0.9986 |
| joint_qaware | 1 | 1.0000 | 0.8244 | 0.8206 | 0.8791 | 0.7080 | 0.9992 |
| joint_qaware | 1 | 2.0000 | 0.7870 | 0.7868 | 0.8623 | 0.6460 | 0.9998 |
| iso_identity | 2 | -1.0000 | 0.6468 | 0.6458 | 0.7152 | 0.5120 | 0.9876 |
| iso_identity | 2 | 0.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |
| iso_identity | 2 | 0.5000 | 0.6575 | 0.6580 | 0.7323 | 0.5800 | 0.9950 |
| iso_identity | 2 | 1.0000 | 0.6576 | 0.6540 | 0.7336 | 0.5800 | 0.9970 |
| iso_identity | 2 | 2.0000 | 0.6527 | 0.6460 | 0.7283 | 0.5740 | 0.9978 |

## Q02 synth s0: item-dependent posterior shrinkage: s = mu_q + (s_hat - mu_q) * rho_j, rho_j = 1 / (1 + c * resid_j^2 / |y_j|^2)

| base | B | c | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso_identity | 1 | 0.0000 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| iso_identity | 1 | 0.5000 | 0.4346 | 0.4190 | 0.5173 | 0.2580 | 0.8768 |
| iso_identity | 1 | 1.0000 | 0.4333 | 0.4196 | 0.5161 | 0.2560 | 0.8744 |
| iso_identity | 1 | 2.0000 | 0.4289 | 0.4176 | 0.5129 | 0.2380 | 0.8712 |
| joint_qaware | 1 | 0.0000 | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |
| joint_qaware | 1 | 0.5000 | 0.8318 | 0.8252 | 0.8841 | 0.7240 | 0.9968 |
| joint_qaware | 1 | 1.0000 | 0.8293 | 0.8248 | 0.8838 | 0.7260 | 0.9962 |
| joint_qaware | 1 | 2.0000 | 0.8229 | 0.8224 | 0.8830 | 0.7160 | 0.9950 |
| rand | 2 | 0.0000 | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 |
| rand | 2 | 0.5000 | 0.6166 | 0.6102 | 0.7184 | 0.4360 | 0.9820 |
| rand | 2 | 1.0000 | 0.6118 | 0.6072 | 0.7146 | 0.4180 | 0.9798 |
| rand | 2 | 2.0000 | 0.5910 | 0.5910 | 0.7020 | 0.3880 | 0.9728 |

## Q03 synth s0: memory-equal: +1 float per item (unbiased factor) vs the same 32 bits spent on codes (B + 32/d bits per dim, fractional plan)

| base | B | variant | bits_total | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|
| iso_identity | 1 | codes_only | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |
| iso_identity | 1 | codes+factor | 1.1600 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| iso_identity | 1 | codes+random_extra_bits | 1.1600 | 0.4408 | 0.4276 | 0.5313 | 0.2560 | 0.8984 |
| joint_qaware | 1 | codes_only | 1.0000 | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |
| joint_qaware | 1 | codes+factor | 1.1600 | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |
| joint_qaware | 1 | codes+random_extra_bits | 1.1600 | 0.8391 | 0.8354 | 0.8910 | 0.7020 | 0.9974 |
| iso_identity | 2 | codes_only | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |
| iso_identity | 2 | codes+factor | 2.1600 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |
| iso_identity | 2 | codes+random_extra_bits | 2.1600 | 0.6711 | 0.6670 | 0.7446 | 0.5600 | 0.9954 |
| joint_qaware | 2 | codes_only | 2.0000 | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |
| joint_qaware | 2 | codes+factor | 2.1600 | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |
| joint_qaware | 2 | codes+random_extra_bits | 2.1600 | 0.8707 | 0.8730 | 0.9322 | 0.7040 | 0.9978 |

## Q04 synth s0: per-dimension-group factors: G = 1, 2, 4, 8 unbiased factors per item (G floats) for iso 1-bit and joint 1-bit

constant: B=1
| base | G | floats_per_item | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso_identity | 1 | 1 | 0.4329 | 0.4182 | 0.5159 | 0.2640 | 0.8788 |
| iso_identity | 2 | 2 | 0.4344 | 0.4188 | 0.5167 | 0.2740 | 0.8778 |
| iso_identity | 4 | 4 | 0.4336 | 0.4262 | 0.5165 | 0.2660 | 0.8782 |
| iso_identity | 8 | 8 | 0.4374 | 0.4274 | 0.5181 | 0.2700 | 0.8770 |
| joint_qaware | 1 | 1 | 0.8334 | 0.8264 | 0.8839 | 0.7180 | 0.9976 |
| joint_qaware | 2 | 2 | 0.8334 | 0.8266 | 0.8841 | 0.7200 | 0.9976 |
| joint_qaware | 4 | 4 | 0.8150 | 0.8100 | 0.8711 | 0.7160 | 0.9972 |
| joint_qaware | 8 | 8 | 0.8114 | 0.8050 | 0.8644 | 0.7040 | 0.9978 |

## Q05 synth s0: error sketch: m sign bits of <y - f yhat, u_k> (random u_k) + one scale; score += scale * sum_k sign_k <q', u_k> / m

constant: B=1
| base | m | r10_val | r10 | r100 | r1 | r10_rerank100 | extra_bits_per_dim |
|---|---|---|---|---|---|---|---|
| iso_identity | 0 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |  |
| iso_identity | 8 | 0.4367 | 0.4256 | 0.5218 | 0.2340 | 0.8844 | 0.2000 |
| iso_identity | 16 | 0.4395 | 0.4222 | 0.5251 | 0.2560 | 0.8842 | 0.2400 |
| iso_identity | 32 | 0.4604 | 0.4504 | 0.5373 | 0.2940 | 0.8988 | 0.3200 |
| joint_qaware | 0 | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |  |
| joint_qaware | 8 | 0.8353 | 0.8290 | 0.8856 | 0.7360 | 0.9976 | 0.2000 |
| joint_qaware | 16 | 0.8360 | 0.8334 | 0.8867 | 0.7300 | 0.9980 | 0.2400 |
| joint_qaware | 32 | 0.8379 | 0.8370 | 0.8903 | 0.7260 | 0.9980 | 0.3200 |

## Q06 synth s0: factor quantised to 2 / 4 / 8 bits (log-uniform grid) vs float32: is a 1-byte calibration enough?

| base | B | factor_bits | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso_identity | 1 | 0 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |
| iso_identity | 1 | 2 | 0.4302 | 0.4180 | 0.5152 | 0.2660 | 0.8788 |
| iso_identity | 1 | 4 | 0.4337 | 0.4172 | 0.5160 | 0.2640 | 0.8794 |
| iso_identity | 1 | 8 | 0.4329 | 0.4182 | 0.5159 | 0.2640 | 0.8788 |
| iso_identity | 1 | 32 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| iso_identity | 2 | 0 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |
| iso_identity | 2 | 2 | 0.6553 | 0.6560 | 0.7269 | 0.5600 | 0.9932 |
| iso_identity | 2 | 4 | 0.6570 | 0.6572 | 0.7287 | 0.5580 | 0.9932 |
| iso_identity | 2 | 8 | 0.6583 | 0.6568 | 0.7293 | 0.5540 | 0.9930 |
| iso_identity | 2 | 32 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |
| rand | 2 | 0 | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |
| rand | 2 | 2 | 0.5202 | 0.5190 | 0.6735 | 0.2740 | 0.9674 |
| rand | 2 | 4 | 0.5941 | 0.5904 | 0.7168 | 0.3320 | 0.9744 |
| rand | 2 | 8 | 0.5972 | 0.5940 | 0.7181 | 0.3240 | 0.9748 |
| rand | 2 | 32 | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 |

## Q07 synth s0: diagnostic: spread of the unbiased factor across items (CV, quantiles) and its correlation with propensity / norm, per level

| base | B | f_cv | f_q01 | f_med | f_q99 | rho_f_propensity | rho_f_norm | f_ratio_mean_hi_vs_lo |
|---|---|---|---|---|---|---|---|---|
| iso_identity | 1 | 0.0187 | 1.5082 | 1.5702 | 1.6445 | 0.0227 | 0.0220 | 1.0007 |
| iso_identity | 2 | 0.0298 | 1.0625 | 1.1340 | 1.2205 | 0.0091 | 0.0082 | 1.0005 |
| iso_identity | 3 | 0.0199 | 0.9962 | 1.0376 | 1.0928 | 0.0060 | 0.0053 | 1.0002 |
| rand | 1 | 0.2910 | 0.7511 | 1.4310 | 2.8239 | 0.7286 | 0.9927 | 1.4645 |
| rand | 2 | 0.1275 | 0.9465 | 1.0881 | 1.6505 | 0.6944 | 0.9132 | 1.1560 |
| rand | 3 | 0.0653 | 0.9669 | 1.0238 | 1.3158 | 0.6292 | 0.7943 | 1.0643 |
| joint_qaware | 1 | 0.0205 | 0.9859 | 1.0091 | 1.0818 | 0.0672 | 0.1172 | 1.0040 |
| joint_qaware | 2 | 0.0122 | 0.9860 | 1.0032 | 1.0395 | 0.1079 | 0.1640 | 1.0030 |
| joint_qaware | 3 | 0.0091 | 0.9867 | 1.0013 | 1.0237 | 0.1129 | 0.1572 | 1.0021 |

## Q08 synth s0: does the factor subsume RC-Clip? kappa sweep with and without the unbiased factor, iso / rand / joint at B = 1, 2

| base | B | kappa | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|
| iso_identity | 1 | 1.0000 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |
| iso_identity | 1 | 1.0000 | item_unbiased | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| iso_identity | 2 | 1.0000 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |
| iso_identity | 2 | 1.0000 | item_unbiased | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |
| iso_identity | 2 | 1.2500 | none | 0.6419 | 0.6354 | 0.7066 | 0.5840 | 0.9900 |
| iso_identity | 2 | 1.2500 | item_unbiased | 0.6438 | 0.6426 | 0.7121 | 0.5880 | 0.9902 |
| iso_identity | 2 | 1.5000 | none | 0.5944 | 0.5854 | 0.6722 | 0.4800 | 0.9786 |
| iso_identity | 2 | 1.5000 | item_unbiased | 0.6026 | 0.5926 | 0.6768 | 0.4900 | 0.9804 |
| iso_identity | 2 | 2.0000 | none | 0.5137 | 0.5188 | 0.6048 | 0.3540 | 0.9522 |
| iso_identity | 2 | 2.0000 | item_unbiased | 0.5263 | 0.5268 | 0.6081 | 0.3480 | 0.9546 |
| rand | 1 | 1.0000 | none | 0.0585 | 0.0570 | 0.1722 | 0.0140 | 0.2916 |
| rand | 1 | 1.0000 | item_unbiased | 0.4458 | 0.4348 | 0.5301 | 0.2740 | 0.8896 |
| rand | 1 | 1.2500 | none | 0.0585 | 0.0572 | 0.1723 | 0.0140 | 0.2914 |
| rand | 1 | 1.2500 | item_unbiased | 0.4458 | 0.4348 | 0.5302 | 0.2740 | 0.8896 |
| rand | 1 | 1.5000 | none | 0.0585 | 0.0572 | 0.1723 | 0.0140 | 0.2916 |
| rand | 1 | 1.5000 | item_unbiased | 0.4458 | 0.4348 | 0.5302 | 0.2740 | 0.8896 |
| rand | 1 | 2.0000 | none | 0.0585 | 0.0570 | 0.1722 | 0.0140 | 0.2916 |
| rand | 1 | 2.0000 | item_unbiased | 0.4458 | 0.4348 | 0.5301 | 0.2740 | 0.8896 |
| rand | 2 | 1.0000 | none | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |
| rand | 2 | 1.0000 | item_unbiased | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 |
| rand | 2 | 1.2500 | none | 0.4253 | 0.4294 | 0.6019 | 0.1960 | 0.8642 |
| rand | 2 | 1.2500 | item_unbiased | 0.6532 | 0.6440 | 0.7359 | 0.4780 | 0.9896 |
| rand | 2 | 1.5000 | none | 0.4771 | 0.4746 | 0.6456 | 0.2160 | 0.9194 |
| rand | 2 | 1.5000 | item_unbiased | 0.6614 | 0.6538 | 0.7338 | 0.4840 | 0.9936 |
| rand | 2 | 2.0000 | none | 0.5836 | 0.5848 | 0.6624 | 0.3900 | 0.9748 |
| rand | 2 | 2.0000 | item_unbiased | 0.6647 | 0.6578 | 0.6934 | 0.5280 | 0.9896 |
| joint_qaware | 1 | 1.0000 | none | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |
| joint_qaware | 1 | 1.0000 | item_unbiased | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |
| joint_qaware | 1 | 1.2500 | none | 0.8455 | 0.8442 | 0.8913 | 0.7660 | 0.9974 |
| joint_qaware | 1 | 1.2500 | item_unbiased | 0.8540 | 0.8554 | 0.8931 | 0.8080 | 0.9992 |
| joint_qaware | 1 | 1.5000 | none | 0.8581 | 0.8616 | 0.8918 | 0.8000 | 0.9988 |
| joint_qaware | 1 | 1.5000 | item_unbiased | 0.8621 | 0.8650 | 0.8929 | 0.8300 | 0.9994 |
| joint_qaware | 1 | 2.0000 | none | 0.8505 | 0.8550 | 0.8783 | 0.7980 | 0.9998 |
| joint_qaware | 1 | 2.0000 | item_unbiased | 0.8551 | 0.8580 | 0.8789 | 0.8000 | 0.9998 |
| joint_qaware | 2 | 1.0000 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |
| joint_qaware | 2 | 1.0000 | item_unbiased | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |
| joint_qaware | 2 | 1.2500 | none | 0.9010 | 0.9006 | 0.9359 | 0.7840 | 0.9992 |
| joint_qaware | 2 | 1.2500 | item_unbiased | 0.9117 | 0.9102 | 0.9371 | 0.8460 | 0.9996 |
| joint_qaware | 2 | 1.5000 | none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |
| joint_qaware | 2 | 1.5000 | item_unbiased | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |
| joint_qaware | 2 | 2.0000 | none | 0.9092 | 0.9054 | 0.9245 | 0.8920 | 0.9998 |
| joint_qaware | 2 | 2.0000 | item_unbiased | 0.9118 | 0.9078 | 0.9251 | 0.8960 | 0.9998 |

## Q09 synth s0: k-dependence of the factor's gain: recall@1 / @10 / @100 (codes only), iso 1/2-bit and rand 2-bit

| base | B | cal | r1 | r10 | r100 |
|---|---|---|---|---|---|
| iso_identity | 1 | none | 0.2660 | 0.4190 | 0.5173 |
| iso_identity | 1 | item_unbiased | 0.2640 | 0.4180 | 0.5160 |
| iso_identity | 2 | none | 0.5000 | 0.6528 | 0.7236 |
| iso_identity | 2 | item_unbiased | 0.5540 | 0.6566 | 0.7294 |
| rand | 2 | none | 0.1440 | 0.3376 | 0.5242 |
| rand | 2 | item_unbiased | 0.4360 | 0.6130 | 0.7194 |

## Q10 synth s0: probabilistic candidate lists: rank the top-400 by z = (s_hat - tau_L) / sigma_j (per-item sigma, tau_L = estimated L-th score), L = 50 / 100; recall@100 and rerank

constant: B=1
| base | rank | r100_in_list100 | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso_identity | mean | 0.5160 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| iso_identity | z_tau50 | 0.5292 | 0.3953 | 0.3888 | 0.5292 | 0.1560 | 0.8996 |
| iso_identity | z_tau100 | 0.5160 | 0.3731 | 0.3630 | 0.5160 | 0.1420 | 0.8788 |
| joint_qaware | mean | 0.8838 | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |
| joint_qaware | z_tau50 | 0.8536 | 0.6702 | 0.6632 | 0.8536 | 0.2780 | 0.9994 |
| joint_qaware | z_tau100 | 0.8838 | 0.5774 | 0.5714 | 0.8838 | 0.2200 | 0.9976 |

## R01 synth s0: exact query-mean channel: one float <mq, x - mu> per item + code of the rest, vs codes alone (iso / rand / joint, B = 1, 2)

| base | B | channel | bits_per_dim | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|
| iso_identity | 1 | none | 1.0000 | 0.4353 | 0.4190 | 0.5172 | 0.2660 | 0.8784 |
| iso_identity | 1 | query_mean | 1.1600 | 0.4453 | 0.4334 | 0.5245 | 0.2300 | 0.8706 |
| iso_identity | 2 | none | 2.0000 | 0.6509 | 0.6528 | 0.7237 | 0.5000 | 0.9928 |
| iso_identity | 2 | query_mean | 2.1600 | 0.6570 | 0.6504 | 0.7298 | 0.4640 | 0.9918 |
| rand | 1 | none | 1.0000 | 0.0585 | 0.0572 | 0.1723 | 0.0140 | 0.2916 |
| rand | 1 | query_mean | 1.1600 | 0.1239 | 0.1264 | 0.2451 | 0.0500 | 0.4274 |
| rand | 2 | none | 2.0000 | 0.3350 | 0.3374 | 0.5242 | 0.1440 | 0.7802 |
| rand | 2 | query_mean | 2.1600 | 0.3724 | 0.3742 | 0.5488 | 0.1660 | 0.8042 |
| joint_qaware | 1 | none | 1.0000 | 0.7566 | 0.7542 | 0.8782 | 0.5520 | 0.9914 |
| joint_qaware | 1 | query_mean | 1.1600 | 0.7682 | 0.7684 | 0.8808 | 0.5740 | 0.9972 |
| joint_qaware | 2 | none | 2.0000 | 0.8120 | 0.8054 | 0.9236 | 0.5840 | 0.9930 |
| joint_qaware | 2 | query_mean | 2.1600 | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |

## R02 synth s0: rank-r exact query-PC channel (r = 1, 2, 4, 8, 16) + coded remainder, vs spending 32r bits on more code bits

| base | B | r | bits_per_dim | r10_val | r10 | r100 | r1 | r10_rerank100 | variant |
|---|---|---|---|---|---|---|---|---|---|
| iso_identity | 1 | 1 | 1.1600 | 0.4441 | 0.4360 | 0.5645 | 0.2920 | 0.9118 |  |
| iso_identity | 1 | 2 | 1.3200 | 0.4602 | 0.4538 | 0.5735 | 0.3320 | 0.9178 |  |
| iso_identity | 1 | 4 | 1.6400 | 0.5146 | 0.5116 | 0.6152 | 0.3720 | 0.9502 |  |
| iso_identity | 1 | 8 | 2.2800 | 0.5395 | 0.5404 | 0.6423 | 0.4320 | 0.9612 |  |
| iso_identity | 1 | 16 | 3.5600 | 0.5712 | 0.5690 | 0.6609 | 0.4980 | 0.9742 |  |
| iso_identity | 1 | 4 | 1.6400 | 0.5350 | 0.5248 | 0.6238 | 0.3780 | 0.9686 | same_bits_as_extra_code |
| iso_identity | 1 | 16 | 2.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | same_bits_as_extra_code |
| joint_qaware | 1 | 1 | 1.1600 | 0.8068 | 0.8052 | 0.8818 | 0.6660 | 0.9946 |  |
| joint_qaware | 1 | 2 | 1.3200 | 0.8181 | 0.8170 | 0.8863 | 0.7000 | 0.9964 |  |
| joint_qaware | 1 | 4 | 1.6400 | 0.8372 | 0.8356 | 0.8916 | 0.7440 | 0.9974 |  |
| joint_qaware | 1 | 8 | 2.2800 | 0.8510 | 0.8556 | 0.9006 | 0.7620 | 0.9996 |  |
| joint_qaware | 1 | 16 | 3.5600 | 0.8738 | 0.8700 | 0.9115 | 0.8300 | 0.9998 |  |
| joint_qaware | 1 | 4 | 1.6400 | 0.8529 | 0.8524 | 0.9118 | 0.6880 | 0.9976 | same_bits_as_extra_code |
| joint_qaware | 1 | 16 | 2.0000 | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 | same_bits_as_extra_code |
| rand | 2 | 1 | 2.1600 | 0.5524 | 0.5558 | 0.6795 | 0.3740 | 0.9396 |  |
| rand | 2 | 2 | 2.3200 | 0.5802 | 0.5832 | 0.6918 | 0.4200 | 0.9502 |  |
| rand | 2 | 4 | 2.6400 | 0.6543 | 0.6580 | 0.7390 | 0.5300 | 0.9778 |  |
| rand | 2 | 8 | 3.2800 | 0.6929 | 0.6866 | 0.7628 | 0.5820 | 0.9918 |  |
| rand | 2 | 16 | 4.5600 | 0.7334 | 0.7326 | 0.7878 | 0.6520 | 0.9984 |  |
| rand | 2 | 4 | 2.6400 | 0.6810 | 0.6720 | 0.7828 | 0.4880 | 0.9946 | same_bits_as_extra_code |
| rand | 2 | 16 | 3.0000 | 0.7254 | 0.7152 | 0.8232 | 0.5320 | 0.9960 | same_bits_as_extra_code |

## R03 synth s0: what explains propensity? Spearman of empirical propensity with <mq, x>, |x|, x' Sq x, and the analytic propensity

| rho_mean_proj | rho_norm | rho_quad | rho_analytic | cos_mq_mu | mean_share_of_q_energy |
|---|---|---|---|---|---|
| 0.2885 | 0.7213 | 0.5030 | 0.5878 | -0.1579 | 0.1950 |

## R04 synth s0: log-free tiers: score = <mq, x> (needs only the mean query) vs empirical / analytic propensity, calibrated merge

| score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| mean_proj | (1, 3, 0.5) | none | 0.6784 | 0.6722 | 0.7205 | 0.6160 | 0.8916 |
| mean_proj | (1, 3, 0.5) | item_unbiased | 0.5815 | 0.5672 | 0.6813 | 0.4480 | 0.9684 |
| mean_proj | (1, 2, 0.5) | none | 0.5791 | 0.5834 | 0.6488 | 0.4720 | 0.9082 |
| mean_proj | (1, 2, 0.5) | item_unbiased | 0.5462 | 0.5376 | 0.6331 | 0.3960 | 0.9602 |
| mean_proj_from_100q | (1, 3, 0.5) | none | 0.6694 | 0.6568 | 0.7127 | 0.6100 | 0.9048 |
| mean_proj_from_100q | (1, 3, 0.5) | item_unbiased | 0.5969 | 0.5782 | 0.6853 | 0.4760 | 0.9698 |
| mean_proj_from_100q | (1, 2, 0.5) | none | 0.5752 | 0.5710 | 0.6435 | 0.4580 | 0.9158 |
| mean_proj_from_100q | (1, 2, 0.5) | item_unbiased | 0.5499 | 0.5392 | 0.6315 | 0.4400 | 0.9608 |
| analytic | (1, 3, 0.5) | none | 0.7968 | 0.7888 | 0.8432 | 0.6920 | 1.0000 |
| analytic | (1, 3, 0.5) | item_unbiased | 0.7882 | 0.7858 | 0.8214 | 0.7060 | 1.0000 |
| analytic | (1, 2, 0.5) | none | 0.6511 | 0.6528 | 0.7228 | 0.5000 | 0.9934 |
| analytic | (1, 2, 0.5) | item_unbiased | 0.6522 | 0.6530 | 0.7132 | 0.5520 | 0.9926 |
| empirical | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| empirical | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| empirical | (1, 2, 0.5) | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |
| empirical | (1, 2, 0.5) | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |
| uniform2 |  |  | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |

## R05 synth s0: share of the boundary score spread explained by the query-mean part: var_j<mq,x_j> / var_j<q,x_j> over each query's top-100

| var_share_mean_part | corr_mean_part_vs_score |
|---|---|
| 0.5151 | 0.1080 |

## R06 synth s0: query-mean channel + calibrated tiers (1/3 at 2 bits) vs tiers alone vs channel alone

| base | variant | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso_identity | channel+tiers | none | 0.8013 | 0.7942 | 0.8453 | 0.7340 | 0.6712 |
| iso_identity | channel+tiers | item_unbiased | 0.8054 | 0.7952 | 0.8385 | 0.7480 | 0.6712 |
| iso_identity | tiers | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| iso_identity | tiers | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| iso_identity | channel_uniform2 |  | 0.6570 | 0.6504 | 0.7298 | 0.4640 | 0.9918 |
| joint_qaware | channel+tiers | none | 0.8429 | 0.8382 | 0.9502 | 0.6580 | 0.6702 |
| joint_qaware | channel+tiers | item_unbiased | 0.8915 | 0.8944 | 0.9526 | 0.7980 | 0.6688 |
| joint_qaware | tiers | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| joint_qaware | tiers | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |
| joint_qaware | channel_uniform2 |  | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |

## R07 synth s0: centred-query basis: joint basis built from the centred query covariance + exact mean channel vs joint from the second moment

| B | variant | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| 1 | joint_second_moment | 0.7566 | 0.7542 | 0.8782 | 0.5520 | 0.9914 |
| 1 | joint_centred+mean_channel | 0.7682 | 0.7684 | 0.8808 | 0.5740 | 0.9972 |
| 2 | joint_second_moment | 0.8120 | 0.8054 | 0.9236 | 0.5840 | 0.9930 |
| 2 | joint_centred+mean_channel | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |

## R08 synth s0: which subspace to keep exact (r = 8 floats): top query PCs vs top item PCs vs random directions

constant: B=1
| base | subspace | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| iso_identity | query_pcs | 0.5395 | 0.5404 | 0.6423 | 0.4320 | 0.9612 |
| iso_identity | item_pcs | 0.6296 | 0.6280 | 0.6975 | 0.5360 | 0.9834 |
| iso_identity | random | 0.4539 | 0.4358 | 0.5341 | 0.3200 | 0.8996 |
| joint_qaware | query_pcs | 0.8510 | 0.8556 | 0.9006 | 0.7620 | 0.9996 |
| joint_qaware | item_pcs | 0.8440 | 0.8452 | 0.8960 | 0.7760 | 0.9988 |
| joint_qaware | random | 0.7662 | 0.7634 | 0.8823 | 0.5760 | 0.9932 |

## R09 synth s0: span of 16 query k-means centroids kept exact (16 floats per item) vs the top-16 query PCs

| base | B | variant | bits_per_dim | r10_val | r10 | r100 | r1 | r10_rerank100 | cluster_sizes |
|---|---|---|---|---|---|---|---|---|---|
| iso_identity | 1 | centroid_span_16 | 3.5600 | 0.5655 | 0.5624 | 0.6532 | 0.4720 | 0.9690 |  |
| iso_identity | 1 | query_pcs_16 | 3.5600 | 0.5712 | 0.5690 | 0.6609 | 0.4980 | 0.9742 |  |
| joint_qaware | 1 | centroid_span_16 | 3.5600 | 0.8547 | 0.8548 | 0.9024 | 0.7660 | 0.9990 |  |
| joint_qaware | 1 | query_pcs_16 | 3.5600 | 0.8738 | 0.8700 | 0.9115 | 0.8300 | 0.9998 |  |
|  |  |  |  |  |  |  |  |  | [104, 69, 77, 85, 85, 112, 94, 84, 108, 102, 88, 103, 65, 90, 112, 122] |

## R10 synth s0: channel + unbiased factor (2 floats per item) vs factor alone vs channel alone, iso 1/2-bit

| B | variant | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| 1 | codes | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |
| 1 | codes+mean_channel | none | 0.4453 | 0.4334 | 0.5245 | 0.2300 | 0.8706 |
| 1 | codes | item_unbiased | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| 1 | codes+mean_channel | item_unbiased | 0.4253 | 0.4092 | 0.5128 | 0.2040 | 0.8580 |
| 2 | codes | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |
| 2 | codes+mean_channel | none | 0.6570 | 0.6504 | 0.7298 | 0.4640 | 0.9918 |
| 2 | codes | item_unbiased | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |
| 2 | codes+mean_channel | item_unbiased | 0.6579 | 0.6550 | 0.7321 | 0.4720 | 0.9922 |

## S01 synth s0: stack v2 (joint + kappa* + tiers + calibration), all choices on Q_val, at 1.5 / 2 / 2.5 / 3 bits vs best uniform

| base | budget | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | summary |
|---|---|---|---|---|---|---|---|---|---|
| joint_qaware | 1.5000 | (1, 2, 0.5) | none | 0.9157 | 0.9156 | 0.9365 | 0.8800 | 0.9996 |  |
| joint_qaware | 1.5000 | (1, 2, 0.5) | item_unbiased | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |  |
| joint_qaware | 1.5000 | (1, 3, 0.25) | none | 0.9470 | 0.9426 | 0.9586 | 0.9200 | 1.0000 |  |
| joint_qaware | 1.5000 | (1, 3, 0.25) | item_unbiased | 0.9475 | 0.9478 | 0.9593 | 0.9240 | 1.0000 |  |
| joint_qaware | 1.5000 | (1, 3, 0.25) | item_unbiased |  | 0.9478 | 0.9593 |  | 1.0000 | val_choice |
| joint_qaware | 2.0000 | (1, 3, 0.5) | none | 0.9470 | 0.9426 | 0.9599 | 0.9200 | 1.0000 |  |
| joint_qaware | 2.0000 | (1, 3, 0.5) | item_unbiased | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |  |
| joint_qaware | 2.0000 | (1, 4, 0.3333333333333333) | none | 0.9678 | 0.9684 | 0.9743 | 0.9380 | 1.0000 |  |
| joint_qaware | 2.0000 | (1, 4, 0.3333333333333333) | item_unbiased | 0.9694 | 0.9698 | 0.9750 | 0.9480 | 1.0000 |  |
| joint_qaware | 2.0000 | (2, 2, 0.0) | none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |  |
| joint_qaware | 2.0000 | (2, 2, 0.0) | item_unbiased | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |  |
| joint_qaware | 2.0000 | (1, 4, 0.3333333333333333) | item_unbiased |  | 0.9698 | 0.9750 |  | 1.0000 | val_choice |
| joint_qaware | 2.5000 | (2, 3, 0.5) | none | 0.9470 | 0.9426 | 0.9600 | 0.9200 | 1.0000 |  |
| joint_qaware | 2.5000 | (2, 3, 0.5) | item_unbiased | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |  |
| joint_qaware | 2.5000 | (1, 4, 0.5) | none | 0.9678 | 0.9684 | 0.9746 | 0.9380 | 1.0000 |  |
| joint_qaware | 2.5000 | (1, 4, 0.5) | item_unbiased | 0.9694 | 0.9698 | 0.9754 | 0.9480 | 1.0000 |  |
| joint_qaware | 2.5000 | (1, 4, 0.5) | item_unbiased |  | 0.9698 | 0.9754 |  | 1.0000 | val_choice |
| joint_qaware | 3.0000 | (2, 4, 0.5) | none | 0.9678 | 0.9684 | 0.9746 | 0.9380 | 1.0000 |  |
| joint_qaware | 3.0000 | (2, 4, 0.5) | item_unbiased | 0.9694 | 0.9698 | 0.9754 | 0.9480 | 1.0000 |  |
| joint_qaware | 3.0000 | (3, 3, 0.0) | none | 0.9470 | 0.9426 | 0.9600 | 0.9200 | 1.0000 |  |
| joint_qaware | 3.0000 | (3, 3, 0.0) | item_unbiased | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |  |
| joint_qaware | 3.0000 | (2, 4, 0.5) | item_unbiased |  | 0.9698 | 0.9754 |  | 1.0000 | val_choice |
| iso_identity | 1.5000 | (1, 2, 0.5) | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |
| iso_identity | 1.5000 | (1, 2, 0.5) | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |
| iso_identity | 1.5000 | (1, 3, 0.25) | none | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 |  |
| iso_identity | 1.5000 | (1, 3, 0.25) | item_unbiased | 0.7905 | 0.7856 | 0.7931 | 0.7080 | 0.9998 |  |
| iso_identity | 1.5000 | (1, 3, 0.25) | none |  | 0.7888 | 0.8449 |  | 1.0000 | val_choice |
| iso_identity | 2.0000 | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| iso_identity | 2.0000 | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |
| iso_identity | 2.0000 | (1, 4, 0.3333333333333333) | none | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |
| iso_identity | 2.0000 | (1, 4, 0.3333333333333333) | item_unbiased | 0.8760 | 0.8716 | 0.8740 | 0.8560 | 1.0000 |  |
| iso_identity | 2.0000 | (2, 2, 0.0) | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |
| iso_identity | 2.0000 | (2, 2, 0.0) | item_unbiased | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |  |
| iso_identity | 2.0000 | (1, 4, 0.3333333333333333) | none |  | 0.8754 | 0.9108 |  | 1.0000 | val_choice |
| iso_identity | 2.5000 | (2, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8456 | 0.6920 | 1.0000 |  |
| iso_identity | 2.5000 | (2, 3, 0.5) | item_unbiased | 0.8013 | 0.7942 | 0.8499 | 0.7120 | 1.0000 |  |
| iso_identity | 2.5000 | (1, 4, 0.5) | none | 0.8773 | 0.8754 | 0.9111 | 0.8360 | 1.0000 |  |
| iso_identity | 2.5000 | (1, 4, 0.5) | item_unbiased | 0.8803 | 0.8748 | 0.8997 | 0.8560 | 1.0000 |  |
| iso_identity | 2.5000 | (1, 4, 0.5) | item_unbiased |  | 0.8748 | 0.8997 |  | 1.0000 | val_choice |
| iso_identity | 3.0000 | (2, 4, 0.5) | none | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |
| iso_identity | 3.0000 | (2, 4, 0.5) | item_unbiased | 0.8811 | 0.8772 | 0.9138 | 0.8560 | 1.0000 |  |
| iso_identity | 3.0000 | (3, 3, 0.0) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| iso_identity | 3.0000 | (3, 3, 0.0) | item_unbiased | 0.8013 | 0.7942 | 0.8502 | 0.7120 | 1.0000 |  |
| iso_identity | 3.0000 | (2, 4, 0.5) | item_unbiased |  | 0.8772 | 0.9138 |  | 1.0000 | val_choice |

## S02 synth s0: 2^4 factorial at 2 bits: basis {rand, joint} x kappa {1, kappa*} x tiers {uniform, 1/3} x calibration {none, item}

| base | kappa | tiers | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|
| rand | 1 | uniform | none | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |
| rand | 1 | uniform | item_unbiased | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 |
| rand | 1 | tiers | none | 0.5385 | 0.5318 | 0.7211 | 0.2700 | 0.9306 |
| rand | 1 | tiers | item_unbiased | 0.7248 | 0.7150 | 0.8144 | 0.5320 | 0.9960 |
| rand | star | uniform | none | 0.4771 | 0.4746 | 0.6456 | 0.2160 | 0.9194 |
| rand | star | uniform | item_unbiased | 0.6614 | 0.6538 | 0.7338 | 0.4840 | 0.9936 |
| rand | star | tiers | none | 0.7281 | 0.7212 | 0.8282 | 0.5060 | 0.9946 |
| rand | star | tiers | item_unbiased | 0.7971 | 0.7858 | 0.8405 | 0.6800 | 0.9996 |
| joint_qaware | 1 | uniform | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |
| joint_qaware | 1 | uniform | item_unbiased | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |
| joint_qaware | 1 | tiers | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| joint_qaware | 1 | tiers | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |
| joint_qaware | star | uniform | none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |
| joint_qaware | star | uniform | item_unbiased | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |
| joint_qaware | star | tiers | none | 0.9470 | 0.9426 | 0.9599 | 0.9200 | 1.0000 |
| joint_qaware | star | tiers | item_unbiased | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |

## S03 synth s0: matched-bit baselines vs stack v2 at 1 / 2 bits: PQ (rand rot), LVQ (rot), ext-RaBitQ-like, iso + factor

| B | pq_nb | pq_ds | method | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 8 | pq_rand | 0.4061 | 0.3994 | 0.5478 | 0.2040 | 0.8638 |
| 1 |  |  | lvq_rot | 0.3525 | 0.3532 | 0.4841 | 0.2380 | 0.8326 |
| 1 |  |  | ext_rabitq_like | 0.4067 | 0.4070 | 0.5113 | 0.2760 | 0.8668 |
| 1 |  |  | iso+factor | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| 1 |  |  | joint_kstar_none | 0.8581 | 0.8616 | 0.8918 | 0.8000 | 0.9988 |
| 1 |  |  | joint_kstar_item_unbiased | 0.8621 | 0.8650 | 0.8929 | 0.8300 | 0.9994 |
| 2 | 8 | 4 | pq_rand | 0.6081 | 0.5932 | 0.7312 | 0.3680 | 0.9792 |
| 2 |  |  | lvq_rot | 0.5306 | 0.5378 | 0.6392 | 0.4260 | 0.9560 |
| 2 |  |  | ext_rabitq_like | 0.6587 | 0.6580 | 0.7260 | 0.5820 | 0.9900 |
| 2 |  |  | iso+factor | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |
| 2 |  |  | joint_kstar_none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |
| 2 |  |  | joint_kstar_item_unbiased | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |

## S04 synth s0: seeds: stack v2 val-chosen config at 2 bits under 3 rotation seeds (spread of test recall and of the chosen config)

constant: plan=(1, 4, 0.3333333333333333), cal=item_unbiased
| rot_seed | r10 | r10_uniform2 | delta |
|---|---|---|---|
| 0 | 0.9698 | 0.9156 | 0.0542 |
| 1 | 0.9664 | 0.9100 | 0.0564 |
| 2 | 0.9666 | 0.9096 | 0.0570 |

## S05 synth s0: paired bootstrap CI (2000 resamples of test queries) of stack v2 minus best uniform, per budget

constant: cal=item_unbiased
| budget | plan | mean_delta | ci_lo | ci_hi |
|---|---|---|---|---|
| 2.0000 | (1, 4, 0.3333333333333333) | 0.0542 | 0.0476 | 0.0608 |
| 3.0000 | (2, 4, 0.5) | 0.0272 | 0.0210 | 0.0334 |

## S06 synth s0: very low budgets: 1.0 / 1.25 bits: (1,2,.25) tiers + calibration, joint 1-bit + factor, iso 1-bit + factor

| base | avgbits | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|
| joint_qaware | 1.0000 | uniform1 | none | 0.8581 | 0.8616 | 0.8918 | 0.8000 | 0.9988 |
| joint_qaware | 1.2500 | (1,2,0.25) | none | 0.9157 | 0.9156 | 0.9355 | 0.8800 | 0.9996 |
| joint_qaware | 1.0000 | uniform1 | item_unbiased | 0.8621 | 0.8650 | 0.8929 | 0.8300 | 0.9994 |
| joint_qaware | 1.2500 | (1,2,0.25) | item_unbiased | 0.9185 | 0.9188 | 0.9361 | 0.8860 | 0.9996 |
| iso_identity | 1.0000 | uniform1 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |
| iso_identity | 1.2500 | (1,2,0.25) | none | 0.6509 | 0.6528 | 0.7246 | 0.5000 | 0.9934 |
| iso_identity | 1.0000 | uniform1 | item_unbiased | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| iso_identity | 1.2500 | (1,2,0.25) | item_unbiased | 0.6529 | 0.6528 | 0.6957 | 0.5520 | 0.9922 |

## S07 synth s0: timing (numpy, 1 thread equivalent shares): encode time / item and scan time / query of each stack component

| base | encode_us_per_item | scan_ms_per_query_per_100k | threads | variant | ratio | note |
|---|---|---|---|---|---|---|
| iso_identity | 3.0229 | 0.0983 | 4 |  |  |  |
| joint_qaware | 1.8425 | 0.5276 | 4 |  |  |  |
|  |  |  |  | tiers_topk_vs_uniform1_topk_time_ratio | 0.8255 | float16 decoded scan; packed-code kernels not measured |

## S08 synth s0: per-tier kappa + calibration: (kappa_lo, kappa_hi) grid chosen on Q_val with val-chosen calibration, joint basis, 1/3 tiers

| k_lo | k_hi | r10_val | r10 | r100 | r1 | r10_rerank100 | summary | best_test |
|---|---|---|---|---|---|---|---|---|
| 1.0000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| 1.0000 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 |  |  |
| 1.0000 | 1.5000 | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |  |  |
| 1.2500 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| 1.2500 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 |  |  |
| 1.2500 | 1.5000 | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |  |  |
| 1.5000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| 1.5000 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 |  |  |
| 1.5000 | 1.5000 | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |  |  |
| 2.0000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| 2.0000 | 1.2500 | 0.9384 | 0.9358 | 0.9614 | 0.8840 | 1.0000 |  |  |
| 2.0000 | 1.5000 | 0.9475 | 0.9478 | 0.9605 | 0.9240 | 1.0000 |  |  |
| 1.0000 | 1.5000 |  | 0.9478 |  |  |  | val_choice | 0.9478 |

## S09 synth s0: stack v2 on IVF residuals (1024 lists, exhaustive scoring): tiers + calibration on residual codes

| base | config | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| iso_identity | uniform2 | 0.7677 | 0.7640 | 0.8120 | 0.6900 | 0.9996 |
| iso_identity | tiers | 0.8709 | 0.8614 | 0.8938 | 0.8040 | 1.0000 |
| iso_identity | tiers_cal | 0.8703 | 0.8614 | 0.8897 | 0.8140 | 1.0000 |
| joint_qaware | uniform2 | 0.8648 | 0.8646 | 0.9289 | 0.7880 | 0.9990 |
| joint_qaware | tiers | 0.8978 | 0.9066 | 0.9551 | 0.8420 | 1.0000 |
| joint_qaware | tiers_cal | 0.9271 | 0.9264 | 0.9589 | 0.8940 | 1.0000 |

## S10 synth s0: stack v2 + exact query-mean channel (round-2 R01) at 2 bits: does the channel add on top of tiers + calibration?

| variant | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|
| joint_uniform2 | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |
| joint_tiers_cal | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |
| joint_uniform2+channel | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |
| joint_uniform2+channel+factor | 0.8744 | 0.8818 | 0.9305 | 0.7700 | 0.9988 |

## T01 synth s0: drift: propensity from half of 16 query clusters; test on test queries of the held-out clusters vs of the seen clusters

| split | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|
| seen_clusters | 241 | 0.6726 | 0.7967 | 0.8062 |
| held_out_clusters | 259 | 0.6344 | 0.7815 | 0.7780 |

## T02 synth s0: small query logs: propensity from 100 / 1k / 10k / 90k calibration queries, calibrated 1/3 tiers

constant: nq=500, uniform2=0.6528
| log_size | tiers | tiers_cal |
|---|---|---|
| 100 | 0.7880 | 0.7476 |
| 1000 | 0.7888 | 0.7852 |
| 10000 | 0.7888 | 0.7922 |
| 90000 | 0.7888 | 0.7936 |

## T03 synth s0: out-of-distribution queries: items used as queries (in-modal) on tiers built from the real query log

| queries | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|
| items_as_queries | 2000 | 0.7863 | 0.8566 | 0.8840 |
| real_test | 500 | 0.6528 | 0.7888 | 0.7936 |

## T04 synth s0: query noise: test queries + Gaussian noise (relative 0.1 / 0.3 / 0.5), GT recomputed; tier gain vs noise

constant: nq=500
| noise | uniform2 | tiers | tiers_cal |
|---|---|---|---|
| 0.0000 | 0.6528 | 0.7888 | 0.7936 |
| 0.1000 | 0.6548 | 0.7888 | 0.7936 |
| 0.3000 | 0.6364 | 0.7814 | 0.7890 |
| 0.5000 | 0.6386 | 0.7864 | 0.7934 |

## T05 synth s0: calibration under drift: affine calibration fitted on seen-cluster queries vs query-free item_unbiased, on held-out clusters

| split | cal | r10 |
|---|---|---|
| seen | none | 0.7967 |
| seen | affine | 0.7967 |
| seen | item_unbiased | 0.8062 |
| held_out | none | 0.7815 |
| held_out | affine | 0.7815 |
| held_out | item_unbiased | 0.7780 |

## T06 synth s0: kappa transfer: kappa* chosen for uniform codes reused inside tiers vs kappa chosen for the tiered system (joint basis)

constant: r10=0.9478
| k_lo | k_hi | r10_val | r100 | r1 | r10_rerank100 | summary |
|---|---|---|---|---|---|---|
| 1.0000 | 1.5000 | 0.9475 | 0.9606 | 0.9240 | 1.0000 |  |
| 1.2500 | 1.5000 | 0.9475 | 0.9606 | 0.9240 | 1.0000 |  |
| 1.5000 | 1.5000 | 0.9475 | 0.9606 | 0.9240 | 1.0000 |  |
| 2.0000 | 1.5000 | 0.9475 | 0.9605 | 0.9240 | 1.0000 |  |
| 1.5000 |  |  |  |  |  | transfer |
| 1.0000 |  |  |  |  |  | tiered_val_choice |

## T07 synth s0: worst subgroup: test queries whose true top-10 is >= 50% low-tier items; recall uniform vs tiers vs tiers+cal (+ bootstrap CI)

| subgroup_size |
|---|
| 0 |

## T08 synth s0: cheap logs: propensity from code-based top-100 (1-bit iso / 4-bit iso codes) instead of exact top-100

constant: nq=500, uniform2=0.6528, tiers=0.7888
| log | tiers_cal |
|---|---|
| code1bit_30k | 0.7942 |
| code4bit_30k | 0.7932 |
| exact_30k | 0.7932 |

## T09 synth s0: deduplicated log: calibration queries with a near-duplicate (cos > 0.95) earlier in the log removed

| dup_frac | log | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|---|
| 0.0013 |  |  |  |  |  |
|  | dedup | 500 | 0.6528 | 0.7888 | 0.7932 |
|  | raw_same_size | 500 | 0.6528 | 0.7888 | 0.7932 |

## T10 synth s0: per-cluster fairness: recall change (tiers+cal - uniform 2) in each of 16 query clusters; worst cluster and its CI

| cluster | nq | delta | ci_lo | ci_hi |
|---|---|---|---|---|
| 0 | 33 | 0.1303 | 0.0879 | 0.1788 |
| 1 | 25 | 0.1080 | 0.0720 | 0.1440 |
| 2 | 23 | 0.1130 | 0.0609 | 0.1609 |
| 3 | 22 | 0.1227 | 0.0636 | 0.1818 |
| 4 | 32 | 0.1281 | 0.0875 | 0.1688 |
| 5 | 33 | 0.1212 | 0.0818 | 0.1606 |
| 6 | 41 | 0.1707 | 0.1317 | 0.2122 |
| 7 | 32 | 0.1531 | 0.1125 | 0.1906 |
| 8 | 38 | 0.1342 | 0.0947 | 0.1763 |
| 9 | 31 | 0.1484 | 0.1032 | 0.1968 |
| 10 | 29 | 0.1517 | 0.1069 | 0.2000 |
| 11 | 35 | 0.1343 | 0.0971 | 0.1744 |
| 12 | 14 | 0.1000 | 0.0429 | 0.1571 |
| 13 | 34 | 0.1706 | 0.1294 | 0.2059 |
| 14 | 38 | 0.1447 | 0.1132 | 0.1737 |
| 15 | 40 | 0.1650 | 0.1149 | 0.2125 |

## U01 synth s0: database size: n = 10% / 30% / 100% (exact GT recomputed): calibration gain and calibrated tier gain vs n

| base | n_frac | n_items | uniform2 | uniform2_cal | tiers | tiers_cal |
|---|---|---|---|---|---|---|
| iso_identity | 0.1000 | 2000 | 0.7218 | 0.7254 | 0.8364 | 0.8334 |
| joint_qaware | 0.1000 | 2000 | 0.9174 | 0.9252 | 0.9350 | 0.9424 |
| iso_identity | 0.3000 | 6000 | 0.6706 | 0.6792 | 0.8120 | 0.8210 |
| joint_qaware | 0.3000 | 6000 | 0.9022 | 0.9114 | 0.9130 | 0.9250 |
| iso_identity | 1.0000 | 20000 | 0.6528 | 0.6566 | 0.7888 | 0.7932 |
| joint_qaware | 1.0000 | 20000 | 0.8056 | 0.8716 | 0.8270 | 0.8822 |

## U02 synth s0: dimension: PCA-truncate data and queries to r = 32 / 64 / 128 dims (new exact problem): calibration and tier gains vs d

| base | r | uniform2 | uniform2_cal | tiers | tiers_cal |
|---|---|---|---|---|---|
| iso_identity | 32 | 0.3736 | 0.3764 | 0.6264 | 0.5528 |
| joint_qaware | 32 | 0.6420 | 0.7824 | 0.7530 | 0.8508 |
| iso_identity | 64 | 0.4696 | 0.4912 | 0.6674 | 0.6682 |
| joint_qaware | 64 | 0.7256 | 0.8244 | 0.7844 | 0.8740 |
| iso_identity | 128 | 0.6120 | 0.6132 | 0.7506 | 0.7532 |
| joint_qaware | 128 | 0.7856 | 0.8586 | 0.8172 | 0.8744 |

## U03 synth s0: high rate: B = 1..6 for iso, rand, joint, each with and without the unbiased factor (where do gains vanish?)

| base | B | r10 | r10_cal | gain | r100 | r100_cal |
|---|---|---|---|---|---|---|
| iso_identity | 1 | 0.4190 | 0.4180 | -0.0010 | 0.5173 | 0.5160 |
| iso_identity | 2 | 0.6528 | 0.6566 | 0.0038 | 0.7236 | 0.7294 |
| iso_identity | 3 | 0.7888 | 0.7942 | 0.0054 | 0.8455 | 0.8502 |
| iso_identity | 4 | 0.8754 | 0.8772 | 0.0018 | 0.9112 | 0.9142 |
| iso_identity | 5 | 0.9300 | 0.9324 | 0.0024 | 0.9505 | 0.9521 |
| iso_identity | 6 | 0.9562 | 0.9596 | 0.0034 | 0.9731 | 0.9742 |
| rand | 1 | 0.0570 | 0.4348 | 0.3778 | 0.1722 | 0.5301 |
| rand | 2 | 0.3376 | 0.6130 | 0.2754 | 0.5242 | 0.7194 |
| rand | 3 | 0.5320 | 0.7152 | 0.1832 | 0.7220 | 0.8232 |
| rand | 4 | 0.6690 | 0.7894 | 0.1204 | 0.8284 | 0.8838 |
| rand | 5 | 0.7532 | 0.8346 | 0.0814 | 0.8927 | 0.9216 |
| rand | 6 | 0.8094 | 0.8726 | 0.0632 | 0.9301 | 0.9455 |
| joint_qaware | 1 | 0.7540 | 0.8270 | 0.0730 | 0.8782 | 0.8838 |
| joint_qaware | 2 | 0.8056 | 0.8716 | 0.0660 | 0.9237 | 0.9285 |
| joint_qaware | 3 | 0.8270 | 0.8822 | 0.0552 | 0.9477 | 0.9520 |
| joint_qaware | 4 | 0.8370 | 0.8902 | 0.0532 | 0.9614 | 0.9639 |
| joint_qaware | 5 | 0.8378 | 0.8994 | 0.0616 | 0.9686 | 0.9714 |
| joint_qaware | 6 | 0.8344 | 0.8816 | 0.0472 | 0.9704 | 0.9731 |

## U04 synth s0: recall@k for k = 1 / 10 / 100 / 1000 (exact top-1000 GT for 500 test queries): calibrated tiers vs uniform vs joint

| config | r1 | r10 | r100 | r1000 |
|---|---|---|---|---|
| iso_uniform2 | 0.5000 | 0.6528 | 0.7236 | 0.8023 |
| iso_tiers_cal | 0.7120 | 0.7936 | 0.8390 | 0.8276 |
| joint_uniform2 | 0.5840 | 0.8056 | 0.9237 | 0.9517 |

## U05 synth s0: tier gain vs bit budget: calibrated (lo, lo+2, 0.5) tiers at 2 / 3 / 4 / 5 bits vs uniform at the same budget

| budget | uniform | uniform_cal | tiers_cal | tiers |
|---|---|---|---|---|
| 2 | 0.6528 | 0.6566 | 0.7936 | 0.7888 |
| 3 | 0.7888 | 0.7942 | 0.8772 | 0.8754 |
| 4 | 0.8754 | 0.8772 | 0.9324 | 0.9300 |
| 5 | 0.9300 | 0.9324 | 0.9596 | 0.9562 |

## U06 synth s0: query-mean channel vs n (10% / 100%) and vs B (1, 2, 3): does the exact channel's gain shrink with rate?

| B | n_frac | codes | codes_channel |
|---|---|---|---|
| 1 | 1.0000 | 0.4190 | 0.4334 |
| 2 | 1.0000 | 0.6528 | 0.6504 |
| 3 | 1.0000 | 0.7888 | 0.7942 |
| 1 | 0.1000 | 0.5146 | 0.5146 |
| 2 | 0.1000 | 0.7218 | 0.7166 |

## U07 synth s0: number of test queries: spread of recall@10 differences (tiers_cal - uniform) over random 500 / 1000 / 2000-query subsets

| nq | mean | sd | frac_sign_flip |
|---|---|---|---|
| 500 | 0.1410 | 0.0055 | 0.0000 |

## U08 synth s0: calibration gain vs dimension for iso codes (PCA-truncated r = 32 / 64 / 128 / full) at B = 1, 2

| r | B | r10 | r10_cal |
|---|---|---|---|
| 32 | 1 | 0.2052 | 0.1950 |
| 32 | 2 | 0.3736 | 0.3764 |
| 64 | 1 | 0.2518 | 0.2484 |
| 64 | 2 | 0.4696 | 0.4912 |
| 128 | 1 | 0.3642 | 0.3574 |
| 128 | 2 | 0.6120 | 0.6132 |
| 200 | 1 | 0.4190 | 0.4180 |
| 200 | 2 | 0.6528 | 0.6566 |

## U09 synth s0: tier plan vs n at a fixed 1.5 bits: val-chosen among (1,2,.5) / (1,3,.25) / (1,4,1/6) at n = 10% / 100%

| n_frac | f | r10_val | r10 | r100 | r1 | r10_rerank100 | summary |
|---|---|---|---|---|---|---|---|
| 0.1000 | 0.1000 | 0.6447 | 0.6498 | 0.6718 | 0.6160 | 0.9892 |  |
| 0.1000 | 0.2500 | 0.6930 | 0.6954 | 0.7142 | 0.6680 | 0.9958 |  |
| 0.1000 | 0.5000 | 0.7272 | 0.7218 | 0.7714 | 0.6900 | 0.9988 |  |
| 0.1000 | 0.5000 |  | 0.7218 |  |  |  | val_choice |
| 1.0000 | 0.1000 | 0.6244 | 0.6190 | 0.6318 | 0.5440 | 0.9860 |  |
| 1.0000 | 0.2500 | 0.6529 | 0.6532 | 0.6952 | 0.5520 | 0.9922 |  |
| 1.0000 | 0.5000 | 0.6579 | 0.6558 | 0.7206 | 0.5540 | 0.9928 |  |
| 1.0000 | 0.5000 |  | 0.6558 |  |  |  | val_choice |

## U10 synth s0: recall-vs-memory frontier (bits incl. side floats) over {iso, joint} x {uniform B, +factor, tiers+cal, +channel}

| base | config | bits | r10 |
|---|---|---|---|
| iso_identity | uniform | 1.0000 | 0.4190 |
| iso_identity | uniform+factor | 1.1600 | 0.4180 |
| iso_identity | uniform+channel | 1.1600 | 0.4334 |
| iso_identity | uniform | 2.0000 | 0.6528 |
| iso_identity | uniform+factor | 2.1600 | 0.6566 |
| iso_identity | uniform+channel | 2.1600 | 0.6504 |
| iso_identity | tiers+factor | 2.1600 | 0.7936 |
| iso_identity | uniform | 3.0000 | 0.7888 |
| iso_identity | uniform+factor | 3.1600 | 0.7942 |
| iso_identity | uniform+channel | 3.1600 | 0.7942 |
| iso_identity | tiers+factor | 3.1600 | 0.8772 |
| joint_qaware | uniform | 1.0000 | 0.7540 |
| joint_qaware | uniform+factor | 1.1600 | 0.8270 |
| joint_qaware | uniform+channel | 1.1600 | 0.7684 |
| joint_qaware | uniform | 2.0000 | 0.8056 |
| joint_qaware | uniform+factor | 2.1600 | 0.8716 |
| joint_qaware | uniform+channel | 2.1600 | 0.8252 |
| joint_qaware | tiers+factor | 2.1600 | 0.8822 |
| joint_qaware | uniform | 3.0000 | 0.8270 |
| joint_qaware | uniform+factor | 3.1600 | 0.8822 |
| joint_qaware | uniform+channel | 3.1600 | 0.8382 |
| joint_qaware | tiers+factor | 3.1600 | 0.8902 |
