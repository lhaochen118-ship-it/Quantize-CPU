# Direction results (20 jobs)

## K06 synth s0: pseudo-query propensity without a query log: items recoloured to the query mean / covariance (needs Sigma_q only)

| score | r10_val | r10 | r100 | r1 | r10_rerank100 | spearman_vs_learn | spearman_vs_test_oracle | cal |
|---|---|---|---|---|---|---|---|---|
| uniform2 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  |
| learn | 0.8002 | 0.7932 | 0.8352 | 0.7120 | 1.0000 | 1.0000 | 0.6726 | item_unbiased |
| raw_items | 0.7938 | 0.7878 | 0.8171 | 0.7060 | 1.0000 | 0.6274 | 0.5759 | item_unbiased |
| recoloured | 0.7996 | 0.7924 | 0.8281 | 0.7120 | 1.0000 | 0.7556 | 0.6989 | item_unbiased |
| mean_shift | 0.7987 | 0.7920 | 0.8283 | 0.7100 | 1.0000 | 0.6886 | 0.6243 | item_unbiased |

## L01 synth s0: merge rule x calibration for 1/3 tiers: recall@10 after exact rerank of L = 100 / 200 / 400 vs uniform 2-bit

| plan | rule | cal | L | r10_rerank100 | r100_at100 | r10_rerank200 | r100_at200 | r10_rerank400 | r100_at400 |
|---|---|---|---|---|---|---|---|---|---|
| uniform2 | score | none | 100 | 0.9928 | 0.7236 |  |  |  |  |
| 1/3@0.5 | score | none | 100 | 1.0000 | 0.8455 |  |  |  |  |
| 1/3@0.5 | z | none | 100 | 0.9974 | 0.4879 |  |  |  |  |
| 1/3@0.5 | rank | none | 100 | 0.9970 | 0.4927 |  |  |  |  |
| 1/3@0.5 | score | item_unbiased | 100 | 1.0000 | 0.8390 |  |  |  |  |
| 1/3@0.5 | z | item_unbiased | 100 | 0.9988 | 0.4891 |  |  |  |  |
| 1/3@0.5 | rank | item_unbiased | 100 | 0.9988 | 0.4929 |  |  |  |  |
| uniform2 | score | none | 200 |  |  | 0.9980 | 0.7236 |  |  |
| 1/3@0.5 | score | none | 200 |  |  | 1.0000 | 0.8455 |  |  |
| 1/3@0.5 | z | none | 200 |  |  | 1.0000 | 0.4879 |  |  |
| 1/3@0.5 | rank | none | 200 |  |  | 1.0000 | 0.4927 |  |  |
| 1/3@0.5 | score | item_unbiased | 200 |  |  | 1.0000 | 0.8390 |  |  |
| 1/3@0.5 | z | item_unbiased | 200 |  |  | 1.0000 | 0.4891 |  |  |
| 1/3@0.5 | rank | item_unbiased | 200 |  |  | 1.0000 | 0.4929 |  |  |
| uniform2 | score | none | 400 |  |  |  |  | 0.9990 | 0.7236 |
| 1/3@0.5 | score | none | 400 |  |  |  |  | 1.0000 | 0.8455 |
| 1/3@0.5 | z | none | 400 |  |  |  |  | 1.0000 | 0.4879 |
| 1/3@0.5 | rank | none | 400 |  |  |  |  | 1.0000 | 0.4927 |
| 1/3@0.5 | score | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.8390 |
| 1/3@0.5 | z | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.4891 |
| 1/3@0.5 | rank | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.4929 |

## L02 synth s0: quota merge: share of the candidate list given to the low tier (0.1 .. 0.9), L = 200, recall after rerank

| q_lo | r10_rerank200 | r100_at200 |
|---|---|---|
| 0.1000 | 1.0000 | 0.7971 |
| 0.2500 | 1.0000 | 0.7029 |
| 0.5000 | 1.0000 | 0.4927 |
| 0.7500 | 0.9970 | 0.2495 |
| 0.9000 | 0.9600 | 0.1001 |
| prop_mass=0.000 | 1.0000 | 0.8456 |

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

| L_lo | r10_rerank200 | r100_at200 |
|---|---|---|
| 20 | 1.0000 | 0.7373 |
| 50 | 1.0000 | 0.4927 |
| 100 | 1.0000 | 0.0001 |
| 150 | 0.9970 | 0.0001 |

## L07 synth s0: recall@100 of the candidate list (L = 100 / 1000) under tiers vs uniform: is the loss confined to the rerank boundary?

| config | L | r100_atL | r10_atL |
|---|---|---|---|
| uniform2 | 100 | 0.9237 | 0.8056 |
| uniform2 | 1000 | 0.9237 | 0.8056 |
| tiers | 100 | 0.9477 | 0.8270 |
| tiers | 1000 | 0.9477 | 0.8270 |
| tiers_cal | 100 | 0.9519 | 0.8822 |
| tiers_cal | 1000 | 0.9519 | 0.8822 |

## L08 synth s0: where do missed neighbours live: share of missed true top-10 (after rerank100) in the low tier vs its population share

constant: missed_total=0, missed_in_low_tier=0, low_tier_share_missed=0.0000, low_tier_share_true_top10=0.0000, low_tier_share_items=0.5000
| cal |
|---|
| none |
| item_unbiased |

## L09 synth s0: merge rule under a 3-tier plan 1/2/4 (5% / 85% / 10%): plain score vs calibrated vs z-score, after rerank 100

constant: avgbits=1.9500, r10_rerank100=1.0000
| cal | rule | r100_at100 |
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

## N01 synth s0: closed-form recall formula Phi((s_j - tau)/(sqrt2 sigma_b)) vs simulation-free actual recall@10, per config and per query

| method | B | kappa | pred | act | per_query_spearman | summary | spearman_cfg | mae_cfg |
|---|---|---|---|---|---|---|---|---|
| rand | 2 | 1.0000 | 0.6023 | 0.3374 | 0.3492 |  |  |  |
| rand | 2 | 1.5000 | 0.6518 | 0.4746 | 0.3443 |  |  |  |
| rand | 3 | 1.0000 | 0.6601 | 0.5320 | 0.3672 |  |  |  |
| rand | 3 | 1.5000 | 0.7531 | 0.7212 | 0.3281 |  |  |  |
| pca_qaware | 2 | 1.0000 | 0.7334 | 0.6896 | 0.4459 |  |  |  |
| pca_qaware | 2 | 1.5000 | 0.7816 | 0.7654 | 0.5294 |  |  |  |
| pca_qaware | 3 | 1.0000 | 0.7684 | 0.7598 | 0.3817 |  |  |  |
| pca_qaware | 3 | 1.5000 | 0.8457 | 0.8610 | 0.4582 |  |  |  |
| joint_qaware | 2 | 1.0000 | 0.7955 | 0.8054 | 0.4732 |  |  |  |
| joint_qaware | 2 | 1.5000 | 0.8923 | 0.9154 | 0.4734 |  |  |  |
| joint_qaware | 3 | 1.0000 | 0.8116 | 0.8274 | 0.4649 |  |  |  |
| joint_qaware | 3 | 1.5000 | 0.9246 | 0.9430 | 0.4031 |  |  |  |
| iso_identity | 2 | 1.0000 | 0.7194 | 0.6528 | 0.4100 |  |  |  |
| iso_identity | 3 | 1.0000 | 0.7968 | 0.7888 | 0.4005 |  |  |  |
|  |  |  |  |  |  | 1 | 0.9956 | 0.0591 |

## N02 synth s0: GT-free per-query noise from the code (per-dim error variance x mapped query): vs measured sigma_b, and as recall predictor

| method | B | sigma_ratio_med | spearman_sa_sb | act | pred_analytic_exactprofile | pred_gt_free | q_spearman_gt_free |
|---|---|---|---|---|---|---|---|
| rand | 2 | 0.2344 | 0.6720 | 0.3374 | 0.7843 | 0.6745 | 0.2281 |
| rand | 3 | 0.2461 | 0.6557 | 0.5320 | 0.8428 | 0.7830 | 0.3109 |
| pca_qaware | 2 | 0.4606 | 0.6611 | 0.6896 | 0.8295 | 0.8018 | 0.4260 |
| pca_qaware | 3 | 0.3799 | 0.6561 | 0.7598 | 0.8770 | 0.8641 | 0.3352 |
| joint_qaware | 2 | 0.2980 | 0.4668 | 0.8054 | 0.9121 | 0.9043 | 0.2432 |
| joint_qaware | 3 | 0.2219 | 0.5214 | 0.8274 | 0.9335 | 0.9266 | 0.2682 |
| iso_identity | 2 | 0.5506 | 0.8450 | 0.6528 | 0.7957 | 0.7925 | 0.4548 |
| iso_identity | 3 | 0.5582 | 0.8861 | 0.7888 | 0.8580 | 0.8574 | 0.3819 |

## N03 synth s0: bit-budget extrapolation: fit sigma_b(B) = c 2^{-gB} on B = 1, 2; predict sigma_b and recall at B = 3, 4

| method | B | slope_bits | sb_med_pred | sb_med_act | r10_pred | r10_formula_actual_sb | r10_act |
|---|---|---|---|---|---|---|---|
| rand | 3 | 1.2455 | 0.2112 | 0.2910 | 0.6988 | 0.6601 | 0.5320 |
| rand | 4 | 1.2455 | 0.0891 | 0.1801 | 0.8078 | 0.7169 | 0.6690 |
| pca_qaware | 3 | 0.5949 | 0.1127 | 0.1241 | 0.7863 | 0.7684 | 0.7598 |
| pca_qaware | 4 | 0.5949 | 0.0746 | 0.0840 | 0.8339 | 0.8107 | 0.8244 |
| joint_qaware | 3 | 0.3237 | 0.0777 | 0.0879 | 0.8212 | 0.8116 | 0.8274 |
| joint_qaware | 4 | 0.3237 | 0.0621 | 0.0951 | 0.8448 | 0.8089 | 0.8374 |
| iso_identity | 3 | 1.0316 | 0.0912 | 0.1020 | 0.8099 | 0.7968 | 0.7888 |
| iso_identity | 4 | 1.0316 | 0.0446 | 0.0570 | 0.8810 | 0.8593 | 0.8752 |

## N04 synth s0: tiers in the law: per-item noise + per-tier bias (measured) predicts uncalibrated vs calibrated tier recall

| base | cal | act | pred_noise_only | pred_noise_plus_tier_bias | bias_lo_minus_hi |
|---|---|---|---|---|---|
| iso_identity | none | 0.7888 | 0.7969 | 0.7992 | -0.3032 |
| iso_identity | item_unbiased | 0.7936 | 0.8011 | 0.8008 | 0.0347 |
| joint_qaware | none | 0.8270 | 0.8116 | 0.8118 | -0.0096 |
| joint_qaware | item_unbiased | 0.8822 | 0.8579 | 0.8581 | -0.0159 |

## N05 synth s0: recall after exact rerank of the top-L predicted by the law (tau at rank L) across configs, L = 20 / 50 / 100

| method | B | L | pred | act | summary | spearman | mae |
|---|---|---|---|---|---|---|---|
| rand | 2 | 20 | 0.6778 | 0.3374 |  |  |  |
| rand | 2 | 50 | 0.7669 | 0.3374 |  |  |  |
| rand | 2 | 100 | 0.8237 | 0.3374 |  |  |  |
| rand | 3 | 20 | 0.7713 | 0.5320 |  |  |  |
| rand | 3 | 50 | 0.8797 | 0.5320 |  |  |  |
| rand | 3 | 100 | 0.9312 | 0.5320 |  |  |  |
| pca_qaware | 2 | 20 | 0.8767 | 0.6896 |  |  |  |
| pca_qaware | 2 | 50 | 0.9662 | 0.6896 |  |  |  |
| pca_qaware | 2 | 100 | 0.9884 | 0.6896 |  |  |  |
| pca_qaware | 3 | 20 | 0.9186 | 0.7598 |  |  |  |
| pca_qaware | 3 | 50 | 0.9870 | 0.7598 |  |  |  |
| pca_qaware | 3 | 100 | 0.9974 | 0.7598 |  |  |  |
| joint_qaware | 2 | 20 | 0.9407 | 0.8054 |  |  |  |
| joint_qaware | 2 | 50 | 0.9910 | 0.8054 |  |  |  |
| joint_qaware | 2 | 100 | 0.9980 | 0.8054 |  |  |  |
| joint_qaware | 3 | 20 | 0.9556 | 0.8274 |  |  |  |
| joint_qaware | 3 | 50 | 0.9950 | 0.8274 |  |  |  |
| joint_qaware | 3 | 100 | 0.9990 | 0.8274 |  |  |  |
| iso_identity | 2 | 20 | 0.8587 | 0.6528 |  |  |  |
| iso_identity | 2 | 50 | 0.9569 | 0.6528 |  |  |  |
| iso_identity | 2 | 100 | 0.9852 | 0.6528 |  |  |  |
| iso_identity | 3 | 20 | 0.9472 | 0.7888 |  |  |  |
| iso_identity | 3 | 50 | 0.9955 | 0.7888 |  |  |  |
| iso_identity | 3 | 100 | 0.9995 | 0.7888 |  |  |  |
|  |  |  |  |  | 1 | 0.7329 | 0.2512 |

## N07 synth s0: hard-query detection without labels: AUROC for recall@10 < 0.7 from GT-free sigma/gap vs code-score gap vs query norm

| method | B | hard_frac | auroc_sigma_over_gap | auroc_neg_code_gap | auroc_formula | auroc_qnorm |
|---|---|---|---|---|---|---|
| joint_qaware | 1 | 0.1880 | 0.6517 | 0.6463 | 0.7075 | 0.4309 |
| iso_identity | 2 | 0.4800 | 0.6977 | 0.7185 | 0.7376 | 0.3450 |
| rand | 2 | 0.9880 | 0.5351 | 0.5334 | 0.7868 | 0.4521 |

## N08 synth s0: per-query adaptive rerank depth from the GT-free formula (smallest L with predicted recall >= t) vs fixed L, same mean L

constant: r10_adaptive=0.7542, r10_fixed_same_mean_L=0.7542, cvar10_adaptive=0.5620, cvar10_fixed=0.5620
| target | mean_L |
|---|---|
| 0.9000 | 17.5600 |
| 0.9500 | 20.5800 |
| 0.9800 | 23.0700 |

## N09 synth s0: sample efficiency of the law-based selector: sigma_b from 25 / 50 / 100 / 200 calibration queries (exact top-300 computed)

constant: mean_regret=0.0000, p90_regret=0.0000
| nq |
|---|
| 25 |
| 50 |
| 100 |
| 200 |
| 1000 |

## N10 synth s0: law-predicted kappa*: kappa minimising the GT-free formula (analytic sigma, code profile) vs val-chosen kappa, regret on test

| method | B | selector | kappa | r10 | regret |
|---|---|---|---|---|---|
| rand | 2 | formula | 1.5000 | 0.4746 | 0.1102 |
| rand | 2 | val | 2.0000 | 0.5848 | 0.0000 |
| rand | 2 | kappa1 | 1.0000 | 0.3374 | 0.2474 |
| pca_qaware | 2 | formula | 1.2500 | 0.7570 | 0.0084 |
| pca_qaware | 2 | val | 1.5000 | 0.7654 | 0.0000 |
| pca_qaware | 2 | kappa1 | 1.0000 | 0.6896 | 0.0758 |
| joint_qaware | 1 | formula | 1.2500 | 0.8440 | 0.0180 |
| joint_qaware | 1 | val | 1.5000 | 0.8620 | 0.0000 |
| joint_qaware | 1 | kappa1 | 1.0000 | 0.7542 | 0.1078 |
| joint_qaware | 2 | formula | 1.2500 | 0.9008 | 0.0146 |
| joint_qaware | 2 | val | 1.5000 | 0.9154 | 0.0000 |
| joint_qaware | 2 | kappa1 | 1.0000 | 0.8054 | 0.1100 |
| rand | 3 | formula | 1.5000 | 0.7212 | 0.0480 |
| rand | 3 | val | 2.0000 | 0.7692 | 0.0000 |
| rand | 3 | kappa1 | 1.0000 | 0.5320 | 0.2372 |
