# Direction results (100 jobs)

## K01 synth s0: propensity concentration (Gini, top-1% mass) and transfer: split-half Spearman of learn counts; learn vs test-oracle

| gini | top1pct_mass | zero_frac | spearman_split_half | spearman_learn_vs_test | oracle | n_learn | n_test | kp |
|---|---|---|---|---|---|---|---|---|
| 0.9382 | 0.3986 | 0.5121 | 0.9472 | 0.7242 | 1 | 90000 | 500 |  |
| 0.9869 |  |  | 0.8562 |  |  |  |  | 10 |
| 0.9382 |  |  | 0.9472 |  |  |  |  | 100 |

## K02 synth s0: coverage curve: share of test top-10 / top-100 neighbours inside the top-f items by each propensity score (oracle diagnostic)

constant: oracle=1
| k | score | f | coverage |
|---|---|---|---|
| 10 | emp | 0.0100 | 0.7282 |
| 10 | emp | 0.0500 | 0.9712 |
| 10 | emp | 0.1000 | 0.9952 |
| 10 | emp | 0.2500 | 1.0000 |
| 10 | emp | 0.5000 | 1.0000 |
| 10 | norm | 0.0100 | 0.6510 |
| 10 | norm | 0.0500 | 0.9240 |
| 10 | norm | 0.1000 | 0.9738 |
| 10 | norm | 0.2500 | 0.9984 |
| 10 | norm | 0.5000 | 1.0000 |
| 10 | random | 0.0100 | 0.0026 |
| 10 | random | 0.0500 | 0.0390 |
| 10 | random | 0.1000 | 0.1154 |
| 10 | random | 0.2500 | 0.2404 |
| 10 | random | 0.5000 | 0.6080 |
| 10 | analytic | 0.0100 | 0.6740 |
| 10 | analytic | 0.0500 | 0.8566 |
| 10 | analytic | 0.1000 | 0.9134 |
| 10 | analytic | 0.2500 | 0.9868 |
| 10 | analytic | 0.5000 | 0.9998 |
| 100 | emp | 0.0100 | 0.3980 |
| 100 | emp | 0.0500 | 0.8097 |
| 100 | emp | 0.1000 | 0.9302 |
| 100 | emp | 0.2500 | 0.9948 |
| 100 | emp | 0.5000 | 0.9999 |
| 100 | norm | 0.0100 | 0.2795 |
| 100 | norm | 0.0500 | 0.6592 |
| 100 | norm | 0.1000 | 0.8237 |
| 100 | norm | 0.2500 | 0.9580 |
| 100 | norm | 0.5000 | 0.9966 |
| 100 | random | 0.0100 | 0.0060 |
| 100 | random | 0.0500 | 0.0375 |
| 100 | random | 0.1000 | 0.0830 |
| 100 | random | 0.2500 | 0.2273 |
| 100 | random | 0.5000 | 0.5081 |
| 100 | analytic | 0.0100 | 0.3913 |
| 100 | analytic | 0.0500 | 0.7127 |
| 100 | analytic | 0.1000 | 0.8041 |
| 100 | analytic | 0.2500 | 0.9329 |
| 100 | analytic | 0.5000 | 0.9923 |

## K03 synth s0: hubness: skewness of N_10 (test queries -> items) vs in-modal N_10 (items as queries); predicts tier gains?

| skew_N10_queries | skew_N10_items | gini_queries | gini_items | max_N10_queries | max_N10_items | q_norm_cv | cos_mean_q_mean_x |
|---|---|---|---|---|---|---|---|
| 25.7910 | 20.7138 | 0.9876 | 0.9632 | 1604.0000 | 1197.0000 | 0.2280 | -0.1559 |

## K04 synth s0: controlled modality gap: queries moved toward the item distribution, q_t = (1-t) q + t x_rand; tier gain vs t

| diag | base | cands | avgbits | cal_chosen | val_r10 | t | gini_N10 | skew_N10 | uniform2 | tiers_none | tiers_unb | tiers_aff | tiers_val |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 0.0000 | 0.9876 | 25.7910 | 0.6528 | 0.7888 | 0.7932 | 0.7888 | 0.7950 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8143 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 0.2500 | 0.9827 | 24.3962 | 0.6682 | 0.7998 | 0.8094 | 0.8000 | 0.8098 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8543 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 0.5000 | 0.9701 | 23.8346 | 0.7330 | 0.8396 | 0.8580 | 0.8444 | 0.8580 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8799 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 0.7500 | 0.9664 | 23.0392 | 0.7770 | 0.8458 | 0.8740 | 0.8572 | 0.8740 |

## K05 synth s0: safe BTQ: choose {uniform, tier plans} x {none, calibrated} on Q_val only; report the chosen test recall vs uniform

| base | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | summary | r10_uniform2 |
|---|---|---|---|---|---|---|---|---|---|
| iso_identity | uniform2 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |
| iso_identity | uniform2 | item_unbiased | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |  |  |
| iso_identity | uniform2 | item_ls | 0.6560 | 0.6572 | 0.7285 | 0.5440 | 0.9934 |  |  |
| iso_identity | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |
| iso_identity | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |  |
| iso_identity | (1, 3, 0.5) | item_ls | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |
| iso_identity | (1, 3, 0.5) | affine | 0.7967 | 0.7888 | 0.8454 | 0.6920 | 1.0000 |  |  |
| iso_identity | (1, 2, 0.5) | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |  |
| iso_identity | (1, 2, 0.5) | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |  |
| iso_identity | (1, 2, 0.5) | item_ls | 0.6560 | 0.6572 | 0.7285 | 0.5440 | 0.9934 |  |  |
| iso_identity | (1, 2, 0.5) | affine | 0.6509 | 0.6528 | 0.7235 | 0.5000 | 0.9930 |  |  |
| iso_identity | (1, 3, 0.5) | item_ls |  | 0.7950 |  |  |  | val_choice | 0.6528 |
| joint_qaware | uniform2 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |
| joint_qaware | uniform2 | item_unbiased | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |  |  |
| joint_qaware | uniform2 | item_ls | 0.8692 | 0.8670 | 0.9283 | 0.7180 | 0.9974 |  |  |
| joint_qaware | (1, 3, 0.5) | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |
| joint_qaware | (1, 3, 0.5) | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| joint_qaware | (1, 3, 0.5) | item_ls | 0.8867 | 0.8810 | 0.9519 | 0.7220 | 0.9992 |  |  |
| joint_qaware | (1, 3, 0.5) | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |
| joint_qaware | (1, 2, 0.5) | none | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  |
| joint_qaware | (1, 2, 0.5) | item_unbiased | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |  |  |
| joint_qaware | (1, 2, 0.5) | item_ls | 0.8692 | 0.8670 | 0.9282 | 0.7180 | 0.9974 |  |  |
| joint_qaware | (1, 2, 0.5) | affine | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  |
| joint_qaware | (1, 3, 0.5) | item_unbiased |  | 0.8822 |  |  |  | val_choice | 0.8056 |

## K06 synth s0: pseudo-query propensity without a query log: items recoloured to the query mean / covariance (needs Sigma_q only)

| score | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | base | cands | avgbits | cal_chosen | val_r10 | spearman_vs_learn | spearman_vs_test_oracle | cal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform2 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |
| learn | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  | 1.0000 | 0.6726 | val |
|  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8024 |  |  |  |
| raw_items | 0.8024 | 0.7948 | 0.8474 | 0.7180 | 0.9998 |  |  |  |  | item_ls |  | 0.6274 | 0.5759 | val |
|  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |
| recoloured | 0.8027 | 0.7950 | 0.8506 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  | 0.7556 | 0.6989 | val |
|  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8026 |  |  |  |
| mean_shift | 0.8026 | 0.7950 | 0.8495 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  | 0.6886 | 0.6243 | val |

## K07 synth s0: learn -> test shift: propensity from test-query half A (queries only, no labels) evaluated on half B vs from learn

| score | r10_half_B | diag | base | cands | avgbits | cal_chosen | val_r10 | nq | r10_half_B_none | r10_half_B_cal |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform2 | 0.6616 |  |  |  |  |  |  |  |  |  |
|  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8025 |  |  |  |
| test_half_A |  |  |  |  |  |  |  | 250 | 0.7976 | 0.8004 |
|  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8024 |  |  |  |
| learn_same_size |  |  |  |  |  |  |  | 250 | 0.7980 | 0.8004 |
|  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |
| learn_90k |  |  |  |  |  |  |  | 90000 | 0.7976 | 0.8008 |

## K08 synth s0: who loses under tiers: per-query recall change (tiers+cal vs uniform 2) vs query propensity mass of its true top-10

| diag | base | cands | avgbits | cal_chosen | val_r10 | hi_tier_share_of_true_top10 | nq | mean_delta | frac_lose | frac_gain | summary | cvar10_uniform | cvar10_tiers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | [0.8,1.01) | 500 | 0.1422 | 0.0620 | 0.7840 |  |  |  |
|  |  |  |  |  |  |  |  | 0.1422 |  |  | 1 | 0.4200 | 0.6080 |

## K09 synth s0: propensity from query k-means centroids (m = 100 / 1k / 10k centroids, size-weighted) vs 90k raw queries

constant: cal_chosen=item_ls
| diag | base | cands | avgbits | val_r10 | centroids | spearman_vs_90k | r10_val | r10 | r100 | r1 | r10_rerank100 | source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8014 |  |  |  |  |  |  |  |  |
|  |  |  |  |  | 100 | 0.4610 | 0.8014 | 0.7908 | 0.8277 | 0.7180 | 0.9948 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8025 |  |  |  |  |  |  |  |  |
|  |  |  |  |  | 1000 | 0.6094 | 0.8025 | 0.7950 | 0.8454 | 0.7180 | 0.9994 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  | 10000 | 0.8479 | 0.8027 | 0.7952 | 0.8504 | 0.7180 | 1.0000 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  | 0 |  | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | 90k_raw |

## K10 synth s0: hi-tier stability: Jaccard of hi-tier sets from disjoint calibration halves at f = 0.05 / 0.1 / 0.25 / 0.5

| f | jaccard | random_baseline |
|---|---|---|
| 0.0500 | 0.9822 | 0.0256 |
| 0.1000 | 0.9646 | 0.0526 |
| 0.2500 | 0.9342 | 0.1429 |
| 0.5000 | 0.8769 | 0.3333 |

## L01 synth s0: merge rule x calibration for 1/3 tiers: recall@10 after exact rerank of L = 100 / 200 / 400 vs uniform 2-bit

| plan | rule | cal | L | r10_rerank100 | r100_in_list100 | cal_chosen | diag | base | cands | avgbits | val_r10 | r10_rerank200 | r100_in_list200 | r10_rerank400 | r100_in_list400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform2 | score | none | 100 | 0.9928 | 0.7236 |  |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | score | none | 100 | 1.0000 | 0.8455 | none |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | z | none | 100 | 0.9974 | 0.4879 | none |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | rank | none | 100 | 0.9970 | 0.4927 | none |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | score | item_unbiased | 100 | 1.0000 | 0.8390 | item_unbiased |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | z | item_unbiased | 100 | 0.9988 | 0.4891 | item_unbiased |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | rank | item_unbiased | 100 | 0.9988 | 0.4929 | item_unbiased |  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | item_ls | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |
| 1/3@0.5 | score | val | 100 | 1.0000 | 0.8507 | item_ls |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | z | val | 100 | 0.9984 | 0.4885 | item_ls |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | rank | val | 100 | 0.9984 | 0.4929 | item_ls |  |  |  |  |  |  |  |  |  |
| uniform2 | score | none | 200 |  |  |  |  |  |  |  |  | 0.9980 | 0.9141 |  |  |
| 1/3@0.5 | score | none | 200 |  |  | none |  |  |  |  |  | 1.0000 | 0.9880 |  |  |
| 1/3@0.5 | z | none | 200 |  |  | none |  |  |  |  |  | 1.0000 | 0.8573 |  |  |
| 1/3@0.5 | rank | none | 200 |  |  | none |  |  |  |  |  | 1.0000 | 0.8457 |  |  |
| 1/3@0.5 | score | item_unbiased | 200 |  |  | item_unbiased |  |  |  |  |  | 1.0000 | 0.9858 |  |  |
| 1/3@0.5 | z | item_unbiased | 200 |  |  | item_unbiased |  |  |  |  |  | 1.0000 | 0.8606 |  |  |
| 1/3@0.5 | rank | item_unbiased | 200 |  |  | item_unbiased |  |  |  |  |  | 1.0000 | 0.8504 |  |  |
| 1/3@0.5 | score | val | 200 |  |  | item_ls |  |  |  |  |  | 1.0000 | 0.9891 |  |  |
| 1/3@0.5 | z | val | 200 |  |  | item_ls |  |  |  |  |  | 1.0000 | 0.8620 |  |  |
| 1/3@0.5 | rank | val | 200 |  |  | item_ls |  |  |  |  |  | 1.0000 | 0.8509 |  |  |
| uniform2 | score | none | 400 |  |  |  |  |  |  |  |  |  |  | 0.9990 | 0.9826 |
| 1/3@0.5 | score | none | 400 |  |  | none |  |  |  |  |  |  |  | 1.0000 | 0.9994 |
| 1/3@0.5 | z | none | 400 |  |  | none |  |  |  |  |  |  |  | 1.0000 | 0.9912 |
| 1/3@0.5 | rank | none | 400 |  |  | none |  |  |  |  |  |  |  | 1.0000 | 0.9881 |
| 1/3@0.5 | score | item_unbiased | 400 |  |  | item_unbiased |  |  |  |  |  |  |  | 1.0000 | 0.9992 |
| 1/3@0.5 | z | item_unbiased | 400 |  |  | item_unbiased |  |  |  |  |  |  |  | 1.0000 | 0.9919 |
| 1/3@0.5 | rank | item_unbiased | 400 |  |  | item_unbiased |  |  |  |  |  |  |  | 1.0000 | 0.9895 |
| 1/3@0.5 | score | val | 400 |  |  | item_ls |  |  |  |  |  |  |  | 1.0000 | 0.9995 |
| 1/3@0.5 | z | val | 400 |  |  | item_ls |  |  |  |  |  |  |  | 1.0000 | 0.9918 |
| 1/3@0.5 | rank | val | 400 |  |  | item_ls |  |  |  |  |  |  |  | 1.0000 | 0.9893 |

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

| plan | cal | avgbits | r10_val | r10 | r100 | r1 | r10_rerank100 | r10_rerank100_val | diag | base | cands | cal_chosen | val_r10 | summary | budget |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (1, 3, 0.5) | none | 2.0000 | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 | 1.0000 |  |  |  |  |  |  |  |
| (1, 3, 0.5) | item_unbiased | 2.0000 | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 | 0.9999 |  |  |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8027 |  |  |
| (1, 3, 0.5) | val | 2.0000 | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | 0.9999 |  |  |  |  |  |  |  |
| (1, 4, 0.3333333333333333) | none | 2.0000 | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 | 1.0000 |  |  |  |  |  |  |  |
| (1, 4, 0.3333333333333333) | item_unbiased | 2.0000 | 0.8760 | 0.8716 | 0.8740 | 0.8560 | 1.0000 | 1.0000 |  |  |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8832 |  |  |
| (1, 4, 0.3333333333333333) | val | 2.0000 | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 | 1.0000 |  |  |  |  |  |  |  |
| (2, 3, 0.0) | none | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 | 0.9944 |  |  |  |  |  |  |  |
| (2, 3, 0.0) | item_unbiased | 2.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | 0.9950 |  |  |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.6581 |  |  |
| (2, 3, 0.0) | val | 2.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | 0.9950 |  |  |  |  |  |  |  |
| (1, 3, 0.25) | none | 1.5000 | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 | 1.0000 |  |  |  |  |  |  |  |
| (1, 3, 0.25) | item_unbiased | 1.5000 | 0.7905 | 0.7856 | 0.7931 | 0.7080 | 0.9998 | 0.9999 |  |  |  |  |  |  |  |
|  |  | 1.5000 |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8027 |  |  |
| (1, 3, 0.25) | val | 1.5000 | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 | 0.9999 |  |  |  |  |  |  |  |
| (1, 2, 0.0) | none | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 | 0.8835 |  |  |  |  |  |  |  |
| (1, 2, 0.0) | item_unbiased | 1.0000 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 | 0.8832 |  |  |  |  |  |  |  |
|  |  | 1.0000 |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | none | 0.4353 |  |  |
| (1, 2, 0.0) | val | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 | 0.8835 |  |  |  |  |  |  |  |
| (1, 3, 0.25) | val |  |  | 0.7952 |  |  | 1.0000 |  |  |  |  |  |  | r10_val | 1.5000 |
| (1, 3, 0.5) | val |  |  | 0.7950 |  |  | 1.0000 |  |  |  |  |  |  | r10_val | 2.0000 |
| (1, 3, 0.25) | none |  |  | 0.7888 |  |  | 1.0000 |  |  |  |  |  |  | r10_rerank100_val | 1.5000 |
| (1, 3, 0.5) | none |  |  | 0.7888 |  |  | 1.0000 |  |  |  |  |  |  | r10_rerank100_val | 2.0000 |

## L04 synth s0: floor on the low tier: 2/3 and 2/4 tiers (2.5 / 3 bits) vs uniform 3: does a 2-bit floor remove the rerank loss?

| plan | avgbits | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | base | cands | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (2, 3, 0.5) | 2.5000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |  |
| (2, 3, 0.5) | 2.5000 | item_unbiased | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 |  |  |  |  |  |
|  | 2.5000 |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8872 |
| (2, 3, 0.5) | 2.5000 | val | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 |  |  |  | item_unbiased |  |
| (2, 4, 0.5) | 3.0000 | none | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |  |  |  |  |
| (2, 4, 0.5) | 3.0000 | item_unbiased | 0.8934 | 0.8902 | 0.9639 | 0.6800 | 0.9966 |  |  |  |  |  |
|  | 3.0000 |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8934 |
| (2, 4, 0.5) | 3.0000 | val | 0.8934 | 0.8902 | 0.9639 | 0.6800 | 0.9966 |  |  |  | item_unbiased |  |
| (2, 3, 0.25) | 2.2500 | none | 0.8350 | 0.8270 | 0.9474 | 0.6240 | 0.9962 |  |  |  |  |  |
| (2, 3, 0.25) | 2.2500 | item_unbiased | 0.8872 | 0.8822 | 0.9517 | 0.7200 | 0.9992 |  |  |  |  |  |
|  | 2.2500 |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8872 |
| (2, 3, 0.25) | 2.2500 | val | 0.8872 | 0.8822 | 0.9517 | 0.7200 | 0.9992 |  |  |  | item_unbiased |  |
| uniform2 | 2.0000 |  | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |  |  |  |
| uniform3 | 3.0000 |  | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |  |

## L05 synth s0: rerank depth needed for recall@10 >= 0.9 / 0.95 / 0.99 per configuration (uniform, tiers, calibrated tiers)

| config | r10_L10 | r10_L20 | r10_L50 | r10_L100 | r10_L200 | r10_L400 | r10_L800 | L_for_0.9 | L_for_0.95 | L_for_0.99 | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform2 | 0.8056 | 0.9268 | 0.9800 | 0.9930 | 0.9972 | 0.9988 | 0.9992 | 20 | 50 | 100 |  |  |  |  |  |  |
| tiers | 0.8270 | 0.9386 | 0.9886 | 0.9962 | 0.9986 | 0.9994 | 1.0000 | 20 | 50 | 100 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| tiers_cal | 0.8822 | 0.9876 | 0.9976 | 0.9992 | 0.9998 | 1.0000 | 1.0000 | 20 | 20 | 50 |  |  |  |  |  |  |
| uniform1 | 0.7540 | 0.8990 | 0.9756 | 0.9914 | 0.9970 | 0.9988 | 0.9998 | 50 | 50 | 100 |  |  |  |  |  |  |

## L06 synth s0: low-tier score offset c x (tier noise x |q|) before the score merge, c chosen on Q_val after rerank (L = 100 / 200)

| L | c | rerank_val | r10_rerank100 | r100_in_list100 | summary | r10_rerank200 | r100_in_list200 |
|---|---|---|---|---|---|---|---|
| 100 | -1.0000 | 1.0000 | 1.0000 | 0.8456 |  |  |  |
| 100 | 0.0000 | 1.0000 | 1.0000 | 0.8455 |  |  |  |
| 100 | 0.5000 | 1.0000 | 1.0000 | 0.8454 |  |  |  |
| 100 | 1.0000 | 0.9999 | 1.0000 | 0.8449 |  |  |  |
| 100 | 2.0000 | 0.9999 | 1.0000 | 0.8305 |  |  |  |
| 100 | 4.0000 | 0.9803 | 0.9784 | 0.5675 |  |  |  |
| 100 | 0.0000 |  | 1.0000 | 0.8455 | val_choice |  |  |
| 200 | -1.0000 | 1.0000 |  |  |  | 1.0000 | 0.9880 |
| 200 | 0.0000 | 1.0000 |  |  |  | 1.0000 | 0.9880 |
| 200 | 0.5000 | 1.0000 |  |  |  | 1.0000 | 0.9879 |
| 200 | 1.0000 | 1.0000 |  |  |  | 1.0000 | 0.9873 |
| 200 | 2.0000 | 1.0000 |  |  |  | 1.0000 | 0.9768 |
| 200 | 4.0000 | 0.9902 |  |  |  | 0.9896 | 0.7212 |
| 200 | 0.0000 |  |  |  | val_choice | 1.0000 | 0.9880 |

## L07 synth s0: recall@100 of the candidate list (L = 100 / 1000) under tiers vs uniform: is the loss confined to the rerank boundary?

| config | L | r100_in_list | r10_in_list | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|
| uniform2 | 100 | 0.9237 | 0.9930 |  |  |  |  |  |  |
| uniform2 | 1000 | 0.9995 | 0.9996 |  |  |  |  |  |  |
| tiers | 100 | 0.9477 | 0.9962 |  |  |  |  |  |  |
| tiers | 1000 | 0.9997 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| tiers_cal | 100 | 0.9519 | 0.9992 |  |  |  |  |  |  |
| tiers_cal | 1000 | 0.9999 | 1.0000 |  |  |  |  |  |  |

## L08 synth s0: where do missed neighbours live: share of missed true top-10 (after rerank100) in the low tier vs its population share

| cal | missed_total | missed_in_low_tier | low_tier_share_missed | low_tier_share_true_top10 | low_tier_share_items | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 0 | 0.0000 | 0.0000 | 0.5000 |  |  |  |  |  |  |
| item_unbiased | 0 | 0 | 0.0000 | 0.0000 | 0.5000 |  |  |  |  |  |  |
|  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| val | 0 | 0 | 0.0000 | 0.0000 | 0.5000 |  |  |  |  |  |  |

## L09 synth s0: merge rule under a 3-tier plan 1/2/4 (5% / 85% / 10%): plain score vs calibrated vs z-score, after rerank 100

constant: avgbits=1.9500, r10_rerank100=1.0000
| cal | rule | r100_in_list100 |
|---|---|---|
| none | score | 0.8586 |
| none | z | 0.4471 |
| item_unbiased | score | 0.8341 |
| item_unbiased | z | 0.4476 |
| item_ls | score | 0.8623 |
| item_ls | z | 0.4481 |
| tier_unbiased | score | 0.8300 |
| tier_unbiased | z | 0.4471 |

## L10 synth s0: k-dependence of the tier effect: recall@1 / @10 / @50 / @100 (codes only and after rerank 200), tiers_cal vs uniform

| config | r1 | r10 | r50 | r100 | r1_rerank200 | r10_rerank200 | r50_rerank200 | r100_rerank200 | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform2 | 0.5840 | 0.8056 | 0.9069 | 0.9237 | 1.0000 | 0.9972 | 0.9957 | 0.9930 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| tiers_cal | 0.7200 | 0.8822 | 0.9413 | 0.9519 | 1.0000 | 0.9998 | 0.9992 | 0.9982 |  |  |  |  |  |  |
| tiers | 0.6240 | 0.8270 | 0.9294 | 0.9477 | 1.0000 | 0.9986 | 0.9974 | 0.9950 |  |  |  |  |  |  |

## M01 synth s0: random 1/3 tiers (no propensity): does calibration alone close the gap to uniform 2-bit? (isolates calibration)

| base | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iso_identity | random1/3@0.5 | none | 0.6041 | 0.6042 | 0.6062 | 0.5520 | 0.8762 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | tier_ls | 0.6043 | 0.6042 | 0.6067 | 0.5520 | 0.8764 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | tier_unbiased | 0.4998 | 0.4952 | 0.6129 | 0.3780 | 0.9626 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | item_unbiased | 0.4956 | 0.4948 | 0.6133 | 0.3840 | 0.9634 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | item_ls | 0.6063 | 0.6062 | 0.6085 | 0.5620 | 0.8770 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | affine | 0.6468 | 0.6432 | 0.6729 | 0.5580 | 0.9280 |  |  |  |  |  |
| iso_identity |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | affine | 0.6468 |
| iso_identity | random1/3@0.5 | val | 0.6468 | 0.6432 | 0.6729 | 0.5580 | 0.9280 |  |  |  | affine |  |
| iso_identity |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.0000 | affine | 0.6468 |
| iso_identity | random1/3@0.5 | val0 | 0.6468 | 0.6432 | 0.6729 | 0.5580 | 0.9280 |  |  |  | affine |  |
| iso_identity | uniform2 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  |  |  |
| iso_identity | uniform1 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |  |  |  |  |
| rand | random1/3@0.5 | none | 0.3925 | 0.3940 | 0.4572 | 0.2000 | 0.5956 |  |  |  |  |  |
| rand | random1/3@0.5 | tier_ls | 0.3923 | 0.3942 | 0.4552 | 0.2000 | 0.5892 |  |  |  |  |  |
| rand | random1/3@0.5 | tier_unbiased | 0.3403 | 0.3406 | 0.4284 | 0.1640 | 0.6816 |  |  |  |  |  |
| rand | random1/3@0.5 | item_unbiased | 0.5100 | 0.5014 | 0.6176 | 0.2940 | 0.9608 |  |  |  |  |  |
| rand | random1/3@0.5 | item_ls | 0.5701 | 0.5726 | 0.6187 | 0.4220 | 0.8954 |  |  |  |  |  |
| rand | random1/3@0.5 | affine | 0.3921 | 0.3940 | 0.4614 | 0.2000 | 0.6110 |  |  |  |  |  |
| rand |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.5701 |
| rand | random1/3@0.5 | val | 0.5701 | 0.5726 | 0.6187 | 0.4220 | 0.8954 |  |  |  | item_ls |  |
| rand |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.0000 | none | 0.3925 |
| rand | random1/3@0.5 | val0 | 0.3925 | 0.3940 | 0.4572 | 0.2000 | 0.5956 |  |  |  | none |  |
| rand | uniform2 | none | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |  |  |  |  |  |
| rand | uniform1 | none | 0.0585 | 0.0570 | 0.1722 | 0.0140 | 0.2916 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | none | 0.7973 | 0.7964 | 0.9117 | 0.5860 | 0.9938 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | tier_ls | 0.7974 | 0.7968 | 0.9115 | 0.5880 | 0.9940 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | tier_unbiased | 0.7982 | 0.7948 | 0.9127 | 0.5860 | 0.9938 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | item_unbiased | 0.8539 | 0.8496 | 0.9174 | 0.7200 | 0.9980 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | item_ls | 0.8515 | 0.8462 | 0.9168 | 0.7100 | 0.9976 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | affine | 0.7996 | 0.7954 | 0.9118 | 0.5860 | 0.9940 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8539 |
| joint_qaware | random1/3@0.5 | val | 0.8539 | 0.8496 | 0.9174 | 0.7200 | 0.9980 |  |  |  | item_unbiased |  |
| joint_qaware |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.0000 | affine | 0.7996 |
| joint_qaware | random1/3@0.5 | val0 | 0.7996 | 0.7954 | 0.9118 | 0.5860 | 0.9940 |  |  |  | affine |  |
| joint_qaware | uniform2 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |  |  |  |
| joint_qaware | uniform1 | none | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |  |  |  |  |  |

## M02 synth s0: diagnosis: per-tier score shrinkage (slope / bias of estimated vs exact score on top-100 pairs) per level and kappa

| base | kappa | bits | slope_est_vs_true | intercept | mean_bias | rmse |
|---|---|---|---|---|---|---|
| iso_identity | 1.0000 | 1 | 0.6487 | -0.0516 | -0.5915 | 0.6949 |
| iso_identity | 1.0000 | 2 | 0.8846 | -0.0158 | -0.1931 | 0.2774 |
| iso_identity | 1.0000 | 3 | 0.9610 | -0.0017 | -0.0616 | 0.1252 |
| iso_identity | 1.0000 | 4 | 0.9885 | -0.0029 | -0.0206 | 0.0645 |
| iso_identity | 2.0000 | 1 | 1.2975 | -0.0102 | 0.4469 | 0.7003 |
| iso_identity | 2.0000 | 2 | 1.0274 | -0.0200 | 0.0221 | 0.3035 |
| iso_identity | 2.0000 | 3 | 1.0041 | -0.0044 | 0.0019 | 0.1825 |
| iso_identity | 2.0000 | 4 | 0.9997 | -0.0013 | -0.0017 | 0.1055 |
| rand | 1.0000 | 1 | 0.3326 | 0.0540 | -0.9717 | 1.1132 |
| rand | 1.0000 | 2 | 0.5809 | 0.1034 | -0.5407 | 0.6630 |
| rand | 1.0000 | 3 | 0.7389 | 0.0964 | -0.3048 | 0.4110 |
| rand | 1.0000 | 4 | 0.8356 | 0.0773 | -0.1754 | 0.2664 |
| rand | 2.0000 | 1 | 0.6653 | 0.2010 | -0.3133 | 0.5471 |
| rand | 2.0000 | 2 | 0.9324 | 0.0349 | -0.0690 | 0.2234 |
| rand | 2.0000 | 3 | 0.9766 | 0.0178 | -0.0182 | 0.1199 |
| rand | 2.0000 | 4 | 0.9971 | 0.0018 | -0.0026 | 0.0640 |
| joint_qaware | 1.0000 | 1 | 0.9710 | -0.0092 | -0.0537 | 0.1315 |
| joint_qaware | 1.0000 | 2 | 0.9634 | 0.0199 | -0.0363 | 0.1147 |
| joint_qaware | 1.0000 | 3 | 0.9628 | 0.0275 | -0.0297 | 0.1024 |
| joint_qaware | 1.0000 | 4 | 0.9638 | 0.0294 | -0.0262 | 0.0992 |
| joint_qaware | 2.0000 | 1 | 1.0027 | -0.0119 | -0.0078 | 0.0673 |
| joint_qaware | 2.0000 | 2 | 1.0003 | -0.0020 | -0.0017 | 0.0401 |
| joint_qaware | 2.0000 | 3 | 1.0000 | -0.0004 | -0.0004 | 0.0251 |
| joint_qaware | 2.0000 | 4 | 0.9999 | -0.0001 | -0.0003 | 0.0161 |

## M03 synth s0: calibrated BTQ (empirical propensity) vs uncalibrated vs uniform, plans 1/2 1/3 1/4 2/3 2/4

| base | plan | avgbits | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | cands | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iso_identity | 1/2@0.500 | 1.5000 | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |  |  |  |
| iso_identity | 1/2@0.500 | 1.5000 | tier_ls | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |  |  |  |
| iso_identity | 1/2@0.500 | 1.5000 | tier_unbiased | 0.6507 | 0.6520 | 0.7177 | 0.5000 | 0.9924 |  |  |  |  |
| iso_identity | 1/2@0.500 | 1.5000 | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |  |  |  |
| iso_identity | 1/2@0.500 | 1.5000 | item_ls | 0.6560 | 0.6572 | 0.7285 | 0.5440 | 0.9934 |  |  |  |  |
| iso_identity | 1/2@0.500 | 1.5000 | affine | 0.6509 | 0.6528 | 0.7235 | 0.5000 | 0.9930 |  |  |  |  |
| iso_identity |  | 1.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.6579 |
| iso_identity | 1/2@0.500 | 1.5000 | val | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |  | item_unbiased |  |
| iso_identity |  | 1.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.6509 |
| iso_identity | 1/2@0.500 | 1.5000 | val0 | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |  | none |  |
| iso_identity | 1/3@0.500 | 2.0000 | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | 1/3@0.500 | 2.0000 | tier_ls | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | 1/3@0.500 | 2.0000 | tier_unbiased | 0.7961 | 0.7880 | 0.8347 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | 1/3@0.500 | 2.0000 | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |  |  |  |
| iso_identity | 1/3@0.500 | 2.0000 | item_ls | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |  |  |
| iso_identity | 1/3@0.500 | 2.0000 | affine | 0.7967 | 0.7888 | 0.8454 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity |  | 2.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8027 |
| iso_identity | 1/3@0.500 | 2.0000 | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  | item_ls |  |
| iso_identity |  | 2.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.7967 |
| iso_identity | 1/3@0.500 | 2.0000 | val0 | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  | none |  |
| iso_identity | 1/4@0.333 | 2.0000 | none | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |  |  |  |
| iso_identity | 1/4@0.333 | 2.0000 | tier_ls | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |  |  |  |
| iso_identity | 1/4@0.333 | 2.0000 | tier_unbiased | 0.8721 | 0.8700 | 0.8728 | 0.8360 | 1.0000 |  |  |  |  |
| iso_identity | 1/4@0.333 | 2.0000 | item_unbiased | 0.8760 | 0.8716 | 0.8740 | 0.8560 | 1.0000 |  |  |  |  |
| iso_identity | 1/4@0.333 | 2.0000 | item_ls | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 |  |  |  |  |
| iso_identity | 1/4@0.333 | 2.0000 | affine | 0.8773 | 0.8754 | 0.9105 | 0.8360 | 1.0000 |  |  |  |  |
| iso_identity |  | 2.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8832 |
| iso_identity | 1/4@0.333 | 2.0000 | val | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 |  |  | item_ls |  |
| iso_identity |  | 2.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.8773 |
| iso_identity | 1/4@0.333 | 2.0000 | val0 | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |  | none |  |
| iso_identity | 2/3@0.500 | 2.5000 | none | 0.7967 | 0.7888 | 0.8456 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | 2/3@0.500 | 2.5000 | tier_ls | 0.7967 | 0.7888 | 0.8456 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | 2/3@0.500 | 2.5000 | tier_unbiased | 0.7967 | 0.7888 | 0.8453 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | 2/3@0.500 | 2.5000 | item_unbiased | 0.8013 | 0.7942 | 0.8499 | 0.7120 | 1.0000 |  |  |  |  |
| iso_identity | 2/3@0.500 | 2.5000 | item_ls | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |  |  |  |  |
| iso_identity | 2/3@0.500 | 2.5000 | affine | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity |  | 2.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8027 |
| iso_identity | 2/3@0.500 | 2.5000 | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |  |  | item_ls |  |
| iso_identity |  | 2.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.7967 |
| iso_identity | 2/3@0.500 | 2.5000 | val0 | 0.7967 | 0.7888 | 0.8456 | 0.6920 | 1.0000 |  |  | none |  |
| iso_identity | 2/4@0.500 | 3.0000 | none | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |  |  |  |
| iso_identity | 2/4@0.500 | 3.0000 | tier_ls | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |  |  |  |
| iso_identity | 2/4@0.500 | 3.0000 | tier_unbiased | 0.8773 | 0.8754 | 0.9107 | 0.8360 | 1.0000 |  |  |  |  |
| iso_identity | 2/4@0.500 | 3.0000 | item_unbiased | 0.8811 | 0.8772 | 0.9138 | 0.8560 | 1.0000 |  |  |  |  |
| iso_identity | 2/4@0.500 | 3.0000 | item_ls | 0.8832 | 0.8768 | 0.9143 | 0.8520 | 1.0000 |  |  |  |  |
| iso_identity | 2/4@0.500 | 3.0000 | affine | 0.8773 | 0.8754 | 0.9111 | 0.8360 | 1.0000 |  |  |  |  |
| iso_identity |  | 3.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8832 |
| iso_identity | 2/4@0.500 | 3.0000 | val | 0.8832 | 0.8768 | 0.9143 | 0.8520 | 1.0000 |  |  | item_ls |  |
| iso_identity |  | 3.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.8773 |
| iso_identity | 2/4@0.500 | 3.0000 | val0 | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |  | none |  |
| iso_identity | 1/3@0.250 | 1.5000 | none | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | 1/3@0.250 | 1.5000 | tier_ls | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | 1/3@0.250 | 1.5000 | tier_unbiased | 0.7869 | 0.7816 | 0.7917 | 0.6880 | 0.9998 |  |  |  |  |
| iso_identity | 1/3@0.250 | 1.5000 | item_unbiased | 0.7905 | 0.7856 | 0.7931 | 0.7080 | 0.9998 |  |  |  |  |
| iso_identity | 1/3@0.250 | 1.5000 | item_ls | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 |  |  |  |  |
| iso_identity | 1/3@0.250 | 1.5000 | affine | 0.7967 | 0.7888 | 0.8440 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity |  | 1.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8027 |
| iso_identity | 1/3@0.250 | 1.5000 | val | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 |  |  | item_ls |  |
| iso_identity |  | 1.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.7967 |
| iso_identity | 1/3@0.250 | 1.5000 | val0 | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 |  |  | none |  |
| iso_identity | uniform1 | 1.0000 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |  |  |  |
| iso_identity | uniform2 | 2.0000 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  |  |
| iso_identity | uniform3 | 3.0000 | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |
| iso_identity | uniform4 | 4.0000 | none | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |  |  |  |
| joint_qaware | 1/2@0.500 | 1.5000 | none | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  |  |  |
| joint_qaware | 1/2@0.500 | 1.5000 | tier_ls | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  |  |  |
| joint_qaware | 1/2@0.500 | 1.5000 | tier_unbiased | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  |  |  |
| joint_qaware | 1/2@0.500 | 1.5000 | item_unbiased | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |  |  |  |  |
| joint_qaware | 1/2@0.500 | 1.5000 | item_ls | 0.8692 | 0.8670 | 0.9282 | 0.7180 | 0.9974 |  |  |  |  |
| joint_qaware | 1/2@0.500 | 1.5000 | affine | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  |  |  |
| joint_qaware |  | 1.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8709 |
| joint_qaware | 1/2@0.500 | 1.5000 | val | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |  |  | item_unbiased |  |
| joint_qaware |  | 1.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.8120 |
| joint_qaware | 1/2@0.500 | 1.5000 | val0 | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  | none |  |
| joint_qaware | 1/3@0.500 | 2.0000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 1/3@0.500 | 2.0000 | tier_ls | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 1/3@0.500 | 2.0000 | tier_unbiased | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 1/3@0.500 | 2.0000 | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |  |  |
| joint_qaware | 1/3@0.500 | 2.0000 | item_ls | 0.8867 | 0.8810 | 0.9519 | 0.7220 | 0.9992 |  |  |  |  |
| joint_qaware | 1/3@0.500 | 2.0000 | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware |  | 2.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8872 |
| joint_qaware | 1/3@0.500 | 2.0000 | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  | item_unbiased |  |
| joint_qaware |  | 2.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.8350 |
| joint_qaware | 1/3@0.500 | 2.0000 | val0 | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  | none |  |
| joint_qaware | 1/4@0.333 | 2.0000 | none | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |  |  |  |
| joint_qaware | 1/4@0.333 | 2.0000 | tier_ls | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |  |  |  |
| joint_qaware | 1/4@0.333 | 2.0000 | tier_unbiased | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |  |  |  |
| joint_qaware | 1/4@0.333 | 2.0000 | item_unbiased | 0.8934 | 0.8902 | 0.9633 | 0.6800 | 0.9966 |  |  |  |  |
| joint_qaware | 1/4@0.333 | 2.0000 | item_ls | 0.8920 | 0.8888 | 0.9633 | 0.6860 | 0.9964 |  |  |  |  |
| joint_qaware | 1/4@0.333 | 2.0000 | affine | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |  |  |  |
| joint_qaware |  | 2.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8934 |
| joint_qaware | 1/4@0.333 | 2.0000 | val | 0.8934 | 0.8902 | 0.9633 | 0.6800 | 0.9966 |  |  | item_unbiased |  |
| joint_qaware |  | 2.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.8428 |
| joint_qaware | 1/4@0.333 | 2.0000 | val0 | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |  | none |  |
| joint_qaware | 2/3@0.500 | 2.5000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 2/3@0.500 | 2.5000 | tier_ls | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 2/3@0.500 | 2.5000 | tier_unbiased | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 2/3@0.500 | 2.5000 | item_unbiased | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 |  |  |  |  |
| joint_qaware | 2/3@0.500 | 2.5000 | item_ls | 0.8867 | 0.8810 | 0.9519 | 0.7220 | 0.9992 |  |  |  |  |
| joint_qaware | 2/3@0.500 | 2.5000 | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware |  | 2.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8872 |
| joint_qaware | 2/3@0.500 | 2.5000 | val | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 |  |  | item_unbiased |  |
| joint_qaware |  | 2.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.8350 |
| joint_qaware | 2/3@0.500 | 2.5000 | val0 | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  | none |  |
| joint_qaware | 2/4@0.500 | 3.0000 | none | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |  |  |  |
| joint_qaware | 2/4@0.500 | 3.0000 | tier_ls | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |  |  |  |
| joint_qaware | 2/4@0.500 | 3.0000 | tier_unbiased | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |  |  |  |
| joint_qaware | 2/4@0.500 | 3.0000 | item_unbiased | 0.8934 | 0.8902 | 0.9639 | 0.6800 | 0.9966 |  |  |  |  |
| joint_qaware | 2/4@0.500 | 3.0000 | item_ls | 0.8920 | 0.8888 | 0.9638 | 0.6860 | 0.9964 |  |  |  |  |
| joint_qaware | 2/4@0.500 | 3.0000 | affine | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |  |  |  |
| joint_qaware |  | 3.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8934 |
| joint_qaware | 2/4@0.500 | 3.0000 | val | 0.8934 | 0.8902 | 0.9639 | 0.6800 | 0.9966 |  |  | item_unbiased |  |
| joint_qaware |  | 3.0000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.8428 |
| joint_qaware | 2/4@0.500 | 3.0000 | val0 | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |  | none |  |
| joint_qaware | 1/3@0.250 | 1.5000 | none | 0.8350 | 0.8270 | 0.9466 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 1/3@0.250 | 1.5000 | tier_ls | 0.8350 | 0.8270 | 0.9465 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 1/3@0.250 | 1.5000 | tier_unbiased | 0.8350 | 0.8270 | 0.9467 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | 1/3@0.250 | 1.5000 | item_unbiased | 0.8872 | 0.8822 | 0.9508 | 0.7200 | 0.9992 |  |  |  |  |
| joint_qaware | 1/3@0.250 | 1.5000 | item_ls | 0.8867 | 0.8810 | 0.9507 | 0.7220 | 0.9992 |  |  |  |  |
| joint_qaware | 1/3@0.250 | 1.5000 | affine | 0.8350 | 0.8270 | 0.9467 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware |  | 1.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.8872 |
| joint_qaware | 1/3@0.250 | 1.5000 | val | 0.8872 | 0.8822 | 0.9508 | 0.7200 | 0.9992 |  |  | item_unbiased |  |
| joint_qaware |  | 1.5000 |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | none | 0.8350 |
| joint_qaware | 1/3@0.250 | 1.5000 | val0 | 0.8350 | 0.8270 | 0.9466 | 0.6240 | 0.9962 |  |  | none |  |
| joint_qaware | uniform1 | 1.0000 | none | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |  |  |  |  |
| joint_qaware | uniform2 | 2.0000 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |  |  |
| joint_qaware | uniform3 | 3.0000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |
| joint_qaware | uniform4 | 4.0000 | none | 0.8428 | 0.8370 | 0.9614 | 0.5620 | 0.9928 |  |  |  |  |

## M04 synth s0: optimistic merge for candidate generation: score + beta * tier noise (UCB) -> recall@100 / rerank

constant: noise={1: 0.1100867887735024, 3: 0.03537466945152559}
| cal | beta | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| none | 0.0000 | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| none | 0.5000 | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| none | 1.0000 | 0.7967 | 0.7888 | 0.8453 | 0.6920 | 1.0000 |
| none | 2.0000 | 0.7966 | 0.7888 | 0.8431 | 0.6920 | 1.0000 |
| none | 4.0000 | 0.7932 | 0.7862 | 0.7776 | 0.6900 | 0.9990 |
| item_unbiased | 0.0000 | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |
| item_unbiased | 0.5000 | 0.7996 | 0.7930 | 0.8291 | 0.7100 | 1.0000 |
| item_unbiased | 1.0000 | 0.7971 | 0.7918 | 0.8135 | 0.7100 | 1.0000 |
| item_unbiased | 2.0000 | 0.7858 | 0.7816 | 0.7505 | 0.7080 | 0.9996 |
| item_unbiased | 4.0000 | 0.6908 | 0.6908 | 0.5137 | 0.6820 | 0.9872 |

## M05 synth s0: kappa = 2 collapse: does calibration rescue BTQ with clipped codes?

| kappa | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| 1.0000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| 1.0000 | tier_ls | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| 1.0000 | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |
| 1.0000 | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| 1.5000 | none | 0.9470 | 0.9426 | 0.9599 | 0.9200 | 1.0000 |
| 1.5000 | tier_ls | 0.9470 | 0.9426 | 0.9600 | 0.9200 | 1.0000 |
| 1.5000 | item_unbiased | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |
| 1.5000 | affine | 0.9470 | 0.9426 | 0.9600 | 0.9200 | 1.0000 |
| 2.0000 | none | 0.9420 | 0.9466 | 0.9516 | 0.9400 | 1.0000 |
| 2.0000 | tier_ls | 0.9420 | 0.9466 | 0.9517 | 0.9400 | 1.0000 |
| 2.0000 | item_unbiased | 0.9419 | 0.9462 | 0.9527 | 0.9420 | 1.0000 |
| 2.0000 | affine | 0.9420 | 0.9466 | 0.9517 | 0.9400 | 1.0000 |

## M06 synth s0: kappa per tier chosen on Q_val WITH calibration (item_unbiased) vs without

| k_lo | k_hi | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | summary |
|---|---|---|---|---|---|---|---|---|
| 1.0000 | 1.0000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| 1.0000 | 1.0000 | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |
| 1.0000 | 1.2500 | none | 0.9350 | 0.9328 | 0.9607 | 0.8640 | 0.9996 |  |
| 1.0000 | 1.2500 | item_unbiased | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 |  |
| 1.5000 | 1.0000 | none | 0.8350 | 0.8270 | 0.9476 | 0.6240 | 0.9962 |  |
| 1.5000 | 1.0000 | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |
| 1.5000 | 1.2500 | none | 0.9350 | 0.9328 | 0.9606 | 0.8640 | 0.9996 |  |
| 1.5000 | 1.2500 | item_unbiased | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 |  |
| 2.0000 | 1.0000 | none | 0.8350 | 0.8270 | 0.9476 | 0.6240 | 0.9962 |  |
| 2.0000 | 1.0000 | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |
| 2.0000 | 1.2500 | none | 0.9350 | 0.9328 | 0.9605 | 0.8640 | 0.9996 |  |
| 2.0000 | 1.2500 | item_unbiased | 0.9384 | 0.9358 | 0.9614 | 0.8840 | 1.0000 |  |
| 1.0000 | 1.2500 | none |  | 0.9328 |  |  | 0.9996 | val_choice |
| 1.0000 | 1.2500 | item_unbiased |  | 0.9358 |  |  | 1.0000 | val_choice |

## M07 synth s0: calibrated BTQ + exact rerank: does calibration also repair the rerank loss of tiers?

| plan | cal | r10_rerank400 | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| (1, 3, 0.5) | none | 0.9994 | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| (1, 3, 0.5) | tier_unbiased | 0.9994 | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| (1, 3, 0.5) | item_unbiased | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |
| (1, 3, 0.5) | affine | 0.9994 | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| (1, 2, 0.5) | none | 0.9988 | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |
| (1, 2, 0.5) | tier_unbiased | 0.9988 | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |
| (1, 2, 0.5) | item_unbiased | 0.9998 | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |
| (1, 2, 0.5) | affine | 0.9988 | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |
| (2, 3, 0.5) | none | 0.9994 | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| (2, 3, 0.5) | tier_unbiased | 0.9994 | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| (2, 3, 0.5) | item_unbiased | 1.0000 | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 |
| (2, 3, 0.5) | affine | 0.9994 | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |

## M08 synth s0: affine calibration from few calibration queries (50 / 200 / 1000 / 5000): sample efficiency

constant: r10_val=0.7967, r10=0.7888, r1=0.6920, r10_rerank100=1.0000
| nq | coef | r100 |
|---|---|---|
| 50 | {1: (1.3034443725108547, -0.0977027074825394), 3: (1.0299999287685135, -0.015417653522556)} | 0.8454 |
| 200 | {1: (1.2736811789007165, -0.08556810982379831), 3: (1.0323512780729183, -0.02048517733778005)} | 0.8454 |
| 1000 | {1: (1.2832798202519746, -0.08985499371412217), 3: (1.0312275998714457, -0.019191260718631517)} | 0.8454 |
| 5000 | {1: (1.278906354196013, -0.08688972102837512), 3: (1.0306657199868445, -0.018278664029337286)} | 0.8454 |
| 0 |  | 0.8455 |

## M09 synth s0: calibrated mixed precision without propensity: random / norm-ranked tiers at 1.5 and 2 bits vs uniform

| avg | score | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| 1.5000 | random | none | 0.7766 | 0.7698 | 0.8992 | 0.5520 | 0.9918 |
| 1.5000 | random | item_unbiased | 0.8447 | 0.8434 | 0.9053 | 0.6820 | 0.9976 |
| 1.5000 | norm | none | 0.8121 | 0.8056 | 0.9235 | 0.5840 | 0.9932 |
| 1.5000 | norm | item_unbiased | 0.8710 | 0.8716 | 0.9282 | 0.7340 | 0.9978 |
| 1.5000 | emp | none | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |
| 1.5000 | emp | item_unbiased | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |
| 2.0000 | random | none | 0.7973 | 0.7964 | 0.9117 | 0.5860 | 0.9938 |
| 2.0000 | random | item_unbiased | 0.8539 | 0.8496 | 0.9174 | 0.7200 | 0.9980 |
| 2.0000 | norm | none | 0.8350 | 0.8270 | 0.9472 | 0.6240 | 0.9962 |
| 2.0000 | norm | item_unbiased | 0.8872 | 0.8822 | 0.9513 | 0.7200 | 0.9992 |
| 2.0000 | emp | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| 2.0000 | emp | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |

## M10 synth s0: per-vector unbiased factor for UNIFORM codes (no tiers) across bases: the calibration gain without mixing

| base | B | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|
| iso_identity | 1 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |
| iso_identity | 1 | item_unbiased | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| iso_identity | 1 | item_ls | 0.4333 | 0.4196 | 0.5162 | 0.2560 | 0.8744 |
| iso_identity | 2 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |
| iso_identity | 2 | item_unbiased | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |
| iso_identity | 2 | item_ls | 0.6560 | 0.6572 | 0.7285 | 0.5440 | 0.9934 |
| iso_identity | 3 | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |
| iso_identity | 3 | item_unbiased | 0.8013 | 0.7942 | 0.8502 | 0.7120 | 1.0000 |
| iso_identity | 3 | item_ls | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |
| rand | 1 | none | 0.0585 | 0.0570 | 0.1722 | 0.0140 | 0.2916 |
| rand | 1 | item_unbiased | 0.4458 | 0.4348 | 0.5301 | 0.2740 | 0.8896 |
| rand | 1 | item_ls | 0.4536 | 0.4462 | 0.5366 | 0.2700 | 0.8946 |
| rand | 2 | none | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |
| rand | 2 | item_unbiased | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 |
| rand | 2 | item_ls | 0.6118 | 0.6072 | 0.7146 | 0.4180 | 0.9798 |
| rand | 3 | none | 0.5387 | 0.5320 | 0.7220 | 0.2700 | 0.9306 |
| rand | 3 | item_unbiased | 0.7254 | 0.7152 | 0.8232 | 0.5320 | 0.9960 |
| rand | 3 | item_ls | 0.7180 | 0.7082 | 0.8210 | 0.5020 | 0.9940 |
| joint_qaware | 1 | none | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |
| joint_qaware | 1 | item_unbiased | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |
| joint_qaware | 1 | item_ls | 0.8293 | 0.8248 | 0.8838 | 0.7260 | 0.9962 |
| joint_qaware | 2 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |
| joint_qaware | 2 | item_unbiased | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |
| joint_qaware | 2 | item_ls | 0.8692 | 0.8670 | 0.9283 | 0.7180 | 0.9974 |
| joint_qaware | 3 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |
| joint_qaware | 3 | item_unbiased | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 |
| joint_qaware | 3 | item_ls | 0.8867 | 0.8810 | 0.9519 | 0.7220 | 0.9992 |
| pca_qaware | 1 | none | 0.5411 | 0.5318 | 0.6892 | 0.3460 | 0.9562 |
| pca_qaware | 1 | item_unbiased | 0.5499 | 0.5534 | 0.6870 | 0.4020 | 0.9888 |
| pca_qaware | 1 | item_ls | 0.6230 | 0.6218 | 0.7175 | 0.5460 | 0.9874 |
| pca_qaware | 2 | none | 0.6951 | 0.6898 | 0.8084 | 0.4920 | 0.9868 |
| pca_qaware | 2 | item_unbiased | 0.7127 | 0.7158 | 0.8048 | 0.5400 | 0.9972 |
| pca_qaware | 2 | item_ls | 0.7445 | 0.7504 | 0.8193 | 0.6120 | 0.9952 |
| pca_qaware | 3 | none | 0.7707 | 0.7598 | 0.8734 | 0.5420 | 0.9936 |
| pca_qaware | 3 | item_unbiased | 0.7945 | 0.7932 | 0.8748 | 0.6820 | 0.9998 |
| pca_qaware | 3 | item_ls | 0.8152 | 0.8182 | 0.8827 | 0.7220 | 0.9996 |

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
| rand | 2 | 20 | 0.6778 | 0.4662 |  |  |  |
| rand | 2 | 50 | 0.7669 | 0.6492 |  |  |  |
| rand | 2 | 100 | 0.8237 | 0.7802 |  |  |  |
| rand | 3 | 20 | 0.7713 | 0.6902 |  |  |  |
| rand | 3 | 50 | 0.8797 | 0.8592 |  |  |  |
| rand | 3 | 100 | 0.9312 | 0.9306 |  |  |  |
| pca_qaware | 2 | 20 | 0.8767 | 0.8632 |  |  |  |
| pca_qaware | 2 | 50 | 0.9662 | 0.9624 |  |  |  |
| pca_qaware | 2 | 100 | 0.9884 | 0.9868 |  |  |  |
| pca_qaware | 3 | 20 | 0.9186 | 0.9086 |  |  |  |
| pca_qaware | 3 | 50 | 0.9870 | 0.9798 |  |  |  |
| pca_qaware | 3 | 100 | 0.9974 | 0.9936 |  |  |  |
| joint_qaware | 2 | 20 | 0.9407 | 0.9266 |  |  |  |
| joint_qaware | 2 | 50 | 0.9910 | 0.9798 |  |  |  |
| joint_qaware | 2 | 100 | 0.9980 | 0.9930 |  |  |  |
| joint_qaware | 3 | 20 | 0.9556 | 0.9388 |  |  |  |
| joint_qaware | 3 | 50 | 0.9950 | 0.9886 |  |  |  |
| joint_qaware | 3 | 100 | 0.9990 | 0.9962 |  |  |  |
| iso_identity | 2 | 20 | 0.8587 | 0.8524 |  |  |  |
| iso_identity | 2 | 50 | 0.9569 | 0.9724 |  |  |  |
| iso_identity | 2 | 100 | 0.9852 | 0.9928 |  |  |  |
| iso_identity | 3 | 20 | 0.9472 | 0.9598 |  |  |  |
| iso_identity | 3 | 50 | 0.9955 | 0.9970 |  |  |  |
| iso_identity | 3 | 100 | 0.9995 | 1.0000 |  |  |  |
|  |  |  |  |  | 1 | 0.9791 | 0.0256 |

## N06 synth s0: leave-method-out: z = sigma_b / gap -> recall curve fitted on 3 methods predicts the 4th (isotonic fit)

| held_out | n_cfg | mae | max_err |
|---|---|---|---|
| iso_identity | 2 | 0.0173 | 0.0203 |
| joint_qaware | 8 | 0.0516 | 0.0858 |
| pca_qaware | 8 | 0.0083 | 0.0138 |
| rand | 8 | 0.1151 | 0.3154 |

## N07 synth s0: hard-query detection without labels: AUROC for recall@10 < 0.7 from GT-free sigma/gap vs code-score gap vs query norm

| method | B | hard_frac | auroc_sigma_over_gap | auroc_neg_code_gap | auroc_formula | auroc_qnorm |
|---|---|---|---|---|---|---|
| joint_qaware | 1 | 0.1880 | 0.6517 | 0.6463 | 0.7075 | 0.4309 |
| iso_identity | 2 | 0.4800 | 0.6977 | 0.7185 | 0.7376 | 0.3450 |
| rand | 2 | 0.9880 | 0.5351 | 0.5334 | 0.7868 | 0.4521 |

## N08 synth s0: per-query adaptive rerank depth from the GT-free formula (smallest L with predicted recall >= t) vs fixed L, same mean L

| target | mean_L | r10_adaptive | r10_fixed_same_mean_L | cvar10_adaptive | cvar10_fixed |
|---|---|---|---|---|---|
| 0.9000 | 17.5600 | 0.8718 | 0.8856 | 0.6740 | 0.6820 |
| 0.9500 | 20.5800 | 0.9028 | 0.9046 | 0.7280 | 0.7200 |
| 0.9800 | 23.0700 | 0.9154 | 0.9190 | 0.7520 | 0.7380 |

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

## P01 synth s0: error-aware tiers: score = propensity x (1-bit error - 3-bit error) vs propensity alone vs error alone

| score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| propensity | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| propensity | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  |
| err_gain | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8441 | 0.6920 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| err_gain | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8495 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  |
| prop_x_gain | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| prop_x_gain | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  |
| prop_x_sqrtgain | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| prop_x_sqrtgain | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  |
| propensity | (1, 3, 0.5) | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| propensity | (1, 3, 0.5) | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |  |  | item_unbiased |  |
| err_gain | (1, 3, 0.5) | none | 0.8365 | 0.8310 | 0.9457 | 0.6460 | 0.9982 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9089 |
| err_gain | (1, 3, 0.5) | val | 0.9089 | 0.9034 | 0.9501 | 0.8220 | 1.0000 |  |  |  |  | item_unbiased |  |
| prop_x_gain | (1, 3, 0.5) | none | 0.8388 | 0.8358 | 0.9494 | 0.6440 | 0.9982 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9089 |
| prop_x_gain | (1, 3, 0.5) | val | 0.9089 | 0.9042 | 0.9542 | 0.8220 | 1.0000 |  |  |  |  | item_unbiased |  |
| prop_x_sqrtgain | (1, 3, 0.5) | none | 0.7928 | 0.7912 | 0.9116 | 0.5460 | 0.9946 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8587 |
| prop_x_sqrtgain | (1, 3, 0.5) | val | 0.8587 | 0.8596 | 0.9180 | 0.7460 | 0.9982 |  |  |  |  | item_unbiased |  |

## P02 synth s0: boundary-aware propensity: counts at ranks 5..50 (near the cut) vs top-100 counts vs top-10 counts

constant: cal_chosen=item_ls
| diag | base | cands | avgbits | val_r10 | score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  | top100 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8026 |  |  |  |  |  |  |  |  |
|  |  |  |  |  | top10 | (1, 3, 0.5) | val | 0.8026 | 0.7952 | 0.8398 | 0.7180 | 0.9996 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  | ranks5_50 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8503 | 0.7180 | 1.0000 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  | ranks5_50_plus_top10 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8504 | 0.7180 | 1.0000 |

## P03 synth s0: four levels 1/2/3/4 by greedy marginal value (propensity x error reduction per bit) at 2 bits average vs two tiers

constant: avgbits=2.0000
| diag | base | cands | cal_chosen | val_r10 | variant | share | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8832 |  |  |  |  |  |  |  |  |
|  |  |  | item_ls |  | greedy_1234 | [11811, 1575, 1417, 5197] | val | 0.8832 | 0.8768 | 0.9135 | 0.8520 | 1.0000 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  | item_ls |  | (1, 3, 0.5) |  | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.6581 |  |  |  |  |  |  |  |  |
|  |  |  | item_unbiased |  | (1, 2, 1.0) |  | val | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |

## P04 synth s0: graph-smoothed propensity: counts of items near the tier cut (30-70% quantile, 30k-query log) mixed with their item 10-NN mean

| band_frac | smoothed_items | diag | base | cands | avgbits | cal_chosen | val_r10 | score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.4000 | 8000 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8024 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | item_ls |  | smoothed_a0.25 | (1, 3, 0.5) | val | 0.8024 | 0.7944 | 0.8315 | 0.7180 | 0.9980 |
|  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8019 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | item_ls |  | smoothed_a0.5 | (1, 3, 0.5) | val | 0.8019 | 0.7942 | 0.8296 | 0.7180 | 0.9978 |
|  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8018 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | item_ls |  | smoothed_a1.0 | (1, 3, 0.5) | val | 0.8018 | 0.7942 | 0.8293 | 0.7180 | 0.9978 |
|  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | item_ls |  | raw_30k | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |
|  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | item_ls |  | raw_90k | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |

## P05 synth s0: cold start: 20% of items 'inserted later' (excluded from propensity), scored by their item-kNN neighbours vs by zero

| diag | base | cands | avgbits | cal_chosen | val_r10 | score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | new_share_of_test_top10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | affine | 0.7402 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | affine |  | new_zero | (1, 3, 0.5) | val | 0.7402 | 0.7348 | 0.7836 | 0.6520 | 0.9732 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | new_knn | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | full_oracle_log | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.1598 |

## P06 synth s0: fraction sweep at 2 bits average (lo/hi, f): (1,3,.5) (1,4,.33) (1,5,.25) (1,6,.2) (0,4,.5)* with calibration

| plan | cal | avgbits | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | base | cands | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (1, 3, 0.5) | none | 2.0000 | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8027 |
| (1, 3, 0.5) | val | 2.0000 | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |  | item_ls |  |
| (1, 4, 0.3333333333333333) | none | 2.0000 | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8832 |
| (1, 4, 0.3333333333333333) | val | 2.0000 | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 |  |  |  | item_ls |  |
| (1, 5, 0.25) | none | 2.0000 | 0.9300 | 0.9300 | 0.9481 | 0.9080 | 1.0000 |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.9328 |
| (1, 5, 0.25) | val | 2.0000 | 0.9328 | 0.9320 | 0.9500 | 0.9160 | 1.0000 |  |  |  | item_ls |  |
| (1, 6, 0.2) | none | 2.0000 | 0.9575 | 0.9562 | 0.9664 | 0.9460 | 1.0000 |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.9609 |
| (1, 6, 0.2) | val | 2.0000 | 0.9609 | 0.9600 | 0.9676 | 0.9460 | 1.0000 |  |  |  | item_ls |  |
| uniform2 | none | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  |  |  |

## P07 synth s0: hybrid basis per tier: high tier joint_qaware, low tier iso 1-bit (different encoders), calibrated merge

| lo | hi | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iso | joint | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso/joint | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8867 |
| iso | joint | val | 0.8867 | 0.8810 | 0.9518 | 0.7220 | 0.9992 |  |  |  |  | item_ls |  |
| iso | joint | affine | 0.8350 | 0.8270 | 0.9475 | 0.6240 | 0.9962 |  |  |  |  |  |  |
| joint | iso | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | joint/iso | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| joint | iso | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  |
| joint | iso | affine | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |  |
| joint | joint | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | joint/joint | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| joint | joint | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |  |  | item_unbiased |  |
| joint | joint | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |  |  |
| iso | iso | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso/iso | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| iso | iso | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  |
| iso | iso | affine | 0.7967 | 0.7888 | 0.8454 | 0.6920 | 1.0000 |  |  |  |  |  |  |

## P08 synth s0: low budgets with calibration: 1.25 / 1.5 bits via (1,2,f) and (1,3,f) vs uniform 1 and joint 1-bit

| diag | base | cands | avgbits | cal_chosen | val_r10 | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.2500 | item_ls | 0.6560 |  |  |  |  |  |  |  |
|  | iso_identity |  | 1.2500 | item_ls |  | (1, 2, 0.25) | val | 0.6560 | 0.6572 | 0.7288 | 0.5440 | 0.9934 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_unbiased | 0.6579 |  |  |  |  |  |  |  |
|  | iso_identity |  | 1.5000 | item_unbiased |  | (1, 2, 0.5) | val | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.2500 | item_ls | 0.8026 |  |  |  |  |  |  |  |
|  | iso_identity |  | 1.2500 | item_ls |  | (1, 3, 0.125) | val | 0.8026 | 0.7946 | 0.8380 | 0.7180 | 0.9986 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_ls | 0.8027 |  |  |  |  |  |  |  |
|  | iso_identity |  | 1.5000 | item_ls |  | (1, 3, 0.25) | val | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | none | 0.4353 |  |  |  |  |  |  |  |
|  | iso_identity |  | 1.0000 | none |  | uniform1 | val | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 1.2500 | item_unbiased | 0.8709 |  |  |  |  |  |  |  |
|  | joint_qaware |  | 1.2500 | item_unbiased |  | (1, 2, 0.25) | val | 0.8709 | 0.8716 | 0.9276 | 0.7340 | 0.9980 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_unbiased | 0.8709 |  |  |  |  |  |  |  |
|  | joint_qaware |  | 1.5000 | item_unbiased |  | (1, 2, 0.5) | val | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 1.2500 | item_unbiased | 0.8869 |  |  |  |  |  |  |  |
|  | joint_qaware |  | 1.2500 | item_unbiased |  | (1, 3, 0.125) | val | 0.8869 | 0.8818 | 0.9443 | 0.7200 | 0.9992 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_unbiased | 0.8872 |  |  |  |  |  |  |  |
|  | joint_qaware |  | 1.5000 | item_unbiased |  | (1, 3, 0.25) | val | 0.8872 | 0.8822 | 0.9508 | 0.7200 | 0.9992 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | item_unbiased | 0.8334 |  |  |  |  |  |  |  |
|  | joint_qaware |  | 1.0000 | item_unbiased |  | uniform1 | val | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |

## P09 synth s0: item norm x propensity (MIPS: large-norm items dominate top lists): score = p * |x|^a, a in {0, 1, 2}

| diag | base | cands | avgbits | cal_chosen | val_r10 | score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | norm_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | p_x_norm^0 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | p_x_norm^1 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | p_x_norm^2 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | norm_only | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8498 | 0.7180 | 1.0000 |  |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  | 0.2690 |

## P10 synth s0: oracle ceiling: tiers from test-query counts (label leak, upper bound) vs learn counts, with calibration

| diag | base | cands | avgbits | cal_chosen | val_r10 | score | oracle | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8029 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | test_oracle | 1 | (1, 3, 0.5) | val | 0.8029 | 0.7950 | 0.8525 | 0.7180 | 1.0000 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_ls | 0.6561 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | test_oracle | 1 | (1, 2, 0.5) | val | 0.6561 | 0.6572 | 0.7321 | 0.5440 | 0.9934 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | learn | 0 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_unbiased | 0.6579 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | learn | 0 | (1, 2, 0.5) | val | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |
|  |  |  |  |  |  | uniform2 |  |  |  | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |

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

| base | B | variant | bits_total | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iso_identity | 1 | codes_only | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |  |  |  |  |
| iso_identity | 1 | codes+factor | 1.1600 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |  |  |  |  |  |
| iso_identity |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 1.1600 | affine | 0.4660 |
| iso_identity | 1 | codes+random_extra_bits | 1.1600 | 0.4660 | 0.4566 | 0.5397 | 0.3200 | 0.8824 |  |  |  | affine |  |
| joint_qaware | 1 | codes_only | 1.0000 | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |  |  |  |  |  |
| joint_qaware | 1 | codes+factor | 1.1600 | 0.8334 | 0.8270 | 0.8838 | 0.7180 | 0.9976 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 1.1600 | affine | 0.7620 |
| joint_qaware | 1 | codes+random_extra_bits | 1.1600 | 0.7620 | 0.7610 | 0.8851 | 0.5460 | 0.9916 |  |  |  | affine |  |
| iso_identity | 2 | codes_only | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  |  |  |
| iso_identity | 2 | codes+factor | 2.1600 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |  |  |  |  |  |
| iso_identity |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.1600 | affine | 0.6708 |
| iso_identity | 2 | codes+random_extra_bits | 2.1600 | 0.6708 | 0.6686 | 0.7399 | 0.5560 | 0.9934 |  |  |  | affine |  |
| joint_qaware | 2 | codes_only | 2.0000 | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |  |  |  |
| joint_qaware | 2 | codes+factor | 2.1600 | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.1600 | affine | 0.8142 |
| joint_qaware | 2 | codes+random_extra_bits | 2.1600 | 0.8142 | 0.8118 | 0.9278 | 0.6040 | 0.9930 |  |  |  | affine |  |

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

| base | B | r | bits_per_dim | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | cands | avgbits | cal_chosen | val_r10 | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iso_identity | 1 | 1 | 1.1600 | 0.4441 | 0.4360 | 0.5645 | 0.2920 | 0.9118 |  |  |  |  |  |  |
| iso_identity | 1 | 2 | 1.3200 | 0.4602 | 0.4538 | 0.5735 | 0.3320 | 0.9178 |  |  |  |  |  |  |
| iso_identity | 1 | 4 | 1.6400 | 0.5146 | 0.5116 | 0.6152 | 0.3720 | 0.9502 |  |  |  |  |  |  |
| iso_identity | 1 | 8 | 2.2800 | 0.5395 | 0.5404 | 0.6423 | 0.4320 | 0.9612 |  |  |  |  |  |  |
| iso_identity | 1 | 16 | 3.5600 | 0.5712 | 0.5690 | 0.6609 | 0.4980 | 0.9742 |  |  |  |  |  |  |
| iso_identity |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 1.6400 | affine | 0.5836 |  |
| iso_identity | 1 | 4 | 1.6400 | 0.5836 | 0.5836 | 0.6491 | 0.4480 | 0.9504 |  |  |  | affine |  | same_bits_as_extra_code |
| iso_identity |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.0000 | none | 0.6509 |  |
| iso_identity | 1 | 16 | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  | none |  | same_bits_as_extra_code |
| joint_qaware | 1 | 1 | 1.1600 | 0.8068 | 0.8052 | 0.8818 | 0.6660 | 0.9946 |  |  |  |  |  |  |
| joint_qaware | 1 | 2 | 1.3200 | 0.8181 | 0.8170 | 0.8863 | 0.7000 | 0.9964 |  |  |  |  |  |  |
| joint_qaware | 1 | 4 | 1.6400 | 0.8372 | 0.8356 | 0.8916 | 0.7440 | 0.9974 |  |  |  |  |  |  |
| joint_qaware | 1 | 8 | 2.2800 | 0.8510 | 0.8556 | 0.9006 | 0.7620 | 0.9996 |  |  |  |  |  |  |
| joint_qaware | 1 | 16 | 3.5600 | 0.8738 | 0.8700 | 0.9115 | 0.8300 | 0.9998 |  |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 1.6400 | none | 0.7836 |  |
| joint_qaware | 1 | 4 | 1.6400 | 0.7836 | 0.7776 | 0.9056 | 0.5480 | 0.9924 |  |  |  | none |  | same_bits_as_extra_code |
| joint_qaware |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.0000 | none | 0.8120 |  |
| joint_qaware | 1 | 16 | 2.0000 | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |  | none |  | same_bits_as_extra_code |
| rand | 2 | 1 | 2.1600 | 0.5524 | 0.5558 | 0.6795 | 0.3740 | 0.9396 |  |  |  |  |  |  |
| rand | 2 | 2 | 2.3200 | 0.5802 | 0.5832 | 0.6918 | 0.4200 | 0.9502 |  |  |  |  |  |  |
| rand | 2 | 4 | 2.6400 | 0.6543 | 0.6580 | 0.7390 | 0.5300 | 0.9778 |  |  |  |  |  |  |
| rand | 2 | 8 | 3.2800 | 0.6929 | 0.6866 | 0.7628 | 0.5820 | 0.9918 |  |  |  |  |  |  |
| rand | 2 | 16 | 4.5600 | 0.7334 | 0.7326 | 0.7878 | 0.6520 | 0.9984 |  |  |  |  |  |  |
| rand |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.6400 | affine | 0.4747 |  |
| rand | 2 | 4 | 2.6400 | 0.4747 | 0.4732 | 0.6477 | 0.2260 | 0.8806 |  |  |  | affine |  | same_bits_as_extra_code |
| rand |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 3.0000 | none | 0.5387 |  |
| rand | 2 | 16 | 3.0000 | 0.5387 | 0.5320 | 0.7220 | 0.2700 | 0.9306 |  |  |  | none |  | same_bits_as_extra_code |

## R03 synth s0: what explains propensity? Spearman of empirical propensity with <mq, x>, |x|, x' Sq x, and the analytic propensity

| rho_mean_proj | rho_norm | rho_quad | rho_analytic | cos_mq_mu | mean_share_of_q_energy |
|---|---|---|---|---|---|
| 0.2885 | 0.7213 | 0.5030 | 0.5878 | -0.1579 | 0.1950 |

## R04 synth s0: log-free tiers: score = <mq, x> (needs only the mean query) vs empirical / analytic propensity, calibrated merge

| score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean_proj | (1, 3, 0.5) | none | 0.6784 | 0.6722 | 0.7205 | 0.6160 | 0.8916 |  |  |  |  |  |  |
| mean_proj | (1, 3, 0.5) | item_unbiased | 0.5815 | 0.5672 | 0.6813 | 0.4480 | 0.9684 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | affine | 0.7027 |
| mean_proj | (1, 3, 0.5) | val | 0.7027 | 0.6912 | 0.7542 | 0.6140 | 0.9390 |  |  |  |  | affine |  |
| mean_proj | (1, 2, 0.5) | none | 0.5791 | 0.5834 | 0.6488 | 0.4720 | 0.9082 |  |  |  |  |  |  |
| mean_proj | (1, 2, 0.5) | item_unbiased | 0.5462 | 0.5376 | 0.6331 | 0.3960 | 0.9602 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | affine | 0.5941 |
| mean_proj | (1, 2, 0.5) | val | 0.5941 | 0.5980 | 0.6675 | 0.4720 | 0.9404 |  |  |  |  | affine |  |
| mean_proj_from_100q | (1, 3, 0.5) | none | 0.6694 | 0.6568 | 0.7127 | 0.6100 | 0.9048 |  |  |  |  |  |  |
| mean_proj_from_100q | (1, 3, 0.5) | item_unbiased | 0.5969 | 0.5782 | 0.6853 | 0.4760 | 0.9698 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | affine | 0.7027 |
| mean_proj_from_100q | (1, 3, 0.5) | val | 0.7027 | 0.6870 | 0.7476 | 0.6320 | 0.9430 |  |  |  |  | affine |  |
| mean_proj_from_100q | (1, 2, 0.5) | none | 0.5752 | 0.5710 | 0.6435 | 0.4580 | 0.9158 |  |  |  |  |  |  |
| mean_proj_from_100q | (1, 2, 0.5) | item_unbiased | 0.5499 | 0.5392 | 0.6315 | 0.4400 | 0.9608 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | affine | 0.5937 |
| mean_proj_from_100q | (1, 2, 0.5) | val | 0.5937 | 0.5878 | 0.6634 | 0.4680 | 0.9430 |  |  |  |  | affine |  |
| analytic | (1, 3, 0.5) | none | 0.7968 | 0.7888 | 0.8432 | 0.6920 | 1.0000 |  |  |  |  |  |  |
| analytic | (1, 3, 0.5) | item_unbiased | 0.7882 | 0.7858 | 0.8214 | 0.7060 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| analytic | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8484 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  |
| analytic | (1, 2, 0.5) | none | 0.6511 | 0.6528 | 0.7228 | 0.5000 | 0.9934 |  |  |  |  |  |  |
| analytic | (1, 2, 0.5) | item_unbiased | 0.6522 | 0.6530 | 0.7132 | 0.5520 | 0.9926 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_ls | 0.6562 |
| analytic | (1, 2, 0.5) | val | 0.6562 | 0.6574 | 0.7275 | 0.5440 | 0.9934 |  |  |  |  | item_ls |  |
| empirical | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |  |
| empirical | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| empirical | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |  |  | item_ls |  |
| empirical | (1, 2, 0.5) | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |  |  |  |  |  |
| empirical | (1, 2, 0.5) | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_unbiased | 0.6579 |
| empirical | (1, 2, 0.5) | val | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |  |  |  | item_unbiased |  |
| uniform2 |  |  | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  |  |  |  |

## R05 synth s0: share of the boundary score spread explained by the query-mean part: var_j<mq,x_j> / var_j<q,x_j> over each query's top-100

| var_share_mean_part | corr_mean_part_vs_score |
|---|---|
| 0.5151 | 0.1080 |

## R06 synth s0: query-mean channel + calibrated tiers (1/3 at 2 bits) vs tiers alone vs channel alone

| base | variant | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iso_identity | channel+tiers | none | 0.8013 | 0.7942 | 0.8453 | 0.7340 | 0.9998 |  |  |  |  |  |
| iso_identity | channel+tiers | item_unbiased | 0.8054 | 0.7952 | 0.8385 | 0.7480 | 0.9998 |  |  |  |  |  |
| iso_identity | channel+tiers | item_ls | 0.8071 | 0.7992 | 0.8497 | 0.7560 | 0.9998 |  |  |  |  |  |
| iso_identity | tiers | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |  |  |  |
| iso_identity | tiers | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |  |  |  |  |
| iso_identity |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| iso_identity | tiers | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |  |  | item_ls |  |
| iso_identity | channel_uniform2 |  | 0.6570 | 0.6504 | 0.7298 | 0.4640 | 0.9918 |  |  |  |  |  |
| joint_qaware | channel+tiers | none | 0.8429 | 0.8382 | 0.9502 | 0.6580 | 0.9956 |  |  |  |  |  |
| joint_qaware | channel+tiers | item_unbiased | 0.8915 | 0.8944 | 0.9526 | 0.7980 | 0.9986 |  |  |  |  |  |
| joint_qaware | channel+tiers | item_ls | 0.8910 | 0.8928 | 0.9526 | 0.7900 | 0.9986 |  |  |  |  |  |
| joint_qaware | tiers | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |  |
| joint_qaware | tiers | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| joint_qaware | tiers | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |  | item_unbiased |  |
| joint_qaware | channel_uniform2 |  | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |  |  |  |  |  |

## R07 synth s0: centred-query basis: joint basis built from the centred query covariance + exact mean channel vs joint from the second moment

| B | variant | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| 1 | joint_second_moment | 0.7566 | 0.7542 | 0.8782 | 0.5520 | 0.9914 |
| 1 | joint_mean_projected+mean_channel | 0.7682 | 0.7684 | 0.8808 | 0.5740 | 0.9972 |
| 1 | joint_centred+mean_channel | 0.7651 | 0.7660 | 0.8809 | 0.5700 | 0.9970 |
| 2 | joint_second_moment | 0.8120 | 0.8054 | 0.9236 | 0.5840 | 0.9930 |
| 2 | joint_mean_projected+mean_channel | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |
| 2 | joint_centred+mean_channel | 0.8219 | 0.8240 | 0.9262 | 0.6340 | 0.9946 |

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

| diag | base | cands | avgbits | cal_chosen | val_r10 | budget | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | summary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_unbiased | 0.9185 |  |  |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 1.5000 | (1, 2, 0.5) | none | 0.9157 | 0.9156 | 0.9365 | 0.8800 | 0.9996 |  |
|  | joint_qaware |  |  | item_unbiased |  | 1.5000 | (1, 2, 0.5) | val | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |  |
|  | joint_qaware |  |  |  |  | 1.5000 | (1, 3, 0.25) | none | 0.9470 | 0.9426 | 0.9586 | 0.9200 | 1.0000 |  |
|  | joint_qaware |  |  | item_ls |  | 1.5000 | (1, 3, 0.25) | val | 0.9476 | 0.9474 | 0.9596 | 0.9260 | 1.0000 |  |
|  | joint_qaware |  |  |  |  | 1.5000 | (1, 3, 0.25) | val |  | 0.9474 | 0.9596 |  | 1.0000 | val_choice |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9694 |  |  |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9185 |  |  |  |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 2.0000 | (1, 3, 0.5) | none | 0.9470 | 0.9426 | 0.9599 | 0.9200 | 1.0000 |  |
|  | joint_qaware |  |  | item_ls |  | 2.0000 | (1, 3, 0.5) | val | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |
|  | joint_qaware |  |  |  |  | 2.0000 | (1, 4, 0.3333333333333333) | none | 0.9678 | 0.9684 | 0.9743 | 0.9380 | 1.0000 |  |
|  | joint_qaware |  |  | item_ls |  | 2.0000 | (1, 4, 0.3333333333333333) | val | 0.9694 | 0.9696 | 0.9752 | 0.9480 | 1.0000 |  |
|  | joint_qaware |  |  |  |  | 2.0000 | (2, 2, 0.0) | none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |  |
|  | joint_qaware |  |  | item_unbiased |  | 2.0000 | (2, 2, 0.0) | val | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |  |
|  | joint_qaware |  |  |  |  | 2.0000 | (1, 4, 0.3333333333333333) | val |  | 0.9696 | 0.9752 |  | 1.0000 | val_choice |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.5000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.5000 | item_ls | 0.9694 |  |  |  |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 2.5000 | (2, 3, 0.5) | none | 0.9470 | 0.9426 | 0.9600 | 0.9200 | 1.0000 |  |
|  | joint_qaware |  |  | item_ls |  | 2.5000 | (2, 3, 0.5) | val | 0.9476 | 0.9474 | 0.9607 | 0.9260 | 1.0000 |  |
|  | joint_qaware |  |  |  |  | 2.5000 | (1, 4, 0.5) | none | 0.9678 | 0.9684 | 0.9746 | 0.9380 | 1.0000 |  |
|  | joint_qaware |  |  | item_ls |  | 2.5000 | (1, 4, 0.5) | val | 0.9694 | 0.9696 | 0.9755 | 0.9480 | 1.0000 |  |
|  | joint_qaware |  |  |  |  | 2.5000 | (1, 4, 0.5) | val |  | 0.9696 | 0.9755 |  | 1.0000 | val_choice |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.9694 |  |  |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 3.0000 | (2, 4, 0.5) | none | 0.9678 | 0.9684 | 0.9746 | 0.9380 | 1.0000 |  |
|  | joint_qaware |  |  | item_ls |  | 3.0000 | (2, 4, 0.5) | val | 0.9694 | 0.9696 | 0.9756 | 0.9480 | 1.0000 |  |
|  | joint_qaware |  |  |  |  | 3.0000 | (3, 3, 0.0) | none | 0.9470 | 0.9426 | 0.9600 | 0.9200 | 1.0000 |  |
|  | joint_qaware |  |  | item_ls |  | 3.0000 | (3, 3, 0.0) | val | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |
|  | joint_qaware |  |  |  |  | 3.0000 | (2, 4, 0.5) | val |  | 0.9696 | 0.9756 |  | 1.0000 | val_choice |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_unbiased | 0.6579 |  |  |  |  |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 1.5000 | (1, 2, 0.5) | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |
|  | iso_identity |  |  | item_unbiased |  | 1.5000 | (1, 2, 0.5) | val | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |
|  | iso_identity |  |  |  |  | 1.5000 | (1, 3, 0.25) | none | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 |  |
|  | iso_identity |  |  | item_ls |  | 1.5000 | (1, 3, 0.25) | val | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 |  |
|  | iso_identity |  |  |  |  | 1.5000 | (1, 3, 0.25) | val |  | 0.7952 | 0.8499 |  | 1.0000 | val_choice |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8832 |  |  |  |  |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6581 |  |  |  |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 2.0000 | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
|  | iso_identity |  |  | item_ls |  | 2.0000 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |
|  | iso_identity |  |  |  |  | 2.0000 | (1, 4, 0.3333333333333333) | none | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |
|  | iso_identity |  |  | item_ls |  | 2.0000 | (1, 4, 0.3333333333333333) | val | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 |  |
|  | iso_identity |  |  |  |  | 2.0000 | (2, 2, 0.0) | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |
|  | iso_identity |  |  | item_unbiased |  | 2.0000 | (2, 2, 0.0) | val | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |  |
|  | iso_identity |  |  |  |  | 2.0000 | (1, 4, 0.3333333333333333) | val |  | 0.8768 | 0.9139 |  | 1.0000 | val_choice |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.5000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.5000 | item_ls | 0.8832 |  |  |  |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 2.5000 | (2, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8456 | 0.6920 | 1.0000 |  |
|  | iso_identity |  |  | item_ls |  | 2.5000 | (2, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |  |
|  | iso_identity |  |  |  |  | 2.5000 | (1, 4, 0.5) | none | 0.8773 | 0.8754 | 0.9111 | 0.8360 | 1.0000 |  |
|  | iso_identity |  |  | item_ls |  | 2.5000 | (1, 4, 0.5) | val | 0.8832 | 0.8768 | 0.9142 | 0.8520 | 1.0000 |  |
|  | iso_identity |  |  |  |  | 2.5000 | (1, 4, 0.5) | val |  | 0.8768 | 0.9142 |  | 1.0000 | val_choice |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.8832 |  |  |  |  |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 3.0000 | (2, 4, 0.5) | none | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |
|  | iso_identity |  |  | item_ls |  | 3.0000 | (2, 4, 0.5) | val | 0.8832 | 0.8768 | 0.9143 | 0.8520 | 1.0000 |  |
|  | iso_identity |  |  |  |  | 3.0000 | (3, 3, 0.0) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
|  | iso_identity |  |  | item_ls |  | 3.0000 | (3, 3, 0.0) | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |  |
|  | iso_identity |  |  |  |  | 3.0000 | (2, 4, 0.5) | val |  | 0.8768 | 0.9143 |  | 1.0000 | val_choice |

## S02 synth s0: 2^4 factorial at 2 bits: basis {rand, joint} x kappa {1, kappa*} x tiers {uniform, 1/3} x calibration {none, item}

| base | kappa | tiers | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rand | 1 | uniform | none | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |  |  |  |  |  |
| rand | 1 | uniform | item_unbiased | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 |  |  |  |  |  |
| rand |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6178 |
| rand | 1 | uniform | val | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 |  |  |  | item_unbiased |  |
| rand | 1 | tiers | none | 0.5385 | 0.5318 | 0.7211 | 0.2700 | 0.9306 |  |  |  |  |  |
| rand | 1 | tiers | item_unbiased | 0.7248 | 0.7150 | 0.8144 | 0.5320 | 0.9960 |  |  |  |  |  |
| rand |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.7248 |
| rand | 1 | tiers | val | 0.7248 | 0.7150 | 0.8144 | 0.5320 | 0.9960 |  |  |  | item_unbiased |  |
| rand | star | uniform | none | 0.4771 | 0.4746 | 0.6456 | 0.2160 | 0.9194 |  |  |  |  |  |
| rand | star | uniform | item_unbiased | 0.6614 | 0.6538 | 0.7338 | 0.4840 | 0.9936 |  |  |  |  |  |
| rand |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6614 |
| rand | star | uniform | val | 0.6614 | 0.6538 | 0.7338 | 0.4840 | 0.9936 |  |  |  | item_unbiased |  |
| rand | star | tiers | none | 0.7281 | 0.7212 | 0.8282 | 0.5060 | 0.9946 |  |  |  |  |  |
| rand | star | tiers | item_unbiased | 0.7971 | 0.7858 | 0.8405 | 0.6800 | 0.9996 |  |  |  |  |  |
| rand |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.7971 |
| rand | star | tiers | val | 0.7971 | 0.7858 | 0.8405 | 0.6800 | 0.9996 |  |  |  | item_unbiased |  |
| joint_qaware | 1 | uniform | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |  |  |  |
| joint_qaware | 1 | uniform | item_unbiased | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8709 |
| joint_qaware | 1 | uniform | val | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |  |  |  | item_unbiased |  |
| joint_qaware | 1 | tiers | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |  |  |  |
| joint_qaware | 1 | tiers | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| joint_qaware | 1 | tiers | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |  | item_unbiased |  |
| joint_qaware | star | uniform | none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |  |  |  |  |  |
| joint_qaware | star | uniform | item_unbiased | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9185 |
| joint_qaware | star | uniform | val | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |  |  |  | item_unbiased |  |
| joint_qaware | star | tiers | none | 0.9470 | 0.9426 | 0.9599 | 0.9200 | 1.0000 |  |  |  |  |  |
| joint_qaware | star | tiers | item_unbiased | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |
| joint_qaware | star | tiers | val | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |  |  | item_ls |  |

## S03 synth s0: matched-bit baselines vs stack v2 at 1 / 2 bits: PQ (rand rot), LVQ (rot), ext-RaBitQ-like, iso + factor

| B | pq_nb | pq_ds | method | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 8 | pq_rand | 0.4061 | 0.3994 | 0.5478 | 0.2040 | 0.8638 |
| 1 |  |  | lvq_rot | 0.3525 | 0.3532 | 0.4841 | 0.2380 | 0.8326 |
| 1 |  |  | ext_rabitq_like | 0.4067 | 0.4070 | 0.5113 | 0.2760 | 0.8668 |
| 1 |  |  | iso+factor | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |
| 1 |  |  | joint_kstar_none | 0.8581 | 0.8616 | 0.8918 | 0.8000 | 0.9988 |
| 1 |  |  | joint_kstar_item_unbiased | 0.8621 | 0.8650 | 0.8929 | 0.8300 | 0.9994 |
| 1 |  |  | joint_kstar_item_ls | 0.8622 | 0.8636 | 0.8931 | 0.8280 | 0.9994 |
| 2 | 8 | 4 | pq_rand | 0.6081 | 0.5932 | 0.7312 | 0.3680 | 0.9792 |
| 2 |  |  | lvq_rot | 0.5306 | 0.5378 | 0.6392 | 0.4260 | 0.9560 |
| 2 |  |  | ext_rabitq_like | 0.6587 | 0.6580 | 0.7260 | 0.5820 | 0.9900 |
| 2 |  |  | iso+factor | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |
| 2 |  |  | joint_kstar_none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |
| 2 |  |  | joint_kstar_item_unbiased | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |
| 2 |  |  | joint_kstar_item_ls | 0.9178 | 0.9184 | 0.9371 | 0.8880 | 0.9996 |

## S04 synth s0: seeds: stack v2 val-chosen config at 2 bits under 3 rotation seeds (spread of test recall and of the chosen config)

| diag | base | cands | avgbits | cal_chosen | val_r10 | rot_seed | plan | cal | r10 | r10_uniform2 | uniform_cal | delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9694 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9185 |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 0 | (1, 4, 0.3333333333333333) | val | 0.9696 | 0.9188 | val | 0.0508 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | none | 0.9480 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9629 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9170 |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 1 | (1, 4, 0.3333333333333333) | val | 0.9664 | 0.9124 | val | 0.0540 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9499 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9665 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9176 |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 2 | (1, 4, 0.3333333333333333) | val | 0.9666 | 0.9150 | val | 0.0516 |

## S05 synth s0: paired bootstrap CI (2000 resamples of test queries) of stack v2 minus best uniform, per budget

| diag | base | cands | avgbits | cal_chosen | val_r10 | budget | plan | cal | uniform_cal | mean_delta | ci_lo | ci_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9694 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9185 |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 2.0000 | (1, 4, 0.3333333333333333) | val | val | 0.0508 | 0.0444 | 0.0576 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.9694 |  |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 3.0000 | (2, 4, 0.5) | val | val | 0.0222 | 0.0164 | 0.0282 |

## S06 synth s0: very low budgets: 1.0 / 1.25 bits: (1,2,.25) tiers + calibration, joint 1-bit + factor, iso 1-bit + factor

| base | avgbits | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | cands | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| joint_qaware | 1.0000 | uniform1 | none | 0.8581 | 0.8616 | 0.8918 | 0.8000 | 0.9988 |  |  |  |  |
| joint_qaware | 1.2500 | (1,2,0.25) | none | 0.9157 | 0.9156 | 0.9355 | 0.8800 | 0.9996 |  |  |  |  |
| joint_qaware | 1.0000 | uniform1 | item_unbiased | 0.8621 | 0.8650 | 0.8929 | 0.8300 | 0.9994 |  |  |  |  |
| joint_qaware | 1.2500 | (1,2,0.25) | item_unbiased | 0.9185 | 0.9188 | 0.9361 | 0.8860 | 0.9996 |  |  |  |  |
| joint_qaware | 1.0000 |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.8622 |
| joint_qaware | 1.0000 | uniform1 | val | 0.8622 | 0.8636 | 0.8931 | 0.8280 | 0.9994 |  |  | item_ls |  |
| joint_qaware | 1.2500 |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_unbiased | 0.9185 |
| joint_qaware | 1.2500 | (1,2,0.25) | val | 0.9185 | 0.9188 | 0.9361 | 0.8860 | 0.9996 |  |  | item_unbiased |  |
| iso_identity | 1.0000 | uniform1 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |  |  |  |
| iso_identity | 1.2500 | (1,2,0.25) | none | 0.6509 | 0.6528 | 0.7246 | 0.5000 | 0.9934 |  |  |  |  |
| iso_identity | 1.0000 | uniform1 | item_unbiased | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |  |  |  |  |
| iso_identity | 1.2500 | (1,2,0.25) | item_unbiased | 0.6529 | 0.6528 | 0.6957 | 0.5520 | 0.9922 |  |  |  |  |
| iso_identity | 1.0000 |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | none | 0.4353 |
| iso_identity | 1.0000 | uniform1 | val | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |  | none |  |
| iso_identity | 1.2500 |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | item_ls | 0.6560 |
| iso_identity | 1.2500 | (1,2,0.25) | val | 0.6560 | 0.6572 | 0.7288 | 0.5440 | 0.9934 |  |  | item_ls |  |

## S07 synth s0: timing (numpy, 1 thread equivalent shares): encode time / item and scan time / query of each stack component

| base | encode_us_per_item | scan_ms_per_query_per_100k | threads | variant | ratio | note |
|---|---|---|---|---|---|---|
| iso_identity | 4.6842 | 0.1379 | 4 |  |  |  |
| joint_qaware | 4.1043 | 0.1079 | 4 |  |  |  |
|  |  |  |  | tiers_topk_vs_uniform1_topk_time_ratio | 0.8392 | float16 decoded scan; packed-code kernels not measured |

## S08 synth s0: per-tier kappa + calibration: (kappa_lo, kappa_hi) grid chosen on Q_val with val-chosen calibration, joint basis, 1/3 tiers

| diag | base | cands | avgbits | cal_chosen | val_r10 | k_lo | k_hi | r10_val | r10 | r100 | r1 | r10_rerank100 | summary | best_test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | 1.0000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9384 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | 1.0000 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | 1.0000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | 1.2500 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9384 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | 1.2500 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | 1.2500 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | 1.5000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9384 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | 1.5000 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | 1.5000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | 2.0000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9384 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | 2.0000 | 1.2500 | 0.9384 | 0.9358 | 0.9614 | 0.8840 | 1.0000 |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | 2.0000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |  |
|  |  |  |  |  |  | 1.0000 | 1.5000 |  | 0.9474 |  |  |  | val_choice | 0.9474 |

## S09 synth s0: stack v2 on IVF residuals (1024 lists, exhaustive scoring): tiers + calibration on residual codes

| base | config | r10_val | r10 | r100 | r1 | r10_rerank100 |
|---|---|---|---|---|---|---|
| iso_identity | uniform2 | 0.7677 | 0.7640 | 0.8120 | 0.6900 | 0.9996 |
| iso_identity | tiers | 0.8709 | 0.8614 | 0.8938 | 0.8040 | 1.0000 |
| iso_identity | tiers_ls | 0.8717 | 0.8638 | 0.8942 | 0.8240 | 1.0000 |
| iso_identity | tiers_unb | 0.8703 | 0.8614 | 0.8897 | 0.8140 | 1.0000 |
| joint_qaware | uniform2 | 0.8648 | 0.8646 | 0.9289 | 0.7880 | 0.9990 |
| joint_qaware | tiers | 0.8978 | 0.9066 | 0.9551 | 0.8420 | 1.0000 |
| joint_qaware | tiers_ls | 0.9267 | 0.9282 | 0.9589 | 0.8880 | 1.0000 |
| joint_qaware | tiers_unb | 0.9271 | 0.9264 | 0.9589 | 0.8940 | 1.0000 |

## S10 synth s0: stack v2 + exact query-mean channel (round-2 R01) at 2 bits: does the channel add on top of tiers + calibration?

| variant | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| joint_uniform2 | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |  |  |  |  |
|  |  |  |  |  |  | cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| joint_tiers_cal | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |  |  | item_unbiased |  |
| joint_uniform2+channel | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |  |  |  |  |  |  |
| joint_uniform2+channel+factor | 0.8744 | 0.8818 | 0.9305 | 0.7700 | 0.9988 |  |  |  |  |  |  |

## T01 synth s0: drift: propensity from half of 16 query clusters; test on test queries of the held-out clusters vs of the seen clusters

constant: cal_chosen=item_ls
| diag | base | cands | avgbits | val_r10 | split | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |
|  |  |  |  |  | seen_clusters | 241 | 0.6726 | 0.7967 | 0.8050 |
|  |  |  |  |  | held_out_clusters | 259 | 0.6344 | 0.7815 | 0.7857 |

## T02 synth s0: small query logs: propensity from 100 / 1k / 10k / 90k calibration queries, calibrated 1/3 tiers

constant: cal_chosen=item_ls
| diag | base | cands | avgbits | val_r10 | log_size | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8019 |  |  |  |  |  |
|  |  |  |  |  | 100 | 500 | 0.6528 | 0.7880 | 0.7938 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8026 |  |  |  |  |  |
|  |  |  |  |  | 1000 | 500 | 0.6528 | 0.7888 | 0.7948 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |
|  |  |  |  |  | 10000 | 500 | 0.6528 | 0.7888 | 0.7950 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |
|  |  |  |  |  | 90000 | 500 | 0.6528 | 0.7888 | 0.7950 |

## T03 synth s0: out-of-distribution queries: items used as queries (in-modal) on tiers built from the real query log

| diag | base | cands | avgbits | cal_chosen | val_r10 | queries | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8857 |  |  |  |  |  |
|  |  |  |  | item_unbiased |  | items_as_queries | 2000 | 0.7863 | 0.8566 | 0.8840 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |
|  |  |  |  | item_ls |  | real_test | 500 | 0.6528 | 0.7888 | 0.7950 |

## T04 synth s0: query noise: test queries + Gaussian noise (relative 0.1 / 0.3 / 0.5), GT recomputed; tier gain vs noise

constant: cal_chosen=item_ls
| diag | base | cands | avgbits | val_r10 | noise | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |
|  |  |  |  |  | 0.0000 | 500 | 0.6528 | 0.7888 | 0.7950 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8038 |  |  |  |  |  |
|  |  |  |  |  | 0.1000 | 500 | 0.6548 | 0.7888 | 0.7956 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.7983 |  |  |  |  |  |
|  |  |  |  |  | 0.3000 | 500 | 0.6364 | 0.7814 | 0.7916 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.7917 |  |  |  |  |  |
|  |  |  |  |  | 0.5000 | 500 | 0.6386 | 0.7864 | 0.7932 |

## T05 synth s0: calibration under drift: affine calibration fitted on seen-cluster queries vs query-free item_unbiased, on held-out clusters

| split | cal | r10 | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|
| seen | none | 0.7967 |  |  |  |  |  |  |
| seen | affine | 0.7967 |  |  |  |  |  |  |
|  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| seen | val | 0.8050 |  |  |  |  |  |  |
| held_out | none | 0.7815 |  |  |  |  |  |  |
| held_out | affine | 0.7815 |  |  |  |  |  |  |
| held_out | val | 0.7857 |  |  |  |  |  |  |

## T06 synth s0: kappa transfer: kappa* chosen for uniform codes reused inside tiers vs kappa chosen for the tiered system (joint basis)

| diag | base | cands | avgbits | cal_chosen | val_r10 | k_lo | k_hi | r10_val | r10 | r100 | r1 | r10_rerank100 | summary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | 1.0000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | 1.2500 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | 1.5000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |
|  |  |  |  | item_ls |  | 2.0000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9476 |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | 1.5000 |  |  | 0.9474 |  |  |  | transfer |
|  |  |  |  |  |  | 1.0000 |  |  | 0.9474 |  |  |  | tiered_val_choice |

## T07 synth s0: worst subgroup: test queries whose true top-10 is >= 50% low-tier items; recall uniform vs tiers vs tiers+cal (+ bootstrap CI)

| subgroup_size |
|---|
| 0 |

## T08 synth s0: cheap logs: propensity from code-based top-100 (1-bit iso / 4-bit iso codes) instead of exact top-100

constant: cal_chosen=item_ls
| diag | base | cands | avgbits | val_r10 | log | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8026 |  |  |  |  |  |
|  |  |  |  |  | code1bit_30k | 500 | 0.6528 | 0.7888 | 0.7952 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |
|  |  |  |  |  | code4bit_30k | 500 | 0.6528 | 0.7888 | 0.7950 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | 0.8027 |  |  |  |  |  |
|  |  |  |  |  | exact_30k | 500 | 0.6528 | 0.7888 | 0.7950 |

## T09 synth s0: deduplicated log: calibration queries with a near-duplicate (cos > 0.95) earlier in the log removed

| dup_frac | diag | base | cands | avgbits | cal_chosen | val_r10 | log | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0013 |  |  |  |  |  |  |  |  |  |  |  |
|  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |
|  |  |  |  |  | item_ls |  | dedup | 500 | 0.6528 | 0.7888 | 0.7950 |
|  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |
|  |  |  |  |  | item_ls |  | raw_same_size | 500 | 0.6528 | 0.7888 | 0.7950 |

## T10 synth s0: per-cluster fairness: recall change (tiers+cal - uniform 2) in each of 16 query clusters; worst cluster and its CI

| diag | base | cands | avgbits | cal_chosen | val_r10 | cluster | nq | delta | ci_lo | ci_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |
|  |  |  |  |  |  | 0 | 33 | 0.1273 | 0.0818 | 0.1727 |
|  |  |  |  |  |  | 1 | 25 | 0.1040 | 0.0600 | 0.1440 |
|  |  |  |  |  |  | 2 | 23 | 0.1174 | 0.0696 | 0.1609 |
|  |  |  |  |  |  | 3 | 22 | 0.1182 | 0.0636 | 0.1773 |
|  |  |  |  |  |  | 4 | 32 | 0.1250 | 0.0874 | 0.1656 |
|  |  |  |  |  |  | 5 | 33 | 0.1212 | 0.0848 | 0.1545 |
|  |  |  |  |  |  | 6 | 41 | 0.1707 | 0.1317 | 0.2146 |
|  |  |  |  |  |  | 7 | 32 | 0.1500 | 0.1094 | 0.1875 |
|  |  |  |  |  |  | 8 | 38 | 0.1447 | 0.1000 | 0.1868 |
|  |  |  |  |  |  | 9 | 31 | 0.1516 | 0.1129 | 0.1968 |
|  |  |  |  |  |  | 10 | 29 | 0.1483 | 0.1034 | 0.2000 |
|  |  |  |  |  |  | 11 | 35 | 0.1514 | 0.1171 | 0.1857 |
|  |  |  |  |  |  | 12 | 14 | 0.1143 | 0.0643 | 0.1643 |
|  |  |  |  |  |  | 13 | 34 | 0.1676 | 0.1324 | 0.1971 |
|  |  |  |  |  |  | 14 | 38 | 0.1421 | 0.1158 | 0.1684 |
|  |  |  |  |  |  | 15 | 40 | 0.1675 | 0.1150 | 0.2150 |

## U01 synth s0: database size: n = 10% / 30% / 100% (exact GT recomputed): calibration gain and calibrated tier gain vs n

| diag | base | cands | avgbits | cal_chosen | val_r10 | n_frac | n_items | uniform2 | uniform2_cal | tiers | tiers_cal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.7314 |  |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8478 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 0.1000 | 2000 | 0.7218 | 0.7254 | 0.8364 | 0.8436 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.9224 |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9426 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 0.1000 | 2000 | 0.9174 | 0.9252 | 0.9350 | 0.9424 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6877 |  |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8223 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 0.3000 | 6000 | 0.6706 | 0.6792 | 0.8120 | 0.8214 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9071 |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.9306 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 0.3000 | 6000 | 0.9022 | 0.9114 | 0.9130 | 0.9250 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6581 |  |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 1.0000 | 20000 | 0.6528 | 0.6566 | 0.7888 | 0.7950 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8709 |  |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 1.0000 | 20000 | 0.8056 | 0.8716 | 0.8270 | 0.8822 |

## U02 synth s0: dimension: PCA-truncate data and queries to r = 32 / 64 / 128 dims (new exact problem): calibration and tier gains vs d

| diag | base | cands | avgbits | cal_chosen | val_r10 | r | uniform2 | uniform2_cal | tiers | tiers_cal |
|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.3931 |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.6419 |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 32 | 0.3736 | 0.3850 | 0.6264 | 0.6414 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.7747 |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8501 |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 32 | 0.6420 | 0.7824 | 0.7530 | 0.8508 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.4971 |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.6888 |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 64 | 0.4696 | 0.4880 | 0.6674 | 0.6816 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8290 |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8763 |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 64 | 0.7256 | 0.8244 | 0.7844 | 0.8740 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.6143 |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.7569 |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 128 | 0.6120 | 0.6180 | 0.7506 | 0.7636 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8634 |  |  |  |  |  |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8821 |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 128 | 0.7856 | 0.8586 | 0.8172 | 0.8744 |

## U03 synth s0: high rate: B = 1..6 for iso, rand, joint, each with and without the unbiased factor (where do gains vanish?)

| diag | base | cands | avgbits | cal_chosen | val_r10 | B | r10 | r10_cal | gain | r100 | r100_cal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | none | 0.4353 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 1 | 0.4190 | 0.4190 | 0.0000 | 0.5173 | 0.5173 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6581 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 2 | 0.6528 | 0.6566 | 0.0038 | 0.7236 | 0.7294 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.8027 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 3 | 0.7888 | 0.7950 | 0.0062 | 0.8455 | 0.8508 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 4.0000 | item_ls | 0.8832 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 4 | 0.8754 | 0.8768 | 0.0014 | 0.9112 | 0.9143 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 5.0000 | item_ls | 0.9328 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 5 | 0.9300 | 0.9320 | 0.0020 | 0.9505 | 0.9522 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 6.0000 | item_unbiased | 0.9612 |  |  |  |  |  |  |
|  | iso_identity |  |  |  |  | 6 | 0.9562 | 0.9596 | 0.0034 | 0.9731 | 0.9742 |
| cal_choice | rand | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | item_ls | 0.4536 |  |  |  |  |  |  |
|  | rand |  |  |  |  | 1 | 0.0570 | 0.4462 | 0.3892 | 0.1722 | 0.5366 |
| cal_choice | rand | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6178 |  |  |  |  |  |  |
|  | rand |  |  |  |  | 2 | 0.3376 | 0.6130 | 0.2754 | 0.5242 | 0.7194 |
| cal_choice | rand | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_unbiased | 0.7254 |  |  |  |  |  |  |
|  | rand |  |  |  |  | 3 | 0.5320 | 0.7152 | 0.1832 | 0.7220 | 0.8232 |
| cal_choice | rand | none,tier_ls,item_ls,item_unbiased,affine | 4.0000 | item_unbiased | 0.7984 |  |  |  |  |  |  |
|  | rand |  |  |  |  | 4 | 0.6690 | 0.7894 | 0.1204 | 0.8284 | 0.8838 |
| cal_choice | rand | none,tier_ls,item_ls,item_unbiased,affine | 5.0000 | item_ls | 0.8463 |  |  |  |  |  |  |
|  | rand |  |  |  |  | 5 | 0.7532 | 0.8338 | 0.0806 | 0.8927 | 0.9235 |
| cal_choice | rand | none,tier_ls,item_ls,item_unbiased,affine | 6.0000 | item_ls | 0.8779 |  |  |  |  |  |  |
|  | rand |  |  |  |  | 6 | 0.8094 | 0.8714 | 0.0620 | 0.9301 | 0.9473 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | item_unbiased | 0.8334 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 1 | 0.7540 | 0.8270 | 0.0730 | 0.8782 | 0.8838 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8709 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 2 | 0.8056 | 0.8716 | 0.0660 | 0.9237 | 0.9285 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_unbiased | 0.8872 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 3 | 0.8270 | 0.8822 | 0.0552 | 0.9477 | 0.9520 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 4.0000 | item_unbiased | 0.8934 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 4 | 0.8370 | 0.8902 | 0.0532 | 0.9614 | 0.9639 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 5.0000 | item_unbiased | 0.8907 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 5 | 0.8378 | 0.8994 | 0.0616 | 0.9686 | 0.9714 |
| cal_choice | joint_qaware | none,tier_ls,item_ls,item_unbiased,affine | 6.0000 | item_ls | 0.8888 |  |  |  |  |  |  |
|  | joint_qaware |  |  |  |  | 6 | 0.8344 | 0.8796 | 0.0452 | 0.9704 | 0.9733 |

## U04 synth s0: recall@k for k = 1 / 10 / 100 / 1000 (exact top-1000 GT for 500 test queries): calibrated tiers vs uniform vs joint

| config | r1 | r10 | r100 | r1000 | diag | base | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|
| iso_uniform2 | 0.5000 | 0.6528 | 0.7236 | 0.8023 |  |  |  |  |  |  |
|  |  |  |  |  | cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| iso_tiers_cal | 0.7180 | 0.7950 | 0.8507 | 0.8677 |  |  |  |  |  |  |
| joint_uniform2 | 0.5840 | 0.8056 | 0.9237 | 0.9517 |  |  |  |  |  |  |

## U05 synth s0: tier gain vs bit budget: calibrated (lo, lo+2, 0.5) tiers at 2 / 3 / 4 / 5 bits vs uniform at the same budget

| diag | base | cands | avgbits | cal_chosen | val_r10 | budget | uniform | uniform_cal | tiers_cal | tiers |
|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6581 |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |  |
|  |  |  |  |  |  | 2 | 0.6528 | 0.6566 | 0.7950 | 0.7888 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.8027 |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.8832 |  |  |  |  |  |
|  |  |  |  |  |  | 3 | 0.7888 | 0.7950 | 0.8768 | 0.8754 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 4.0000 | item_ls | 0.8832 |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 4.0000 | item_ls | 0.9328 |  |  |  |  |  |
|  |  |  |  |  |  | 4 | 0.8754 | 0.8768 | 0.9320 | 0.9300 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 5.0000 | item_ls | 0.9328 |  |  |  |  |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 5.0000 | item_unbiased | 0.9612 |  |  |  |  |  |
|  |  |  |  |  |  | 5 | 0.9300 | 0.9320 | 0.9596 | 0.9562 |

## U06 synth s0: query-mean channel vs n (10% / 100%) and vs B (1, 2, 3): does the exact channel's gain shrink with rate?

| B | n_frac | codes | codes_channel |
|---|---|---|---|
| 1 | 1.0000 | 0.4190 | 0.4334 |
| 2 | 1.0000 | 0.6528 | 0.6504 |
| 3 | 1.0000 | 0.7888 | 0.7942 |
| 1 | 0.1000 | 0.5146 | 0.5146 |
| 2 | 0.1000 | 0.7218 | 0.7166 |

## U07 synth s0: number of test queries: spread of recall@10 differences (tiers_cal - uniform) over random 500 / 1000 / 2000-query subsets

| diag | base | cands | avgbits | cal_chosen | val_r10 | nq | mean | sd | frac_sign_flip |
|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |  |  |  |  |
|  |  |  |  |  |  | 500 | 0.1425 | 0.0054 | 0.0000 |

## U08 synth s0: calibration gain vs dimension for iso codes (PCA-truncated r = 32 / 64 / 128 / full) at B = 1, 2

| diag | base | cands | avgbits | cal_chosen | val_r10 | r | B | r10 | r10_cal |
|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | item_ls | 0.2132 |  |  |  |  |
|  |  |  |  |  |  | 32 | 1 | 0.2052 | 0.2074 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.3931 |  |  |  |  |
|  |  |  |  |  |  | 32 | 2 | 0.3736 | 0.3850 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | none | 0.2503 |  |  |  |  |
|  |  |  |  |  |  | 64 | 1 | 0.2518 | 0.2518 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.4971 |  |  |  |  |
|  |  |  |  |  |  | 64 | 2 | 0.4696 | 0.4880 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | item_ls | 0.3619 |  |  |  |  |
|  |  |  |  |  |  | 128 | 1 | 0.3642 | 0.3692 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.6143 |  |  |  |  |
|  |  |  |  |  |  | 128 | 2 | 0.6120 | 0.6180 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | none | 0.4353 |  |  |  |  |
|  |  |  |  |  |  | 200 | 1 | 0.4190 | 0.4190 |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6581 |  |  |  |  |
|  |  |  |  |  |  | 200 | 2 | 0.6528 | 0.6566 |

## U09 synth s0: tier plan vs n at a fixed 1.5 bits: val-chosen among (1,2,.5) / (1,3,.25) / (1,4,1/6) at n = 10% / 100%

| diag | base | cands | avgbits | cal_chosen | val_r10 | n_frac | f | r10_val | r10 | r100 | r1 | r10_rerank100 | summary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_ls | 0.7296 |  |  |  |  |  |  |  |  |
|  |  |  | 1.5000 | item_ls |  | 0.1000 | (1, 2, 0.5) | 0.7296 | 0.7260 | 0.7986 | 0.6640 | 0.9992 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_ls | 0.8425 |  |  |  |  |  |  |  |  |
|  |  |  | 1.5000 | item_ls |  | 0.1000 | (1, 3, 0.25) | 0.8425 | 0.8388 | 0.8178 | 0.8180 | 0.9958 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.4995 | item_ls | 0.8786 |  |  |  |  |  |  |  |  |
|  |  |  | 1.4995 | item_ls |  | 0.1000 | (1, 4, 0.16666666666666666) | 0.8786 | 0.8844 | 0.7781 | 0.9000 | 0.9914 |  |
|  |  |  |  |  |  | 0.1000 | (1, 4, 0.16666666666666666) |  | 0.8844 |  |  |  | val_choice |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_unbiased | 0.6579 |  |  |  |  |  |  |  |  |
|  |  |  | 1.5000 | item_unbiased |  | 1.0000 | (1, 2, 0.5) | 0.6579 | 0.6558 | 0.7206 | 0.5540 | 0.9928 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.5000 | item_ls | 0.8027 |  |  |  |  |  |  |  |  |
|  |  |  | 1.5000 | item_ls |  | 1.0000 | (1, 3, 0.25) | 0.8027 | 0.7952 | 0.8500 | 0.7180 | 1.0000 |  |
| cal_choice | iso_identity | none,tier_ls,item_ls,item_unbiased,affine | 1.4999 | item_ls | 0.8831 |  |  |  |  |  |  |  |  |
|  |  |  | 1.4999 | item_ls |  | 1.0000 | (1, 4, 0.16666666666666666) | 0.8831 | 0.8768 | 0.9064 | 0.8520 | 0.9998 |  |
|  |  |  |  |  |  | 1.0000 | (1, 4, 0.16666666666666666) |  | 0.8768 |  |  |  | val_choice |

## U10 synth s0: recall-vs-memory frontier (bits incl. side floats) over {iso, joint} x {uniform B, +factor, tiers+cal, +channel}

| base | config | bits | r10 | diag | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|
| iso_identity | uniform | 1.0000 | 0.4190 |  |  |  |  |  |
| iso_identity |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | none | 0.4353 |
| iso_identity | uniform+factor | 1.1600 | 0.4190 |  |  |  |  |  |
| iso_identity | uniform+channel | 1.1600 | 0.4334 |  |  |  |  |  |
| iso_identity | uniform | 2.0000 | 0.6528 |  |  |  |  |  |
| iso_identity |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6581 |
| iso_identity | uniform+factor | 2.1600 | 0.6566 |  |  |  |  |  |
| iso_identity | uniform+channel | 2.1600 | 0.6504 |  |  |  |  |  |
| iso_identity |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_ls | 0.8027 |
| iso_identity | tiers+factor | 2.1600 | 0.7950 |  |  |  |  |  |
| iso_identity | uniform | 3.0000 | 0.7888 |  |  |  |  |  |
| iso_identity |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.8027 |
| iso_identity | uniform+factor | 3.1600 | 0.7950 |  |  |  |  |  |
| iso_identity | uniform+channel | 3.1600 | 0.7942 |  |  |  |  |  |
| iso_identity |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_ls | 0.8832 |
| iso_identity | tiers+factor | 3.1600 | 0.8768 |  |  |  |  |  |
| joint_qaware | uniform | 1.0000 | 0.7540 |  |  |  |  |  |
| joint_qaware |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 1.0000 | item_unbiased | 0.8334 |
| joint_qaware | uniform+factor | 1.1600 | 0.8270 |  |  |  |  |  |
| joint_qaware | uniform+channel | 1.1600 | 0.7684 |  |  |  |  |  |
| joint_qaware | uniform | 2.0000 | 0.8056 |  |  |  |  |  |
| joint_qaware |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8709 |
| joint_qaware | uniform+factor | 2.1600 | 0.8716 |  |  |  |  |  |
| joint_qaware | uniform+channel | 2.1600 | 0.8252 |  |  |  |  |  |
| joint_qaware |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.8872 |
| joint_qaware | tiers+factor | 2.1600 | 0.8822 |  |  |  |  |  |
| joint_qaware | uniform | 3.0000 | 0.8270 |  |  |  |  |  |
| joint_qaware |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_unbiased | 0.8872 |
| joint_qaware | uniform+factor | 3.1600 | 0.8822 |  |  |  |  |  |
| joint_qaware | uniform+channel | 3.1600 | 0.8382 |  |  |  |  |  |
| joint_qaware |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 3.0000 | item_unbiased | 0.8934 |
| joint_qaware | tiers+factor | 3.1600 | 0.8902 |  |  |  |  |  |
