# Direction results (9 jobs)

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

| t | gini_N10 | skew_N10 | uniform2 | tiers_none | tiers_cal | tiers_aff |
|---|---|---|---|---|---|---|
| 0.0000 | 0.9876 | 25.7910 | 0.6528 | 0.7888 | 0.7932 | 0.7888 |
| 0.2500 | 0.9827 | 24.3962 | 0.6682 | 0.7998 | 0.8094 | 0.8000 |
| 0.5000 | 0.9701 | 23.8346 | 0.7330 | 0.8396 | 0.8580 | 0.8444 |
| 0.7500 | 0.9664 | 23.0392 | 0.7770 | 0.8458 | 0.8740 | 0.8572 |

## K05 synth s0: safe BTQ: choose {uniform, tier plans} x {none, calibrated} on Q_val only; report the chosen test recall vs uniform

| base | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | summary | r10_uniform2 |
|---|---|---|---|---|---|---|---|---|---|
| iso_identity | uniform2 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |
| iso_identity | uniform2 | item_unbiased | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 |  |  |
| iso_identity | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |
| iso_identity | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |  |
| iso_identity | (1, 3, 0.5) | affine | 0.7967 | 0.7888 | 0.8454 | 0.6920 | 1.0000 |  |  |
| iso_identity | (1, 2, 0.5) | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |  |
| iso_identity | (1, 2, 0.5) | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |  |
| iso_identity | (1, 2, 0.5) | affine | 0.6509 | 0.6528 | 0.7235 | 0.5000 | 0.9930 |  |  |
| iso_identity | (1, 3, 0.5) | item_unbiased |  | 0.7936 |  |  |  | val_choice | 0.6528 |
| joint_qaware | uniform2 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |
| joint_qaware | uniform2 | item_unbiased | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |  |  |
| joint_qaware | (1, 3, 0.5) | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |
| joint_qaware | (1, 3, 0.5) | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |  |
| joint_qaware | (1, 3, 0.5) | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |  |
| joint_qaware | (1, 2, 0.5) | none | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  |
| joint_qaware | (1, 2, 0.5) | item_unbiased | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |  |  |
| joint_qaware | (1, 2, 0.5) | affine | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |  |
| joint_qaware | (1, 3, 0.5) | item_unbiased |  | 0.8822 |  |  |  | val_choice | 0.8056 |

## K07 synth s0: learn -> test shift: propensity from test-query half A (queries only, no labels) evaluated on half B vs from learn

| score | r10_half_B | nq | r10_half_B_none | r10_half_B_cal |
|---|---|---|---|---|
| uniform2 | 0.6616 |  |  |  |
| test_half_A |  | 250 | 0.7976 | 0.7796 |
| learn_same_size |  | 250 | 0.7980 | 0.7768 |
| learn_90k |  | 90000 | 0.7976 | 0.8008 |

## K08 synth s0: who loses under tiers: per-query recall change (tiers+cal vs uniform 2) vs query propensity mass of its true top-10

constant: mean_delta=0.1408
| hi_tier_share_of_true_top10 | nq | frac_lose | frac_gain | summary | cvar10_uniform | cvar10_tiers |
|---|---|---|---|---|---|---|
| [0.8,1.01) | 500 | 0.0720 | 0.7760 |  |  |  |
|  |  |  |  | 1 | 0.4200 | 0.5920 |

## K09 synth s0: propensity from query k-means centroids (m = 100 / 1k / 10k centroids, size-weighted) vs 90k raw queries

| centroids | spearman_vs_90k | r10_val | r10 | r100 | r1 | r10_rerank100 | source |
|---|---|---|---|---|---|---|---|
| 100 | 0.4610 | 0.7349 | 0.7272 | 0.7207 | 0.6620 | 0.9978 |  |
| 1000 | 0.6094 | 0.7647 | 0.7638 | 0.7653 | 0.6880 | 0.9996 |  |
| 10000 | 0.8479 | 0.7971 | 0.7902 | 0.8180 | 0.7080 | 1.0000 |  |
| 0 |  | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 | 90k_raw |

## K10 synth s0: hi-tier stability: Jaccard of hi-tier sets from disjoint calibration halves at f = 0.05 / 0.1 / 0.25 / 0.5

| f | jaccard | random_baseline |
|---|---|---|
| 0.0500 | 0.9822 | 0.0256 |
| 0.1000 | 0.9646 | 0.0526 |
| 0.2500 | 0.9342 | 0.1429 |
| 0.5000 | 0.8769 | 0.3333 |
