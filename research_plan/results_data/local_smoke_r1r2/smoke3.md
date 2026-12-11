# Direction results (27 jobs)

## K04 synth s0: controlled modality gap: queries moved toward the item distribution, q_t = (1-t) q + t x_rand; tier gain vs t

| t | gini_N10 | skew_N10 | uniform2 | tiers_none | tiers_unb | tiers_aff | tiers_val |
|---|---|---|---|---|---|---|---|
| 0.0000 | 0.9876 | 25.7910 | 0.6528 | 0.7888 | 0.7932 | 0.7888 | 0.7950 |
| 0.2500 | 0.9827 | 24.3962 | 0.6682 | 0.7998 | 0.8094 | 0.8000 | 0.8098 |
| 0.5000 | 0.9701 | 23.8346 | 0.7330 | 0.8396 | 0.8580 | 0.8444 | 0.8580 |
| 0.7500 | 0.9664 | 23.0392 | 0.7770 | 0.8458 | 0.8740 | 0.8572 | 0.8740 |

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

## K07 synth s0: learn -> test shift: propensity from test-query half A (queries only, no labels) evaluated on half B vs from learn

| score | r10_half_B | nq | r10_half_B_none | r10_half_B_cal |
|---|---|---|---|---|
| uniform2 | 0.6616 |  |  |  |
| test_half_A |  | 250 | 0.7976 | 0.8004 |
| learn_same_size |  | 250 | 0.7980 | 0.8004 |
| learn_90k |  | 90000 | 0.7976 | 0.8008 |

## K08 synth s0: who loses under tiers: per-query recall change (tiers+cal vs uniform 2) vs query propensity mass of its true top-10

constant: mean_delta=0.1422
| hi_tier_share_of_true_top10 | nq | frac_lose | frac_gain | summary | cvar10_uniform | cvar10_tiers |
|---|---|---|---|---|---|---|
| [0.8,1.01) | 500 | 0.0620 | 0.7840 |  |  |  |
|  |  |  |  | 1 | 0.4200 | 0.6080 |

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
| 1/3@0.5 | score | val | 100 | 1.0000 | 0.8507 |  |  |  |  |
| 1/3@0.5 | z | val | 100 | 0.9984 | 0.4885 |  |  |  |  |
| 1/3@0.5 | rank | val | 100 | 0.9984 | 0.4929 |  |  |  |  |
| uniform2 | score | none | 200 |  |  | 0.9980 | 0.9141 |  |  |
| 1/3@0.5 | score | none | 200 |  |  | 1.0000 | 0.9880 |  |  |
| 1/3@0.5 | z | none | 200 |  |  | 1.0000 | 0.8573 |  |  |
| 1/3@0.5 | rank | none | 200 |  |  | 1.0000 | 0.8457 |  |  |
| 1/3@0.5 | score | item_unbiased | 200 |  |  | 1.0000 | 0.9858 |  |  |
| 1/3@0.5 | z | item_unbiased | 200 |  |  | 1.0000 | 0.8606 |  |  |
| 1/3@0.5 | rank | item_unbiased | 200 |  |  | 1.0000 | 0.8504 |  |  |
| 1/3@0.5 | score | val | 200 |  |  | 1.0000 | 0.9891 |  |  |
| 1/3@0.5 | z | val | 200 |  |  | 1.0000 | 0.8620 |  |  |
| 1/3@0.5 | rank | val | 200 |  |  | 1.0000 | 0.8509 |  |  |
| uniform2 | score | none | 400 |  |  |  |  | 0.9990 | 0.9826 |
| 1/3@0.5 | score | none | 400 |  |  |  |  | 1.0000 | 0.9994 |
| 1/3@0.5 | z | none | 400 |  |  |  |  | 1.0000 | 0.9912 |
| 1/3@0.5 | rank | none | 400 |  |  |  |  | 1.0000 | 0.9881 |
| 1/3@0.5 | score | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.9992 |
| 1/3@0.5 | z | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.9919 |
| 1/3@0.5 | rank | item_unbiased | 400 |  |  |  |  | 1.0000 | 0.9895 |
| 1/3@0.5 | score | val | 400 |  |  |  |  | 1.0000 | 0.9995 |
| 1/3@0.5 | z | val | 400 |  |  |  |  | 1.0000 | 0.9918 |
| 1/3@0.5 | rank | val | 400 |  |  |  |  | 1.0000 | 0.9893 |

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
| (1, 3, 0.5) | val | 2.0000 | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | 0.9999 |  |  |
| (1, 4, 0.3333333333333333) | none | 2.0000 | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 | 1.0000 |  |  |
| (1, 4, 0.3333333333333333) | item_unbiased | 2.0000 | 0.8760 | 0.8716 | 0.8740 | 0.8560 | 1.0000 | 1.0000 |  |  |
| (1, 4, 0.3333333333333333) | val | 2.0000 | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 | 1.0000 |  |  |
| (2, 3, 0.0) | none | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 | 0.9944 |  |  |
| (2, 3, 0.0) | item_unbiased | 2.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | 0.9950 |  |  |
| (2, 3, 0.0) | val | 2.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | 0.9950 |  |  |
| (1, 3, 0.25) | none | 1.5000 | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 | 1.0000 |  |  |
| (1, 3, 0.25) | item_unbiased | 1.5000 | 0.7905 | 0.7856 | 0.7931 | 0.7080 | 0.9998 | 0.9999 |  |  |
| (1, 3, 0.25) | val | 1.5000 | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 | 0.9999 |  |  |
| (1, 2, 0.0) | none | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 | 0.8835 |  |  |
| (1, 2, 0.0) | item_unbiased | 1.0000 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 | 0.8832 |  |  |
| (1, 2, 0.0) | val | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 | 0.8835 |  |  |
| (1, 3, 0.25) | val |  |  | 0.7952 |  |  | 1.0000 |  | r10_val | 1.5000 |
| (1, 3, 0.5) | val |  |  | 0.7950 |  |  | 1.0000 |  | r10_val | 2.0000 |
| (1, 3, 0.25) | none |  |  | 0.7888 |  |  | 1.0000 |  | r10_rerank100_val | 1.5000 |
| (1, 3, 0.5) | none |  |  | 0.7888 |  |  | 1.0000 |  | r10_rerank100_val | 2.0000 |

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

## M01 synth s0: random 1/3 tiers (no propensity): does calibration alone close the gap to uniform 2-bit? (isolates calibration)

| base | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|---|
| iso_identity | random1/3@0.5 | none | 0.6041 | 0.6042 | 0.6062 | 0.5520 | 0.8762 |  |
| iso_identity | random1/3@0.5 | tier_ls | 0.6043 | 0.6042 | 0.6067 | 0.5520 | 0.8764 |  |
| iso_identity | random1/3@0.5 | tier_unbiased | 0.4998 | 0.4952 | 0.6129 | 0.3780 | 0.9626 |  |
| iso_identity | random1/3@0.5 | item_unbiased | 0.4956 | 0.4948 | 0.6133 | 0.3840 | 0.9634 |  |
| iso_identity | random1/3@0.5 | item_ls | 0.6063 | 0.6062 | 0.6085 | 0.5620 | 0.8770 |  |
| iso_identity | random1/3@0.5 | affine | 0.6468 | 0.6432 | 0.6729 | 0.5580 | 0.9280 |  |
| iso_identity | random1/3@0.5 | val | 0.6468 | 0.6432 | 0.6729 | 0.5580 | 0.9280 | affine |
| iso_identity | uniform2 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |
| iso_identity | uniform1 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |
| rand | random1/3@0.5 | none | 0.3925 | 0.3940 | 0.4572 | 0.2000 | 0.5956 |  |
| rand | random1/3@0.5 | tier_ls | 0.3923 | 0.3942 | 0.4552 | 0.2000 | 0.5892 |  |
| rand | random1/3@0.5 | tier_unbiased | 0.3403 | 0.3406 | 0.4284 | 0.1640 | 0.6816 |  |
| rand | random1/3@0.5 | item_unbiased | 0.5100 | 0.5014 | 0.6176 | 0.2940 | 0.9608 |  |
| rand | random1/3@0.5 | item_ls | 0.5701 | 0.5726 | 0.6187 | 0.4220 | 0.8954 |  |
| rand | random1/3@0.5 | affine | 0.3921 | 0.3940 | 0.4614 | 0.2000 | 0.6110 |  |
| rand | random1/3@0.5 | val | 0.5701 | 0.5726 | 0.6187 | 0.4220 | 0.8954 | item_ls |
| rand | uniform2 | none | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |  |
| rand | uniform1 | none | 0.0585 | 0.0570 | 0.1722 | 0.0140 | 0.2916 |  |
| joint_qaware | random1/3@0.5 | none | 0.7973 | 0.7964 | 0.9117 | 0.5860 | 0.9938 |  |
| joint_qaware | random1/3@0.5 | tier_ls | 0.7974 | 0.7968 | 0.9115 | 0.5880 | 0.9940 |  |
| joint_qaware | random1/3@0.5 | tier_unbiased | 0.7982 | 0.7948 | 0.9127 | 0.5860 | 0.9938 |  |
| joint_qaware | random1/3@0.5 | item_unbiased | 0.8539 | 0.8496 | 0.9174 | 0.7200 | 0.9980 |  |
| joint_qaware | random1/3@0.5 | item_ls | 0.8515 | 0.8462 | 0.9168 | 0.7100 | 0.9976 |  |
| joint_qaware | random1/3@0.5 | affine | 0.7996 | 0.7954 | 0.9118 | 0.5860 | 0.9940 |  |
| joint_qaware | random1/3@0.5 | val | 0.8539 | 0.8496 | 0.9174 | 0.7200 | 0.9980 | item_unbiased |
| joint_qaware | uniform2 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |
| joint_qaware | uniform1 | none | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |  |

## M03 synth s0: calibrated BTQ (empirical propensity) vs uncalibrated vs uniform, plans 1/2 1/3 1/4 2/3 2/4

| base | plan | avgbits | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|---|---|
| iso_identity | 1/2@0.500 | 1.5000 | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |
| iso_identity | 1/2@0.500 | 1.5000 | tier_ls | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |
| iso_identity | 1/2@0.500 | 1.5000 | tier_unbiased | 0.6507 | 0.6520 | 0.7177 | 0.5000 | 0.9924 |  |
| iso_identity | 1/2@0.500 | 1.5000 | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |
| iso_identity | 1/2@0.500 | 1.5000 | item_ls | 0.6560 | 0.6572 | 0.7285 | 0.5440 | 0.9934 |  |
| iso_identity | 1/2@0.500 | 1.5000 | affine | 0.6509 | 0.6528 | 0.7235 | 0.5000 | 0.9930 |  |
| iso_identity | 1/2@0.500 | 1.5000 | val | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 | item_unbiased |
| iso_identity | 1/3@0.500 | 2.0000 | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| iso_identity | 1/3@0.500 | 2.0000 | tier_ls | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| iso_identity | 1/3@0.500 | 2.0000 | tier_unbiased | 0.7961 | 0.7880 | 0.8347 | 0.6920 | 1.0000 |  |
| iso_identity | 1/3@0.500 | 2.0000 | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |
| iso_identity | 1/3@0.500 | 2.0000 | item_ls | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 |  |
| iso_identity | 1/3@0.500 | 2.0000 | affine | 0.7967 | 0.7888 | 0.8454 | 0.6920 | 1.0000 |  |
| iso_identity | 1/3@0.500 | 2.0000 | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |
| iso_identity | 1/4@0.333 | 2.0000 | none | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |
| iso_identity | 1/4@0.333 | 2.0000 | tier_ls | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |
| iso_identity | 1/4@0.333 | 2.0000 | tier_unbiased | 0.8721 | 0.8700 | 0.8728 | 0.8360 | 1.0000 |  |
| iso_identity | 1/4@0.333 | 2.0000 | item_unbiased | 0.8760 | 0.8716 | 0.8740 | 0.8560 | 1.0000 |  |
| iso_identity | 1/4@0.333 | 2.0000 | item_ls | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 |  |
| iso_identity | 1/4@0.333 | 2.0000 | affine | 0.8773 | 0.8754 | 0.9105 | 0.8360 | 1.0000 |  |
| iso_identity | 1/4@0.333 | 2.0000 | val | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 | item_ls |
| iso_identity | 2/3@0.500 | 2.5000 | none | 0.7967 | 0.7888 | 0.8456 | 0.6920 | 1.0000 |  |
| iso_identity | 2/3@0.500 | 2.5000 | tier_ls | 0.7967 | 0.7888 | 0.8456 | 0.6920 | 1.0000 |  |
| iso_identity | 2/3@0.500 | 2.5000 | tier_unbiased | 0.7967 | 0.7888 | 0.8453 | 0.6920 | 1.0000 |  |
| iso_identity | 2/3@0.500 | 2.5000 | item_unbiased | 0.8013 | 0.7942 | 0.8499 | 0.7120 | 1.0000 |  |
| iso_identity | 2/3@0.500 | 2.5000 | item_ls | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 |  |
| iso_identity | 2/3@0.500 | 2.5000 | affine | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| iso_identity | 2/3@0.500 | 2.5000 | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 | item_ls |
| iso_identity | 2/4@0.500 | 3.0000 | none | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |
| iso_identity | 2/4@0.500 | 3.0000 | tier_ls | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |
| iso_identity | 2/4@0.500 | 3.0000 | tier_unbiased | 0.8773 | 0.8754 | 0.9107 | 0.8360 | 1.0000 |  |
| iso_identity | 2/4@0.500 | 3.0000 | item_unbiased | 0.8811 | 0.8772 | 0.9138 | 0.8560 | 1.0000 |  |
| iso_identity | 2/4@0.500 | 3.0000 | item_ls | 0.8832 | 0.8768 | 0.9143 | 0.8520 | 1.0000 |  |
| iso_identity | 2/4@0.500 | 3.0000 | affine | 0.8773 | 0.8754 | 0.9111 | 0.8360 | 1.0000 |  |
| iso_identity | 2/4@0.500 | 3.0000 | val | 0.8832 | 0.8768 | 0.9143 | 0.8520 | 1.0000 | item_ls |
| iso_identity | 1/3@0.250 | 1.5000 | none | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 |  |
| iso_identity | 1/3@0.250 | 1.5000 | tier_ls | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 |  |
| iso_identity | 1/3@0.250 | 1.5000 | tier_unbiased | 0.7869 | 0.7816 | 0.7917 | 0.6880 | 0.9998 |  |
| iso_identity | 1/3@0.250 | 1.5000 | item_unbiased | 0.7905 | 0.7856 | 0.7931 | 0.7080 | 0.9998 |  |
| iso_identity | 1/3@0.250 | 1.5000 | item_ls | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 |  |
| iso_identity | 1/3@0.250 | 1.5000 | affine | 0.7967 | 0.7888 | 0.8440 | 0.6920 | 1.0000 |  |
| iso_identity | 1/3@0.250 | 1.5000 | val | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 | item_ls |
| iso_identity | uniform1 | 1.0000 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |
| iso_identity | uniform2 | 2.0000 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |
| iso_identity | uniform3 | 3.0000 | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| iso_identity | uniform4 | 4.0000 | none | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |
| joint_qaware | 1/2@0.500 | 1.5000 | none | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |
| joint_qaware | 1/2@0.500 | 1.5000 | tier_ls | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |
| joint_qaware | 1/2@0.500 | 1.5000 | tier_unbiased | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |
| joint_qaware | 1/2@0.500 | 1.5000 | item_unbiased | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 |  |
| joint_qaware | 1/2@0.500 | 1.5000 | item_ls | 0.8692 | 0.8670 | 0.9282 | 0.7180 | 0.9974 |  |
| joint_qaware | 1/2@0.500 | 1.5000 | affine | 0.8120 | 0.8056 | 0.9236 | 0.5840 | 0.9930 |  |
| joint_qaware | 1/2@0.500 | 1.5000 | val | 0.8709 | 0.8716 | 0.9284 | 0.7340 | 0.9978 | item_unbiased |
| joint_qaware | 1/3@0.500 | 2.0000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 1/3@0.500 | 2.0000 | tier_ls | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 1/3@0.500 | 2.0000 | tier_unbiased | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 1/3@0.500 | 2.0000 | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |
| joint_qaware | 1/3@0.500 | 2.0000 | item_ls | 0.8867 | 0.8810 | 0.9519 | 0.7220 | 0.9992 |  |
| joint_qaware | 1/3@0.500 | 2.0000 | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 1/3@0.500 | 2.0000 | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |
| joint_qaware | 1/4@0.333 | 2.0000 | none | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |
| joint_qaware | 1/4@0.333 | 2.0000 | tier_ls | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |
| joint_qaware | 1/4@0.333 | 2.0000 | tier_unbiased | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |
| joint_qaware | 1/4@0.333 | 2.0000 | item_unbiased | 0.8934 | 0.8902 | 0.9633 | 0.6800 | 0.9966 |  |
| joint_qaware | 1/4@0.333 | 2.0000 | item_ls | 0.8920 | 0.8888 | 0.9633 | 0.6860 | 0.9964 |  |
| joint_qaware | 1/4@0.333 | 2.0000 | affine | 0.8428 | 0.8370 | 0.9609 | 0.5620 | 0.9928 |  |
| joint_qaware | 1/4@0.333 | 2.0000 | val | 0.8934 | 0.8902 | 0.9633 | 0.6800 | 0.9966 | item_unbiased |
| joint_qaware | 2/3@0.500 | 2.5000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 2/3@0.500 | 2.5000 | tier_ls | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 2/3@0.500 | 2.5000 | tier_unbiased | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 2/3@0.500 | 2.5000 | item_unbiased | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 |  |
| joint_qaware | 2/3@0.500 | 2.5000 | item_ls | 0.8867 | 0.8810 | 0.9519 | 0.7220 | 0.9992 |  |
| joint_qaware | 2/3@0.500 | 2.5000 | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 2/3@0.500 | 2.5000 | val | 0.8872 | 0.8822 | 0.9520 | 0.7200 | 0.9992 | item_unbiased |
| joint_qaware | 2/4@0.500 | 3.0000 | none | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |
| joint_qaware | 2/4@0.500 | 3.0000 | tier_ls | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |
| joint_qaware | 2/4@0.500 | 3.0000 | tier_unbiased | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |
| joint_qaware | 2/4@0.500 | 3.0000 | item_unbiased | 0.8934 | 0.8902 | 0.9639 | 0.6800 | 0.9966 |  |
| joint_qaware | 2/4@0.500 | 3.0000 | item_ls | 0.8920 | 0.8888 | 0.9638 | 0.6860 | 0.9964 |  |
| joint_qaware | 2/4@0.500 | 3.0000 | affine | 0.8428 | 0.8370 | 0.9613 | 0.5620 | 0.9928 |  |
| joint_qaware | 2/4@0.500 | 3.0000 | val | 0.8934 | 0.8902 | 0.9639 | 0.6800 | 0.9966 | item_unbiased |
| joint_qaware | 1/3@0.250 | 1.5000 | none | 0.8350 | 0.8270 | 0.9466 | 0.6240 | 0.9962 |  |
| joint_qaware | 1/3@0.250 | 1.5000 | tier_ls | 0.8350 | 0.8270 | 0.9465 | 0.6240 | 0.9962 |  |
| joint_qaware | 1/3@0.250 | 1.5000 | tier_unbiased | 0.8350 | 0.8270 | 0.9467 | 0.6240 | 0.9962 |  |
| joint_qaware | 1/3@0.250 | 1.5000 | item_unbiased | 0.8872 | 0.8822 | 0.9508 | 0.7200 | 0.9992 |  |
| joint_qaware | 1/3@0.250 | 1.5000 | item_ls | 0.8867 | 0.8810 | 0.9507 | 0.7220 | 0.9992 |  |
| joint_qaware | 1/3@0.250 | 1.5000 | affine | 0.8350 | 0.8270 | 0.9467 | 0.6240 | 0.9962 |  |
| joint_qaware | 1/3@0.250 | 1.5000 | val | 0.8872 | 0.8822 | 0.9508 | 0.7200 | 0.9992 | item_unbiased |
| joint_qaware | uniform1 | 1.0000 | none | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |  |
| joint_qaware | uniform2 | 2.0000 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |
| joint_qaware | uniform3 | 3.0000 | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | uniform4 | 4.0000 | none | 0.8428 | 0.8370 | 0.9614 | 0.5620 | 0.9928 |  |

## P01 synth s0: error-aware tiers: score = propensity x (1-bit error - 3-bit error) vs propensity alone vs error alone

constant: plan=(1, 3, 0.5)
| score | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|
| propensity | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| propensity | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |
| err_gain | none | 0.7967 | 0.7888 | 0.8441 | 0.6920 | 1.0000 |  |
| err_gain | val | 0.8027 | 0.7950 | 0.8495 | 0.7180 | 1.0000 | item_ls |
| prop_x_gain | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| prop_x_gain | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |
| prop_x_sqrtgain | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| prop_x_sqrtgain | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |
| propensity | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| propensity | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |
| err_gain | none | 0.8365 | 0.8310 | 0.9457 | 0.6460 | 0.9982 |  |
| err_gain | val | 0.9089 | 0.9034 | 0.9501 | 0.8220 | 1.0000 | item_unbiased |
| prop_x_gain | none | 0.8388 | 0.8358 | 0.9494 | 0.6440 | 0.9982 |  |
| prop_x_gain | val | 0.9089 | 0.9042 | 0.9542 | 0.8220 | 1.0000 | item_unbiased |
| prop_x_sqrtgain | none | 0.7928 | 0.7912 | 0.9116 | 0.5460 | 0.9946 |  |
| prop_x_sqrtgain | val | 0.8587 | 0.8596 | 0.9180 | 0.7460 | 0.9982 | item_unbiased |

## P03 synth s0: four levels 1/2/3/4 by greedy marginal value (propensity x error reduction per bit) at 2 bits average vs two tiers

constant: avgbits=2.0000, cal=val
| variant | share | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|
| greedy_1234 | [11811, 1575, 1417, 5197] | 0.8832 | 0.8768 | 0.9135 | 0.8520 | 1.0000 | item_ls |
| (1, 3, 0.5) |  | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |
| (1, 2, 1.0) |  | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | item_unbiased |

## P07 synth s0: hybrid basis per tier: high tier joint_qaware, low tier iso 1-bit (different encoders), calibrated merge

| lo | hi | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|---|
| iso | joint | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| iso | joint | val | 0.8867 | 0.8810 | 0.9518 | 0.7220 | 0.9992 | item_ls |
| iso | joint | affine | 0.8350 | 0.8270 | 0.9475 | 0.6240 | 0.9962 |  |
| joint | iso | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| joint | iso | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 | item_ls |
| joint | iso | affine | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| joint | joint | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint | joint | val | 0.8867 | 0.8810 | 0.9519 | 0.7220 | 0.9992 | item_ls |
| joint | joint | affine | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| iso | iso | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| iso | iso | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |
| iso | iso | affine | 0.7967 | 0.7888 | 0.8454 | 0.6920 | 1.0000 |  |

## R04 synth s0: log-free tiers: score = <mq, x> (needs only the mean query) vs empirical / analytic propensity, calibrated merge

| score | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|---|
| mean_proj | (1, 3, 0.5) | none | 0.6784 | 0.6722 | 0.7205 | 0.6160 | 0.8916 |  |
| mean_proj | (1, 3, 0.5) | item_unbiased | 0.5815 | 0.5672 | 0.6813 | 0.4480 | 0.9684 |  |
| mean_proj | (1, 3, 0.5) | val | 0.7027 | 0.6912 | 0.7542 | 0.6140 | 0.9390 | affine |
| mean_proj | (1, 2, 0.5) | none | 0.5791 | 0.5834 | 0.6488 | 0.4720 | 0.9082 |  |
| mean_proj | (1, 2, 0.5) | item_unbiased | 0.5462 | 0.5376 | 0.6331 | 0.3960 | 0.9602 |  |
| mean_proj | (1, 2, 0.5) | val | 0.5941 | 0.5980 | 0.6675 | 0.4720 | 0.9404 | affine |
| mean_proj_from_100q | (1, 3, 0.5) | none | 0.6694 | 0.6568 | 0.7127 | 0.6100 | 0.9048 |  |
| mean_proj_from_100q | (1, 3, 0.5) | item_unbiased | 0.5969 | 0.5782 | 0.6853 | 0.4760 | 0.9698 |  |
| mean_proj_from_100q | (1, 3, 0.5) | val | 0.7027 | 0.6870 | 0.7476 | 0.6320 | 0.9430 | affine |
| mean_proj_from_100q | (1, 2, 0.5) | none | 0.5752 | 0.5710 | 0.6435 | 0.4580 | 0.9158 |  |
| mean_proj_from_100q | (1, 2, 0.5) | item_unbiased | 0.5499 | 0.5392 | 0.6315 | 0.4400 | 0.9608 |  |
| mean_proj_from_100q | (1, 2, 0.5) | val | 0.5937 | 0.5878 | 0.6634 | 0.4680 | 0.9430 | affine |
| analytic | (1, 3, 0.5) | none | 0.7968 | 0.7888 | 0.8432 | 0.6920 | 1.0000 |  |
| analytic | (1, 3, 0.5) | item_unbiased | 0.7882 | 0.7858 | 0.8214 | 0.7060 | 1.0000 |  |
| analytic | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8484 | 0.7180 | 1.0000 | item_ls |
| analytic | (1, 2, 0.5) | none | 0.6511 | 0.6528 | 0.7228 | 0.5000 | 0.9934 |  |
| analytic | (1, 2, 0.5) | item_unbiased | 0.6522 | 0.6530 | 0.7132 | 0.5520 | 0.9926 |  |
| analytic | (1, 2, 0.5) | val | 0.6562 | 0.6574 | 0.7275 | 0.5440 | 0.9934 | item_ls |
| empirical | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| empirical | (1, 3, 0.5) | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |
| empirical | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |
| empirical | (1, 2, 0.5) | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |
| empirical | (1, 2, 0.5) | item_unbiased | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 |  |
| empirical | (1, 2, 0.5) | val | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 | item_unbiased |
| uniform2 |  |  | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |

## R06 synth s0: query-mean channel + calibrated tiers (1/3 at 2 bits) vs tiers alone vs channel alone

| base | variant | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|---|
| iso_identity | channel+tiers | none | 0.8013 | 0.7942 | 0.8453 | 0.7340 | 0.6712 |  |
| iso_identity | channel+tiers | item_unbiased | 0.8054 | 0.7952 | 0.8385 | 0.7480 | 0.6712 |  |
| iso_identity | tiers | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |
| iso_identity | tiers | item_unbiased | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 |  |
| iso_identity | tiers | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |
| iso_identity | channel_uniform2 |  | 0.6570 | 0.6504 | 0.7298 | 0.4640 | 0.9918 |  |
| joint_qaware | channel+tiers | none | 0.8429 | 0.8382 | 0.9502 | 0.6580 | 0.6702 |  |
| joint_qaware | channel+tiers | item_unbiased | 0.8915 | 0.8944 | 0.9526 | 0.7980 | 0.6688 |  |
| joint_qaware | tiers | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | tiers | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |
| joint_qaware | tiers | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |
| joint_qaware | channel_uniform2 |  | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |  |

## S01 synth s0: stack v2 (joint + kappa* + tiers + calibration), all choices on Q_val, at 1.5 / 2 / 2.5 / 3 bits vs best uniform

| base | budget | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen | summary |
|---|---|---|---|---|---|---|---|---|---|---|
| joint_qaware | 1.5000 | (1, 2, 0.5) | none | 0.9157 | 0.9156 | 0.9365 | 0.8800 | 0.9996 |  |  |
| joint_qaware | 1.5000 | (1, 2, 0.5) | val | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 | item_unbiased |  |
| joint_qaware | 1.5000 | (1, 3, 0.25) | none | 0.9470 | 0.9426 | 0.9586 | 0.9200 | 1.0000 |  |  |
| joint_qaware | 1.5000 | (1, 3, 0.25) | val | 0.9476 | 0.9474 | 0.9596 | 0.9260 | 1.0000 | item_ls |  |
| joint_qaware | 1.5000 | (1, 3, 0.25) | val |  | 0.9474 | 0.9596 |  | 1.0000 |  | val_choice |
| joint_qaware | 2.0000 | (1, 3, 0.5) | none | 0.9470 | 0.9426 | 0.9599 | 0.9200 | 1.0000 |  |  |
| joint_qaware | 2.0000 | (1, 3, 0.5) | val | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 | item_ls |  |
| joint_qaware | 2.0000 | (1, 4, 0.3333333333333333) | none | 0.9678 | 0.9684 | 0.9743 | 0.9380 | 1.0000 |  |  |
| joint_qaware | 2.0000 | (1, 4, 0.3333333333333333) | val | 0.9694 | 0.9696 | 0.9752 | 0.9480 | 1.0000 | item_ls |  |
| joint_qaware | 2.0000 | (2, 2, 0.0) | none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |  |  |
| joint_qaware | 2.0000 | (2, 2, 0.0) | val | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 | item_unbiased |  |
| joint_qaware | 2.0000 | (1, 4, 0.3333333333333333) | val |  | 0.9696 | 0.9752 |  | 1.0000 |  | val_choice |
| joint_qaware | 2.5000 | (2, 3, 0.5) | none | 0.9470 | 0.9426 | 0.9600 | 0.9200 | 1.0000 |  |  |
| joint_qaware | 2.5000 | (2, 3, 0.5) | val | 0.9476 | 0.9474 | 0.9607 | 0.9260 | 1.0000 | item_ls |  |
| joint_qaware | 2.5000 | (1, 4, 0.5) | none | 0.9678 | 0.9684 | 0.9746 | 0.9380 | 1.0000 |  |  |
| joint_qaware | 2.5000 | (1, 4, 0.5) | val | 0.9694 | 0.9696 | 0.9755 | 0.9480 | 1.0000 | item_ls |  |
| joint_qaware | 2.5000 | (1, 4, 0.5) | val |  | 0.9696 | 0.9755 |  | 1.0000 |  | val_choice |
| joint_qaware | 3.0000 | (2, 4, 0.5) | none | 0.9678 | 0.9684 | 0.9746 | 0.9380 | 1.0000 |  |  |
| joint_qaware | 3.0000 | (2, 4, 0.5) | val | 0.9694 | 0.9696 | 0.9756 | 0.9480 | 1.0000 | item_ls |  |
| joint_qaware | 3.0000 | (3, 3, 0.0) | none | 0.9470 | 0.9426 | 0.9600 | 0.9200 | 1.0000 |  |  |
| joint_qaware | 3.0000 | (3, 3, 0.0) | val | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 | item_ls |  |
| joint_qaware | 3.0000 | (2, 4, 0.5) | val |  | 0.9696 | 0.9756 |  | 1.0000 |  | val_choice |
| iso_identity | 1.5000 | (1, 2, 0.5) | none | 0.6509 | 0.6528 | 0.7238 | 0.5000 | 0.9930 |  |  |
| iso_identity | 1.5000 | (1, 2, 0.5) | val | 0.6579 | 0.6562 | 0.7227 | 0.5540 | 0.9928 | item_unbiased |  |
| iso_identity | 1.5000 | (1, 3, 0.25) | none | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 |  |  |
| iso_identity | 1.5000 | (1, 3, 0.25) | val | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 | item_ls |  |
| iso_identity | 1.5000 | (1, 3, 0.25) | val |  | 0.7952 | 0.8499 |  | 1.0000 |  | val_choice |
| iso_identity | 2.0000 | (1, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |
| iso_identity | 2.0000 | (1, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | item_ls |  |
| iso_identity | 2.0000 | (1, 4, 0.3333333333333333) | none | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 |  |  |
| iso_identity | 2.0000 | (1, 4, 0.3333333333333333) | val | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 | item_ls |  |
| iso_identity | 2.0000 | (2, 2, 0.0) | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |
| iso_identity | 2.0000 | (2, 2, 0.0) | val | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | item_unbiased |  |
| iso_identity | 2.0000 | (1, 4, 0.3333333333333333) | val |  | 0.8768 | 0.9139 |  | 1.0000 |  | val_choice |
| iso_identity | 2.5000 | (2, 3, 0.5) | none | 0.7967 | 0.7888 | 0.8456 | 0.6920 | 1.0000 |  |  |
| iso_identity | 2.5000 | (2, 3, 0.5) | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 | item_ls |  |
| iso_identity | 2.5000 | (1, 4, 0.5) | none | 0.8773 | 0.8754 | 0.9111 | 0.8360 | 1.0000 |  |  |
| iso_identity | 2.5000 | (1, 4, 0.5) | val | 0.8832 | 0.8768 | 0.9142 | 0.8520 | 1.0000 | item_ls |  |
| iso_identity | 2.5000 | (1, 4, 0.5) | val |  | 0.8768 | 0.9142 |  | 1.0000 |  | val_choice |
| iso_identity | 3.0000 | (2, 4, 0.5) | none | 0.8773 | 0.8754 | 0.9112 | 0.8360 | 1.0000 |  |  |
| iso_identity | 3.0000 | (2, 4, 0.5) | val | 0.8832 | 0.8768 | 0.9143 | 0.8520 | 1.0000 | item_ls |  |
| iso_identity | 3.0000 | (3, 3, 0.0) | none | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 |  |  |
| iso_identity | 3.0000 | (3, 3, 0.0) | val | 0.8027 | 0.7950 | 0.8508 | 0.7180 | 1.0000 | item_ls |  |
| iso_identity | 3.0000 | (2, 4, 0.5) | val |  | 0.8768 | 0.9143 |  | 1.0000 |  | val_choice |

## S02 synth s0: 2^4 factorial at 2 bits: basis {rand, joint} x kappa {1, kappa*} x tiers {uniform, 1/3} x calibration {none, item}

| base | kappa | tiers | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|---|---|
| rand | 1 | uniform | none | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |  |
| rand | 1 | uniform | item_unbiased | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 |  |
| rand | 1 | uniform | val | 0.6178 | 0.6130 | 0.7194 | 0.4360 | 0.9854 | item_unbiased |
| rand | 1 | tiers | none | 0.5385 | 0.5318 | 0.7211 | 0.2700 | 0.9306 |  |
| rand | 1 | tiers | item_unbiased | 0.7248 | 0.7150 | 0.8144 | 0.5320 | 0.9960 |  |
| rand | 1 | tiers | val | 0.7248 | 0.7150 | 0.8144 | 0.5320 | 0.9960 | item_unbiased |
| rand | star | uniform | none | 0.4771 | 0.4746 | 0.6456 | 0.2160 | 0.9194 |  |
| rand | star | uniform | item_unbiased | 0.6614 | 0.6538 | 0.7338 | 0.4840 | 0.9936 |  |
| rand | star | uniform | val | 0.6614 | 0.6538 | 0.7338 | 0.4840 | 0.9936 | item_unbiased |
| rand | star | tiers | none | 0.7281 | 0.7212 | 0.8282 | 0.5060 | 0.9946 |  |
| rand | star | tiers | item_unbiased | 0.7971 | 0.7858 | 0.8405 | 0.6800 | 0.9996 |  |
| rand | star | tiers | val | 0.7971 | 0.7858 | 0.8405 | 0.6800 | 0.9996 | item_unbiased |
| joint_qaware | 1 | uniform | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |
| joint_qaware | 1 | uniform | item_unbiased | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 |  |
| joint_qaware | 1 | uniform | val | 0.8709 | 0.8716 | 0.9285 | 0.7340 | 0.9978 | item_unbiased |
| joint_qaware | 1 | tiers | none | 0.8350 | 0.8270 | 0.9477 | 0.6240 | 0.9962 |  |
| joint_qaware | 1 | tiers | item_unbiased | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 |  |
| joint_qaware | 1 | tiers | val | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |
| joint_qaware | star | uniform | none | 0.9157 | 0.9156 | 0.9366 | 0.8800 | 0.9996 |  |
| joint_qaware | star | uniform | item_unbiased | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 |  |
| joint_qaware | star | uniform | val | 0.9185 | 0.9188 | 0.9372 | 0.8860 | 0.9996 | item_unbiased |
| joint_qaware | star | tiers | none | 0.9470 | 0.9426 | 0.9599 | 0.9200 | 1.0000 |  |
| joint_qaware | star | tiers | item_unbiased | 0.9475 | 0.9478 | 0.9606 | 0.9240 | 1.0000 |  |
| joint_qaware | star | tiers | val | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 | item_ls |

## S06 synth s0: very low budgets: 1.0 / 1.25 bits: (1,2,.25) tiers + calibration, joint 1-bit + factor, iso 1-bit + factor

| base | avgbits | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|---|---|---|
| joint_qaware | 1.0000 | uniform1 | none | 0.8581 | 0.8616 | 0.8918 | 0.8000 | 0.9988 |  |
| joint_qaware | 1.2500 | (1,2,0.25) | none | 0.9157 | 0.9156 | 0.9355 | 0.8800 | 0.9996 |  |
| joint_qaware | 1.0000 | uniform1 | item_unbiased | 0.8621 | 0.8650 | 0.8929 | 0.8300 | 0.9994 |  |
| joint_qaware | 1.2500 | (1,2,0.25) | item_unbiased | 0.9185 | 0.9188 | 0.9361 | 0.8860 | 0.9996 |  |
| joint_qaware | 1.0000 | uniform1 | val | 0.8622 | 0.8636 | 0.8931 | 0.8280 | 0.9994 | item_ls |
| joint_qaware | 1.2500 | (1,2,0.25) | val | 0.9185 | 0.9188 | 0.9361 | 0.8860 | 0.9996 | item_unbiased |
| iso_identity | 1.0000 | uniform1 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |
| iso_identity | 1.2500 | (1,2,0.25) | none | 0.6509 | 0.6528 | 0.7246 | 0.5000 | 0.9934 |  |
| iso_identity | 1.0000 | uniform1 | item_unbiased | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 |  |
| iso_identity | 1.2500 | (1,2,0.25) | item_unbiased | 0.6529 | 0.6528 | 0.6957 | 0.5520 | 0.9922 |  |
| iso_identity | 1.0000 | uniform1 | val | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 | none |
| iso_identity | 1.2500 | (1,2,0.25) | val | 0.6560 | 0.6572 | 0.7288 | 0.5440 | 0.9934 | item_ls |

## S08 synth s0: per-tier kappa + calibration: (kappa_lo, kappa_hi) grid chosen on Q_val with val-chosen calibration, joint basis, 1/3 tiers

| k_lo | k_hi | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen | summary | best_test |
|---|---|---|---|---|---|---|---|---|---|
| 1.0000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |  |  |
| 1.0000 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 | item_unbiased |  |  |
| 1.0000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 | item_ls |  |  |
| 1.2500 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |  |  |
| 1.2500 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 | item_unbiased |  |  |
| 1.2500 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 | item_ls |  |  |
| 1.5000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |  |  |
| 1.5000 | 1.2500 | 0.9384 | 0.9358 | 0.9615 | 0.8840 | 1.0000 | item_unbiased |  |  |
| 1.5000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 | item_ls |  |  |
| 2.0000 | 1.0000 | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |  |  |
| 2.0000 | 1.2500 | 0.9384 | 0.9358 | 0.9614 | 0.8840 | 1.0000 | item_unbiased |  |  |
| 2.0000 | 1.5000 | 0.9476 | 0.9474 | 0.9606 | 0.9260 | 1.0000 | item_ls |  |  |
| 1.0000 | 1.5000 |  | 0.9474 |  |  |  |  | val_choice | 0.9474 |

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

| variant | r10_val | r10 | r100 | r1 | r10_rerank100 | cal_chosen |
|---|---|---|---|---|---|---|
| joint_uniform2 | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |
| joint_tiers_cal | 0.8872 | 0.8822 | 0.9519 | 0.7200 | 0.9992 | item_unbiased |
| joint_uniform2+channel | 0.8233 | 0.8252 | 0.9260 | 0.6420 | 0.9948 |  |
| joint_uniform2+channel+factor | 0.8744 | 0.8818 | 0.9305 | 0.7700 | 0.9988 |  |

## T01 synth s0: drift: propensity from half of 16 query clusters; test on test queries of the held-out clusters vs of the seen clusters

| split | nq | uniform2 | tiers | tiers_cal |
|---|---|---|---|---|
| seen_clusters | 241 | 0.6726 | 0.7967 | 0.8050 |
| held_out_clusters | 259 | 0.6344 | 0.7815 | 0.7857 |

## T05 synth s0: calibration under drift: affine calibration fitted on seen-cluster queries vs query-free item_unbiased, on held-out clusters

| split | cal | r10 |
|---|---|---|
| seen | none | 0.7967 |
| seen | affine | 0.7967 |
| seen | val | 0.8050 |
| held_out | none | 0.7815 |
| held_out | affine | 0.7815 |
| held_out | val | 0.7857 |

## T07 synth s0: worst subgroup: test queries whose true top-10 is >= 50% low-tier items; recall uniform vs tiers vs tiers+cal (+ bootstrap CI)

| subgroup_size |
|---|
| 0 |

## U01 synth s0: database size: n = 10% / 30% / 100% (exact GT recomputed): calibration gain and calibrated tier gain vs n

| base | n_frac | n_items | uniform2 | uniform2_cal | tiers | tiers_cal |
|---|---|---|---|---|---|---|
| iso_identity | 0.1000 | 2000 | 0.7218 | 0.7254 | 0.8364 | 0.8436 |
| joint_qaware | 0.1000 | 2000 | 0.9174 | 0.9252 | 0.9350 | 0.9424 |
| iso_identity | 0.3000 | 6000 | 0.6706 | 0.6792 | 0.8120 | 0.8214 |
| joint_qaware | 0.3000 | 6000 | 0.9022 | 0.9114 | 0.9130 | 0.9250 |
| iso_identity | 1.0000 | 20000 | 0.6528 | 0.6566 | 0.7888 | 0.7950 |
| joint_qaware | 1.0000 | 20000 | 0.8056 | 0.8716 | 0.8270 | 0.8822 |

## U05 synth s0: tier gain vs bit budget: calibrated (lo, lo+2, 0.5) tiers at 2 / 3 / 4 / 5 bits vs uniform at the same budget

| budget | uniform | uniform_cal | tiers_cal | tiers |
|---|---|---|---|---|
| 2 | 0.6528 | 0.6566 | 0.7950 | 0.7888 |
| 3 | 0.7888 | 0.7950 | 0.8768 | 0.8754 |
| 4 | 0.8754 | 0.8768 | 0.9320 | 0.9300 |
| 5 | 0.9300 | 0.9320 | 0.9596 | 0.9562 |

## U10 synth s0: recall-vs-memory frontier (bits incl. side floats) over {iso, joint} x {uniform B, +factor, tiers+cal, +channel}

| base | config | bits | r10 |
|---|---|---|---|
| iso_identity | uniform | 1.0000 | 0.4190 |
| iso_identity | uniform+factor | 1.1600 | 0.4190 |
| iso_identity | uniform+channel | 1.1600 | 0.4334 |
| iso_identity | uniform | 2.0000 | 0.6528 |
| iso_identity | uniform+factor | 2.1600 | 0.6566 |
| iso_identity | uniform+channel | 2.1600 | 0.6504 |
| iso_identity | tiers+factor | 2.1600 | 0.7950 |
| iso_identity | uniform | 3.0000 | 0.7888 |
| iso_identity | uniform+factor | 3.1600 | 0.7950 |
| iso_identity | uniform+channel | 3.1600 | 0.7942 |
| iso_identity | tiers+factor | 3.1600 | 0.8768 |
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
