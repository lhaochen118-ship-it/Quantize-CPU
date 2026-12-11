# Direction results (5 jobs)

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

## L01 synth s0: merge rule x calibration for 1/3 tiers: recall@10 after exact rerank of L = 100 / 200 / 400 vs uniform 2-bit

| plan | rule | cal | L | r10_rerank100 | r100_in_list100 | cal_chosen | diag | base | avgbits | val_r10 | r10_rerank200 | r100_in_list200 | r10_rerank400 | r100_in_list400 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform2 | score | none | 100 | 0.9928 | 0.7236 |  |  |  |  |  |  |  |  |  |
| 1/3@0.5 | score | none | 100 | 1.0000 | 0.8455 | none |  |  |  |  |  |  |  |  |
| 1/3@0.5 | z | none | 100 | 0.9974 | 0.4879 | none |  |  |  |  |  |  |  |  |
| 1/3@0.5 | rank | none | 100 | 0.9970 | 0.4927 | none |  |  |  |  |  |  |  |  |
| 1/3@0.5 | score | item_unbiased | 100 | 1.0000 | 0.8390 | item_unbiased |  |  |  |  |  |  |  |  |
| 1/3@0.5 | z | item_unbiased | 100 | 0.9988 | 0.4891 | item_unbiased |  |  |  |  |  |  |  |  |
| 1/3@0.5 | rank | item_unbiased | 100 | 0.9988 | 0.4929 | item_unbiased |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  | item_ls | cal_choice | iso_identity | 2.0000 | 0.8027 |  |  |  |  |
| 1/3@0.5 | score | val | 100 | 1.0000 | 0.8507 | item_ls |  |  |  |  |  |  |  |  |
| 1/3@0.5 | z | val | 100 | 0.9984 | 0.4885 | item_ls |  |  |  |  |  |  |  |  |
| 1/3@0.5 | rank | val | 100 | 0.9984 | 0.4929 | item_ls |  |  |  |  |  |  |  |  |
| uniform2 | score | none | 200 |  |  |  |  |  |  |  | 0.9980 | 0.9141 |  |  |
| 1/3@0.5 | score | none | 200 |  |  | none |  |  |  |  | 1.0000 | 0.9880 |  |  |
| 1/3@0.5 | z | none | 200 |  |  | none |  |  |  |  | 1.0000 | 0.8573 |  |  |
| 1/3@0.5 | rank | none | 200 |  |  | none |  |  |  |  | 1.0000 | 0.8457 |  |  |
| 1/3@0.5 | score | item_unbiased | 200 |  |  | item_unbiased |  |  |  |  | 1.0000 | 0.9858 |  |  |
| 1/3@0.5 | z | item_unbiased | 200 |  |  | item_unbiased |  |  |  |  | 1.0000 | 0.8606 |  |  |
| 1/3@0.5 | rank | item_unbiased | 200 |  |  | item_unbiased |  |  |  |  | 1.0000 | 0.8504 |  |  |
| 1/3@0.5 | score | val | 200 |  |  | item_ls |  |  |  |  | 1.0000 | 0.9891 |  |  |
| 1/3@0.5 | z | val | 200 |  |  | item_ls |  |  |  |  | 1.0000 | 0.8620 |  |  |
| 1/3@0.5 | rank | val | 200 |  |  | item_ls |  |  |  |  | 1.0000 | 0.8509 |  |  |
| uniform2 | score | none | 400 |  |  |  |  |  |  |  |  |  | 0.9990 | 0.9826 |
| 1/3@0.5 | score | none | 400 |  |  | none |  |  |  |  |  |  | 1.0000 | 0.9994 |
| 1/3@0.5 | z | none | 400 |  |  | none |  |  |  |  |  |  | 1.0000 | 0.9912 |
| 1/3@0.5 | rank | none | 400 |  |  | none |  |  |  |  |  |  | 1.0000 | 0.9881 |
| 1/3@0.5 | score | item_unbiased | 400 |  |  | item_unbiased |  |  |  |  |  |  | 1.0000 | 0.9992 |
| 1/3@0.5 | z | item_unbiased | 400 |  |  | item_unbiased |  |  |  |  |  |  | 1.0000 | 0.9919 |
| 1/3@0.5 | rank | item_unbiased | 400 |  |  | item_unbiased |  |  |  |  |  |  | 1.0000 | 0.9895 |
| 1/3@0.5 | score | val | 400 |  |  | item_ls |  |  |  |  |  |  | 1.0000 | 0.9995 |
| 1/3@0.5 | z | val | 400 |  |  | item_ls |  |  |  |  |  |  | 1.0000 | 0.9918 |
| 1/3@0.5 | rank | val | 400 |  |  | item_ls |  |  |  |  |  |  | 1.0000 | 0.9893 |

## L03 synth s0: plan chosen on Q_val for recall AFTER rerank (L = 100) vs for code-only recall: does the choice change?

| plan | cal | avgbits | r10_val | r10 | r100 | r1 | r10_rerank100 | r10_rerank100_val | diag | base | cal_chosen | val_r10 | summary | budget |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (1, 3, 0.5) | none | 2.0000 | 0.7967 | 0.7888 | 0.8455 | 0.6920 | 1.0000 | 1.0000 |  |  |  |  |  |  |
| (1, 3, 0.5) | item_unbiased | 2.0000 | 0.8004 | 0.7936 | 0.8390 | 0.7120 | 1.0000 | 0.9999 |  |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  |  | cal_choice | iso_identity | item_ls | 0.8027 |  |  |
| (1, 3, 0.5) | val | 2.0000 | 0.8027 | 0.7950 | 0.8507 | 0.7180 | 1.0000 | 0.9999 |  |  |  |  |  |  |
| (1, 4, 0.3333333333333333) | none | 2.0000 | 0.8773 | 0.8754 | 0.9108 | 0.8360 | 1.0000 | 1.0000 |  |  |  |  |  |  |
| (1, 4, 0.3333333333333333) | item_unbiased | 2.0000 | 0.8760 | 0.8716 | 0.8740 | 0.8560 | 1.0000 | 1.0000 |  |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  |  | cal_choice | iso_identity | item_ls | 0.8832 |  |  |
| (1, 4, 0.3333333333333333) | val | 2.0000 | 0.8832 | 0.8768 | 0.9139 | 0.8520 | 1.0000 | 1.0000 |  |  |  |  |  |  |
| (2, 3, 0.0) | none | 2.0000 | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 | 0.9944 |  |  |  |  |  |  |
| (2, 3, 0.0) | item_unbiased | 2.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | 0.9950 |  |  |  |  |  |  |
|  |  | 2.0000 |  |  |  |  |  |  | cal_choice | iso_identity | item_unbiased | 0.6581 |  |  |
| (2, 3, 0.0) | val | 2.0000 | 0.6581 | 0.6566 | 0.7294 | 0.5540 | 0.9930 | 0.9950 |  |  |  |  |  |  |
| (1, 3, 0.25) | none | 1.5000 | 0.7967 | 0.7888 | 0.8449 | 0.6920 | 1.0000 | 1.0000 |  |  |  |  |  |  |
| (1, 3, 0.25) | item_unbiased | 1.5000 | 0.7905 | 0.7856 | 0.7931 | 0.7080 | 0.9998 | 0.9999 |  |  |  |  |  |  |
|  |  | 1.5000 |  |  |  |  |  |  | cal_choice | iso_identity | item_ls | 0.8027 |  |  |
| (1, 3, 0.25) | val | 1.5000 | 0.8027 | 0.7952 | 0.8499 | 0.7180 | 1.0000 | 0.9999 |  |  |  |  |  |  |
| (1, 2, 0.0) | none | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 | 0.8835 |  |  |  |  |  |  |
| (1, 2, 0.0) | item_unbiased | 1.0000 | 0.4330 | 0.4180 | 0.5160 | 0.2640 | 0.8788 | 0.8832 |  |  |  |  |  |  |
|  |  | 1.0000 |  |  |  |  |  |  | cal_choice | iso_identity | none | 0.4353 |  |  |
| (1, 2, 0.0) | val | 1.0000 | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 | 0.8835 |  |  |  |  |  |  |
| (1, 3, 0.25) | val |  |  | 0.7952 |  |  | 1.0000 |  |  |  |  |  | r10_val | 1.5000 |
| (1, 3, 0.5) | val |  |  | 0.7950 |  |  | 1.0000 |  |  |  |  |  | r10_val | 2.0000 |
| (1, 3, 0.25) | none |  |  | 0.7888 |  |  | 1.0000 |  |  |  |  |  | r10_rerank100_val | 1.5000 |
| (1, 3, 0.5) | none |  |  | 0.7888 |  |  | 1.0000 |  |  |  |  |  | r10_rerank100_val | 2.0000 |

## M01 synth s0: random 1/3 tiers (no propensity): does calibration alone close the gap to uniform 2-bit? (isolates calibration)

| base | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| iso_identity | random1/3@0.5 | none | 0.6041 | 0.6042 | 0.6062 | 0.5520 | 0.8762 |  |  |  |  |
| iso_identity | random1/3@0.5 | tier_ls | 0.6043 | 0.6042 | 0.6067 | 0.5520 | 0.8764 |  |  |  |  |
| iso_identity | random1/3@0.5 | tier_unbiased | 0.4998 | 0.4952 | 0.6129 | 0.3780 | 0.9626 |  |  |  |  |
| iso_identity | random1/3@0.5 | item_unbiased | 0.4956 | 0.4948 | 0.6133 | 0.3840 | 0.9634 |  |  |  |  |
| iso_identity | random1/3@0.5 | item_ls | 0.6063 | 0.6062 | 0.6085 | 0.5620 | 0.8770 |  |  |  |  |
| iso_identity | random1/3@0.5 | affine | 0.6468 | 0.6432 | 0.6729 | 0.5580 | 0.9280 |  |  |  |  |
| iso_identity |  |  |  |  |  |  |  | cal_choice | 2.0000 | affine | 0.6468 |
| iso_identity | random1/3@0.5 | val | 0.6468 | 0.6432 | 0.6729 | 0.5580 | 0.9280 |  |  | affine |  |
| iso_identity | uniform2 | none | 0.6509 | 0.6528 | 0.7236 | 0.5000 | 0.9928 |  |  |  |  |
| iso_identity | uniform1 | none | 0.4353 | 0.4190 | 0.5173 | 0.2660 | 0.8784 |  |  |  |  |
| rand | random1/3@0.5 | none | 0.3925 | 0.3940 | 0.4572 | 0.2000 | 0.5956 |  |  |  |  |
| rand | random1/3@0.5 | tier_ls | 0.3923 | 0.3942 | 0.4552 | 0.2000 | 0.5892 |  |  |  |  |
| rand | random1/3@0.5 | tier_unbiased | 0.3403 | 0.3406 | 0.4284 | 0.1640 | 0.6816 |  |  |  |  |
| rand | random1/3@0.5 | item_unbiased | 0.5100 | 0.5014 | 0.6176 | 0.2940 | 0.9608 |  |  |  |  |
| rand | random1/3@0.5 | item_ls | 0.5701 | 0.5726 | 0.6187 | 0.4220 | 0.8954 |  |  |  |  |
| rand | random1/3@0.5 | affine | 0.3921 | 0.3940 | 0.4614 | 0.2000 | 0.6110 |  |  |  |  |
| rand |  |  |  |  |  |  |  | cal_choice | 2.0000 | item_ls | 0.5701 |
| rand | random1/3@0.5 | val | 0.5701 | 0.5726 | 0.6187 | 0.4220 | 0.8954 |  |  | item_ls |  |
| rand | uniform2 | none | 0.3351 | 0.3376 | 0.5242 | 0.1440 | 0.7800 |  |  |  |  |
| rand | uniform1 | none | 0.0585 | 0.0570 | 0.1722 | 0.0140 | 0.2916 |  |  |  |  |
| joint_qaware | random1/3@0.5 | none | 0.7973 | 0.7964 | 0.9117 | 0.5860 | 0.9938 |  |  |  |  |
| joint_qaware | random1/3@0.5 | tier_ls | 0.7974 | 0.7968 | 0.9115 | 0.5880 | 0.9940 |  |  |  |  |
| joint_qaware | random1/3@0.5 | tier_unbiased | 0.7982 | 0.7948 | 0.9127 | 0.5860 | 0.9938 |  |  |  |  |
| joint_qaware | random1/3@0.5 | item_unbiased | 0.8539 | 0.8496 | 0.9174 | 0.7200 | 0.9980 |  |  |  |  |
| joint_qaware | random1/3@0.5 | item_ls | 0.8515 | 0.8462 | 0.9168 | 0.7100 | 0.9976 |  |  |  |  |
| joint_qaware | random1/3@0.5 | affine | 0.7996 | 0.7954 | 0.9118 | 0.5860 | 0.9940 |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  | cal_choice | 2.0000 | item_unbiased | 0.8539 |
| joint_qaware | random1/3@0.5 | val | 0.8539 | 0.8496 | 0.9174 | 0.7200 | 0.9980 |  |  | item_unbiased |  |
| joint_qaware | uniform2 | none | 0.8120 | 0.8056 | 0.9237 | 0.5840 | 0.9930 |  |  |  |  |
| joint_qaware | uniform1 | none | 0.7565 | 0.7540 | 0.8782 | 0.5520 | 0.9914 |  |  |  |  |

## T05 synth s0: calibration under drift: affine calibration fitted on seen-cluster queries vs query-free item_unbiased, on held-out clusters

| split | cal | r10 | diag | base | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|
| seen | none | 0.7967 |  |  |  |  |  |
| seen | affine | 0.7967 |  |  |  |  |  |
|  |  |  | cal_choice | iso_identity | 2.0000 | item_ls | 0.8027 |
| seen | val | 0.8050 |  |  |  |  |  |
| held_out | none | 0.7815 |  |  |  |  |  |
| held_out | affine | 0.7815 |  |  |  |  |  |
| held_out | val | 0.7857 |  |  |  |  |  |
