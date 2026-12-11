# Direction results (13 jobs)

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

## N08 synth s0: per-query adaptive rerank depth from the GT-free formula (smallest L with predicted recall >= t) vs fixed L, same mean L

| target | mean_L | r10_adaptive | r10_fixed_same_mean_L | cvar10_adaptive | cvar10_fixed |
|---|---|---|---|---|---|
| 0.9000 | 17.5600 | 0.8718 | 0.8856 | 0.6740 | 0.6820 |
| 0.9500 | 20.5800 | 0.9028 | 0.9046 | 0.7280 | 0.7200 |
| 0.9800 | 23.0700 | 0.9154 | 0.9190 | 0.7520 | 0.7380 |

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
