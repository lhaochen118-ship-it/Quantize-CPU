# Direction results (1 jobs)

## M01 deep_n50000 s0: random 1/3 tiers (no propensity): does calibration alone close the gap to uniform 2-bit? (isolates calibration)

| base | plan | cal | r10_val | r10 | r100 | r1 | r10_rerank100 | diag | cands | avgbits | cal_chosen | val_r10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iso_identity | random1/3@0.5 | none | 0.4576 | 0.4562 | 0.5096 | 0.3420 | 0.5855 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | tier_ls | 0.4576 | 0.4562 | 0.5107 | 0.3420 | 0.5889 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | tier_unbiased | 0.4590 | 0.4669 | 0.6348 | 0.2645 | 0.9649 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | item_unbiased | 0.4612 | 0.4656 | 0.6415 | 0.2680 | 0.9693 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | item_ls | 0.4839 | 0.4813 | 0.5178 | 0.4070 | 0.5948 |  |  |  |  |  |
| iso_identity | random1/3@0.5 | affine | 0.5432 | 0.5400 | 0.6708 | 0.3625 | 0.9252 |  |  |  |  |  |
| iso_identity |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | affine | 0.5432 |
| iso_identity | random1/3@0.5 | val | 0.5432 | 0.5400 | 0.6708 | 0.3625 | 0.9252 |  |  |  | affine |  |
| iso_identity |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.0000 | affine | 0.5432 |
| iso_identity | random1/3@0.5 | val0 | 0.5432 | 0.5400 | 0.6708 | 0.3625 | 0.9252 |  |  |  | affine |  |
| iso_identity | uniform2 | none | 0.5760 | 0.5782 | 0.7204 | 0.4045 | 0.9887 |  |  |  |  |  |
| iso_identity | uniform1 | none | 0.4086 | 0.4017 | 0.5508 | 0.2425 | 0.9055 |  |  |  |  |  |
| rand | random1/3@0.5 | none | 0.4567 | 0.4561 | 0.5103 | 0.3440 | 0.5884 |  |  |  |  |  |
| rand | random1/3@0.5 | tier_ls | 0.4569 | 0.4563 | 0.5123 | 0.3440 | 0.5964 |  |  |  |  |  |
| rand | random1/3@0.5 | tier_unbiased | 0.4113 | 0.4183 | 0.5954 | 0.2470 | 0.9544 |  |  |  |  |  |
| rand | random1/3@0.5 | item_unbiased | 0.4596 | 0.4621 | 0.6373 | 0.2685 | 0.9697 |  |  |  |  |  |
| rand | random1/3@0.5 | item_ls | 0.4840 | 0.4819 | 0.5193 | 0.4055 | 0.5997 |  |  |  |  |  |
| rand | random1/3@0.5 | affine | 0.5122 | 0.5148 | 0.6514 | 0.3520 | 0.9064 |  |  |  |  |  |
| rand |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | affine | 0.5122 |
| rand | random1/3@0.5 | val | 0.5122 | 0.5148 | 0.6514 | 0.3520 | 0.9064 |  |  |  | affine |  |
| rand |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.0000 | affine | 0.5122 |
| rand | random1/3@0.5 | val0 | 0.5122 | 0.5148 | 0.6514 | 0.3520 | 0.9064 |  |  |  | affine |  |
| rand | uniform2 | none | 0.5674 | 0.5654 | 0.7147 | 0.3950 | 0.9881 |  |  |  |  |  |
| rand | uniform1 | none | 0.3841 | 0.3821 | 0.5353 | 0.2215 | 0.8879 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | none | 0.5437 | 0.5402 | 0.6720 | 0.4185 | 0.8609 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | tier_ls | 0.5402 | 0.5369 | 0.6682 | 0.4165 | 0.8569 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | tier_unbiased | 0.5486 | 0.5528 | 0.6997 | 0.3915 | 0.9123 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | item_unbiased | 0.6064 | 0.6057 | 0.7404 | 0.4685 | 0.9420 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | item_ls | 0.5457 | 0.5394 | 0.6739 | 0.4350 | 0.8733 |  |  |  |  |  |
| joint_qaware | random1/3@0.5 | affine | 0.5667 | 0.5637 | 0.7047 | 0.4240 | 0.9001 |  |  |  |  |  |
| joint_qaware |  |  |  |  |  |  |  | cal_choice | none,tier_ls,item_ls,item_unbiased,affine | 2.0000 | item_unbiased | 0.6064 |
| joint_qaware | random1/3@0.5 | val | 0.6064 | 0.6057 | 0.7404 | 0.4685 | 0.9420 |  |  |  | item_unbiased |  |
| joint_qaware |  |  |  |  |  |  |  | cal_choice | none,tier_ls,affine | 2.0000 | affine | 0.5667 |
| joint_qaware | random1/3@0.5 | val0 | 0.5667 | 0.5637 | 0.7047 | 0.4240 | 0.9001 |  |  |  | affine |  |
| joint_qaware | uniform2 | none | 0.6603 | 0.6585 | 0.7839 | 0.4675 | 0.9881 |  |  |  |  |  |
| joint_qaware | uniform1 | none | 0.3834 | 0.3826 | 0.5763 | 0.2000 | 0.8756 |  |  |  |  |  |
