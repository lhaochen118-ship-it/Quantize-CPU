# Round 2 (DIRECTIONS_R2): what each direction showed

Source: aggregate of the Kaggle outputs (`aggregate_dirs.py <root> --fams KLMNPQRSTU`; re-runs after fixes supersede older files) (keys `DIR|data|seed`), full runs only: **t2i** (T2I-1M, d=200, 1M items), **dbp** (`dbp_n300000`, DBpedia-OpenAI, d=1536, 300k items), **msm** (MSMARCO e5-small, d=384, 1M items). The `*_n50000` smoke keys are excluded. All 100 directions (K01–U10) have a full run on all three datasets; nothing is missing at the key level. Every run is seed 0 only.
The bugs fixed before the full runs (experiences_code Q19–Q21) are fixed in the outputs used here: the recall@L truncation in N05/N08, the "same memory" arms that were not memory-equal in Q03/R02/S04/S05, and the missing CTiers attribute in P07.

Metrics: r10 is recall@10 on Q_test (2000 queries). r10_val is recall@10 on Q_val. rr100 is r10 after an exact rerank of the code's top-100. B is bits per dimension. "u2" means uniform 2-bit, κ=1. "tiers" means the item-tier plan (lo, hi, f) built from learn-query propensity. "cal" is the calibration mode; "val" means it was chosen on Q_val. "factor" or "unb" is the per-item float (item_unbiased). Side information costs 32 bits per item: 0.16 bpd on t2i, 0.0208 on dbp, 0.0833 on msm.

Noise scale. The 95% CI full width at 2000 queries is about 0.012–0.017 on t2i, 0.0075 on dbp and about 0.01 on msm. A difference below half of that (about 0.007 t2i, 0.004 dbp, 0.005 msm) is treated as noise. U07 confirms the scale: the bootstrap SD of (tiers_cal − u2) at nq=2000 is 0.0046 on t2i, 0.0022 on dbp and 0.0052 on msm.

Sanity scan, run automatically over every full-run row: 0 NaN or inf, and 0 recall-like fields (`r\d+`, `rr\d+`, `recall*`) outside [0, 1].

Verdicts: **KEEP** means it meets the keep criterion, or is above noise, on at least 2 of 3 datasets. **NEGATIVE** means it is worse than the baseline, or the hypothesis is refuted. **NULL** means every effect is inside noise. **MIXED** means the result depends on the dataset. **DIAG** is a diagnostic with no keep criterion. **SUSPICIOUS** means it may be a bug (see the list at the end).

Reference points (r10, no rerank, κ=1):
| | iso u2 | iso u2+factor | joint u2 | joint u2 κ* | iso tiers(val) | joint tiers(val) |
|---|---|---|---|---|---|---|
| t2i | .4225 | .4479 | .5088 | .5383 (+unb) | .5847 | .6168 |
| dbp | .8871 | .9008 | .9421 | .9478 | .8919 | .9166 |
| msm | .5869 | .5999 | .7692 | .7836 (κ1.25) | .6354 | .7353 |

---

## K. Propensity: how skewed it is, and whether it transfers

- **K01** (concentration and transfer). Gini is t2i .477, dbp .284, msm .5934. Top-1% mass is .0651, .0313 and .2264. Split-half Spearman of the learn counts is .6856, .7504 and .6838. Learn-vs-test Spearman is only .2856, .3185 and .2879. **DIAG**: propensity is concentrated on every dataset, but its per-item rank transfers weakly.
- **K02** (coverage of the test top-10 by the top-f items; random gives about f). Empirical counts at f=.05 cover t2i .2328, dbp .1088 and msm .2072. At f=.25 they cover .5856, .398 and .5365. Analytic scores cover .0801, .0725 and .0918 at f=.05. Norm is at random (.0512, .0512, .0581). **DIAG**: empirical propensity is clearly informative everywhere, and least so on dbp. Norm carries no information.
- **K03** (hubness). Skew of N10 is t2i 5.24, dbp 2.61 and msm 286.3 (msm max N10 = 263). gini_q is .9563, .863 and .9583. **DIAG / NEGATIVE as a predictor**: it ranks msm first, but the tier gain ranks t2i first (K04/K05).
- **K04** (controlled modality gap, t = 0…1). tiers_val − u2 is +.138, +.139, +.032, +.022 on t2i. On dbp it is +.0005, −.002, +.004, −.0057. On msm it is +.028, +.110, +.114, +.0225. u2 itself is not monotone in t. **MIXED**: the gain does not fall monotonically as the gap closes. On msm it rises at middle t.
- **K05** (safe BTQ: plan and calibration chosen on val).
  - t2i: iso (1,4,1/3)+item_ls .5847 vs u2 .4225 / u2+unb .4479. joint (1,3,.5)+item_ls .6168 vs .5088 / .5472.
  - dbp: val picks u2+unb (iso .9008, joint .9436).
  - msm: iso (1,3,.5)+item_ls .6354 vs .5869 / .5999. joint val picks u2 with cal none, .7692.
  - The cost is rerank. With tiers, rr100 is t2i iso .7097 vs uniform .8782, t2i joint .8393 vs .9525, and msm iso .8368 vs .9617.
  - **KEEP (code recall, safe rule)**: it never loses on r10, and wins on 2 of 3 (t2i, msm iso). It is NEGATIVE for rerank.
- **K06** (pseudo-query propensity without a log). t2i .4525 vs u2+cal .4479 (learn propensity gives .5605). dbp .8885 vs .8871. msm .5945 vs u2+unb .5999. **NULL** on all 3.
- **K07** (propensity from the test-half queries vs learn, 1k each). t2i .4505 / .4502, dbp .8736 / .8715, msm .5232 / .5268. With 90k learn queries: .582, .8922 and .6326. **NULL** for the shift (learn transfers as well as in-distribution queries). The log size matters, not where it comes from.
- **K08** (who loses under tiers). The overall Δ is t2i +.1533, dbp +.0047, msm +.0485. CVaR10 is t2i .1035→.179, dbp .7385→.728, msm .25→.2825. The worst bucket loses t2i −.384 (56 queries), dbp −.049 and msm −.491. **DIAG / NEGATIVE for fairness**: gains concentrate on high-propensity queries, and low-propensity queries lose a lot (see T07).
- **K09** (propensity from 10k query centroids vs raw). t2i .5467 vs .5758, dbp .8866 vs .8919, msm .5776 vs .6354 (below msm u2 .5869). **NEGATIVE** on all 3.
- **K10** (stability of the hi tier, Jaccard at f=.05). t2i .4399, dbp .3824, msm .4278 (random .0256). **DIAG**: the hi-tier set is stable well above chance, but only about 40% stable.
- **Family takeaway**: no label-free statistic (Gini, skew, gini_q) reproduces the ranking of tier gains (t2i > msm > dbp). They only separate dbp from the other two.

## L. Merging tiers with rerank

- **L01** (merge rule, iso, rr). t2i L100: uniform .8782 vs z+unb .8992 vs score/none .8162. t2i L200: uniform .9394 vs best .9359. L400: .9742 vs .9581. dbp: z/rank → 1.0 = uniform. msm L100 .9617 vs .9449, L200 .9867 vs .9647, L400 .996 vs .9817. **NEGATIVE**: a gain on only one cell (t2i L100, +.021). Uniform wins at L ≥ 200 everywhere.
- **L02** (quota merge, L200). t2i .9316 vs uniform .9394. dbp 1.0 vs 1.0. msm .9669 vs .9867. **NEGATIVE**.
- **L03** (choosing on the rerank objective). t2i: the code objective picks .5847 / rr .7097, the rerank objective picks u2+unb .4479 / rr .9002. msm: .6354 / .8368 vs .5999 / .9671. dbp: the code objective picks u2+unb .9008, the rerank objective picks (1,3,.5)+unb .8919 with rr 1. **DIAG**: the two objectives pick different configurations on all 3. Tiers are a code-only win.
- **L04** (3-bit joint, (2,4,.5)). t2i .7702 / rr .9921 vs u3 .7017 / .9968. dbp .962 vs .9702. msm .8522 / .965 vs .8609 / .9673. item_unbiased hurts msm (.7418 vs .8169). **MIXED**: positive only on t2i code recall.
- **L05** (L needed, joint). t2i: tiers_cal needs L=400 to reach .9 against 100 for u2, and never reaches .95 (L800 .946). msm: u2 reaches .9 at L=20 and .95 at L=50; tiers_cal needs 100 and 400. dbp: equal. **NEGATIVE** on all 3. Note: msm joint u2 reaches only .9857 even at L800 (iso u2 L400 .996): see SUSPICIOUS #1.
- **L06** (val c in the merge). t2i L100 .853, L200 .9039. dbp .9914, .9991. msm .9256, .9586. All below uniform. c=4 on dbp is at the grid edge. **NEGATIVE**.
- **L07** (joint, r10 inside L=1000). t2i .9569 vs .9994. msm .9738 vs .9872. dbp 1 vs 1. **NEGATIVE**: tiers lose candidates for good.
- **L08** (where the misses are). Without cal, 94.9% (t2i), 99.2% (msm) and 100% (dbp) of misses are in the low tier, which holds .186 of the true top-10 on t2i. With unb: 32.8%, 47.7% and 0 missed. **DIAG**: calibration fixes most of the ranking bias across tiers.
- **L09** (1/2/4-bit tiers at 1.95 bpd). t2i score+item_ls .8879 vs .8782. msm score+unb .9675 vs .9617. These are best-on-test picks with no val choice. `none rule=z` and `tier_unbiased rule=z` are identical by construction. **NULL** (the Δ is not val-validated: +.0097 t2i, +.0058 msm, about half a CI).
- **L10** (r1 and rr200, joint). t2i tiers_cal r1 .51 vs .333, but rr200 r1 .9075 vs .9985. dbp and msm are worse even on codes. **NEGATIVE** (t2i code r1 is the only plus).

## M. Calibration

- **M01** (random tiers + val cal vs u2). t2i: iso .4199 vs .4225, rand .4194 vs .4139, joint .4482 vs .5088. dbp: iso unb .8647 vs .8871 (none .5122), joint affine .8928 vs .9421. msm: iso affine .4967 vs .5869, joint .6105 vs .7692. **NEGATIVE**: the tier gain comes from propensity, not from calibration alone. tier_ls ≈ none at κ=1 on every dataset (dbp joint is identical, .8285).
- **M02** (score slope vs B, κ=1). The 1-bit iso slope is t2i .6462, dbp .6403, msm .8822, converging to about 1 at 4b (.9928 / .9962 on t2i / dbp). **msm joint**: the slope *rises* from 1.0655 (1b) to 1.1767 (4b), the intercept falls to −.157, and RMSE at 4b is .0161 vs iso .0032. At κ=2, msm joint 4b has slope 1.0021. **DIAG + SUSPICIOUS #1**.
- **M03** (val tiers vs uniform, 2b and 3b).
  - iso: t2i .5847 vs .4225 (2b) and .7151 vs .6249 (3b). msm .6354 vs .5869 and .7865 vs .7473. dbp .8919 vs .8871 (u+unb .9008) and .9421 vs .9332.
  - joint: t2i .6168 vs .5088 and .7702 vs .7017. dbp .9166 vs .9421 and .962 vs .9702. msm .7353 vs .7692 and .8522 vs .8609.
  - Float-free cal on dbp iso (1,3,.5): tier_unb .886 and affine .8813 recover 97% and 95% of the item_unb gain over none (.6773).
  - **MIXED**: KEEP for iso (t2i, msm). NEGATIVE for joint on dbp and msm.
- **M04** (UCB merge, best-on-test). t2i .8634, dbp .9601, msm .9254. All below uniform. **NEGATIVE**.
- **M05** (κ=2 collapse). t2i none .3821, affine .5177, κ=1 .6107. msm κ1.5+unb .7781. **DIAG**: κ=2 needs calibration. tier_ls only works here.
- **M06** (val per-tier κ). t2i (1,1) none .6107 / unb .6069. dbp (2,1) .9173 / .9209. msm (2,1.25) .7843 / .7713. **NULL / NEGATIVE**: no gain over joint u2 κ* on dbp (.9478) or msm (.7836).
- **M07** (joint rr400, (1,3,.5)). t2i none .9006, unb .9708 vs u2 .9959. msm unb .9788 vs .98. dbp 1. **NEGATIVE** (t2i), NULL (msm, dbp).
- **M08** (affine fitted on 50 vs 5000 queries). t2i .5472 / .5473 (none .5482). dbp .8797 / .8817 (none .6773). msm .628 / .6317 (none .6261). **KEEP (as a cheapness result)**: 50 queries are enough. Affine itself matters only on dbp.
- **M09** (norm-based tiers, joint 2b). t2i .506, dbp .8875, msm .654. All below uniform. **NEGATIVE**.
- **M10** (uniform + per-item factor).
  - iso 2b: t2i +.0254, dbp +.0137, msm +.013. iso 3b: +.0348, +.0083, +.0118. iso 1b: ≤ +.0016.
  - joint 2b: t2i +.0384, dbp +.0015, **msm −.1059**. joint 1b msm −.121, joint 3b msm −.0878.
  - rand 1b msm: .1911→.3173.
  - pca on dbp: unb hurts, LS helps.
  - **KEEP for iso/rand at B ≥ 2** (all 3). **NEGATIVE / SUSPICIOUS for joint on msm** (#1).

## N. The σ∂ law

- **N01** (law vs configuration). mae_cfg t2i .1428 (over-predicts, e.g. .632 vs .4177), dbp .0167, msm .0659. Spearman 1, .978, .9692. **MIXED**: it ranks configurations well, but its level is off on t2i and msm.
- **N02** (GT-free prediction). t2i iso2 .6436 vs actual .4225. dbp .8661 vs .8847. msm .6925 vs .5823. Spearman of sa vs sb for rand/iso ≈ 0. **NEGATIVE**.
- **N03** (extrapolation to B3). t2i .7131 vs .6249. dbp .9183 vs .9332. msm .7853 vs .7473. **NEGATIVE** (errors .04–.09 on t2i and msm).
- **N04** (iso item_unbiased collapse). Actual vs predicted: t2i .2937 vs .6561, msm .4409 vs .7146, dbp .8915 vs .8656. **NEGATIVE**: the law cannot explain the collapse (follow-up).
- **N05** (per-query law, fixed recall@L). t2i Spearman .9583, MAE .0396. dbp MAE .0006. msm .9435 / .019. **KEEP (diagnostic)** on all 3.
- **N06** (MAE by base). t2i ≤ .0228, dbp ≤ .0096. msm joint .0332, rand .0349 (max .1827). **MIXED**: fine on t2i and dbp, weaker on msm.
- **N07** (AUROC for hard queries). t2i .83–.98, dbp .82–.91, msm .83–.87. For iso/rand, sigma/gap equals the code gap, as expected. t2i joint B1 has hard_frac .999 (about 2 easy queries), so its AUROC is degenerate. **DIAG**. See SUSPICIOUS #4.
- **N08** (adaptive L, fixed). t2i ±.003. dbp at target .9: .9501 vs .9715. msm +.011 (.8954 vs .8844) and +.0165 (.9354 vs .9189), CVaR .556 vs .44. **MIXED**: positive on msm only, null on t2i, negative on dbp.
- **N09** (regret vs number of selection queries). msm .0055 at 25 queries and .0082 at 1000. t2i about .002. **NULL**: it does not fall with more queries (noise floor).
- **N10** (formula regret vs val regret). Formula: up to t2i .0161, dbp .0092, msm .0175. Val: ≤ .0019. **NEGATIVE**: choose on val, not with the formula. msm joint2 κ1.25 .7836 vs κ1 .7692.

## P. Which items get the bits

- **P01** (prop × gain vs prop). iso .5774 / .5758, .8921 / .8919, .6369 / .6354. joint .6187 / .6168, .9175 / .9166, .7394 / .7353. **NULL** (all Δ ≤ .0041). Joint prop_x_sqrtgain with cal=none is below both endpoints: SUSPICIOUS #2.
- **P02** (propensity score variants). top100 counts are best: .5758 / .8919 / .6354. ranks5_50 gives .5465 / .8843 / .6057. **NEGATIVE** for the alternatives.
- **P03** (greedy 1/2/3/4-bit levels).
  - t2i .5525 / rr .9035, vs (1,3,.5) .5758 / .8206 and u+cal .4479 / .9002.
  - dbp .9039. The greedy choice is ≈ uniform (shares 24076 / 251849 / 24074 / 1).
  - msm .6523 / rr .9227, vs .6354 / .8368 and u+cal .5999 / .9671.
  - **MIXED / follow-up**: the best code r10 on msm (+.017 over tiers), and the best code/rerank trade-off on t2i.
- **P04** (smoothed vs raw propensity, 30k). .5606 / .5605, .8881 / .8876, .6147 / .6146. **NULL**.
- **P05** (cold start: new items zero / kNN imputation / full log). t2i .5355 / .5682 / .5758. dbp .8827 / .8891 / .8919. msm .6002 / .6208 / .6354. **KEEP**: kNN recovers most of the loss on t2i and msm (dbp within noise).
- **P06** (plan extremity). Best is (1,4,1/3) on t2i (.5847) and (1,3,.5) on dbp (.8919) and msm (.6354). More extreme plans are worse. The (0,4,.5) arm is **absent** from the rows. **NULL / incomplete**.
- **P07** (iso-coded lo tier, joint-coded hi tier, now fixed). .6141 / .9009 / .7095 vs joint/joint .6168 / .9166 / .7353. **NEGATIVE**.
- **P08** (1.25 bits). iso tiers: t2i .3334, dbp .8456, msm .4214 vs u1 .1951 / .8105 / .32. joint: .4082 / .8865 / .6045 vs .2382 / .8711 / .5229 (here .2382 is the u1+factor value). **DIAG**: about 1.25 bits beats 1 bit everywhere, but there is no matched-bit baseline, so it is not a tier win.
- **P09** (propensity exponent a=0/1/2, norm variants). a=0/1/2 are identical within ±.001. norm_only is much worse. norm_cv is 0 on dbp and msm. **NULL**.
- **P10** (oracle propensity, (1,3,.5)). t2i .6593 (rr .9917) vs learn .5758. dbp .9415 vs .8919, above u2+unb .9008. msm .7451 vs .6354. **DIAG (upper bound)**: with perfect propensity, tiers would win even on dbp. The learn log captures well under half of the possible headroom (consistent with K01 transfer .29–.32).

## Q. Per-item floats

- **Q01** (β exponent of the factor). No rerank gain. msm joint1 β=−1 .4906 vs .4015, still below no factor (.5229). **NULL / NEGATIVE**.
- **Q02** (offset c). Within ±.005 of c=0 on all 3, worse on dbp. **NULL**.
- **Q03** (factor vs the same bits spent on random extra code bits; memory-equal after the fix). Each cell is factor / extra bits:

  | | iso1 | joint1 | iso2 | joint2 |
  |---|---|---|---|---|
  | t2i | .1903 / .1741 | .2382 / .2037 | .4479 / .4468 | .5472 / .528 |
  | dbp | .8105 / .8102 | .8711 / .8673 | .9008 / .8883 | .9436 / .9422 |
  | msm | .3173 / .319 | .4016 / .5305 | .5999 / .5983 | .6633 / .7724 |

  **MIXED**: the factor wins t2i joint (+.034 / +.019) and dbp iso2 (+.0125). It ties elsewhere, and on msm joint the extra bits win big (−.13, −.11).
- **Q04** (factor shared over G items, joint1). t2i .2381 / **.1949** / .249 / .2526 for G=1/2/4/8. dbp .871 / .8707 / .8863 / .8878. msm .4014 / .4275 / .5011 / .5181. No effect on iso. **SUSPICIOUS #3** (t2i G=2). Coarser sharing is better on dbp and msm, consistent with the factor hurting joint.
- **Q05** (m=32 sketch). t2i joint1 .2712 vs .2382 at +.32 bpd. dbp +.002. msm iso +.009, joint +.022. **NEGATIVE per bit** (no matched baseline beats it, but the cost is .32 bpd).
- **Q06** (factor precision 2/4/8/32 bits, iso2). t2i .4343 / .4487 / .4479 / .4479. dbp .8949 / .9006 / .9007 / .9008. msm .5933 / .5995 / .6002 / .5999. **KEEP**: a 4-bit factor loses nothing on all 3, so the side cost drops 8×.
- **Q07** (what the factor is). For iso the factor CV within a tier is .007–.03. The median is 1.57 at 1b, 1.13 at 2b and 1.04 at 3b. rho with propensity is ≈ 0 for iso and about −.2 for joint on dbp and msm. **DIAG**: for iso it is nearly a global, B-dependent scale.
- **Q08** (factor with κ). dbp joint2: κ1.25 none .9477, κ1+unb .9436, κ1.25+unb .9478. msm joint2: κ1+unb .6633, κ1.5+unb .771, κ1.25 none .7836. rand 1b is identical across κ (expected). **NULL** (κ*, not the factor, does the work).
- **Q09** (factor gain at r1 / r10 / r100, iso2). t2i +.0255 / .0254 / .0199. dbp +.012 / .0137 / .0065. msm +.0085 / .013 / .0154. 1b ≤ 0. **KEEP** (all 3 at 2b).
- **Q10** (z-score ranking). z_tau100 gives r100_in_list and rr100 identical to mean ranking in all 6 cells. This holds by construction, since sign(z) = sign(s − τ). dbp joint1 z50 .8548 vs .8711. **NULL / NEGATIVE**.

## R. Exact query-mean channel <mq, x>

- **R01** (channel vs none).
  - t2i: iso1 .1829 / .1951, joint1 .2125 / .2032, joint2 .5112 / .5087, rand1 .1568 / .1791.
  - dbp: all slightly lower (rand1 .7786 / .8022).
  - **msm: iso1 .1338 / .32, rand1 .0909 / .1912, iso2 .5548 / .5867, joint1 .4344 / .523, joint2 .7537 / .7692** (but rr .9905 vs .9683).
  - **NEGATIVE** on r10 on all 3. msm drops are SUSPICIOUS #5. Interesting: on msm joint2 the channel raises rr100 by .022.
- **R02** (channel vs the same bits as extra code, fixed). The channel loses everywhere: t2i iso1 r4 .1893 vs .3402, msm iso1 r4 .2122 vs .3785, dbp joint1 r4 .8686 vs .8695 (tie). Note: the r=16 extra-code arm is capped at 2–3 bpd, which is fewer bits than the channel arm. **NEGATIVE**.
- **R03** (Spearman of propensity with item features). mean_proj .0616 / .176 / .1683. norm .1985 / .0031 / −.0002. quad .11 / .22 / .16. analytic .277 / .276 / .2158. The query-mean share of query energy is .1625 / .0857 / **.7467**. **DIAG**: nothing explains propensity. msm queries are dominated by their mean.
- **R04** (log-free tiers from mq). mean_proj .3762 / .8752 / .4834. analytic .4191 / .8805 / .479. All below u2. **NEGATIVE**.
- **R05** (variance share). var_share 1.1582 / .0697 / 5.096. corr −.0286 / −.0463 / −.2193. **DIAG**.
- **R06** (channel + tiers). iso ≈ tiers alone (.575 / .5758, .8911 / .8919, .626 / .6354). joint: t2i .6396 vs tiers .6168 (+.023), dbp .883 vs .9166, msm .7802 (val .7887) vs tiers .7353 and u κ* .7836. **MIXED**: positive only for t2i joint. On msm the channel repairs joint tiers back to the uniform-κ* level, but not above it.
- **R07** (centred basis + channel). t2i ≈. dbp −.001 to −.003. msm .4323 / .523 (B1) and .7516 / .7692 (B2). **NEGATIVE**.
- **R08** (keeping r=8 dimensions exact). No consistent winner. On msm item_pcs is best (.3599, .5649) and query_pcs worst (.2472). **NULL**.
- **R09** (centroid16 vs pcs16). Within ±.01. **NULL**.
- **R10** (factor + channel). ≈ factor alone: .4469 / .4479, .9012 / .9008, .5948 / .5999. msm iso1 channel .1338 → .3187 with the factor. **DIAG**: the msm channel collapse is a scale problem (#5).

## S. Full stack

- **S01** (val-chosen stack).
  - t2i: joint 2b .6183 (rr .8571) vs u κ*+unb .5383 (rr .9671); 3b .7635 vs .7084. iso 2b .5847 vs .4479; 3b .7151 vs .6589.
  - dbp: joint picks uniform (2b .9478, 3b .9728). iso picks u+unb (.9008 / .9415).
  - msm: joint 2b picks uniform .7836; 3b (2,4,.5) .8688 vs u3 .8658 (noise). iso 2b .6354 vs .5999; 3b .7865 vs .7589.
  - Other budgets: 1.5b .4916 / .9165 / .718; 2.5b .7157 / .9606 / .8402.
  - **MIXED**: the safe stack never loses. It wins on t2i (both bases) and msm (iso only).
- **S02** (2b, val cal; rand vs joint κ*, uniform vs tiers). t2i: rand u .4466 / tiers .5717, joint u .5383 / tiers .6183. dbp: rand .9003 / .8913, joint .9478 / .9244. msm: rand .5933 / .6297, joint .7836 / .7683. **MIXED**: tiers help rand on t2i and msm and joint only on t2i. rand κ* = κ1 rows (expected).
- **S03** (B2 at matched bits vs baselines).

  | | PQ | LVQ | ext-RaBitQ-like | iso+factor | joint κ* none / unb |
  |---|---|---|---|---|---|
  | t2i | .4458 | .2828 | .4454 | .4479 | .5087 / .5383 |
  | dbp | .898 | .8014 | .8991 | .9008 | .9477 / .9478 |
  | msm | .5958 | .4115 | .5919 | .5999 | .7836 / .744 |

  At B1, joint wins everywhere (t2i .2469 vs PQ .1923, dbp .8789 vs .8104, msm .5553 vs .2554). **KEEP** on all 3: the joint query-aware basis beats PQ / LVQ / ext-RaBitQ-like at matched bits. iso+factor ≈ PQ ≈ ext-RaBitQ-like.
- **S04** (seed check of the stack Δ). t2i .08 / .0931 / .0921 across seeds. dbp and msm 0 (uniform chosen). **DIAG**: the t2i gain is stable across seeds.
- **S05** (bootstrap of the stack vs best uniform). t2i 2b +.08 [.0699, .0905], 3b +.0551 [.0469, .0633]. dbp 0. msm 2b 0, 3b +.0029 [−.0014, .0076]. **NEGATIVE against the keep criterion** (needs ≥2 datasets): it is a t2i-only win.
- **S06** (1.25b vs 1b). joint .3978 / .2469, .8969 / .8789, .6555 / .5553. iso .3267 / .1951, .8456 / .8105, .4214 / .32. No matched-bit baseline. **DIAG**.
- **S07** (cost). Encode µs/item, iso / joint: t2i 12.3 / 10.9, dbp 159.7 / 106.8, msm 29.2 / 24.2. The tiers scan-time ratio is ≈ .98–.99, measured on float16-decoded scans; packed-code kernels were not measured. **DIAG**: no overhead measured, but the measurement is not representative of a packed kernel.
- **S08** (val per-tier κ). t2i (2,1.25) .6222 vs (1,1) .6168. dbp (2,1) .928 (u κ* .9478). msm (2,1.5) .7875 (rr .9856) vs u κ* .7836 (rr .9774). κ_lo=2 is at the grid edge. **NULL** (Δ ≤ .0054 vs the reference on t2i and msm; negative on dbp).
- **S09** (IVF residual codes, val-consistent). t2i joint: u .5802 (rr .9732), tiers_ls .6793 (rr .9204). dbp picks uniform .9456 (tiers_unb .9023). msm joint u .78 (rr .994), tiers_unb .8045 (rr .9662). iso tiers_ls .6899 vs .6437. The cost of the centroid id is not counted. **KEEP (code r10)** on t2i and msm (+.099, +.025 joint), with the usual rerank loss. Not on dbp.
- **S10** (joint u2 / +channel / +channel+factor). t2i .5088 / .5112 / .5615 (rr .9758). dbp .9421 / .9417 / .9439. msm .7692 / .7537 / .7986 (rr .9963). **MIXED / follow-up**: channel+factor gives +.053 t2i and +.029 msm, but costs 2 floats (.32 / .17 bpd). It is not compared to u2 κ* + 2 floats' worth of bits. There is no tiers+channel arm.

## T. Drift and robustness

- **T01** (seen vs held-out query clusters; each cell is u2 / tiers / tiers_cal). t2i: seen .4138 / .5635 / .5938, held-out .4344 / .3995 / .4154. dbp: seen .8893 / .868 / .927, held-out .8851 / .404 / .825. msm: seen .5655 / .6736 / .6771, held-out .6099 / .4537 / .4833. **NEGATIVE** on all 3: on query clusters the log never saw, calibrated tiers lose to uniform (−.019, −.060, −.127).
- **T02** (log size 100 / 1k / 10k / 90k, tiers_cal). t2i .4287 / .4488 / .5387 / .5758 (u .4225). dbp .8642 / .8707 / .8814 / .8919 (u .8871). msm .5142 / .5174 / .5878 / .6354 (u .5869). **NEGATIVE for small logs**: below about 10k queries, tiers do not beat uniform on dbp and msm. On t2i they only beat it from about 1k.
- **T03** (items used as queries). u2 / tiers / tiers_cal: t2i .6694 / .4929 / .6511, dbp .8989 / .709 / .8994, msm .6981 / .6155 / .6294. **NEGATIVE** for in-modal queries (t2i, msm). NULL on dbp.
- **T04** (propensity noise 0 → 0.5). tiers_cal: t2i .5758 → .5548 (u .4225 → .4096), dbp .8919 → .879 (u .8871 → .879), msm .6354 → .6159 (u .587 → .5325). **KEEP (robust)**: the gain survives heavy noise on t2i and msm.
- **T05** (cal mode on held-out clusters). none / affine / val: t2i .3995 / .4008 / .4154, dbp .404 / .8131 / .825, msm .4537 / .4613 / .46. **DIAG**: calibration rescues dbp, but not the drift loss on t2i or msm.
- **T06** (transfer κ_lo=1.5 vs tiered val κ_lo=2). .6183 / .6181, .9244 / .9275, .7683 / .7843. **NULL** on t2i and dbp; +.016 on msm for val κ_lo=2 (grid edge).
- **T07** (worst subgroup: queries with ≥50% of their top-10 in the low tier). t2i −.135 [−.1619, −.1078] (n 294). dbp −.0289 [−.0357, −.0215] (n 577). msm −.2623 [−.2829, −.2404] (n 334). **NEGATIVE** on all 3, CI excludes 0.
- **T08** (log GT from approximate codes). tiers_cal with code1bit / code4bit / exact (30k logs): t2i .5184 / .5565 / .5605, dbp .8892 / .8872 / .8876, msm .6376 (unb) / .613 / .6146. **KEEP** on all 3: a 4-bit-code log is as good as an exact log, and on dbp and msm even 1-bit works.
- **T09** (dedup of the log). t2i .5619 / .5617 (dup .0019). dbp identical (dup 0). msm .6163 / .615 (dup .0574). **NULL**.
- **T10** (per-cluster Δ CI). No cluster has a CI entirely below 0. The minima are t2i cluster 6 +.0354 [−.0157, .0803], dbp −.011 [−.0224, .0009], and msm cluster 11 −.0444 [−.0911, .0056] and cluster 9 −.0373 [−.0765, .0007]. **NULL / borderline**: msm has 2 clusters that are nearly significant losers.

## U. Scaling

- **U01** (n = 10% / 30% / 100%, 30k-log tiers; Δ = tiers_cal − u2_cal). t2i iso +.0352 / +.0832 / +.1126, joint +.0158 / +.0223 / +.0536. dbp iso −.0065 / −.0115 / −.0132, joint −.0196 / −.0286 / −.0311. msm iso +.0625 / +.0513 / +.0147, joint +.0371 / −.0186 / −.0571. **MIXED**: the gain grows with n on t2i, shrinks on msm, and is negative on dbp at every n. Uncalibrated tiers collapse on dbp (iso .6619 at full n).
- **U02** (PCA-truncated r = 32 / 64 / 128; Δ = tiers_cal − u2_cal).
  - t2i iso +.2121 / +.22 / +.1673. dbp iso +.2301 / +.142 / +.0039. msm iso +.2793 / +.2163 / +.2207.
  - joint, same order: t2i +.2183 / +.2387 / +.1589. dbp +.2083 / +.1202 / +.0135. msm +.0957 / +.1196 / +.1024.
  - **KEEP (all 3 at low d)**: tier gains are large wherever the codes are far from saturated, *including dbp* at r ≤ 64. The null dbp result at full d is a saturation effect. Note msm joint r32 u2 .0401 → u2_cal .3427 (cal ×8.5): the msm joint scale problem again (#1).
- **U03** (B = 1..6, val-gated factor). The factor gain peaks at B=2–3 and decays. iso: t2i .0254 / .034 / .027 / .0134 / .0083 (B2–B6), dbp .0137 → .0027, msm .0129 → .0043. rand msm 1b +.1295. **joint msm: gain 0 at every B** (val chose none), and msm joint r100 < r10 at every B (B2 .728 vs .7692, B6 .8454 vs .9429), unlike iso (B6 .9616). **KEEP** for iso/rand B2–4 on all 3. See SUSPICIOUS #1.
- **U04** (recall@k, 500 queries; iso u2 / iso tiers_cal / joint u2). t2i r1 .272 / .458 / .34; r1000 .6488 / .6494 / .7231. dbp r1 .87 / .85 / .934; r1000 .9054 / .8896 / .9652. msm r1 .406 / .534 / .662; r1000 .6402 / .7341 / .7367. **MIXED**: the tier gain is largest at small k and vanishes at k=1000 on t2i. It persists at every k on msm and is negative on dbp. msm joint r100 .7216 < r10 .7632 (#1).
- **U05** (tier gain vs budget, tiers_cal − u_cal at 2 / 3 / 4 / 5 bits). t2i +.1279 / +.0562 / +.0376 / +.0195. dbp −.0089 / +.0006 / +.0009 / +.0004. msm +.0355 / +.0276 / +.0221 / +.015. **KEEP (t2i, msm)**: the gain shrinks with rate but is still above noise at 5 bits. NULL to negative on dbp.
- **U06** (channel vs n and B). It hurts at every cell. msm B1 .32 → .1338 (n 100%), .3136 → .2089 (n 10%). dbp B1 −.012. t2i B1 −.012 / −.019. At B3 the loss is ≤ .005. **NEGATIVE** (a smaller loss at higher rate, never a gain).
- **U07** (spread over query subsets). Mean Δ: t2i .1537 (SD .0096 at 500, .0046 at 2000), dbp .0047 (SD .0042 → .0022; sign flips 12.8% at nq=500, 1.6% at 2000), msm .0485 (SD .0106 → .0052). **DIAG**: at nq=500, the dbp tier gain is not reliable.
- **U08** (calibration gain vs d, iso; B2 gain at r = 32 / 64 / 128 / full). t2i .0412 / .0342 / .0297 / .0254. dbp .0952 / .0652 / .0516 / .0137. msm .0099 / 0 / .0343 / .013. B1 ≈ 0 everywhere. **KEEP**: the 2-bit factor gain grows as d falls on t2i and dbp (msm is noisy and val-gated).
- **U09** (plan vs n at 1.5 bits). Val picks (1,2,.5) at 10% n on t2i (.4686), dbp (.8601) and msm ((1,3,.25) .5501 vs (1,2,.5) .5442, noise). At 100% n it picks (1,3,.25) on t2i (.4273 vs .3924), (1,2,.5) on dbp (.8669) and (1,2,.5) on msm (.4986). **MIXED**: "more extreme plans at larger n" holds on t2i only. No uniform-1.5b baseline.
- **U10** (memory frontier, bits incl. floats). Best config per (dataset, ≈bits):
  - t2i: joint tiers+factor at both 2.16 (.6168) and 3.16 (.7702).
  - dbp: joint uniform+factor (2.02: .9436; 3.02: .9713). joint tiers+factor is lower (.9166 / .962).
  - msm: joint uniform (2: .7692). At 3.08 bits, **joint uniform+channel .8735 vs uniform .8609 (+.0126)**, the only cell where the channel helps code r10.
  - iso is dominated by joint at every budget on all 3.
  - **DIAG**: the frontier winner is dataset-dependent, and joint is always the right base.

---

## Cross-family summary

**Robustly positive (≥2 datasets, above noise, val-chosen where applicable)**
1. Joint query-aware basis vs PQ / LVQ / ext-RaBitQ-like at matched bits, B1 and B2, on all 3 (S03, U10).
2. Per-item factor on uniform iso/rand at B = 2–4, on all 3 (M10, Q09, U03, U08). It can be stored in 4 bits with no loss (Q06). It does **not** transfer to joint (msm −.09 to −.12; dbp +.0015).
3. Calibrated propensity tiers on **iso**, for code r10: t2i and msm at 2–5 bits (M03, K05, U05). They survive propensity noise (T04), approximate-code logs (T08) and kNN cold start (P05). With truncated d they win on all 3, including dbp (U02).
4. The safe val selection rule (K05, S01) never lost to the best uniform on any dataset.
5. IVF residual + tiers on code r10: t2i and msm (S09); the cost of the centroid id is not counted.
6. Cheap calibration: affine from 50 queries ≈ 5000 (M08). Float-free tier_unb recovers 97% of item_unb on dbp (M03).

**Robust negatives**
- Tiers hurt candidate generation and rerank: rr100, rr200, L-to-target and r10@L1000 on t2i and msm; dbp is saturated (L01, L02, L05–L07, L10, M04, M07, U04 at k=1000).
- Drift and fairness: held-out query clusters lose on all 3 (T01). Low-propensity subgroups lose −.03 to −.26 with CI < 0 on all 3 (T07, K08). In-modal queries lose (T03). The log must be ≥ ~10k queries (T02).
- With a joint base, tiers lose to joint uniform κ* on dbp and msm (M03, S01, S02, S05). The stack wins only on t2i, so the S05 keep criterion fails.
- The query-mean channel: r10 loss on all 3, at every n and B (R01, R02, R04, R07, U06). The only exceptions are msm joint rr100 and msm joint at 3 bits (U10).
- The σ∂ law as a GT-free predictor or selector (N02, N03, N04, N10). As a per-query or ranking diagnostic it is fine (N05, N01 Spearman).
- Log-free propensity of every kind (K06, K09, R04, M09) and norm-based scores (K02, P09).

**Dead (null)**: P01, P04, P09, Q01, Q02, Q08, Q10, K07, L09, R08, R09, S08, T09, M06, N09.

**Surprises that need follow-up**
1. msm joint_qaware behaves unlike the other bases (SUSPICIOUS #1).
2. P10: with oracle propensity, tiers beat uniform+factor even on dbp (.9415 vs .9008). Propensity estimation, not the tier mechanism, is the bottleneck; learn→test Spearman is only about .29–.32 (K01).
3. P03: greedy 4-level allocation gives the best msm code r10 (.6523) and a better code/rerank trade-off on t2i. It deserves val-chosen tests.
4. N04: the iso item_unbiased collapse (t2i .2937, msm .4409) that the law cannot explain.
5. U02: the dbp "no tier gain" result is a saturation effect; at r ≤ 64 the gain is +.12 to +.23.
6. S10 / U10: on msm joint, channel+factor gives +.029, and the channel alone helps at 3 bits. Both may be repairing the msm joint scale problem rather than being real gains.

---

## SUSPICIOUS list (exact keys and rows)

1. **msm joint_qaware score distortion.** Keys: `M02|msm|0`, `M03|msm|0`, `M10|msm|0`, `U03|msm|0`, `U04|msm|0`, `L05|msm|0`, `Q03|msm|0`, `U02|msm|0`.
   - M02: at κ=1 the slope grows with bits, 1.0655 (1b) → 1.1767 (4b), with intercept −.157 and RMSE .0161 vs iso .0032. At κ=2 the 4b slope is 1.0021.
   - U03 (`base=joint_qaware`): r100 < r10 at every B (B2 r10 .7692 / r100 .728; B6 .9429 / .8454). iso B6 r100 is .9616.
   - M03: uniform rr100 is flat across bits (.9683 / .9673 / .9663 for 2–4b; iso 4b .9999). L05: u2 reaches only .9857 at L800.
   - M10: the factor hurts (−.121 / −.1059 / −.0878 at 1–3b).
   - U02: r32 u2 .0401 → cal .3427.
   - Hypothesis: the joint basis/κ handles the dominant query mean wrongly on msm (R03: the mean holds .7467 of query energy). That would leave a query-independent per-item bias, which κ≥1.5, the exact channel or affine partly repair (Q08, S10, R06).
   - Check: exact (unquantised) scores in the joint basis should give r100 = 1. Also check a bias term ∝ <mq, x>.
2. **`P01|dbp_n300000|0`, `P01|msm|0`** (joint, prop_x_sqrtgain, cal=none). dbp .8286 vs endpoints prop .868 and ×gain .8737. msm .5528 vs .7169 / .7198. A mix should not be below both endpoints. A likely cause is sqrt of a negative gain, i.e. NaN/clip. iso is fine.
3. **`Q04|t2i|0`** (joint1, G = 1/2/4/8). .2381 / .1949 / .249 / .2526. G=2 is non-monotone by −.043, about 3× the CI half-width. Check the grouping/indexing for G=2.
4. **`N07|t2i|0`** (joint B1). hard_frac .999, so the AUROC rests on about 2 easy queries. auroc_qnorm .8053 although queries are unit-norm (K03 q_norm_cv = 0). A q_norm-based AUROC on constant norms should be ≈ .5 or undefined, so it is probably driven by ties or float noise.
5. **`R01|msm|0`, `U06|msm|0`, `R10|msm|0`**: an exact extra channel halves recall (iso1 .32 → .1338, rand1 .1912 → .0909, B1 at 10% n .3136 → .2089). Adding the factor restores .3187 (R10). This points to a scale mismatch between the channel term and the residual code scores, not to information loss.
6. **tier_ls ≈ none at κ=1** (`M01|*|0`, `M03|*|0`): identical on dbp joint (.8285). tier_ls only works at κ=2 (M05). It may be a knob that never fits at κ=1.
7. Identical or missing by construction (not bugs, but they make an arm uninformative):
   - Q10: z_tau100 == mean ranking.
   - L09: `none rule=z` == `tier_unbiased rule=z`.
   - rand κ rows are identical (Q08, S02).
   - P06: the (0,4,.5) arm is absent.
   - R02: the r=16 extra-code arm is capped below the channel's bits.
   - S10: no tiers+channel arm.
   - U03 / U10 msm joint "+factor" equals uniform because val chose none. It is not the factor.
8. Grid-edge choices: L06 dbp c=4, S08 / T06 κ_lo=2, M04 dbp β=4. The optimum may lie outside the grid.
9. **`N09|msm|0`**: selection regret rises from .0055 (25 queries) to .0082 (1000 queries). It should not grow. Probably noise, since both are within half a CI.

Limitations: a single seed (seed 0) everywhere; S04 covers only the stack. Rerank and scan-time claims use float16-decoded scans (S07). Memory accounting omits IVF centroid ids (S09).


## Resolution of the suspicious items (coordinator, after round-3 smoke cross-checks)

1. **msm joint_qaware distortion: explained, not a basis bug.** Round-3 W18 (msm, 50k items) splits the score error into clip / granular / dropped parts. At κ=1 the clip share grows from 27% (1 bit) to 79% (8 bits), and the score RMSE stays almost flat from 6 to 8 bits. At κ=2 the RMSE drops by about 0.57× per bit, and rerank recall is 1.0. So the Gaussian clip table (which assumes about 6e-5 exceedance at 8 bits) is too tight for msm's mildly heavy tails. It is not the query-mean handling: selected and random items are clipped at the same rate (5.1% vs 5.2%). The slope growing with bits in M02 is the same effect. r100 < r10 is not by itself a bug: recall@100 is a harder target. Consequence: every msm row of the joint basis at κ=1 understates joint. The val-chosen κ rows (κ*) are the ones to cite. This is confirmed only at 50k items; the full-size W runs are queued.
2. **P01 `prop_x_sqrtgain`: confirmed bug; arm invalid on dbp and msm.** `np.sqrt(gain)` with gain = err(1 bit) − err(3 bits) < 0 for some items gives NaN scores, so the tier assignment is arbitrary. Fixed (`np.sqrt(np.maximum(gain, 0))`). The other P01 arms are unaffected.
3. **Q04 G=2 on t2i: unresolved.** The grouping code is index-correct: `array_split`, per-group ratio. A per-group unbiased factor amplifies noise when ⟨y, ŷ⟩ of a group is small at 1 bit. That would explain non-monotone behaviour, but this is not verified. Treat Q04 as inconclusive.
4. **N07 `auroc_qnorm` on t2i: invalid.** Query norms are constant up to float rounding, and only about 2 queries are "easy". The .8053 is noise on ties. Ignore that column.
5. **R01/U06/R10 exact channel: the negative verdict is confounded.** A 1-bit code's reconstruction has a global scale bias. That bias is harmless when the code is ranked alone, but it is wrong when its score is added to an exact float term. The R family ran the channel with cal=none, so the comparison mixes "channel" with "uncalibrated sum". R10 (channel + factor) restores .3187 on msm, which supports this. The channel idea is therefore untested with proper calibration. It is a round-4 follow-up, not a refuted direction.
6. **tier_ls = none at κ=1:** a knob that never fits at κ=1 (it works at κ=2, M05). Not a bug.
