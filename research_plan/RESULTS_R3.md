# Round 3 (DIRECTIONS_R3): what each direction showed

Source: `research_plan/results_data/r3.json` (keys `DIR|data|seed`), full runs only, families V, W, X, Y, Z (100 directions). Datasets: **t2i** (T2I-1M, d=200, 1M items), **dbp** (`dbp_n300000`, DBpedia-OpenAI, d=1536, 300k items), **msm** (MSMARCO e5-small, d=384, 1M items), **deep** (Deep1M, d=96, 1M items), **hpq** (d=384, 1M items). The smoke keys `dbp_n50000` and `t2i_n50000` are excluded. Seeds: V and W have seeds 0 and 1, X has seeds 0, 1 and 2, Y and Z have seed 0 only. Where several seeds exist, numbers are written `s0/s1[/s2]`.

**Missing keys** (verified against the plan; every other `DIR|data|seed` is present):
`V04|dbp|0`, `V04|dbp|1`, `V11|dbp|1`, `V15|dbp|1`, `V16|dbp|1`, `V17|dbp|0`, `V17|dbp|1`, `V20|dbp|1`, `V20|msm|1`, `V20|hpq|1`.
So V04 and V17 have no dbp result at all. V11, V15, V16 and V20 have dbp at seed 0 only. V20 has msm and hpq at seed 0 only.

**Subsampling inside V.** When the AVQ cost is too high, `dirs_v.budget()` subsamples the items, and every arm of that direction uses the same subsample. The `summary='budget'` row records this:
- V01: dbp 100k items with ntrain 25k; msm and hpq 300k items with ntrain 50k; t2i and deep the full 1M with ntrain 100k.
- V20: dbp 100k items with ntrain 50k; the other datasets use all 1M.
- V03 and V13: dbp 100k items.
- V05, V10 and V14: dbp 300k items.

Metrics: r10 is recall@10 on Q_test (2000 queries) and r10_val is the same on Q_val. rr100 (`r10_rerank100`) is r10 after an exact float rerank of the code's top-100. B is bits per dimension. "joint" is the query-aware joint basis with reverse water-filling bits, κ=1 unless stated.

**"joint+" means three different things in this round:**
- **V**: joint + an 8-bit unbiased factor, with the code shrunk by 8 bits ("joint+@eq", equal `bits_item`).
- **W**: clip (κ or quantile) + per-dimension gain + a 4-bit factor, memory-equal.
- **Z**: joint + a 4-bit LS coefficient.

Memory is `bits_total` per item = code + side information, plus constants (rotation, codebooks) amortised over n where the family does this (V). Z adds a list id and reports constants separately.

**Noise scale** (95% paired-CI full width at 2000 queries): t2i .012–.017, dbp .0075, msm ≈.010–.012. From the V20 and W20 CIs: deep ≈.017–.019, hpq ≈.011–.016. A difference below half of that is treated as noise (t2i .007, dbp .004, msm .005, deep .009, hpq .007).

**Sanity scan** over every row:
- 0 NaN or inf; 0 null recall fields.
- The only values outside [0, 1] are the ratio column `r10_ratio_a_over_b` in W19 (58 rows) and W20 (171 rows). That column is a ratio, not a recall.
- Skipped arms that the rows declare:
  - W20: AVQ skipped where it would need more than 64 sub-spaces (t2i B≥3, dbp at every B, msm and hpq B≥1.5); OPQ skipped above 384 sub-spaces (dbp B3 and B4).
  - Z05: the OPQ B=2 grid on dbp is reduced.
  - **Z07: the main comparison is skipped on all four datasets** that have it (t2i, msm, deep, hpq), because the matched rerank depth L comes out negative (−30525 and −30575, outside [10, 2000]).

Verdicts: **KEEP** meets the family's keep criterion (DIRECTIONS_R3) or is above noise on ≥ 4/5 datasets. **NEGATIVE** is worse than the reference, or the hypothesis is refuted. **NULL** means every effect is inside noise. **MIXED** depends on the dataset. **DIAG** is a diagnostic with no keep criterion. **SUSPICIOUS** may be a bug or a confound (see the list near the end).

Reference points (r10, no rerank; X12 seed 0 at full n; V20 joint+@eq and baseline at equal `bits_item`):

| | iso B1 / B2 | rand B1 / B2 | pca_recon B1 / B2 | joint κ1 B1 / B2 | joint+@eq (V20) B1 / B2 | V20 val-best baseline B1 / B2 | AVQ-PQ (V20) B1 / B2 |
|---|---|---|---|---|---|---|---|
| t2i | .1951 / .4223 | .1791 / .4139 | .1724 / .4319 | .2032 / .5087 | .2374 / .5253 | AVQ .2282 / AVQ .4843 | .2282 / .4843 |
| dbp | .8089 / .8871 | .8022 / .8860 | .8562 / .9277 | .8671 / .9422 | .8791 / .9472 (n=100k) | OPQ .8412 / PQ .9012 | .7754 / .8882 (unequal bits) |
| msm | .3200 / .5867 | .1912 / .5486 | .4936 / .6637 | .5230 / .7692 | .5518 / .7953 | AVQ .4692 / AVQ .7471 | .4692 / .7471 |
| deep | .2584 / .4112 | .2376 / .4038 | .1928 / .4348 | .1971 / .4911 | .2650 / .5517 | AVQ .2691 / AVQ .5695 | .2691 / .5695 |
| hpq | .4291 / .6676 | .4197 / .6595 | .5074 / .7242 | .5373 / .7714 | .5751 / .7832 | OPQ .5032 / AVQ .7411 | .4929 / .7411 |

iso carries +32 bits per item (one norm). At B1 that is +16% memory on t2i, +2% on dbp, +8% on msm and hpq, and **+33% on deep** (128 vs 96 bits).

---

## V. Faithful baselines at equal bits

- **V01** (faithful AVQ-PQ, T on val). Val picks T=.1 on dbp, msm and hpq, .2 on t2i and .3 on deep. joint+@eq vs AVQ, `s0/s1`:
  - t2i B1 .2374/.2349 vs .2282/.2311; B2 .5253/.5269 vs .4843/.4900.
  - dbp B1 .8790/.8796 vs .8120/.8078.
  - msm B1 .5491/.5605 vs .4965/.4955.
  - hpq B1 .5875/.5893 vs .5044/.5023.
  - **deep B1 .2650/.2637 vs .2691/.2686; B2 .5517/.5624 vs .5695/.5748.**
  - On msm B1, plain joint@eq (.555) beats joint+@eq.

  **KEEP on 4/5; deep loses at B2** (−.018/−.012). bits_total is equal within 1.3% except on dbp, where joint is 2292 vs AVQ 1662 at B1 (see S1).
- **V02** (centring). Uncentred AVQ beats centred AVQ on all 5: t2i .2282 vs .2140; dbp .7743 vs .7614; msm B1 .4747 vs .3262; deep .2691 vs .2588; hpq .4850 vs .4543. **NEGATIVE** for centring. The baselines therefore correctly use the MIPS (uncentred) form.
- **V03** (AVQ in the joint basis). Worse than AVQ in a random rotation on all 5: dbp .4854 vs .7811, deep .1326 vs .2591, hpq .2188 vs .4499, t2i .1872 vs .2117. **NEGATIVE**: query whitening does not stack with the anisotropic loss inside PQ.
- **V04** (OPQ / PQ: MSE vs σ∂; no dbp). Joint has the highest relative MSE but the lowest score-MSE everywhere (t2i B1 MSE .4737 vs PQ .303; score-MSE .2017 vs .249). OPQ-PCA has the lowest MSE on deep and hpq B2 but lower recall (deep .3639 vs PQ .4356). **DIAG**: lower reconstruction MSE does not mean lower score error.
- **V05** (PQ in a regularised query metric). λ=1 on dbp, deep and hpq; λ=.3 on t2i and msm. It fixes the round-1 collapse (dbp .5638 → .812) but stays below joint everywhere (msm B2 .7222 vs joint@eq .7836). **KEEP as a fix, NEGATIVE as a competitor.**
- **V06** (RaBitQ 1 bit as published). joint+@eq beats it on all 5: t2i .2953 vs .1872, dbp .8802 vs .8094, msm .5893 vs .3219, deep .3805 vs .2417, hpq .6010 vs .4265. On msm the 32-bit unbiased factor hurts (.5382 < joint .5553). **KEEP.**
- **V07** (extended RaBitQ, B2/3/4). joint+@eq beats it on all 5 at every B: deep B2 .6251 vs .5356; msm B4 .9195 vs .8618; dbp B4 .9843 vs .9676. **KEEP.**
- **V08/V09** (LVQ, faiss-SQ at 4 and 8 bits).
  - At 4 bits joint wins on all 5: LVQ t2i .8643 vs .7843, deep .8808 vs .7892; SQ msm .9082 vs .8389.
  - At 8 bits joint loses on all 5 against LVQ (msm .9603 vs .9871, dbp .9918 vs .9973). Against SQ it is mixed.
  - At B=8, joint@eq is capped at 8 bpd (1600 vs LVQ 1664 bits). That inequality favours the baseline.

  **MIXED** (wins at low bits, loses at high bits; the κ grid stops at 1.5).
- **V10** (16-centroid fast-scan PQ / AVQ-16). joint+@eq beats it on all 5 except deep B2, which ties (.5517 vs .5518). An 8-bit LUT costs ≤ .002. **KEEP.**
- **V11** (score-aware anisotropic levels in the joint basis vs Gaussian levels):

  | | B1 | B2 |
  |---|---|---|
  | t2i | +.010 | +.028 |
  | dbp (s0 only) | −.007 | −.003 |
  | msm | −.048 | −.004 |
  | deep | **+.055** (.2565 vs .2014) | **+.058** (.5488 vs .4911) |
  | hpq | +.014 | +.006 |

  **MIXED**, but this is the direction that explains deep: anisotropic levels close most of the gap to AVQ (deep B2 .5488 vs AVQ .5695).
- **V12** (aniso-optimal per-vector factor). It is ≈ the unbiased factor (≤ +.003). Spending the 32 bits on code instead beats a float factor: t2i .2781 vs .247, msm .5869 vs .5382, deep B1 .3096 vs .2795. **NULL** for the aniso factor.
- **V13** (AVQ in joint coordinates + factor). Worse than joint@eq everywhere; the factor adds ≤ .005 to AVQ. **NEGATIVE.**
- **V14** (Pareto, s0). joint and joint+unb8 are on the front at 1–4 bits on every dataset except deep. On deep at ~96 bits, AVQ (96.79 bits, .2691) dominates plain joint (96.3 bits, .2014). msm joint rr100 at B3/B4 (.9751/.9729) is below B2 (.9774): the clip floor. **KEEP with a deep caveat.**
- **V15** (rerank depth L*).
  - Target .95: joint+ needs the smallest L on t2i (B2 79 vs AVQ 140), msm, hpq and dbp.
  - Target .99: AVQ needs less on msm B2 (73 vs 241) and on deep (B2 129 vs 286; B1 joint+ never reaches it).

  **MIXED.**
- **V16** (8/4-bit queries). An 8-bit query loses ≤ .0014 and the method ranking is unchanged. A 4-bit query loses up to .093 (dbp B1). **KEEP** (the ranking is invariant at 8 bits). Contrast with Z08 below.
- **V17** (baseline training size; no dbp). AVQ moves by ≤ .01 from 10k to 200k. **OPQ is under-trained on msm B1** (.3325 / .4331 / .4869 at 10k / 50k / 200k); hpq .4585 → .5089. msm PQ B1 is non-monotone and seed-dependent. **NULL for AVQ/PQ, CAVEAT for OPQ.**
- **V18** (codebook size). 8-bit codebooks are best except t2i B1 (PQ 6-bit) and deep B2 (AVQ 6-bit .5685). **NULL**: the baselines are configured correctly.
- **V19** (ITQ inside equal-bit blocks). ≤ ±.008. **NULL.**
- **V20** (summary: joint+@eq − Q_val-best baseline, equal `bits_item`, paired CI):

  | | B1 | B2 | B3 |
  |---|---|---|---|
  | t2i (AVQ) | +.0092 [.0008, .0175] / +.0037 [−.0045, .0115] | +.0411 / +.0369 | +.0433 / +.0432 |
  | dbp s0 (OPQ, PQ, PQ; n=100k) | +.0379 | +.0459 | +.0324 |
  | msm s0 (AVQ) | +.0826 | +.0482 | +.0160 |
  | **deep (AVQ)** | −.0041 / −.0049 (ns) | **−.0178 [−.0263, −.0094] / −.0124 [−.0212, −.0041]** | **−.0215 / −.0168** |
  | hpq s0 (OPQ, AVQ, AVQ) | +.0718 | +.0420 | +.0288 |

  - Plain joint (no factor) vs best on deep: −.068 / −.078 / −.063.
  - The keep criterion (≥ 4/5 datasets at 1 and 2 bits) is **met (4/5)**; deep fails.
  - Caveats: (i) V20's AVQ grid is T ∈ {.2, .3}, which excludes the T=.1 that V01 picked on dbp, msm and hpq. From V01, that costs AVQ ≈ .04 at msm B1, .017 at msm B2 and .027 at hpq B1, so the margins shrink but stay positive. (ii) dbp memory is unequal against AVQ (see S1).

## W. Robust quantisation of non-Gaussian coordinates (the msm floor)

- **W01** (DIAG). msm B4: clipping causes .7576 of the selected-item error (.4441 over all items), and the top-5 coordinates carry .6887. The clip fraction on selected items ≈ all items ≈ the Gaussian value. On deep the maximum kurtosis is 13.7, but the clip share is only .31.
- **W02** (fine κ*). At full scale κ* is 1.1–1.4 on msm (the smoke run gave 1.8). Gain vs κ=1: msm B1 +.034, elsewhere ≤ +.02. msm B4 κ1 .9062 vs best .9102: the r10 floor at 1M is much milder than in the 50k smoke (.7826). κ* does not track kurtosis. **MIXED.**
- **W03** (empirical quantile clip). ≈ Gaussian κ except on msm: B4 .9248 vs .9082, **rr100 .9999 vs .9729**; B2 rr .9954 vs .9774. **KEEP for msm** (it removes the rerank floor).
- **W04** (Lloyd levels). −.01 to −.08 everywhere (msm B1 .4769 vs .5553). **NEGATIVE.**
- **W05** (companding). Wins at B≥3 (msm B4 .9229, rr ~.999; t2i B4 +.009) but msm B1 −.10. **MIXED.**
- **W06** (label-free per-coordinate κ). msm B4 .9276 vs .9082 (+.019); elsewhere within ±.005. **MIXED (msm only).**
- **W07** (exact heavy-tailed coordinates). Spending the bits on code wins almost everywhere. The exception is msm B4 sel_err exact .9278/.9127 vs code .9106/.9090. **NEGATIVE.** See S6.
- **W08, W09, W10** (empirical D_i(b) allocation, free 0-bit prediction, linear MMSE decoder). All within ±.007. **NULL.**
- **W11** (per-dimension gain, ridge 1e-6…1e-2). t2i B1 +.031/+.038, B2 +.013/+.010; dbp B1 +.021; hpq B1 +.039; deep B1 +.024/+.028; msm 0. The ridge is still at the **upper** edge (.01) on t2i B1/B2, deep B1 and hpq B1. **KEEP with a grid-edge caveat.**
- **W12** (mixed radix). +.002 to +.009. **NULL / weak.**
- **W13** (dither). −.004 to −.046. **NEGATIVE.**
- **W14, W15** (rotation inside equal-bit blocks, optimal 1-bit thresholds). **NULL.**
- **W16** (L2-normalised + norm). `norm_cv=0` on dbp, msm, deep and hpq, so the arms are identical by construction there. On t2i, normalised .2049 vs raw .2564. **NEGATIVE.**
- **W17** (query-aware centre). ≈ data mean (±.005). A zero centre hurts badly (msm B4 .6894). **NULL** (zero centre NEGATIVE).
- **W18** (msm floor decomposition). At κ=1 the clip share of selected-item error rises from .32 (B1) to .95 (B8), and rr100 is stuck at .966–.977. At κ=2 the clip share is ≈0 and rr is .9999, but r10 B8 .9727 < iso .9829. The κ=1 RMSE ratio is non-monotone in B. t2i and deep have no floor. **DIAG**: the floor is clipping, not allocation.
- **W19** (W's joint+ vs joint κ_val, memory-equal):
  - t2i B1 +.020/+.015, B2 +.022/+.039; dbp +.012 / +.004; msm ≈0 / +.014 / +.017 (B1/B2/B4); deep +.015 / **+.066** / +.030; hpq +.027 / +.009 / +.005.
  - msm B4 rr100 .9999 vs .9663 (floor removed).
  - Ablation: the factor is the main component on deep and t2i (deep B2 without the factor .4911 vs .5575); clip is the main component on msm.

  **KEEP.** The W keep criterion (floor removed, rr joint ≥ iso, no other dataset −.003) is met by this stack.
- **W20** (W's joint+ − best matched-byte PQ-family baseline; `bits_total` equal by assert).
  - t2i, dbp, msm and hpq: a > b at every B. hpq B4 is a > b on s0 and a tie on s1 ([−.0013, .0056]).
  - deep:
    - B1 −.0513/−.0488;
    - B1.5 +.048;
    - B2 −.0143 [−.0226, −.006] / −.0042 [−.0128, .0043];
    - B3 +.029/+.040;
    - B4 −.0152/−.0076.
  - Baselines are weaker than in V20: 20k training items, AVQ skipped above 64 sub-spaces, and AVQ T fixed at .2 at 1M.

  **KEEP on 4/5, deep NEGATIVE.** The deep B1.5/B3 wins coincide with zero-padded PQ layouts (S3).

## X. Robustness of the joint basis to query shift (3 seeds)

- **X01** (log size 100…90k; LW vs val-chosen shrinkage toward I). r10 at log 100 vs 90k for none / val_safe / LW:

  | | none | val_safe | LW |
  |---|---|---|---|
  | t2i B2 | .199 vs .509 | .462 | .413 |
  | dbp B1 | **.0001** | .857 | .852 |
  | msm B1 | .185 | .518 | .189 |
  | deep B2 | .392 | .463 | .461 |
  | hpq B2 | .292 | .758 | .683 |

  - At log 1000, val_safe retains ≥ .87 of the full-log gain on every dataset at B2 (t2i .78–.89).
  - Ledoit-Wolf λ is tiny (≤ .0008 on msm at 1k) and does not rescue small logs.
  - dbp collapses below 300 queries because rank(Sq) < d=1536, so many directions get 0 bits.

  **KEEP** (val-chosen shrinkage); **NEGATIVE** for LW/OAS.
- **X02** (drift: held-out query clusters). joint − iso on unseen clusters:
  - dbp, msm and hpq: +.06 to +.25 at B1 and B2 on all 3 seeds, so joint never loses.
  - t2i B1: random split −.050/−.015/−.002, far split −.001/−.028/−.035, so joint loses there.
  - t2i B2: +.039 to +.058.
  - deep B1: −.05 to −.14, with iso's +33% memory.
  - deep B2 random split: −.008/+.068/+.020, a **sign flip across seeds** because the held-out clusters depend on the seed.

  **MIXED** (B1 on t2i and deep fails).
- **X03** (shrink to Sx vs to I, in distribution and under drift; drift keep_pass per seed s0s1s2). B2 passes 111 on all 5 (worst loss ≤ .002). B1 fails on t2i (001) and deep (000). The in-distribution rows are never evaluable (no shifted part). Shrinking to Sx is never better than shrinking to I. **MIXED.**
- **X04** (length shift). There is no length metadata, so the split uses the proxy "cosine to the query mean". keep_pass on dbp, msm and hpq at B1/B2 and on t2i and deep at B2. It fails at B1 on t2i (loss .012) and deep (.10). **MIXED** (proxy only).
- **X05** (stress: queries steered into the low-Sq directions, t=.5/1). keep fails on t2i (B1 .04–.06, B2 .07–.08), on msm B2 (.017–.051) and on deep (B1 .05, B2 .018–.031). It passes on dbp and hpq. **NEGATIVE**: an adversarial direction shift beats shrinkage.
- **X06** (mixture with items as queries). B2 passes 111 on 4/5; t2i passes 101 (worst loss −.001/+.016/−.004). B1 fails on t2i (items part .087–.108) and deep. **MIXED.**
- **X07** (stale basis, PC1-ordered log).
  - Passes on dbp, msm and hpq.
  - t2i fails: worst decile loss .085–.109 at B1, .025–.063 at B2.
  - **deep fails: .195–.236 at B1, .117–.142 at B2.** On deep B1, joint goes from .349 on decile 0 to .070 on decile 9, while iso stays at .17–.32.

  **NEGATIVE on t2i and deep.**
- **X08** (query noise .1/.3/.5). Passes on 5/5 at B2 and on 4/5 at B1 (deep B1 fails, loss .053–.059, the iso-memory effect). **KEEP.**
- **X09** (low-rank Sq). A small rank never beats the full Sq. Rank 16–64 loses ≤ .012 (dbp rank 16 within .001). **NULL.**
- **X10** (mean only: Sq = m mᵀ + floor). Versus full joint:
  - dbp −.005 to +.001; deep B2 with the Sx floor +.000 to +.003.
  - msm −.003 to −.03; hpq −.006 to −.016.
  - t2i −.03 to −.10.
  - It needs only 100 queries.

  **KEEP as a cheap fallback** on 4/5; NEGATIVE on t2i.
- **X11** (1k-query logs, 3 disjoint). diff vs full log: none / LW / OAS cost −.005 to −.037. val_safe to I costs only +.003 to −.007 (t2i −.006 / −.014). **KEEP** (val-chosen shrinkage to I), **NEGATIVE** for LW/OAS.
- **X12** (queries ≈ items). On dbp, msm and deep, cos(mean q, mean x) is .985–.9999 and tr Sq/Sxu = 1. On deep and dbp, joint ≈ pca_qaware (|Δ| ≤ .004). On t2i the item-moment joint loses −.057 (B1) and −.10 (B2), so the log matters there. **DIAG.**
- **X13** (label-free gain predictor). Within one dataset, Spearman(predicted gain, measured gain) is 1.0 at B2 and .3–.9 at B1. Across datasets it fails: deep has am_gm 4.72 (> t2i 2.48) but a negative B1 gain vs iso. **MIXED** (within-dataset only).
- **X14** (modality gap t). On t2i the gain vs iso at B1 goes +.006 → −.065 as t → .75. On msm it stays +.14 to +.20, except at B2 t=.5 (+.008). **DIAG.**
- **X15** (leave-one-cluster-out, 16 clusters). Number of clusters with CI < 0 vs iso:
  - t2i B1 6/4/5, B2 1/0/0;
  - deep B1 12/13/14, B2 3/2/3;
  - dbp, msm and hpq 0.

  **MIXED.**
- **X16** (OOD routing to an iso fallback). AUROC for detecting losers is .56–.80. At 2B memory, routing loses −.02 to −.24 vs iso and −.04 to −.31 vs joint. **NEGATIVE.**
- **X17** (minimax ρ on the worst val cluster). ±.01 vs ρ=0. **NULL.**
- **X18** (query log stored as 8/4/2/1-bit codes). |Δ| ≤ .005 down to 2 bits on every dataset; at 1 bit the worst is t2i B2 −.020. **KEEP** (a 2-bit log is enough).
- **X19** (basis stability between log halves). Top-16 overlap is .84 (t2i), .90 (deep) and .82 (msm) at 1k per half, and ≥ .99 at 45k. Recall differs by ≤ .009 between halves. **DIAG** (stable).
- **X20** (pre-registered robustness table; keep = worst shifted loss ≤ .005 and retention ≥ .70):

  | | B1 keep_pass argmax / safe (s0s1s2) | B2 keep_pass argmax / safe | B1 worst loss | B2 worst loss |
  |---|---|---|---|---|
  | t2i | 000 / 000 | **100 / 101** | .087–.108 (items) | −.001/+.017/+.012 (argmax), −.001/+.016/−.004 (safe) |
  | dbp | 111 / 111 | 111 / 111 | −.05 to −.06 | −.05 |
  | msm | 111 / 111 | 111 / 111 | −.13 to −.16 | −.08 to −.11 |
  | deep | 000 / 000 | 111 / 111 | .090–.134 | +.002/−.043/−.030 |
  | hpq | 111 / 111 | 111 / 111 | −.07 to −.09 | −.08 |

  - The t2i B2 losses that break keep come from the items-as-queries part, with seed-dependent cluster splits.
  - **Family verdict:**
    - KEEP at B2 on 4/5 × 3 seeds;
    - t2i B2 is seed-dependent (1–2 of 3 seeds pass; worst loss ≤ .017);
    - FAIL at B1 on t2i and deep (all seeds).
  - The B1 failures are partly a memory artefact, because iso carries 32 more bits (deep +33%).

## Y. The σ∂ boundary law as a unified theory (seed 0 only; `$Y_PRIOR` not set)

Y02 and Y18 contain no pooled cross-dataset rows (there is no `pooled` summary in Y18). The cross-dataset prediction the plan asks for was therefore **not run**; every Y fit below is within a single dataset.

- **Y01** (ordering across families).
  - Spearman(σ∂_val, recall) over 29 configs is .989–.998 on all 5. Cross-family pair concordance is .957–1.0.
  - Reconstruction MSE gives ρ .80–.92 and concordance .74–.88. On the PQ-like subset, MSE ρ falls to .09–.60 (msm .086, hpq .143).

  **KEEP**: σ∂ orders every family; MSE does not.
- **Y02** (one z-curve, LOFO). LOFO MAE is .011 / .0026 / .015 / .0095 / .012 (t2i / dbp / msm / deep / hpq), all < .02. The **zero-parameter** law is biased high by +.09 to +.23 (MAE .233 t2i, .145 msm, .222 deep, .095 hpq; dbp .014). **KEEP (fitted curve), NEGATIVE (zero-parameter closed form).**
- **Y03** (does σ∂ explain OPQ/AVQ vs PQ where MSE does not?).
  - AVQ beats PQ in 9 of 10 (dataset, B) pairs, yet reconstruction MSE says AVQ is worse in all 10.
  - The sign of Δσ∂ matches Δr10 in 19/20 contrasts; the exception is dbp B2 AVQ−PQ, a .0014 tie.
  - The law under-predicts the size of the difference (msm B1 joint−PQ predicted +.067 vs +.229 measured).

  **KEEP (sign), MIXED (magnitude).**
- **Y04** (common-mode share of boundary error). PQ/OPQ/scalar .58–.96; **RaBitQ .03–.10** (its error is almost all residual). The MSE-as-noise predictor is no better than σ∂. **DIAG.**
- **Y05** (recall from the spectrum only). MAE over all B: .177 t2i, .013 dbp, .128 msm, .172 deep, .081 hpq. At B3/B4 only: .010–.056. **NEGATIVE** at B ≤ 2.
- **Y06** (allocation theory). Integer greedy is .22–.28 bits/dim from Shannon at B1 and .43–.50 at B2. Continuous scalar is only .02–.04 bits better than integer; mixed radix is ≈ .01 bits / +.002–.008 r10 better. **DIAG**: the remaining gap is the scalar-quantiser gap (~.25 b/dim), not the allocation.
- **Y07** (GT-free σ). Raw MAE .13–.31 (dbp .019); LOFO-linear MAE .014–.052. **NEGATIVE as label-free**; usable only after calibration.
- **Y08** (recall after rerank of top-L from the law). Zero-parameter MAE at L=10 is .27 (t2i), .16 (msm), .27 (deep) and .11 (hpq), falling to .01–.07 at L=200. The val-calibrated σ scale still has MAE .05–.14. **NEGATIVE** (outside dbp).
- **Y09** (per-query adaptive rerank depth). Gain over a fixed L at the same mean depth: mean +.003 to +.008 (max +.018 msm); dbp −.004 (min −.021). **NULL / weak.**
- **Y10** (label-free config choice under a memory budget).
  - val_recall and law_val have regret ≤ .009 on 4/5.
  - On **deep**, law_gtfree picks pca_qaware / joint (regret .036–.071) while val picks iso_unbiased.
  - neg_MSE regret is up to .061.

  **KEEP for the val law; NEGATIVE for the GT-free law on deep.**
- **Y11** (law across k). LOFO-logit MAE at k = 1 / 10 / 100 is ≤ .021 on 4/5; msm k=100 .029. **KEEP.**
- **Y12** (law vs n). The val curve fitted at 10% of n predicts 100% with MAE .005–.017, except msm (.078). Transferring σ alone is biased (.08–.22). **MIXED.**
- **Y13** (law vs d). Leave-one-d-out curve MAE .014–.028; zero-parameter .19–.36. **KEEP (fitted), NEGATIVE (closed form).**
- **Y14** (law under IVF). With residual codes the law over-predicts by .07–.36 (msm joint B2 nprobe 16: −.005). **NEGATIVE.** By-product: IVF residual joint B1 beats iso on deep (.336 vs .310 at nprobe 16).
- **Y15** (predict the factor gain). LOFO MAE .005–.024, sign agreement .79–1.0. **MIXED** (deep .024, msm max .117).
- **Y16** (bootstrap CI of the law). LOFO MAE CI upper bound ≤ .025 on all families except deep RaBitQ (.043). **Prediction-interval coverage is .16–.76** (ALL: .48 t2i, .76 dbp, .52 msm, .16 deep, .40 hpq): the intervals are far too narrow. **NEGATIVE (calibration).**
- **Y17** (quantised queries). Float-query curve MAE .004–.014; the additive analytic σ² adds nothing (MAE = zero-parameter). **KEEP (curve), NULL (additive term).**
- **Y18** (within-dataset Spearman). σ∂_val ρ .994–.998 on all 5. The cheap proxy (50 queries × 5% items) gives .98–.99 except **msm .715** (z proxy .742, worse than the MSE proxy .884). The pooled (cross-dataset) row is absent. **KEEP (full val), MIXED (proxy).**
- **Y19** (1-bit Gaussian closed form vs simulation). Closed-form error is .14–.43 (dbp ≤ .02), but **Gaussian simulation error is only ≤ .047**, and the empirical-shape simulation ≤ .059. Residual kurtosis is ≈ 0. **DIAG, important**: the zero-parameter bias in Y02/Y05/Y08/Y13/Y14 comes from the closed-form approximation (`formula_recall`), not from non-Gaussian noise.
- **Y20** (summary; keep = MAE < .02 per family, LOFO-logit). keep=True for 36 of 40 (family, dataset) cells. It fails on t2i scalar_pca (.022), msm AVQ (.038), msm scalar_rand (.021) and deep RaBitQ (.033). The zero-parameter and GT-free predictors fail everywhere except dbp. **KEEP within dataset (LOFO fitted curve); the plan's 5-dataset single-curve criterion is UNTESTED** (no `$Y_PRIOR`).

## Z. End-to-end CPU system (seed 0 only)

- **Z01/Z02** (IVF 1024 / 4096 + residual codes, nprobe = all). r10 / rr100:
  - t2i B1: joint+ .326 / .803 vs AVQ .288 / .749 vs PQ .265 / .699. The IVF residual is much better than fullscan joint (.203).
  - dbp: joint+ .872 vs PQ .762 (AVQ .696, T fixed at .2).
  - msm B1: joint+ .532 vs AVQ .426.
  - hpq B1: joint+ .582 vs PQ .501.
  - **deep B1: AVQ .403 vs joint+ .352; B2: AVQ .677 vs .621** (Z02: .431 vs .384; .697 vs .641).
  - joint+ carries +4 bits per item vs AVQ (214 vs 210), i.e. ≤ +2%.

  **KEEP on 4/5, deep NEGATIVE.**
- **Z03** (scan kernels, numpy proxy). Byte-LUT scans run at ≈ .2 GB/s: t2i 1-bit joint 132 ns/item vs float GEMV 56 ns/item, so **compressed full scans are 2–3× slower than float in this proxy**. joint 1-bit uses 27 bytes vs rand 25 (bit-plane padding of the variable allocation, not counted in bits_total; S11). **DIAG.**
- **Z04** (encode / train cost). joint encodes 1.2–1.7e5 items/s and trains in ≈ .03 s. AVQ encodes 1.4–2.8e3 items/s and trains in 58–101 s on 20k items, so joint is **≈ 50–100× faster** to encode and ≈ 2000× faster to train. **KEEP** (system advantage).
- **Z05** (full memory table at val-chosen nprobe). Same ordering as Z01. On deep at B1, AVQ .395 vs joint+ .345, at equal 138-bit-with-ids memory. On dbp, PQ's amortised bytes per item are 223 vs joint 250 (the d² rotation over 300k). **MIXED.**
- **Z06** (recall vs QPS proxy, full scan + rerank 100).
  - The QPS proxy is ≈ equal across codes at the same bytes (deep B2 ≈ 7.5–8.2).
  - joint+ is on the recall front at B2 on deep (.957 vs PQ .911).
  - At B1 on deep, iso (+33% memory) .706 and rand .669 beat joint .599 / joint+ .673.

  **MIXED.**
- **Z07** (cascade 1-bit → 4-bit → float). **All main comparisons skipped** (negative matched L). **SUSPICIOUS / not evaluated.**
- **Z08** (fast-scan LUT quantisation, faiss style, 4-bit groups). **Joint is fragile, rand is not.**
  - 8-bit LUT: joint −.003 to −.036 (dbp B2 .9422 → .9064; msm B2 −.024), rand ≤ .001.
  - 6-bit LUT: joint −.07 to −.20.
  - 4-bit LUT: joint collapses (r10 .10–.47), rand loses ≤ .04.

  **NEGATIVE for joint as-is.** This contradicts V16's "8-bit LUT ≤ .0014" (S12).
- **Z09** (float reads at rerank, L*). At target .95 on B2, joint/joint+ need L 50–100 vs PQ / iso 100–300 on t2i, msm, deep and hpq. At B1 on deep, every method needs 750–1000. **KEEP.**
- **Z10** (best (B, L) under a byte / time budget). On t2i joint is chosen at every budget (B1 L1000 .924 vs rand .855). On **deep, rand is chosen** at 16 MB (.965 vs joint .924) and 32 MB. **MIXED.**
- **Z11** (batched vs single query). Decode-once + GEMM beats the byte-LUT only at batch ≥ 16. Float GEMM is faster than decode+GEMM at every batch size (t2i batch 256: 126 vs 102 qps). **NEGATIVE for a CPU speed claim** (numpy proxy).
- **Z12** (basis build). eigh time .03 s at d=200, 3.6 s at d=1536 and 8.6 s at d=2048; item moments 2.4 s on t2i. **DIAG** (cheap).
- **Z13** (add 10% new items with the old basis). Random adds: no change. PC1-shifted adds:
  - rr100 on the new items drops (t2i fullscan B1 .480 old vs .538 rebuilt);
  - with stale IVF centroids it drops further (t2i .731 vs .824).

  **MIXED**: the basis is stable, but the IVF centroids need a rebuild.
- **Z14** (delete 10% / 30%). Stale vs rebuilt within ±.005 everywhere. **NULL** (deletes are safe).
- **Z15** (threads 1/2/4). Float GEMM scales 2.3×; the byte-LUT does not scale (171 → 178 ns/item). **DIAG.**
- **Z16** (IVF residual + coefficient). A 4-bit coefficient adds +.002 to +.023. A 32-bit coefficient is no better than 4-bit and worse on msm (.491 vs .520). **KEEP (4-bit).**
- **Z17** (rerank from an 8/4-bit code instead of float). 8-bit rerank costs ≤ .025 (deep B2 .934 → .909); 4-bit costs up to .15. **MIXED.**
- **Z18** (1-bit scan + 4-bit refine vs one 2-bit code). The rows flag unequal memory (2.5× the bytes). Even so, rr100 is lower for joint (−.010 to −.028); rand gains on deep (+.082). **NEGATIVE** (and unequal memory).
- **Z19** (latency p50/p95/p99, numpy). Full-scan joint 2-bit + rr100 is slower than exact float (t2i p50 255 vs 45 ms). IVF1024 joint2 P32 is 3.3× faster than float on t2i (13.6 ms, rr .928) and 4.6× on deep (6.2 ms, .953), but slower on msm (122 vs 79 ms at P128). **MIXED.**
- **Z20** (recommended config per budget, CI vs best baseline).
  - joint+ beats the best baseline at r10 on 4/5 at every budget, e.g. deep B2 +.109 [.099, .119] vs PQ and msm B1 +.217 vs iso.
  - On deep at B1, joint+ loses to iso: −.015 [−.025, −.005]; rr100 −.033.
  - On msm at the B4 budget, rr100 −.029 [−.034, −.024]: joint+ was capped at B2 by val.
  - **The Z20 baseline set is only {pq, iso, rand}** (no AVQ or OPQ), and the budget is ≤ rather than equal (equal_bits=0 in most rows).

  **KEEP vs this set, but not a faithful-baseline result** (S13). Z keep criterion (on the recall–QPS or recall–bytes front on ≥ 4/5): met for recall–bytes; not met for QPS in the numpy proxy (Z03/Z11).

---

## Cross-family summary

**Robust positives** (seed-stable, above noise, ≥ 4/5 datasets):
1. joint+@eq beats every faithful scalar / RaBitQ / LVQ-4 / SQ-4 / PQ-16 baseline at 1–4 bits on 5/5 (V06, V07, V08/09 at 4 bits, V10), e.g. RaBitQ 1-bit msm .5893 vs .3219.
2. joint+@eq beats the Q_val-best PQ-family baseline (incl. faithful AVQ) at B1–B3 on 4/5 (V20: t2i B2 +.041/+.037, msm B1 +.083, hpq B1 +.072, dbp B2 +.046). The same holds under IVF residual coding (Z01/Z02) and at matched bytes in W20.
3. σ∂ orders recall across all code families (Y01 ρ ≥ .989 on 5/5) where reconstruction MSE fails (Y03: MSE gets AVQ vs PQ wrong in 10/10). A LOFO-fitted z-curve predicts recall with MAE < .02 on 5/5 (Y02).
4. Val-chosen shrinkage to I makes small logs safe: 100 queries keep ≥ .46 r10 on t2i B2 vs .199 unshrunk, and 1k-query logs lose ≤ .007 except on t2i (X01, X11). A 2-bit query log is enough (X18). The basis is stable (X19).
5. The msm floor is removed by empirical clipping (W03 / W19: rr100 .9999 vs .97). The 4-bit coefficient is worth +.002 to +.023 under IVF (Z16). Encode / train is 50–100× faster than AVQ (Z04).

**Robust negatives:**
1. **Deep**: joint+ loses to AVQ at equal bytes at B2/B3 on both seeds (V20 −.018/−.012 and −.022/−.017; Z01 B1 −.05, B2 −.056). Plain joint loses to iso at B1 even after accounting for robustness (X20, X02, X07).
2. Centring AVQ, AVQ in the joint basis, and AVQ + factor in joint coordinates (V02, V03, V13); Lloyd levels (W04); dither (W13); exact heavy-tailed coordinates (W07); normalisation (W16); OOD routing to iso (X16).
3. Ledoit-Wolf / OAS shrinkage (X01, X11): λ is too small to help small logs.
4. The zero-parameter closed-form law and the GT-free σ (Y02, Y05, Y07, Y08, Y13, Y14) are biased by +.1 to +.4 outside dbp. Y19 shows the bias is the closed form itself (Gaussian simulation error ≤ .047).
5. CPU speed: in the numpy proxy, compressed scans are slower than float GEMV (Z03, Z11, Z15). Joint is fragile to fast-scan LUT quantisation (Z08: 8-bit −.036 on dbp, 4-bit collapse).

**Null:** V12 (aniso factor), V18, V19, W08–W10, W12, W14, W15, W17, X09, X17, Y09, Y17 (additive term), Z14.

**Surprises:**
- IVF residual coding raises fullscan joint r10 a lot (deep B1 .197 → .336; t2i .203 → .302). Under IVF, joint beats iso on deep at B1 (Z01, Y14).
- V11 anisotropic levels in the joint basis close the deep gap (+.055/+.058).
- On deep, rand beats joint at B1 (Z10 budget choice, Z13 .237 vs .198).
- W18 / W02: the msm floor at full scale is far milder than the smoke run (κ1 B4 .9062 vs best .9102).
- Z08 vs V16: the LUT sensitivity depends on the LUT scheme.

## SUSPICIOUS list

- **S1 Unequal memory in "equal" dbp contrasts.**
  - V01 / V20 / V03 / V10 / V13 on dbp (n=100k subsample): joint's d² rotation is amortised over n, so joint is 2292 vs AVQ 1662 `bits_total` at B1 (+38%), and 3828 vs 3198 at B2.
  - V20 dbp vs OPQ/PQ is fair (2292 vs 2417).
  - V01 dbp also uses ntrain 25k.
- **S2 V20 AVQ grid** T ∈ {.2, .3} excludes T=.1, which V01 chose on dbp, msm and hpq. AVQ is understated by ≈ .02–.04 at B1.
- **S3 W20 deep wins at B1.5 and B3** coincide with zero-padded PQ layouts (dp=108 for d=96). With the unpadded AVQ64 at B3 in V20, joint+ loses (−.0215). W20 baselines also use 20k training and a fixed T.
- **S4 Sign or significance flips across seeds:**
  - V20 t2i B1: CI > 0 on s0, not on s1;
  - W20 deep B2: significant on s0, tie on s1;
  - W20 hpq B4: a > b on s0, tie on s1;
  - X02 deep B2 random split: −.008 / +.068 / +.020;
  - X02 t2i B1 far split: −.001 / −.028 / −.035.

  The X02 flips are expected, because the held-out clusters are drawn with the seed.
- **S5 PQ k-means instability at 1 bit on msm**: pq256_rand B1 .2449 vs .3053 across seeds, and non-monotone in ntrain (V03, V17). X12 msm rand B1 also varies .1912 / .1673 / .2434 across seeds. OPQ is under-trained on msm B1 at ≤ 100k (V17).
- **S6 W07 msm**: exact coordinates *below* plain joint at B1/B2 (.4258 vs .523; .7518 vs .7692). This contradicts "exact ≥ coded" and is probably a scale mismatch, as with round-2 R.
- **S7 W19 msm "minus clip" collapse** (.5918 on s0 B2, .6684 on s1 B4). Factor + κ=1 interact, and the two seeds pick different configurations.
- **S8 V08 B=8**: joint@eq is capped at 1600 bits vs LVQ 1664 (unequal, favours the baseline).
- **S9 W11 ridge** still at the grid edge (upper end .01) on t2i B1/B2, deep B1 and hpq B1.
- **S10 X20 t2i B2 keep is seed-dependent**: argmax 100, safe 101; worst loss up to +.017. It passes on s0 only for argmax. This is not a bug: the keep_pass values agree with worst_loss on every row checked.
- **S11 Z03 bit-plane padding**: joint 1-bit is 27 bytes/item on t2i vs rand 25 (+8%), 14 vs 12 on deep (+17%). This is not in bits_total, so the memory claims for joint undercount the real scan layout.
- **S12 Z08 vs V16**: 8-bit LUT loss ≤ .0014 in V16 vs up to .036 for joint in Z08 (dbp B2). Different LUT schemes (per-query vs fast-scan group scale), so they are not necessarily contradictory, but the code should be checked before either is cited.
- **S13 Z20 baseline set** {pq, iso, rand} with no AVQ or OPQ, and `equal_bits`=0 in most rows (budget ≤, not equal). The deep B2 "+.109 vs PQ" contradicts V20/Z01, where AVQ wins on deep.
- **S14 Z07** main comparison skipped on all datasets (matched L negative: −30525 / −30575), so the cascade is unevaluated.
- **S15 Three definitions of "joint+"** (V: 8-bit unbiased factor; W: clip + gain + 4-bit factor; Z: 4-bit LS coefficient). Cross-family comparisons of "joint+" are not like-for-like.
- **S16 X B1 contrasts against iso** are unequal by design (+32 bits; +33% on deep). The B1 X20 failures on deep and t2i are partly memory.
- **S17 Y cross-dataset rows absent** (`$Y_PRIOR` not set). The Y keep criterion ("one curve on 5 datasets") was never actually tested.

## Implications for round 4 (ranked)

1. **Headline: joint+ vs the strongest faithful baseline at equal bytes on 5 datasets, with CIs.**
   - Merge the three "joint+" variants into one pre-registered stack: W19 clip + gain + 4-bit factor, plus V11 aniso levels as a candidate.
   - Run one V20-style table at B1/B2/B3 with 2 seeds on all 5 datasets, at full n (no dbp subsample, or report bits_total including the rotation).
   - Use the AVQ grid T ∈ {.1, .2, .3}, OPQ trained on ≥ 200k, and unpadded layouts.
   - Report `bits_total` equality per row.
   - Current state: 4/5 wins (t2i B1 marginal; deep loses −.012 to −.022).
2. **Why deep loses.** The evidence points to score-aware (anisotropic) levels: V11 +.055/+.058 closes most of the gap; AVQ is strongest on deep at T=.3. Deep is also the dataset where queries ≈ items (X12), so query-awareness adds little over PCA. Test:
   - joint + V11 aniso levels + factor vs AVQ at equal bytes;
   - joint under IVF residual vs IVF-AVQ (Z01 −.05);
   - joint at B1 vs iso at equal bytes, i.e. joint given the 32 iso bits.
3. **dbp equal-memory fix.** Count the d×d rotation (1536² floats) per item at the real n, or use a structured (Hadamard / block) rotation. Rerun V20 dbp at 300k with AVQ sub-sampled only for training, so that `bits_total` is equal to within 2%.
4. **σ∂ law out of sample (Y).**
   - Set `$Y_PRIOR` and run the cross-dataset leave-one-dataset-out curve; this is the actual keep criterion.
   - Replace `formula_recall` with Gaussian simulation (Y19: error ≤ .047 vs closed form .14–.43).
   - Fix prediction-interval calibration (Y16 coverage .16–.76).
5. **System / QPS (Z).**
   - Write a real SIMD fast-scan kernel; the numpy proxy shows compressed scans 2–3× slower than float GEMV.
   - Give joint a per-group LUT scale (Z08 collapse) and account for bit-plane padding (S11).
   - Fix Z07's matched-L computation.
   - Add AVQ/OPQ to Z20 with equal bits.
   - IVF + joint2 is already 3–5× faster than exact float on t2i and deep, but not on msm.
6. **Shrinkage robustness (X).**
   - Adopt val-chosen shrinkage to I (safe rule) as the default. It passes X20 at B2 on 4/5 × 3 seeds (t2i 1–2 of 3) and makes 100–1000-query logs usable.
   - Add seeds on t2i B2 (S10: keep passes on 1–2 of 3 seeds).
   - Re-run the B1 contrasts against iso at equal bytes (S16).
   - Stress (X05) and stale-PC1 (X07) shifts on t2i and deep remain open failures: consider a mean-only fallback (X10) or periodic re-estimation of Sq.
