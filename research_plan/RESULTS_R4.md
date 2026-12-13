# Round 4 (DIRECTIONS_R4): what each direction showed

Source: `research_plan/results_data/r4.json.gz` (keys `DIR|data|seed`, the same rows as `r4.md`), full runs only, families AA, AB, AC, AD, AE (100 directions). Datasets: **t2i** (T2I-1M, d=200, 1M items), **msm** (MSMARCO e5-small, d=384, 1M), **hpq** (d=384, 1M), **deep** (Deep1M, d=96, 1M), **dbp** (DBpedia-OpenAI, d=1536). Unless a bullet says otherwise:
- dbp results use `dbp_n300000` (300k items).
- AA02, AA06, AA09 and AA14 use `dbp_n100000` by design (HANDOFF_OPERATIONS §17).
- AB14–AB16 are synthetic problems stored under the `deep` key: 100k items, d ∈ {64, 128}.
- AC19 uses synthetic problems with 200k items at each dataset's d.

Excluded keys:
- the smoke keys `deep_n50000` and `dbp_n50000` (200 keys, 2 per direction);
- 149 round-1 leftover keys A01–E10 that also sit in `r4.json` (data `t2i`, `t2i_n50000`, `dbp_n300000`).

**Seeds.** AA has seeds 0–4 on every dataset, except for the planned drops listed below. AB, AC, AD and AE have seed 0 only. Where several seeds exist, AA numbers are seed means, with the per-seed signs written as a string such as `+0++-`.

**Intentionally dropped jobs (133; not missing):**
- W (round 3) seed 2: 70 jobs.
- Seeds 1–4 of AA06, AA09, AA14, AA18 and AA19: 48 jobs. In practice:
  - AA06 and AA09 have deep and dbp at seed 0 only;
  - AA14 has dbp at seed 0 only (deep keeps seeds 0–4);
  - AA18 has dbp and deep at seed 0 only;
  - AA19 has seed 0 only.
- Seeds 2–4 of AA12 and AA13: 15 jobs. AA12 has deep and dbp at seeds 0–1; AA13 has deep, dbp and t2i at seeds 0–1.

**Missing keys: none.** The plan has 825 full keys:
- AA: 500 − 63 dropped = 437;
- AB: 17 × 5 + 3 deep-only synthetic = 88;
- AC, AD and AE: 100 each.

All 825 are present.

**Reduced budgets declared in `summary='budget'` rows** (all arms of a direction share the reduction):
- **AA01 dbp** uses rung 4: AVQ T fixed, AVQ and OPQ trained on 10k, 6 OPQ rounds. Its dbp baselines are therefore weaker than in AA20, and AA01 dbp is not used for the headline (S4).
- AA01 t2i, msm and hpq use rung 1, with AVQ T tuned at B1 only.
- AA14 uses 2–4 bootstrap reps instead of 5, and AVQ ntrain 10k (except on deep).
- AA09 msm and hpq at seeds 1–4 use rung 4, with B8 AVQ dropped.
- AC05, AC07, AC10 and AC20 use PQ, OPQ and AVQ trained on 20k, 6 OPQ rounds and a fixed AVQ T=.2. These are calibration points, not headline baselines.
- AA20, AA07, AA08 and AA15–AA18 use rung 0 with the full grid T ∈ {.1, .2, .3, .4}.

**Metrics.**
- r10 is recall@10 on Q_test (`test[:2000]`). r10_val is the same on Q_val (`learn[90k:91k]`, 1000 queries).
- Every selection (T, κ/qclip, ridge, factor, baseline family, λ) is made on Q_val; Q_test is reported.
- rr100 (`r10_rerank100`) is r10 after an exact float rerank of the top-100.
- B is bits per dimension. `bits_total` is per item: code plus per-item side information.
- Global floats (rotations, codebooks) are reported separately and are not amortised, except in AA19 and AD15.
- **joint+** is: the joint Σ_q/Σ_x basis with reverse water-filling, plus a clip chosen on Q_val (κ ∈ {1, 1.25, 1.5} or an empirical qclip ∈ {.1, .3, 1.0}), plus a per-dimension ridge gain, plus a 4-bit per-vector factor. It is memory-equal: a (T−4)-bit code plus 4 bits.
- **The selection is greedy and staged** (`dirs_aa.JP.select`): best clip, then the gain only if strictly better, then the factor given the chosen gain. It is not the val-argmax over the full grid (see S1).
- The **best baseline** is the Q_val-best of AVQ-PQ (ScaNN loss, 25k training sample, T on Q_val) and OPQ (20k training, 10 rounds), chosen per seed.

**Noise scale** (95% paired query-bootstrap CI full width, 2000 queries, 2000 resamples, from AA20 and the seed-0 contrast rows):

| Dataset | Full width | Half width (noise threshold) |
|---|---|---|
| t2i | .015–.017 | .008 |
| msm | .012–.018 | .007 |
| hpq | .011–.016 | .007 |
| deep | .016–.019 | .009 |
| dbp | .005–.010 | .004 |

A difference below the half width is treated as noise. For AA20, a query+seed bootstrap is also reported; it is up to 2× wider on deep (seed variance).

**Sanity scan** over every full row (`sanity.py` in the scratchpad):
- 0 NaN or inf.
- 0 recall-like values (r10, r100, r1, rr, r10_val, rerank, test-seen/unseen) outside [0, 1].
- 0 contrast rows with `bits_total_a ≠ bits_total_b`.
- Skipped arms that the rows declare:
  - AA09: 11 rows "dropped by plan" (budget).
  - AB07: 5 rows. The random lift to 2d makes Σ_x rank-deficient, so the joint basis is undefined; only the concatenation variant ran.
  - AD20: 2 rows where no configuration reaches the target on Q_val.
  - AE07: 1 row (deep qpc4 B1: code bits −32 after 4 channel floats).
  - **AE09: 9 rows. Companding was skipped on every dataset except deep** because no coordinate was detected as heavy-tailed, msm included.
- Not declared but found:
  - The AA20 per-query `.npz` files lack the array `B2_best_baseline_rt` (S6).
  - AC17's iso reference rows carry `unequal_memory=1` (S21).
  - AD13 `equal_time` rows have `qps=0` (S23).

Verdicts: **KEEP** meets the family's keep criterion (DIRECTIONS_R4) or is above noise on ≥ 4/5 datasets. **NEGATIVE** is worse than the reference, or the hypothesis is refuted. **NULL** means every effect is inside noise. **MIXED** depends on the dataset. **DIAG** is a diagnostic with no keep criterion. **SUSPICIOUS** may be a bug or a confound (see the list near the end).

### Reference table: AA20 pooled over seeds 0–4 (r10, no rerank, equal `bits_total`)

Δ is the seed-averaged paired difference of joint+ minus the per-seed Q_val-best baseline:
- `q` is the paired bootstrap CI over queries, after averaging the per-query hits over seeds;
- `qs` resamples seeds and queries;
- "flips" counts seeds whose sign differs from the pooled sign.

| | bits_total B1 / B2 | joint+ B1 | best B1 | Δ B1 [q CI] [qs CI] | joint+ B2 | best B2 | Δ B2 [q CI] [qs CI] | flips |
|---|---|---|---|---|---|---|---|---|
| t2i | 200 / 400 | .2389 | AVQ .2254 | **+.0135** [.0087, .0183] [.0069, .0208] | .5374 | AVQ .4820 | **+.0554** [.0507, .0598] [.0456, .0645] | 0 / 0 |
| msm | 384 / 768 | .5555 | AVQ .5104 | **+.0451** [.0384, .0517] [.0378, .0527] | .7947 | AVQ .7453 | **+.0493** [.0457, .0528] [.0450, .0538] | 0 / 0 |
| hpq | 384 / 768 | .5803 | AVQ .5091 | **+.0712** [.0664, .0761] [.0637, .0783] | .7898 | AVQ .7444 | **+.0454** [.0420, .0486] [.0406, .0495] | 0 / 0 |
| deep | 96 / 192 | .2299 | AVQ .2660 | **−.0361** [−.0420, −.0307] [−.0505, −.0200] | .5484 | AVQ .5715 | **−.0231** [−.0288, −.0171] [−.0361, −.0123] | 0 / 0 |
| dbp (300k) | 1536 / 3072 | .8849 | OPQ .8317 | **+.0533** [.0508, .0557] [.0493, .0573] | .9517 | AVQ .9024 | **+.0492** [.0471, .0516] [.0462, .0523] | 0 / 0 |

Per-seed Δ:
- t2i B1: +.022 / +.013 / +.010 / +.013 / +.009.
- deep B1: −.022 / −.049 / −.050 / −.012 / −.046.
- deep B2: −.024 / −.046 / −.015 / −.019 / −.012.

Other contrasts (pooled Δ B1 / B2):
- vs OPQ: t2i +.044 / +.089, msm +.211 / +.196, hpq +.100 / +.097, deep +.017 / +.108, dbp +.053 / +.055.
- vs joint (κ on Q_val): t2i +.018 / +.033, msm −.0007 (tie, 4 flips) / +.012, hpq +.023 / +.012, deep +.028 / +.053, dbp +.012 / +.0055.

**Headline verdict.** "joint+ beats the Q_val-selected AVQ-PQ / OPQ at equal `bits_total`" **survives on 4/5 datasets** (t2i, msm, hpq, dbp) at both B1 and B2. Every CI excludes 0 and no seed flips.

**Deep is a robust loss at both B** (no seed flips, query+seed CI excludes 0).

Against the AA keep criterion:
- ≥ the best baseline at B1 and B2 on ≥ 4/5: met.
- At B2, Δ ≥ .02 with CI > 0 on ≥ 3 datasets: met (4 datasets).
- No sign flips on winning datasets: met.
- The refutation (CI ≤ 0 at B2 on ≥ 2/5): not met (only deep).

**AA is KEEP, with three caveats:**
- dbp memory once globals are counted (S2);
- AVQ T at the grid's lower edge on msm, hpq and dbp (S3);
- the joint+ selector is not the val-argmax, which costs deep B1 ≈ .045 on 3/5 seeds (S1).

---

## AA. Headline: joint+ vs the strongest baselines at equal bytes (seeds 0–4)

- **AA01** (same arms as AA20 at B ∈ {1, 1.5, 2, 3, 4}, plus aniso levels).
  - joint+ minus best:
    - t2i B1.5 +.046, B3 +.061, B4 +.028;
    - msm +.062 / +.034 / +.0063 (B4 `++0++`);
    - hpq +.059 / +.037 / +.014.
  - deep: B1.5 −.005 (`-0000`), B3 −.0095 (`-0-0-`), B4 −.023 (all seeds −).
  - dbp (rung-4, weaker baselines): B1 +.078, B1.5 +.078, B2 +.057, B3 +.043, B4 +.020.
  - Joint aniso levels vs joint+:
    - worse on msm (−.047 B1, −.017 B2) and dbp B1 (−.017);
    - better on deep B1 (+.028; seeds +.009 / +.042 / +.042 / +.001 / +.048), but still below AVQ (−.008 B1, −.018 B2).
  - joint(κ_val) − AVQ at msm B4 is −.0095 on every seed: the msm high-rate floor persists without the factor and gain.

  **KEEP on 4/5 up to B4; deep loses from B1.5 on.**
- **AA02** (vs PQ16 / AVQ16 fast-scan layouts, 4-bit sub-codebooks).
  - joint+ wins everywhere except deep.
  - Deep B1: AVQ16 is val-best on seeds 1–4, Δ −.035; on s0, vs AVQ-PQ, −.012.
  - Deep B2: −.004 (tie). B4: +.003 (tie).
  - dbp (100k): B1 vs OPQ +.059, B2 vs AVQ +.053.

  **KEEP (4/5).**
- **AA03** (vs RaBitQ and ext-RaBitQ). joint+ wins at every B on all 5 datasets, e.g. msm B1 +.269, deep B4 +.009 (`++++0`). **KEEP.**
- **AA04** (vs LVQ and faiss-SQ). Large wins everywhere. Accounting: LVQ bits = B·d + 64, SQ = B·d. SQ at B1 is degenerate (r10 .004–.17), a straw man (S7). **KEEP.**
- **AA05** (vs LeanVec-OOD-like reduction).
  - LeanVec-like minus PCA+SQ ≈ 0, except msm B1 −.205 (S8) and hpq B1 −.023.
  - joint+ minus LeanVec: +.03 to +.29 everywhere except deep B1, −.0067 (`+--+-`, a tie).
  - "Joint basis with uniform bits" is far worse than reduction: water-filling is what matters.
  - Query-awareness adds nothing inside reduction.

  **KEEP (4/5; deep tie).**
- **AA06** (AVQ trained on all items vs a 25k sample). Δ ≤ +.0055, CIs mostly tie; deep and dbp ≈ 0. Full n is 1M, or 300k at B2 for msm and hpq; dbp is 100k. The 25k sample does not handicap the baseline. **NULL (baseline is fair).**
- **AA07** (with exact rerank, L ∈ {10 … 200}).
  - joint+ wins at every L on t2i and hpq B1, and on msm B1.
  - msm B2 at L ≥ 50 is mixed. Seeds 1 and 3 lose (−.015 at L100): those seeds chose a Gaussian κ clip and hit the rerank floor. Seeds 0, 2 and 4 chose qclip and win (S12).
  - hpq B2 at L ≥ 100 ties at .9994.
  - Deep loses at every L (B1 L100 −.069, B2 L200 −.008).
  - dbp ≈ 1.0 at L ≥ 50.

  **MIXED.**
- **AA08** (metric independence: r1 / r10 / r100 / nDCG@10). The signs agree across metrics on every dataset, e.g. t2i r1 B1 +.010 (`+0000`), hpq r1 B1 +.014 (`+0000`). Deep is negative on every metric. **KEEP.**
- **AA09** (curve B ∈ {0.5 … 8}).
  - t2i crosses once at B ≈ .67–.82: joint+ loses at B0.5 by −.015 to −.024.
  - msm and hpq: ahead at every B.
  - dbp (100k): ahead at every B.
  - deep (s0): behind at every B except B6 (+.047) and B8 (tie).
  - The B6 spikes (t2i +.085, deep +.047, msm/hpq +.03) coincide with uneven AVQ sub-space layouts at B6 (deep: 72 sub-spaces of ≈1.33 dims), a baseline artefact (S5).

  **MIXED (low-B crossing on t2i, deep).**
- **AA10** (leave-one-component-out from joint+).
  - Water-filling is the largest component: +.10 to +.37.
  - Basis → iso: +.05 to +.19, except deep B1 −.012.
  - Basis → PCA: large on t2i, msm and hpq; dbp +.0035.
    - **Deep B2 −.0285: the PCA basis is better than joint there, and PCA+ (.5769) beats AVQ (.5715).**
  - Clip → Gaussian κ=1: msm +.028 / +.010; slightly negative on hpq B1 (−.0077) and dbp B1 (−.004), which is val overfit.
  - Gain: deep B1 −.030; ≈ 0 elsewhere.
  - Factor: t2i B2 +.023, deep B2 +.050, msm B2 +.010, hpq +.007 to .009.

  **DIAG.**
- **AA11** (cumulative build-up).
  - Joint step: t2i +.027 / +.092, msm +.331 / +.234, hpq +.12 / +.11, dbp +.065 / +.055. **Deep B1 −.038**, deep B2 +.098.
  - Clip: t2i +.023 / +.002, msm +.033 / +.012, hpq +.020 / +.010, deep +.009 / +.002, dbp +.011 / +.006.
  - Gain: ≤ +.011.
  - Factor: deep B2 +.050, t2i B2 +.023.

  **DIAG.**
- **AA12** (log size; 5 seeds on t2i/msm/hpq, 2 on deep/dbp).
  - A 1k-query log loses .020–.044 vs 90k:
    - t2i B1 1k − AVQ −.013;
    - msm B1 1k ties AVQ;
    - deep loses at every size.
  - A 10k log is within ≈ .004 of 90k (dbp B2 −.004, significant).

  **DIAG (10k queries is enough).**
- **AA13** (Q_val size).
  - Val 100: joint+ test sd .005–.009 (deep .024), mean ≈ full.
  - Val 300: sd ≤ .005 (deep .014).
  - AVQ's T choice is more stable.

  **DIAG (stable except deep).**
- **AA14** (80% item bootstrap; 2–4 reps).
  - No sign flips on t2i, msm, hpq or dbp.
  - Deep B1: −.043 to −.053, 0 flips.
  - Deep B2: −.004 to −.025, with 2 and 1 flips on seeds 3 and 4.

  **KEEP (4/5 robust).**
- **AA15** (per-query win / tie / lose).
  - B1: t2i .42 / .23 / .35; msm .50 / .19 / .31; hpq .56 / .21 / .24; dbp .57 / .31 / .12; deep .32 / .23 / .45 (B2 .35 / .22 / .43).
  - The `q_norm` feature is 1.0 everywhere, so it is degenerate (S11).
  - Deep losers have lower cos to m_q (.22 vs .31) and lower energy in Σ_x's top space (AUROC .30–.37, i.e. .63–.70 inverted).
  - Elsewhere the features are weak (AUROC ≈ .42–.50).

  **DIAG.**
- **AA16** (CVaR10 of per-query recall).
  - t2i B1 ≈ 0 for every method; B2 +.091.
  - msm B1 −.007 (mixed); B2 +.066.
  - hpq +.066 / +.053.
  - dbp +.082 / +.091.
  - deep −.010 (B1, ns) / −.049 (B2, every seed −).

  **MIXED.**
- **AA17** (no-log joint+, Σ_q := Σ_x).
  - t2i: the log matters (log − no-log +.064 / +.111). Without it, joint+ loses to AVQ (−.050 / −.056) and to OPQ.
  - **msm, hpq and dbp: the no-log variant still beats AVQ**: msm +.048 / +.031, hpq +.039 / +.025, dbp +.072 / +.049.
  - log − no-log: msm B1 −.003, msm B2 +.019, hpq +.033 / +.020, dbp ≈ 0.
  - deep: no-log −.028 / −.022 vs AVQ.
  - **Much of the headline gain is not query-shift exploitation:** it comes from the basis and water-filling on anisotropic item spectra.

  **DIAG (important).**
- **AA18** (cost, 4 threads).
  - joint+: train 2–62 s, encode 2–102 s per M items.
  - Selection (Q_val evaluations) takes 125–650 s and dominates the joint+ cost.
  - AVQ: train 18–472 s, encode 88–2547 s per M.
  - OPQ: train 20–530 s, encode 13–430 s per M.
  - joint+ encodes ~13–44× faster than AVQ.

  **DIAG.**
- **AA19** (memory with globals, B1).
  - joint+ global MB: t2i .31, msm/hpq 1.13, deep .07, dbp 18.0.
  - AVQ global MB: t2i .20, msm/hpq .38, deep .09, dbp 1.50.
  - Break-even n (global gap ≤ 1% of the total) vs AVQ: t2i 470k, msm/hpq 1.65M, deep 0 (joint+ is smaller), dbp 9.0M. Vs OPQ on dbp: 4.1M.
  - At dbp n=300k, joint+ globals add 504 bits/item, a total-memory gap of 13.7% (B1) and 15.0% (B2).
  - The dbp win survives this: joint+ B1 (≈ 2040 total bits, .8849) beats AVQ at B1.5 (2304 + 42 bits; .8533 at 300k in AB11).

  **DIAG (S2).**
- **AA20** (headline, pooled; see the reference table). **KEEP on 4/5; deep is a robust loss (−.036 / −.023).**
  - Deep B1 is bimodal across seeds. On seeds 1, 2 and 4 the staged selector picks qclip .3 + ridge .01 + no factor (val ≈ .22, test ≈ .217).
  - AA10's "no gain" arm (clip + factor) has higher Q_val on those seeds (.2675 / .2646 / .2811), with test .2657 / .2656 / .2676.
  - A true val-argmax would put deep B1 at ≈ .266, a tie with AVQ (S1). Ridge .01 is also the top of the grid.

**AA verdicts:**
- KEEP 8: AA01, 02, 03, 04, 05, 08, 14, 20.
- NULL 1: AA06.
- MIXED 3: AA07, 09, 16.
- DIAG 8: AA10, 11, 12, 13, 15, 17, 18, 19.

---

## AB. When knowing the queries wins: query–item shift (seed 0)

- **AB01** (shift metrics, log vs items).
  - tr_sym: t2i .87, msm .95, hpq .21, **deep .0006, dbp .010**. subspace_gap ranks them the same way.
  - dbp has no measurable shift yet wins by +.05; deep has none and loses. Shift alone does not predict the sign.
  - norm_cv = 0 everywhere except t2i (.03).
  - dbp test-query metrics (tr_sym 1.69) are an estimation artefact of 2000 queries in d=1536 (S13).

  **DIAG.**
- **AB02** (deep, controlled shift q + t·v along small-eigenvalue directions of Σ_x).
  - Δ(joint+ − AVQ) rises monotonically with t on all 5 datasets (ρ = 1).
  - **Deep flips sign:**
    - B1 −.051 → −.038 → +.023 → +.089;
    - B2 −.014 → +.016 → +.057 → +.100;
    - mean-shift variant: up to +.124 at B2.
  - The AB refutation ("deep still loses as shift grows") is not met.
  - Caveat: this shift is adversarial for a query-agnostic AVQ. AB02 deep "none" B1 (−.051) differs from AA20 s0 (−.022) because of a different joint+ code path or sample (S10).

  **KEEP.**
- **AB03** (pull queries toward their nearest item, λ ∈ [0, 1]).
  - Only t2i flips: B1 +.019 → −.079, B2 +.044 → −.038 at λ=1.
  - msm (+.045 / +.007 at λ=1), hpq (+.054 / +.033) and dbp (+.064 / +.041) stay positive.
  - Deep stays negative.

  **MIXED.**
- **AB04** (joint − PCA_qaware, both at κ_val).
  - At t=0: t2i +.080 / +.096, msm +.268 / +.158, hpq +.062 / +.051, deep +.006 / +.004 (ns), dbp +.003 / +.005.
  - Deep at spread t=2: −.071 / −.102 (S9). Deep at mean t=2: +.36.
  - The Spearman sign of each candidate index vs benefit flips between datasets (mq_energy +.94 on msm, −1.0 on hpq/dbp). No single index works.
  - The msm gain over centred PCA likely comes from the uncentred mean direction (mq_energy .75, cos of means .985), which items share.

  **NEGATIVE.**
- **AB05** (AVQ in joint coordinates).
  - Centring hurts AVQ on 5/5 (msm −.18 / −.14).
  - avq_joint − avq_centred: + on t2i and msm, − on hpq, deep and dbp.
  - **t2i B1: avq_joint .2541 > joint+ .2441 (−.010, significant)**; at B2, joint+ +.039.
  - Deep: joint+ − avq_raw −.051 / −.014; aniso levels − avq_raw −.012 / −.022.

  **MIXED (mostly not additive; a t2i B1 exception).**
- **AB06** (basis vs quantiser).
  - SQ in the OPQ rotation < OPQ-PQ everywhere (−.007 to −.29): PQ is the better quantiser in that rotation.
  - SQ in the joint basis ≫ SQ in the OPQ rotation (+.014 to +.51).
  - SQ@joint − OPQ-PQ is positive everywhere except deep B1 (−.014).
  - The basis, not the scalar quantiser, carries the gain.

  **DIAG.**
- **AB07** (deep concatenated to d=192; unpaired).
  - Deep B1 −.051 → −.016; B2 −.014 → +.004 (tie).
  - The advantage grows with d elsewhere (msm B1 +.06 → +.26; dbp +.08 → +.24).
  - The random-lift variant was skipped (rank-deficient Σ_x).
  - Supports "small d favours PQ".

  **DIAG.**
- **AB08** (PCA-cut to d=96; deep to 48; energy kept .51–.81).
  - t2i B1 −.007 (ns), B2 +.032.
  - msm B1 −.030, B2 +.022.
  - hpq +.050 / +.036.
  - dbp −.052 / −.013.
  - deep at 48: −.054 / −.069.
  - A small d hurts joint+ even where shift exists, which supports d as a factor.

  **DIAG.**
- **AB09** (normalise items). No change except t2i (B1 +.020 → +.001, B2 +.054 → +.033). The other datasets already have norm_cv 0. **NULL.**
- **AB10** (8-bit PQ in the joint basis vs SQ joint at equal bytes).
  - PQ@joint − PQ@centred: + on t2i (+.042 / +.019) and msm (+.189 / +.080); − on hpq (−.069 / −.087), deep (−.031 / −.078) and dbp (−.172 / −.108).
  - A balancing rotation hurts PQ@joint everywhere (−.010 to −.126).
  - joint+ − PQ@joint: t2i B1 +.006 (tie); elsewhere +.04 to +.26 (deep B2 +.204).
  - Score-aware levels (aniso) − PQ@joint: + except t2i B1 (tie).

  **NEGATIVE (PQ in the joint basis is not a better quantiser).**
- **AB11** (per-dataset selector between joint+ and AVQ on Q_val; B ∈ {1, 1.5, 2}).
  - The selector picks joint+ in 13/15 cells and AVQ on deep B1 and B2. Test regret is 0 in all 15 cells; it is never worse than both.
  - Bootstrap pick rates: deep B2 joint+ .069, p95 regret .014; t2i B1 .996.
  - Selector − AVQ: deep B1.5 +.048; dbp +.074 / +.073 / +.052.

  **KEEP.**
- **AB12** (hybrid: PQ on high-a_i coordinates, SQ on the rest).
  - hybrid(val) − joint(κ_val): t2i B1 +.014, deep B1 +.011; elsewhere −.003 to −.046.
  - hybrid − aniso levels: −.012 to −.083, except msm B1 (+.053) and t2i B1 (tie).

  **NEGATIVE.**
- **AB13** (predict the sign of Δ; 6 points per dataset at B2: real, spread t ∈ {.5, 1, 2}, mix-to-items {.5, 1}).
  - Within dataset, leave-one-point-out works: tr_sym and mat_dist ρ = 1.0 (t2i, msm), .77 (hpq), .94 / .83 (deep), .83 (dbp), with LOO sign accuracy .83–1.0.
  - A "Q_val sign" rule is 100% accurate on all 5 datasets.
  - **The leave-one-dataset-out part was not evaluated** (`lodo evaluable=0`, `AB_PRIOR` not set) (S15).
  - Our offline cross-dataset check on the 5 real points (tr_sym vs Δ B2) gives Spearman .60 < .7, and the held-out sign of dbp (tr_sym .01, Δ +.047) is predicted wrong.

  **MIXED (the within-dataset criterion holds; the cross-dataset criterion fails).**
- **AB14** (synthetic Gaussian, d ∈ {64, 128}, 5 shift levels, 100k items).
  - Δ grows with level: d=64 B1 .343 → .488; d=128 B1 .351 → .572.
  - **But it is already +.34 / +.22 (B1 / B2) at level 0 (tr_sym .002)**, where AVQ reaches only .32 at B1.
  - The planned d=384 cell was not run.

  **SUSPICIOUS (S14).**
- **AB15** (Student-t ν=3). The same pattern: +.11 to +.31, and +.11 / +.13 already at level 0. ν=5 was not run. **SUSPICIOUS (S14).**
- **AB16** (Gaussian mixture, cluster-subset queries). +.13 to +.39 at every level, including level 0. **SUSPICIOUS (S14).**
- **AB17** (items as queries).
  - When the "queries" are held-out items (no shift):
    - **t2i flips** (B1 −.071, B2 −.060);
    - **msm (+.044 / +.010), hpq (+.033 / +.022) and dbp (+.065 / +.045) still win**;
    - deep still loses (−.052 / −.031).
  - Training on items and evaluating real queries ("iaq_log_real_eval"): t2i −.046 / −.055, msm +.055 / +.024, hpq +.031 / +.023, dbp +.074 / +.048, deep −.048 / −.038.
  - Deep is genuinely "query ≈ item". On msm, hpq and dbp, joint+ wins without any shift (consistent with AA17).

  **DIAG.**
- **AB18** (drift: clusters held out of the log; first-half vs second-half log).
  - Out-of-log clusters:
    - t2i ties (−.010 / +.004 random; +.036 at B2 far);
    - msm ties (+.016 / +.007 random; +.041 at B2 far);
    - hpq keeps +.026 to +.079;
    - dbp keeps +.073 / +.049;
    - deep collapses (−.114 / −.116 random).
  - First-half log → second half: no change anywhere (t2i +.025 / +.051, deep −.049 / +.001).

  **MIXED.**
- **AB19** (role of m_q: γ scales the query-mean shift).
  - γ=0 (no mean shift): joint+ still wins on t2i (+.023 / +.061), msm (+.035 / +.033), hpq (+.027 / +.031) and dbp (+.071 / +.047). Deep B1 −.049, B2 +.003.
  - γ=2: AVQ collapses (msm B1 .34; joint+ +.450).
  - Centring Σ_q hurts (msm −.066 / −.153; deep ≈ 0).
  - An exact mean channel plus joint is worse than joint(Σ_q) everywhere (deep −.094 / −.063; dbp tie).

  **DIAG.**
- **AB20** (synthesis).
  - Per dataset (3 points: real, spread t1, items as queries), Δ rises monotonically with tr_sym (ρ = 1) and changes sign once on t2i. Deep is not in that trend output.
  - Across datasets the AB keep criterion is **not met**: no pre-encoding index orders the 5 real datasets with Spearman ≥ .7 and predicts the held-out sign (AB13).
  - The refutation is not met either: Δ does grow with controlled shift, and deep flips (AB02).
  - Conclusion: shift is sufficient for a gain but not necessary. The non-shift gain (msm, hpq, dbp) and the deep loss are driven by spectrum and d (AB07, AB08, AB17, AA17).

  **DIAG.**

**AB verdicts:**
- KEEP 2: AB02, 11.
- NEGATIVE 3: AB04, 10, 12.
- NULL 1: AB09.
- MIXED 4: AB03, 05, 13, 18.
- DIAG 7: AB01, 06, 07, 08, 17, 19, 20.
- SUSPICIOUS 3: AB14, 15, 16.

**Family verdict: keep criterion not met; refutation not met.**

---

## AC. Theory: the σ∂ recall law and optimality of the joint allocation (seed 0)

- **AC01** (assumption A1: independent, Gaussian coordinate errors in the joint basis).
  - Independence holds on 5/5: cross-correlation |r| ≤ .008, indep_ratio .996–1.000.
  - Per-coordinate errors are non-Gaussian (excess kurtosis 1–8.5), but the score error is close to Gaussian (CLT): excess kurtosis .10–.74 on t2i, hpq, deep and dbp.
  - msm is the exception (4.8 at B2, 17.1 at B3, `a1_gauss_ok=False` at B3).

  **DIAG (A1 holds except msm B ≥ 2).**
- **AC02** (assumption A2: locality of boundary intruders).
  - At B2, intruders come from rank ≤ 50 in 75–99% of cases.
  - At B1 the locality is weak: t2i .33, deep .35, msm .67, hpq .81, with 22–24% of intruders from rank > 300 on t2i and deep.
  - val ≈ test_oracle throughout.

  **MIXED (A2 holds at B ≥ 2, fails at B1 on t2i and deep).**
- **AC03** (predicted vs measured σ̃² under uniform / water-filling / greedy allocations).
  - Rank agreement across configurations: ρ = .93–1.0.
  - The measured/predicted ratio is 1.15–3.0 (median by dataset: deep 1.15, t2i 1.40, dbp 1.76, hpq 2.71, msm 3.02), with CV .16–.44.
  - The order of the three allocations is matched in only about half of the cells.
  - Water-filling ≈ greedy-empirical in r10 (±.006).

  **DIAG (rank yes, scale no).**
- **AC04** (Cantelli / Markov bounds on recall@10 misses).
  - Always valid, but loose: median tightness ×1.9 (t2i, deep), ×3.0 (msm), ×3.8 (hpq), ×10–12 (dbp).
  - 21–28 of 28 configurations per dataset are vacuous (deep 28/28).

  **NEGATIVE (as a usable bound).**
- **AC05** (LOFO: fit the z-curve on the other code families, predict the held-out family).
  - All-family LOFO MAE: t2i .0132, msm .0160, hpq .0120, deep .0167, dbp .0026. ρ(−z_v, r10) ≥ .99 on 5/5.
  - Worst family: scalar_pca on t2i (.022), AVQ on msm/hpq/dbp, RaBitQ on deep.
  - The zero-parameter law has MAE .09–.23 (dbp .014).
  - The predictor uses σ∂ measured with Q_val labels.

  **KEEP (5/5 < .02).**
- **AC06** (extrapolation across B and d).
  - Leave-one-B MAE: t2i .041, msm .031, hpq .023, deep .038, dbp .002. Holding out B1 is worst (.05–.06).
  - Leave-one-d (all): t2i .014, msm .023, hpq .021, deep .016, dbp .028, i.e. 2/5 < .02.

  **NEGATIVE.**
- **AC07** (cross-dataset: fit on 4 datasets, predict the 5th).
  - Only the within-dataset rows were written: LOFO .003–.018, ρ ≥ .98. The cross-dataset aggregate needs `aggregate_ac(root)`, which was not run (S15).
  - Our offline fit (logit(r10) ~ log z_v on the 22 configurations per dataset, fit on 4, predict the 5th) gives MAE t2i .028, msm .026, hpq .029, deep .024, dbp .023, i.e. 0/5 < .02. Biases are of either sign, up to ±.029.

  **NEGATIVE (offline check).**
- **AC08** (theory allocation vs greedy allocation on r10_val, greedy capped at 60 Q_val evaluations). greedy − theory r10 on test ranges from −.0097 to +.0031 over the 10 dataset×B cells. The theory allocation is never worse than greedy by more than .0031; the capped greedy is worse by up to .0097 (t2i B2). ρ(−D, r10) = .7–1.0. **KEEP (10/10).**
- **AC09** (adding a clip term to σ∂).
  - Gaussian vs empirical clip terms give the same results (MAE difference ≤ .002).
  - Zero-parameter MAE: .21 (t2i), .10 (msm), .08 (hpq), .23 (deep), .013 (dbp).
  - LOCO-scaled MAE: .07–.16 (dbp .014).

  **NEGATIVE.**
- **AC10** (σ∂ for PQ/AVQ). ρ(−z_v, r10) is .94 / 1.0 / 1.0 / 1.0 / .83 for PQ and .98–.99 for scalars (t2i / msm / hpq / deep / dbp). PQ sits on the same z curve. **KEEP.**
- **AC11** (per-query law).
  - Per-query r10 MAE: .06–.13; ρ: .33–.71.
  - Hard-query AUROC: GT-free z .76–.85; code-gap .75–.84.
  - Oracle z is only +.01 to +.03 better.

  **DIAG (useful to flag hard queries; not a per-query predictor).**
- **AC12** (choose the minimal B for a target rr100 without GT).
  - Q_val recall picks the oracle B on every cell.
  - GT-free σ: mean |B error| 0 to .5 bit, worst shortfall .063 (t2i), .063 (msm), .069 (deep).
  - The scale-on-val variant over-provisions: |B err| .17–.67, no shortfall above .045.
  - dbp is perfect for every selector.

  **MIXED.**
- **AC13** (label-free κ selection). Mean test regret, with the maximum in brackets:

  | Selector | Mean regret | Max regret |
  |---|---|---|
  | proxy-σ (exact rescoring of the code's own top-300, no labels) | ≤ .001 | .0048 |
  | Q_val recall | ≤ .0007 | .0036 |
  | pure GT-free σ | .001–.009 | .031 (deep) |

  **KEEP (the proxy-σ selector is as good as labels).**
- **AC14** (optimality of the joint basis).
  - Joint is the argmin of measured distortion D among 14 orthogonal perturbations in 14/15 cells. The exception is msm B4, where 2/14 are up to 8% lower (heavy tails).
  - The minimum D ratio is 1.0002–1.0185.
  - Yet 7–43% of the perturbations have higher r10_val (msm B1 .43, deep B1 .36, dbp B2 .36).

  **KEEP (D-optimal, but not r10-optimal).**
- **AC15** (sensitivity to Σ_q from small logs; shrinkage).
  - At B2, logs of 1k / 300 / 100 queries:
    - 1k loses .004–.03;
    - 300 loses .02–.15;
    - 100 loses .10–.63.
  - Shrinkage to Σ_x restores most of the loss (msm 300: .650 → .718; t2i 300: .397 → .454).
  - "Optimism" (D_true / D_believed) reaches ×1700 at 100 queries on msm and hpq.
  - **dbp raw at ≤ 300 queries gives r10 = 0.000** (rank-deficient Σ_q at d=1536); shrinkage gives .93 (S16).

  **DIAG.**
- **AC16** (gap to the Gaussian Shannon bound).
  - joint SQ is .23–.29 bit above the rate-distortion bound at B1, .44–.52 at B2 and .84–1.11 at B4 (D/D_Shannon 1.5–4.7).
  - rand and iso are .7–2.4 bit away (D ratio up to ×30 on dbp).

  **DIAG.**
- **AC17** (closed-form gain prediction joint vs rand/iso).
  - Zero-parameter MAE: .023–.091; the scaled version is .011–.11. Only dbp is < .02.
  - Signs agree except deep B1, where joint loses to rand and iso.
  - The iso reference rows are memory-unequal (S21).

  **NEGATIVE.**
- **AC18** (predict the rerank depth L for a target).
  - The σ_b(val) and GT-free predictors have median L ratio .67–1.0, but shortfalls up to .069 (msm) and .11 (deep).
  - The val-scaled predictor has shortfall ≤ .004 but over-provisions L by 1.3–2×.

  **MIXED.**
- **AC19** (law on synthetic problems with a known distribution, 200k items at each dataset's d).
  - Leave-one-problem-out MAE: .037–.059.
  - LOFO MAE: .028–.052 (t2i .028, msm .052, hpq .037, deep .032, dbp .032).
  - keep = False on 5/5.

  **NEGATIVE.**
- **AC20** (synthesis).
  - The job-level keep is True on 5/5 (LOFO MAE .0028–.0179), and the AC08 allocation criterion is met on 10/10.
  - **The literal AC keep criterion is met.**
  - But the law is a calibrated within-dataset curve that needs Q_val labels to measure σ∂:
    - cross-dataset (AC07 offline), cross-B (AC06) and synthetic (AC19) transfer all fail the .02 bar;
    - the zero-parameter form is off by .1–.2.

  **KEEP (with that scope).**

**AC verdicts:**
- KEEP 6: AC05, 08, 10, 13, 14, 20.
- NEGATIVE 6: AC04, 06, 07, 09, 17, 19.
- MIXED 3: AC02, 12, 18.
- DIAG 5: AC01, 03, 11, 15, 16.

---

## AD. System: scan kernels and recall–QPS (seed 0)

Setup: numba 0.61.2, numpy 2.1.3, 4 threads (OMP and BLAS), median of 3 timings. All methods use the same engine.

- **AD01** (2/4-bit packed SQ scan, single thread).
  - The byte-LUT kernel is 8–11× faster than per-field decoding. For example, t2i B1 is 31 ns/item (byte) vs 334 (field); dbp B2 is 615 vs 3909.
  - Recall is identical between kernels.

  **DIAG.**
- **AD02** (joint+ byte-LUT vs PQ 8-bit and 4-bit LUT, same engine, equal bytes).
  - ns/item at B1:
    - t2i 18.5 vs PQ 19.5;
    - msm 55.8 vs 55.6;
    - deep 17.9 vs 17.7;
    - dbp 308 vs 267 (+15%).
  - The nibble kernels are ~2× slower than byte kernels for both methods; there is no SIMD shuffle.
  - Recall at equal bytes: joint+ ≥ PQ, e.g. msm .556 vs .274.

  **KEEP (scan parity except dbp −13%).**
- **AD03** (int8 query × code). ≤ 3% faster than a float query; recall unchanged (±.001). **NULL.**
- **AD04** (quantised LUTs for SQ).
  - A uint8 LUT is 1.0–1.9× faster than a float LUT at ≤ .007 recall cost (dbp .886 → .879).
  - **A uint4 LUT collapses joint+** (msm .556 → .229, dbp .886 → .538, t2i .244 → .196), while rand is barely affected. This repeats R3 Z08.

  **MIXED.**
- **AD05 / AD06 / AD07** (IVF-1024 joint+ residual; IVF-1024 PQ/PQ4/AVQ; IVF-4096 all).
  - Best QPS at rr_val ≥ .9, B2, IVF-1024:

    | Method | t2i | msm | hpq | deep | dbp |
    |---|---|---|---|---|---|
    | joint+ | 420 | 164 | 220 | 1093 | 132 |
    | best of PQ / PQ4 / AVQ | 440–456 | 105–107 | 206–212 | 1066–1108 | 119–126 |

  - IVF-4096: joint+ / best baseline = t2i 714 / 463 (but test rr .896), msm 148 / 150, hpq 156 / 155, deep 1565 / 1557, dbp 188 / 185.
  - These are the curves that AD08 and AD20 use.

  **DIAG.**
- **AD08** (Pareto at equal bytes, B2, IVF-1024; the keep criterion).
  - QPS ratio joint+ / best baseline at rr target .9 and .95:
    - t2i 1.000 / .994;
    - msm .999 / 1.004;
    - hpq 1.003 / 1.006;
    - deep .967 / .987;
    - dbp .979 / .990.
  - The ratio is ≥ .90 in 10/10 cells.
  - **Confound:** at a given (nprobe, L), QPS is identical to 3 digits across methods. Time is dominated by IVF probing and rerank, not by the code scan, so the criterion is weak evidence (S17).

  **KEEP (by the letter).**
- **AD09** (threads 1 / 2 / 4, full scan, B2).
  - Equal scaling on t2i (17.8 → 39.5 QPS) and deep (30.7 → 49.5).
  - **dbp: joint+ 5.5 → 8.5 vs PQ 5.8 → 16.6 at 4 threads** (S18).

  **MIXED.**
- **AD10** (query batch 1 / 32 / 256). No method gains from batching; QPS falls 5–8%. **NULL.**
- **AD11** (latency p50 / p99 at target).
  - Identical across methods at rr .9: t2i 2.2 / 3.6 ms; msm 9.3 / 11; hpq 4.5 / 6.1; deep 0.78 / 1.1; dbp 7.5 / 9.2.
  - At rr .95 on msm, PQ4 needs 34.0 ms vs 17.8 ms for joint+.

  **DIAG.**
- **AD12** (float reads per query to reach rr ≥ .95, full scan): the minimal rerank depth L* per method.

  | Dataset | B | joint+ | joint | rand | PQ | PQ4 |
  |---|---|---|---|---|---|---|
  | msm | 1 | 200 | 500 | — | — | — |
  | msm | 2 | 20 | 30 | 150 | 100 | 100 |
  | hpq | 1 | 100 | 200 | 500 | 200 | 300 |
  | hpq | 2 | 20 | — | — | 50 | 50 |
  | deep | 2 | 75 | — | — | 200 | 200 |
  | t2i | 2 | 100 | — | 300 | 300 | 300 |
  | dbp | 2 | 10 | — | — | 20 | 20 |

  - At B1, PQ, PQ4 and rand do not reach .95 on msm by L=1000.

  **KEEP (2–5× fewer float reads).**
- **AD13** (cascade: 1-bit joint → 4-bit → float).
  - The cascade is ~2× the QPS of single-stage 2-bit, but recall drops:
    - t2i .81 vs .99 (2-bit, L200);
    - deep .76 vs .99;
    - msm .957, hpq .984;
    - dbp 1.0 for both.
  - It uses 5 bits per dimension of memory (2.5×).

  **NEGATIVE (except dbp).**
- **AD14** (build time). The full joint+ build, selection included, takes 741 s (t2i), 1132 s (msm), 741 s (deep) per 1M items, and 990 s (dbp 300k). **DIAG.**
- **AD15** (full IVF memory).
  - Amortised bytes per item are within 1% of PQ/AVQ on t2i, msm and deep.
  - dbp: joint+ 249.8 vs PQ 223.5 bytes at B1 (+12%), 441.8 vs 415.5 at B2 (+6%), because of the 15.75 MB basis.

  **DIAG.**
- **AD16** (add 10% new items encoded with the old basis).
  - Random split: old ≈ rebuilt for both methods (t2i joint+ .931 vs .928).
  - Shifted split (PC1): joint+ holds better than PQ4 on new items (rr100 on new items: t2i .794 vs .668, msm .967 vs .954), except deep (old joint+ .913 vs rebuilt PQ4 .915).
  - dbp: joint+ and PQ4 are identical to 4 digits (S17).

  **DIAG.**
- **AD17** (swap in a new query map without re-encoding the items).
  - The share of the re-encode gain recovered is 0 in every evaluable cell. The msm arm shows 2.28, a ratio of tiny numbers (S24).
  - The re-encode gain itself is only .001–.067.

  **NEGATIVE.**
- **AD18** (bit-plane scan with early stop at fixed recall). 1.3–3.6× QPS at ≤ .002 recall cost (t2i B4 7.7 → 20.8 QPS, dbp B2 5.3 → 13.9). **KEEP.**
- **AD19** (kernel correctness vs numpy). 391 of 405 checks pass. 14 miss the 1e-5 tolerance at relative error 1.0–1.6e-5: dbp nib/field for joint+, and msm field for rand. This is float32 accumulation over d=1536 (S19). **KEEP.**
- **AD20** (recommendations).
  - Recommended at B2: joint+ on t2i (.9), msm (.9 / .95), hpq (.95) and dbp (.9); PQ4 on t2i (.95) and dbp (.95); PQ on hpq (.9); AVQ on deep everywhere.
  - QPS ratios in the full-scan and B1 cells:
    - deep IVF B1 at .9: **.60**;
    - dbp full scan B1: **.87**;
    - other evaluable cells .92–1.76.
  - 10 cells are not evaluable because no method reaches the target (all at B1: 4 on t2i, 3 on msm, 3 on deep).

  **MIXED.**

**AD verdicts:**
- KEEP 5: AD02, 08, 12, 18, 19.
- NEGATIVE 2: AD13, 17.
- NULL 2: AD03, 10.
- MIXED 3: AD04, 09, 20.
- DIAG 8: AD01, 05, 06, 07, 11, 14, 15, 16.

**The family keep criterion (QPS ≥ 90% at equal recall on ≥ 4/5) is met (AD08), but see S17.**

---

## AE. Robustness and conditional extensions (seed 0)

Columns are "worst loss vs iso on the unseen part" and "retention" of the gain (keep: loss ≤ .005 and retention ≥ .7).

- **AE01** (shrink Σ_q toward Σ_x or I, λ by a safe rule; held-out query clusters, random or far).
  - The safe rule passes 8/10 dataset×B cells.
  - It fails on t2i B1 (loss .033 / .026) and deep B1 (.130 / .123), where iso beats any joint basis at B1.

  **MIXED.**
- **AE02** (the same with 1k / 10k logs). 16/20 pass; the fails are again t2i B1 and deep B1 at both log sizes (deep loss up to .141). **MIXED.**
- **AE03** (items in the log, drift).
  - Shrinkage to I passes 8/10; shrinkage to Σ_x passes 7/10.
  - t2i B1 fails (loss .11 / .087); deep B1 fails.

  **MIXED.**
- **AE04** (shrinkage inside the full joint+, equal bytes).
  - Passes 9/10 vs iso; deep B1 fails (.124).
  - Against plain joint+:
    - **deep improves** (far B1 λ=.4: +.053, to .2698, ≈ AVQ .268; far B2 +.021; random B2 +.014);
    - dbp +.004 / −.004;
    - t2i −.007 to −.014;
    - msm −.002 to −.006.

  **MIXED (a deep lead).**
- **AE05** (exact ⟨m_q, x⟩ float channel + residual code + affine calibration, equal `bits_total`). The channel loses to spending the same bits on code on 9/10 cells: −.003 (dbp B2) to −.125 (deep B2). The exception is msm B1 (+.005, tie). Affine calibration adds +.004 to +.007 over none. **NEGATIVE.**
- **AE06** (the same with tier_ls / tier_unbiased calibration). Identical conclusion; tier_ls is worse than no calibration on t2i (−.007). **NEGATIVE.**
- **AE07** (exact channels for the top-k query PCs, k ∈ {1, 2, 4}). Every k loses to joint+, and the loss grows with k (deep qpc4 B2 −.391). Only msm qpc1 B1 ties. **NEGATIVE.**
- **AE08** (empirical-quantile clip).
  - msm B1 **+.030** and deep B1 **+.034** vs joint+; hpq B2 +.005.
  - But deep B2 −.008 and dbp B1 −.002 (ns).
  - The Gaussian-table-only clip is never better.
  - Fails the "no other loss > .003" clause on deep B2.

  **MIXED.**
- **AE09** (μ-law companding). Skipped on t2i, msm, hpq and dbp (no heavy-tailed coordinate detected). Deep B2: −.0006 (tie). **NULL (S22).**
- **AE10** (empirical D_i(b) in water-filling). All within noise (−.014 to +.0065); deep B2 −.010 / −.014. **NULL.**
- **AE11** (MMSE decoder folded into the query map). Exactly 0 on every cell except deep B2 (+.0024, ns): val never selects it, or it equals identity. **NULL.**
- **AE12** (predict zero-bit dimensions). |Δ| ≤ .0013. **NULL.**
- **AE13** (supervised propensity).
  - Spearman learn-half → other half: .44–.77.
  - Learn → test: .17–.41.
  - Only the hpq blend (.407) passes the > .4 bar (1/5).

  **NEGATIVE.**
- **AE14** (tiers from AE13 propensity with a 2-bit floor, B 2.5 and 3).
  - vs joint+: hpq +.050 / +.037, t2i +.015 / +.008, deep B2.5 −.022 (B3 tie), msm −.009 / −.010, dbp −.006 / −.007.
  - vs random tiers: +.04 to +.12.

  **MIXED.**
- **AE15** (greedy 4-level allocation by propensity, val choice).
  - vs joint+: **t2i +.073 / +.070, hpq +.123 / +.094**, deep +.018 / +.012, msm 0, dbp −.014 / −.005.
  - **On t2i B2, rr100 drops from .9645 to .7289 and r100 from .646 to .616, while r1 rises from .380 to .558.** The bits concentrate on popular items.
  - The per-item tier-id cost is not visible in the rows.

  **SUSPICIOUS (S20).**
- **AE16** (query quantisation by a_i).
  - 4-bit importance allocation vs a float query: −.0003 to −.013.
  - 2-bit: −.013 (msm B1) to −.109 (t2i B2).
  - Importance allocation beats uniform at equal query bits (+.004 to +.097).
  - 8-bit is lossless.

  **DIAG.**
- **AE17** (multi-tenant: pooled code + per-tenant map).
  - A per-tenant gain gives msm B1 +.027; elsewhere ≤ +.002.
  - Per-tenant MMSE: 0.
  - "Separate codes at equal memory" lose −.19 to −.53, a straw man (each tenant gets 1/K of the bits).

  **MIXED.**
- **AE18** (per-group κ). msm B1 +.037; every other cell 0 or noise. **MIXED.**
- **AE19** (factor bits 2 / 4 / 8 chosen on val). Never better than 4 bits. hpq B1 −.010 (val overfit); deep B2 −.006 (ns). **NULL.**
- **AE20** (all-in: the val-selected combination).
  - vs joint+: msm B1 +.030, deep B1 +.034 (.2504, still below AVQ .266), hpq B1 −.010 (val overfit via the factor bits). Every other cell is 0.
  - The exact q-mean channel is never worth it.
  - Cost: 263–280 full evaluations, 113–308 min per dataset.

  **MIXED.**

**AE verdicts:**
- KEEP 0.
- NEGATIVE 4: AE05, 06, 07, 13.
- NULL 5: AE09, 10, 11, 12, 19.
- MIXED 9: AE01, 02, 03, 04, 08, 14, 17, 18, 20.
- DIAG 1: AE16.
- SUSPICIOUS 1: AE15.

**Group keep criteria:**
- Shrinkage: fails (t2i B1 and deep B1 lose > .005 to iso).
- Exact channel: fails (0/5 datasets).
- Adaptive clip: msm B1 +.030, but deep B2 −.008 > .003, so it fails strictly.
- Propensity: fails (1/5).

---

## Cross-family summary

**Robust positives** (seed-stable, above noise, ≥ 4/5 datasets):
1. **The headline survives.** joint+ beats the Q_val-best AVQ-PQ/OPQ at equal `bits_total` on t2i, msm, hpq and dbp at B1 and B2 (5 seeds, 0 flips; AA20 +.014 to +.071).
   - It holds against RaBitQ, LVQ, SQ, PQ16/AVQ16 and LeanVec (AA02–AA05), up to B4 (AA01), on every metric (AA08), under item bootstrap (AA14) and with a full-n AVQ (AA06).
2. **The gain is mostly not query shift.**
   - No-log joint+ (Σ_q := Σ_x) still beats AVQ on msm, hpq and dbp (AA17), as do items-as-queries (AB17) and removing the mean shift (AB19 γ=0).
   - The basis plus water-filling carry it (AA10, AA11, AB06).
   - Only t2i needs the log.
3. A val selector between joint+ and AVQ is never worse than both (AB11: regret 0 in 15/15 cells).
4. **Theory.**
   - σ∂/gap orders recall for every code family, PQ included (AC05, AC10: ρ ≥ .83, mostly ≥ .98), with LOFO MAE < .02 on 5/5.
   - The theory allocation is within .005 of greedy (AC08 10/10).
   - The joint basis is D-optimal (AC14 14/15).
   - A label-free proxy-σ selects κ with regret ≤ .001 (AC13).
5. **System.**
   - The joint+ byte-LUT scan matches PQ LUT speed in the same engine (AD02).
   - It needs 2–5× fewer float reads for rr .95 (AD12).
   - Bit-plane early stop gives 1.3–3.6× (AD18).
   - IVF QPS is ≥ .97× the best baseline at equal bytes (AD08).

**Robust negatives:**
1. **Deep.** joint+ loses at B1 and B2 on 5/5 seeds (−.036 / −.023), at every rerank L (AA07), and on CVaR (AA16); it also loses on held-out drift clusters (AB18).
2. No single pre-encoding shift index predicts the sign across datasets (AB04, AB13, AB20).
3. Exact float channels (mean or top-k PCs) lose to spending the bits on code (AE05–AE07, AB19).
4. Hybrid PQ/SQ and PQ in the joint basis (AB10, AB12).
5. The σ∂ law does not transfer across datasets, B or synthetic problems (AC06, AC07, AC19). Zero-parameter forms are off by .1–.2 (AC05, AC09, AC17). The probabilistic bounds are mostly vacuous (AC04).
6. A cascade (AD13) and swapping the query map without re-encoding (AD17).
7. Supervised propensity does not transfer learn → test (AE13).

**Null:** AA06, AB09, AD03, AD10, AE09–AE12, AE19.

**Surprises:**
- AB02: a controlled shift flips deep to a large win (+.089 B1, +.100 B2).
- AA10: on deep B2 the PCA basis beats joint, and PCA+ beats AVQ (.5769 vs .5715).
- AE04: shrinking toward Σ_x lifts deep B1 to the AVQ level (.270 vs .268; far split).
- AE08: an empirical clip lifts deep B1 (+.034) and msm B1 (+.030).
- AE15: popularity-tiered allocation gives +.07 to +.12 r10 on t2i and hpq, but costs rerank recall on t2i.
- AB14–AB16: on synthetic data AVQ is crushed even with no shift (S14).

## SUSPICIOUS list

- **S1 The joint+ selector is greedy and staged, not the val-argmax.**
  - On deep B1, seeds 1, 2 and 4 pick gain without factor (val ≈ .22). The clip+factor path has higher Q_val (.265–.281) and test (.266–.268).
  - This costs ≈ .045 on those seeds; a val-argmax would put pooled deep B1 at ≈ a tie with AVQ.
  - Ridge .01 is the top of LAMS (grid edge).
- **S2 dbp memory once globals are counted.**
  - joint+ stores 2d² = 4.72M floats = 504 bits/item at n=300k, i.e. +13.7% (B1) and +15.0% (B2) of total memory vs the best baseline. Break-even n: 9.0M vs AVQ, 4.1M vs OPQ.
  - The dbp win survives against AVQ at B1.5, but "equal `bits_total`" is per-item only.
  - IVF dbp (AD15) is +6–12% amortised.
- **S3 Baseline tuning edges.**
  - AVQ T=.1 is the lower edge of the grid on msm, hpq and dbp (and some t2i B2 seeds); T < .1 was never tried.
  - OPQ is trained on 20k only; R3 V17 showed OPQ under-trained on msm B1 (OPQ msm B1 .344 here).
  - OPQ is the val-best only on dbp B1. A better-trained OPQ could become the best baseline on msm, where AVQ is now chosen.
- **S4 Weakened baselines in some directions.**
  - AA01 dbp: rung 4 (fixed T, 10k training, 6 OPQ rounds).
  - AA14: 10k AVQ training.
  - AC05/07/10/20: T=.2 fixed, 20k training, 6 rounds.
  - Do not cite these as headline numbers.
- **S5 AA09 B6 spikes** (t2i +.085, deep +.047) coincide with uneven AVQ sub-spaces (deep 72 × 1.33 dims).
- **S6 AA20 npz lacks `B2_best_baseline_rt`** in all 25 files. The pooled CIs were rebuilt from the named best-baseline array. The npz means match the json on every seed.
- **S7 AA04 1-bit faiss-SQ is degenerate** (r10 .004–.17).
- **S8 AA05 LeanVec-like on msm B1** is −.205 vs PCA+SQ at the same d′, which is implausibly large.
- **S9 AB04 deep, spread t=2:** joint < PCA_qaware by .07–.10, the opposite of every other cell.
- **S10 joint+ differs between code paths.** Deep B1 seed 0: AA20 Δ −.022, but AB02/AB11/AB17 have joint+ .2165 (Δ −.051). The AB, AE and AD families use a different joint+ build (fixed resample seed, different sample). Within-family contrasts are paired and valid; cross-family absolute numbers are not interchangeable.
- **S11 AA15 `q_norm` is 1.0 for every query** (normalised queries), so that feature is degenerate.
- **S12 AA07 msm B2 rerank floor** returns on the seeds whose val picks a Gaussian κ clip instead of qclip.
- **S13 AB01 dbp test-query shift metrics** (tr_sym 1.69) are an estimation artefact of 2000 queries in d=1536.
- **S14 AB14–AB16 synthetic problems.**
  - joint+ beats AVQ by +.20 to +.34 at level 0 (tr_sym .002, no shift), where AVQ gets r10 .32 at B1, d=64.
  - Either AVQ is badly configured for these spectra, or the synthetic spectrum strongly favours water-filling. In both cases the "phase map" says nothing about shift.
  - The planned d=384 and ν=5 cells were not run.
- **S15 Cross-dataset components were never computed by the jobs.** AB13 `lodo` (needs `AB_PRIOR`), AC07 and AC20 (need `aggregate_ac(root)`). The AB13 and AC07 cross-dataset numbers above are offline estimates from the seed-0 rows.
- **S16 AC15 dbp:** a raw Σ_q from ≤ 300 queries gives r10 = 0.000 (rank-deficient joint basis at d=1536). There is no guard in the code path; shrinkage fixes it.
- **S17 AD QPS confound.** In IVF, QPS and latency at a given (nprobe, L) are identical across methods to 3 digits, and on dbp joint+ and PQ4 rr values are identical to 4 digits (AD08 d_rr 0.000, AD16). Probing and rerank dominate the time, so the AD08 pass says little about the code scan itself.
- **S18 AD09 dbp thread scaling:** joint+ goes 5.5 → 8.5 QPS (1 → 4 threads) vs PQ 5.8 → 16.6. The likely cause is a serial query transform (d×d) per query.
- **S19 AD19:** 14 correctness checks exceed the 1e-5 tolerance (max 1.6e-5) on dbp and msm. This is float32 accumulation, not a logic error.
- **S20 AE15 greedy4 popularity tiers.** The r10 gains (t2i +.07, hpq +.12) come with t2i rr100 .73 vs .96 and lower r100. The per-item tier-id cost is not shown in the rows; check that it is in `bits_total`. The gain is seed 0 only.
- **S21 AC17 iso reference rows** carry `unequal_memory=1` (iso stores a norm).
- **S22 AE09 found no heavy-tailed coordinate on msm**, contradicting the msm-floor story of R3 W. The detection threshold may be too strict.
- **S23 AD13 `equal_time` rows have `qps=0`:** the field is not filled.
- **S24 AD17 msm recovered share 2.28 (> 1):** a ratio of near-zero gains.

## Implications for round 5 (ranked)

1. **Fix the joint+ selector, then re-decide deep.**
   - Use a val-argmax over the full clip × gain × factor grid, or at least also evaluate "clip + factor, no gain". Extend LAMS above .01.
   - Add the deep levers found here as val-selectable candidates:
     - Σ_x shrinkage (AE04, +.053 far);
     - empirical clip (AE08, +.034);
     - aniso levels (AA01, +.028);
     - PCA basis at B2 (AA10, .5769 > AVQ).
   - Rerun AA20 deep at 5 seeds. Target: deep B1 and B2 ≥ AVQ.
2. **Strengthen the baselines before publishing the headline.**
   - Extend AVQ T below .1 (.02, .05).
   - Train OPQ on ≥ 200k items.
   - Rerun AA20 on msm, hpq and dbp at 5 seeds.
   - Report total memory including globals. For dbp, either use a structured or low-rank basis (Hadamard, block-diagonal, rank-r Σ_q) or report n ≥ 9M.
3. **Re-frame the mechanism.** The gain on msm, hpq and dbp does not need a query log (AA17, AB17, AB19). Test whether it is "scalar water-filling vs equal-rate PQ sub-spaces" by giving PQ/OPQ the same bit allocation (variable codebook sizes per sub-space from the Σ_x spectrum). If PQ with water-filled codebooks closes the gap, the paper is about allocation, not query awareness.
4. **Check the synthetic phase map (S14).** Verify the AVQ configuration on AB14 level 0 (it should not lose .34 with no shift), then run the missing d=384 and ν=5 cells.
5. **Theory out of sample.** Run `aggregate_ac(root)` and AB13 LODO with `AB_PRIOR`. Add a dataset-level scale term (for example the gap distribution at rank 10) to the z-curve, and re-test cross-dataset and leave-one-B (target MAE < .02). Keep the label-free proxy-σ (AC13) as the practical κ selector.
6. **System measurement that isolates the scan.**
   - Time the code scan separately from probing and rerank.
   - Use operating points where the scan dominates (full scan; large nprobe).
   - Write a real SIMD nibble fast-scan; the numba nibble kernel is 2× slower than byte.
   - Fix the dbp thread scaling (S18).
   - Give joint+ per-group LUT scales (the AD04 uint4 collapse).
7. **Selection-aware tiers (AE14, AE15).** Replicate with 3 seeds, verify tier-id accounting, and report r10, rr100 and r100 together, split by item popularity. The t2i rr100 drop must be explained before any claim.
8. **Guard rails.** Shrink Σ_q automatically when n_log < d (S16). Make the iso fallback val-selected for B1 on t2i and deep (AE01–AE03 fail exactly there).
