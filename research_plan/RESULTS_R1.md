# Round 1 (DIRECTIONS_100): what each direction showed

Source: aggregate of the round-1 Kaggle outputs (`aggregate_dirs.py`), 183 full-data keys; the `n50000` smoke runs are excluded. Partial snapshot: the directions listed under Suspicious #16 had not finished when it was written.
Datasets: **t2i** = T2I-1M (d=200, text→image); **dbp** = DBpedia-OpenAI-1536 (300k items; ground truth recomputed); **synth** = G04–G06 (3 seeds).
Metrics: r10 is recall@10 on Q_test (2000 queries). r10_val is recall@10 on Q_val (1000 queries). rr100 is r10 after an exact rerank of the code's top-100. B is bits per dimension. Unless stated otherwise, "2-bit joint" means joint_qaware at κ=1.

Noise scale. J04 (t2i) measures the per-query paired SD of method differences at 0.14–0.19. With 2000 queries that gives a 95% CI *full* width of 0.012–0.017 (half-width ≈ 0.006–0.008). Rotation-seed SD (G10) is 0.0007–0.0028. Below, Δ < 0.003 is treated as noise. Δ from 0.003 to 0.008 is called "small, not individually significant" unless both datasets agree.

Verdicts: POSITIVE / NEGATIVE / MIXED (dataset-dependent) / DIAGNOSTIC / MISSING.

Reference points (no rerank, κ=1):
- t2i: rand 2b 0.4139, iso 2b 0.4223, pca 2b 0.4127, joint 2b 0.5087; joint 3b 0.7016.
- dbp: rand 2b 0.8860, iso 2b 0.8871, pca 2b 0.9404, joint 2b 0.9422; joint 2b κ=1.25 0.9476.

---

## A. Predicting recall from σ∂

- **A01** (per-query recall from σ∂). Mean prediction is very good: |pred − act| ≤ 0.012 on t2i and ≤ 0.006 on dbp. **Per-query** prediction is poor. On t2i, MAE_q is 0.11–0.14 and corr_q 0.48–0.63. On dbp, MAE_q is 0.03–0.07 and corr_q 0.30–0.40. This fails the stated keep criterion (MAE < 0.05) on t2i and for 2-bit dbp. **NEGATIVE** for a per-query law; it holds as an aggregate predictor (both datasets).
- **A02** (heteroscedastic noise). Adds nothing. dbp MAE: hetero 0.0663 vs homo 0.0653 (rand 2b), slightly worse everywhere. t2i: ±0.004 either way. **NEGATIVE** (both).
- **A03** (universal curve z = σ∂/gap). Across 20 configurations, Spearman(z, recall) is −0.9955 on dbp and −0.9910 on t2i. Per-query corr with z is −0.22 to −0.66, against −0.00 to −0.21 for σ∂ alone, so the local gap carries most of the per-query signal. **POSITIVE (theory, aggregate level)** on both. Per query it does not reach the A01 standard.
- **A04** (one σ∂ → r1/r10/r100). r10 and r100 are predicted within ~0.01. r1 is over-predicted by up to 0.03 (dbp rand 0.892 vs 0.860; t2i joint 0.362 vs 0.333). **DIAGNOSTIC** (both).
- **A05** (cheap σ∂ proxy, 50 queries × 5% items). Rank correlation with test recall over 50 configurations: σ∂-proxy 0.9865 on dbp and 0.9869 on t2i. The MSE proxy gets 0.8997 and 0.7560; a cheap r10 proxy gets 0.9717 and 0.9772. **POSITIVE** (both): σ∂ ranks configurations better than MSE, and slightly better than a cheap recall estimate.
- **A06** (selection regret; regret is computed with test labels). σ∂-proxy regret is 0.0000 and 0.0001 on dbp, and 0.0000 and 0.0053 on t2i (3b). Val-recall regret is 0.0046 and 0.0001 on dbp, and 0.0003 and 0.0000 on t2i. All regrets are ≤ 0.0053, at the noise level. **NEGATIVE / no clear winner**: the proxy is as good as val recall, not better.
- **A07** (shape of boundary errors). On dbp, pca/joint errors have negative skew (−0.50 to −0.64) and excess kurtosis 0.6–0.78. On t2i they are near-Gaussian (|skew| < 0.11). A Gaussian simulation still matches recall within ≤ 0.006. **DIAGNOSTIC**.
- **A08** (common-mode error). The share of top-50 error variance that cannot change the ranking is 0.64–0.96 on dbp and 0.51–0.85 on t2i. This explains why MSE ≠ recall. **DIAGNOSTIC**.
- **A09** (near-ties). Allowing ε = 0.1·σ∂ raises recall by +0.03 to +0.05 (t2i joint 2b: 0.5484 vs strict 0.5118). **DIAGNOSTIC, but SUSPICIOUS**: the tie-aware recall at ε=0 is *below* strict recall on both datasets (dbp rand 0.8627 vs 0.8851; t2i 0.4070 vs 0.4177). That is impossible by definition (see Suspicious #1).
- **A10** (difficulty quintiles). The joint gain is largest on the hardest quintile. t2i q1: 0.4135 vs rand 0.2780 (+0.136); q5: +0.053. dbp q1: +0.093; q5: +0.029. **DIAGNOSTIC** (both): the gain is concentrated on hard queries.

## B. Clipping for recall

- **B01** (fine κ grid for iso at B ≥ 2). κ chosen on val gains at most +0.0026 on test (dbp iso 2b). The other five cases are 0 or negative (down to −0.0046). **NEGATIVE** (both): κ = 1 is right for isotropic codes.
- **B02** (per-bit-level κ_b): **MISSING at snapshot → see addenda**. Only the n50000 smoke run exists for t2i and dbp.
- **B03** (per-dimension-group κ): **MISSING at snapshot → see addenda**. Only the smoke run exists (t2i est. 338 min, dbp 507 min).
- **B04** (clip from coordinate quantiles of boundary vs all items). Every quantile clip is ≤ the Gaussian table. dbp joint 3b: 0.9674 (best boundary) vs 0.9700 (table). t2i joint 2b: 0.4896 vs 0.5087. Boundary ≈ all items (Δ ≤ 0.006). **NEGATIVE** (both).
- **B05** (Lloyd-Max levels). Slightly worse than uniform levels almost everywhere. dbp joint 2b 0.9367 vs 0.9422; t2i pca 2b 0.4064 vs 0.4127. The only exception is t2i rand (+0.002, noise). **NEGATIVE** (both).
- **B06** (selection-weighted Lloyd). λ ∈ {0, 1, 10} moves r10 by ≤ 0.003 on dbp and ≤ 0.004 on t2i. **NEGATIVE** (λ is a near-dead knob).
- **B07** (asymmetric quantile clip). On val it is chosen only where it gains ≤ +0.0016 on test (t2i pca 2b tail 0.02: 0.4143 vs 0.4127). It is otherwise worse (t2i joint 2b at tail 0.005: 0.4926 vs 0.5087). **NEGATIVE** (both).
- **B08** (outlier side channel). It costs 0.24 bits per dimension per 2 outliers on t2i and 0.035 on dbp, and loses at matched bits. t2i joint at 2.96 bpd: 0.5840, vs joint 3b at 0.7016. dbp pca at 2.14 bpd: 0.9431, vs 2b at 0.9404 (+0.0027 for +0.14 bpd). **NEGATIVE** (both).
- **B09** (does κ* transfer?). On dbp, κ* (1.25–1.5) transfers across seeds and budgets with loss ≤ 0.004. Gain over κ=1 is +0.003 to +0.009 at 1–2 bits and ~0 at 3 bits. On t2i, κ* = 1 at B ≥ 2, so all columns are identical (by construction). At 1 bit, κ=1.5 gains +0.015 (pca) and +0.020 (joint). **DIAGNOSTIC**: κ* is stable. The clip gain is dbp-only and small, apart from 1 bit on t2i.
- **B10** (clip by MSE on selected items). On dbp, k_sel = 1.0 in every case (constant), giving r10_sel = r10_k1, while val-measured κ* gives up to +0.0054 (joint 2b). On t2i, k_sel = 1.1 once (joint 3b: 0.7118 vs 0.7016, +0.010 on test; val had chosen 1.0). **NEGATIVE** (MSE on selected items does not recover κ*). The single t2i point should not be over-read.

## C. Bit allocation and basis

- **C01** (γ in a^γ·s, PCA basis). t2i: γ chosen on val beats γ=1 at every B. B=1: γ=0, 0.1724 vs 0.1283 (+0.044). B=2: γ=0, 0.4319 vs 0.4127 (+0.019). B=3: γ=1.5, 0.6432 vs 0.6371 (+0.006). The joint basis is still much better (0.5087 at 2b). dbp: γ=0.5 is chosen at B=1 and 2 (+0.0024, +0.0009); B=3 gives 0. **MIXED**: the PCA-basis weighting is suboptimal on t2i, with no effect on dbp.
- **C02** (fractional per-dimension levels, mixed-radix). Consistent small gains at integer rates. dbp: 1b +0.0038, 2b +0.0031, 3b +0.0026. t2i: 1b +0.0075, 2b +0.0006, 3b +0.0068. It also delivers clean 1.5- and 2.5-bit points (t2i 0.3746 / 0.6211; dbp 0.9190 / 0.9601). **POSITIVE (weak)**: every gain is < 0.008. The packing overhead is not counted.
- **C03** (number of calibration queries for Σ_q). 10k queries ≈ 90k (dbp 2b 0.9406 vs 0.9422; t2i 0.5006 vs 0.5087). 1k queries lose 0.027 (dbp) and 0.032 (t2i). 100 queries collapse: dbp r10 = 0.0001, t2i 0.199. **DIAGNOSTIC**: about 10k queries are needed without shrinkage.
- **C04** (Ledoit-Wolf shrinkage). Rescues small logs. dbp, 100 queries: 0.0001 → 0.9335 (shrink 0.6, 2b); 1k queries: 0.9149 → 0.9403 (≈ 0.9422 with 90k). t2i, 100 queries: 0.199 → 0.457; 1k queries: 0.4772 → 0.4936 (still −0.015 vs 90k). The val choice of shrinkage matches the test best within ~0.004. **POSITIVE** (both).
- **C05** (no query log: item moments or identity in place of Σ_q). dbp: items-as-queries 0.9416 ≈ true 0.9422 (2b); identity 0.9277. t2i: items-as-queries 0.4044 is *worse than identity* (0.4319), and far below true queries (0.5087). **MIXED**: the substitute works in-modality (dbp) and fails cross-modal (t2i).
- **C06** (basis from boundary items). dbp: Δ ≤ +0.0014. t2i: 1b +0.007 and 3b +0.007 on test, but val Δ is only +0.0006 to +0.014 and 2b is −0.0003. **NEGATIVE / noise** (both).
- **C07** (rotation inside equal-bit blocks; random rotation vs identity). Block rotation on vs off: dbp 2b +0.0027 (val −0.003), t2i 2b +0.006, 3b −0.003. Random vs identity at uniform bits: dbp +0.013 / +0.005 / +0.004 (1b/2b/3b); t2i ±0.004. **NEGATIVE / noise**, except random rotation at 1 bit on dbp.
- **C08** (allow 0-bit dimensions). At 1 bit this is decisive: dbp 0.8671 vs 0.4910 with min-1 (966 dims dropped); t2i 0.2032 vs 0.1231. At 2 bits: dbp +0.009, t2i +0.005. At 3 bits it is noise. **POSITIVE** (both; at 1 bit).
- **C09** (ITQ rotation, 1 bit). dbp: 0.8017 vs 0.8022. t2i: +0.002 to +0.004 r10 (rr100 +0.010 to +0.013). **NEGATIVE** (r10 within noise).
- **C10** (selection-weighted ITQ). dbp: λ>0 hurts (0.7952 vs 0.8017). t2i: +0.003 (noise). **NEGATIVE**.

## D. Per-item bits (BTQ); the base code is iso_identity unless stated

- **D01** (three tiers at 2 bits avg). t2i: the val-chosen plan 1/3/6 (f_hi=0.05, f_mid=0.375) gives r10 0.5792 vs uniform 0.4225 (+0.157). However rr100 falls from 0.8782 to 0.7736. dbp: **every** tier plan loses; the best is 0.7780 vs uniform 0.8871 (−0.109). **MIXED** (strong opposite signs).
- **D02** (IVF-cell propensity). t2i: the best cell plan is 0.4253, ≈ uniform 0.4225 and far below empirical 0.5678. dbp: all plans are below uniform 0.887. **NEGATIVE**.
- **D03** (soft rank-weighted propensity). Soft beats hard counts at equal m by +0.005 to +0.01. t2i m=20k: 0.5366 vs hard 0.5267, emp-90k 0.5678, so about 78% of the 90k gain over uniform. dbp: tiers lose anyway. **MIXED / weak**. t2i m=1000: r=50/100/200 rows are identical (dead knob).
- **D04** (mixture-of-Gaussians analytic propensity). t2i gmm16 0.4083 vs gmm1 0.4017 vs empirical 0.5482 (1/3 plan); dbp all below uniform. **NEGATIVE**.
- **D05** (items as pseudo-queries). t2i 0.3967 (pseudo-emp 5k, 1/3) is below uniform 0.4225; dbp is below uniform everywhere. **NEGATIVE**.
- **D06** (empirical counts shrunk toward the analytic prior). λ = 0.3, 1 and 3 give **identical** rows (both datasets, m=500, and t2i m=2000), so the knob is effectively dead. The best t2i result, 0.4250 (m2000), is ≈ uniform. **NEGATIVE**.
- **D07** (query drift). Propensity built from seen clusters is catastrophic on unseen-cluster queries. t2i 1/3: 0.3321, 1/4: 0.2586 and 1/6: 0.1787, vs uniform 0.4008. dbp 1/3: 0.4890 vs uniform 0.8906. **NEGATIVE** (robustness failure, both).
- **D08** (continuous per-item bits). t2i: val-chosen γ=2 gives 0.5755 at 2.0 bits vs uniform 0.4225, and +0.008 over the best two-tier plan. At 3 bits, γ=2 gives 0.7450 vs iso-3b 0.6249. rr100 drops (0.8251). dbp: every γ is below uniform (best 0.8409 vs 0.8871). **MIXED**.
- **D09** (exact float cache + 1-bit rest). t2i 0.2401 vs tiers 0.5482 (2b); dbp 0.3555 vs uniform 0.887. **NEGATIVE** (strong). Note: the "1/3 tiers" row at budget 3 is really uniform 3-bit.
- **D10** (online propensity from the test stream). It does not beat the 90k calibration log (t2i 0.5511 vs 0.5532; dbp 0.6516 vs 0.6829). **NEGATIVE**. The "both" row tracks "stream" rather than calibration (see Suspicious #11).

## E. Score estimators on the codes

- **E01** (query precision, t2i). 8-bit queries ≈ float (|Δ| ≤ 0.0004). 4-bit queries lose 0.012–0.027. **DIAGNOSTIC / POSITIVE (8-bit is free)**. dbp **MISSING at snapshot → see addenda**.
- **E02** (iso + one float per vector). Val-chosen correction: dbp iso 2b 0.8871 → 0.9003 (+0.013), 3b +0.008. t2i iso 2b 0.4223 → 0.4516 (norm, +0.029), 3b 0.6249 → 0.6617 (+0.037); iso_geomean 2b +0.042. At 1 bit it is ≤ 0 on both. The cost is 4 bytes per vector (0.16 bpd on t2i, 0.02 on dbp). **POSITIVE** (both, B ≥ 2).
- **E03** (per-vector rescale for non-iso codes). t2i: joint 2b 0.5087 → 0.5473 (unbiased, val-chosen, +0.039); joint 1b +0.035; joint 3b +0.007; pca 2b +0.042. dbp: joint +0.001 (noise); pca LS +0.006 (2b) and +0.010 (1b); "unbiased" *hurts* pca (−0.011 at 1b); rand 2b +0.014. **MIXED**: large on t2i, ~0 for joint on dbp.
- **E04** (candidates for a recall guarantee, 2b). At c=2 sd: dbp joint median 14 candidates (recall 0.997) vs rand 27; t2i joint 455 vs rand 1019 (0.999). **DIAGNOSTIC**: joint about halves the candidates needed.
- **E05** (2× stochastic 1-bit vs deterministic 2-bit, t2i). 0.1883 vs 0.4139 (rand). **NEGATIVE**. dbp **MISSING at snapshot → see addenda**.
- **E06** (two 1-bit codes under different rotations vs one 2-bit code, t2i). 0.2893 vs 0.4139 (rand); iso 0.3120 vs 0.4223. **NEGATIVE**. dbp **MISSING at snapshot → see addenda**.
- **E07** (centring). The data mean is best or tied. t2i zero-centring −0.014 (2b); boundary mean ±0.001. dbp: all within 0.004. **NEGATIVE** (boundary-mean centring adds nothing).
- **E08** (median threshold at 1 bit, t2i). rand: no change. pca: conditional-mean levels give +0.021 to +0.023 (0.1517 vs 0.1283), but the zero threshold is ≥ the median threshold, and pca 1b stays below rand 1b (0.1791). **NEGATIVE** (median threshold). dbp **MISSING at snapshot → see addenda**.
- **E09** (learned per-dimension gains, ridge). Ridge 1e-3 is chosen on val in all 2b cases. dbp: joint 0.9513 vs 0.9422 (+0.009); pca +0.009; rand ±0. t2i: joint 0.5213 vs 0.5087 (+0.013); pca +0.016; rand +0.0055. **POSITIVE** (both). Caveats: the best ridge sits at the grid edge, and ridge=10 collapses (t2i 0.07); see Suspicious #10.
- **E10** (norm-decile score correction, t2i). joint +0.0075 (val +0.0044), rand +0.008, iso 0. **weak POSITIVE / within noise**. dbp **MISSING at snapshot → see addenda**.

## F. Rerank and budget curves

- **F01** (rerank depth). dbp is saturated: every method reaches ≥ 0.996 at L=20 (2b) and 1.0 at L=50. t2i: joint 2b reaches 0.9525 at L=100 vs rand 0.8690 and iso 0.8782, and joint at L=50 (0.8803) ≈ rand at L=100 (0.8690), about 2× fewer candidates. **POSITIVE on t2i; dbp DIAGNOSTIC (rerank removes all differences)**.
- **F02** (adaptive per-query depth at the same mean L). It loses at L=20 (t2i −0.016 to −0.024; dbp −0.003) and gains slightly at L=100 on t2i (rand 2b +0.012, iso 2b +0.010). **NEGATIVE / MIXED by L**.
- **F03** (1-bit filter + 3-bit refine, t2i). joint L=400: 0.6499 vs single 3b 0.7016 and single 4b 0.8237 at the same 4 bits of memory, although it scans one third of the bytes. **NEGATIVE** at matched memory. dbp **MISSING at snapshot → see addenda**.
- **F04** (residual bit-planes, t2i). joint 1+1: 0.3785 vs 2b 0.5087; pca 0.3038 vs 0.4127. **NEGATIVE**. dbp **MISSING at snapshot → see addenda**.
- **F05** (κ chosen by r100 vs r10). The choices are identical or differ in rr100 by ≤ 0.0007 (dbp rr100 = 1.0 everywhere). **NEGATIVE / no effect**.
- **F06** (4-bit rerank instead of float, t2i). joint 2b: 0.8099 vs float 0.9525 (no rerank 0.5087). **NEGATIVE** vs float, though still +0.30 over no rerank. dbp **MISSING at snapshot → see addenda**.
- **F07** (bytes vs r10 Pareto). t2i: joint_qaware is on the frontier at every byte level from 1b/L=10 to 4b. dbp: 1-bit + L=50–100 rerank already reaches 0.9995–1.0 at ~58 MB, so higher B is dominated. **DIAGNOSTIC**. The pareto flags are buggy (Suspicious #2).
- **F08** (skip rerank when "confident", t2i). Skipping 10% of queries: joint 2b 0.9525 → 0.9135. The skipped queries only reach 0.58 recall, so the confidence signal is poor. **NEGATIVE**. dbp **MISSING at snapshot → see addenda**.
- **F09** (multi-k under rerank). t2i 2b after rerank of 400: r1 joint 0.9995 vs rand 0.9860; r100 joint 0.9402 vs rand 0.8623. dbp saturated. **POSITIVE (t2i) / DIAGNOSTIC (dbp)**.
- **F10** (rerank with the leading PCA dimensions only). t2i iso 2b at 50% of dims: 0.3115 vs full 0.8782. dbp: 0.9458 at 50% vs 1.0. **NEGATIVE** (both). On dbp the three methods give near-identical numbers (0.9458 ×3), which is expected once all candidate sets contain the true top-10.

## G. Generality

- **G01** (database size). t2i joint − rand at 2b: +0.090 (100k), +0.094 (300k), +0.095 (1M), a constant gap. κ=1.5 hurts at every n at B ≥ 2; at 1 bit, κ=1.5 helps at every n (+0.016 to +0.022). dbp: only 100k and 300k exist; the "full" rows duplicate 300k. Joint gain over rand is +0.057 at both sizes, and the κ=1.5 gain is ≈ +0.002 to +0.004. **DIAGNOSTIC**.
- **G02** (PCA-truncated dimension). dbp: the joint advantage over iso *grows* with dimension. At 32 dims iso *beats* joint (0.3659 vs 0.3302, −0.036). The gap is +0.008 at 64, +0.033 at 128 and 256, +0.046 at 512, and +0.055 at 1536. t2i: joint > iso at all dims (+0.03 at 32, +0.05 at 128, +0.086 at 200). **DIAGNOSTIC**: the joint gain needs enough dimensions (on dbp).
- **G03** (cosine vs raw IP). dbp: the two problems give **bit-identical** results (the embeddings are already unit-norm), so the test is uninformative. t2i: cosine joint 2b 0.5001 vs raw 0.5087, method ranking unchanged. **DIAGNOSTIC**.
- **G04** (heavy tails, synth, 3 seeds). Gaussian: κ*=1.5 for joint (2b 0.756 vs 0.706 at κ=1) and rand (+0.04), consistent across seeds. Student-t3: rand ≈ 0 (≤ 0.005) at every κ; iso 0.24–0.29; joint rises monotonically to 0.69–0.70 at κ=3, the grid edge. **DIAGNOSTIC**. The heavy-tail setting is degenerate (see Suspicious #6).
- **G05** (mixture of 50 Gaussians, 3 seeds). joint 2b 0.66–0.70 vs pca 0.33–0.39, rand 0.10–0.12, iso 0.07–0.09. Tiers on iso: (1,6,0.2) analytic 0.28–0.29 vs uniform 0.07–0.09, with analytic ≥ empirical. **POSITIVE (synthetic) for joint and for tiers over iso**. Note that tiers on iso remain far below joint uniform.
- **G06** (BTQ synthetic sweep, 3 seeds). Tiers (1,6,0.2) give 0.94–0.97 vs uniform 0.50–0.72 in every overlap/anisotropy cell. Analytic ≈ empirical: identical to 4 decimals for (1,3,0.5), by construction (Suspicious #8). **POSITIVE (synthetic only)**. It contradicts dbp (D01).
- **G07** (replication grid). Wave 1 is reproduced. dbp: val picks κ=1.25 for pca/joint (+0.004 / +0.0054 at 2b; joint 1b +0.009). t2i: val picks κ=1.25 for joint 2b, which gives −0.0003 on test; κ>1 helps only at 1 bit (joint +0.017 to +0.020). rand 1-bit rows are identical across κ (expected for sign codes). **DIAGNOSTIC**.
- **G08** (κ* by k; uses test labels). dbp: κ* = 1.25 for r1, r10 and r100 in most cells. t2i: κ* = 1.0 for B ≥ 2 at every k, and 1.25–1.5 at B=1. **DIAGNOSTIC**: κ* hardly depends on k.
- **G09** (calibration queries from another file, t2i). 2b: 0.5029 vs learn 0.5009; 1b: 0.1951 vs 0.2018. **DIAGNOSTIC**: no difference. dbp **MISSING at snapshot → see addenda** (planned).
- **G10** (5 rotation seeds). SD of r10 is 0.0007–0.0028 (2b) and up to 0.0042 (t2i pca 1b κ=1.5). **DIAGNOSTIC**.

## H. Baselines at equal bits

- **H01** (PQ vs scalar SA, t2i). 2b: PQ 0.4468 vs joint 0.5087 (iso 0.4223). 1b: PQ 0.1910 vs joint 0.2032. **POSITIVE for SA (joint)**. dbp **MISSING at snapshot → see addenda**.
- **H02** (OPQ-lite, t2i). 2b: 0.4550 < joint 0.5087. **1b: 0.2255 > joint 0.2032 (+0.022, val +0.029)**, so OPQ beats joint at 1 bit. **MIXED**. dbp **MISSING at snapshot → see addenda**.
- **H03** (propensity-weighted PQ). t2i 2b +0.010 at floor 0.1 (val +0.0045), 1b +0.004; dbp ±0.001. **NEGATIVE / noise**.
- **H04** (query-metric PQ). dbp: 1b 0.5663 vs pq_rand 0.8068; 2b 0.7782 vs 0.8992. t2i: −0.01. **NEGATIVE** (strong on dbp).
- **H05** (ScaNN-like anisotropic PQ, t2i). Monotonically worse as η grows. 2b: 0.4465 (η=0) → 0.4340 → 0.3770 → 0.2756 (η=9). **NEGATIVE**, possibly an implementation issue (Suspicious #13). dbp **MISSING at snapshot → see addenda**.
- **H06** (LVQ). Far below the SA codes. dbp lvq_rot 2b 0.8014 vs iso 0.8871 / joint 0.9422; t2i lvq 2b 0.2823 vs iso 0.4223. **POSITIVE for SA**, though the LVQ implementation looks weak (worse than plain iso at 2b).
- **H07** (extended-RaBitQ-like). Beats iso with a fixed clip: dbp 2b +0.012, 3b +0.009; t2i 2b +0.023, 3b +0.027. It is ≈ iso + norm rescale (E02: dbp 0.9002, t2i 0.4516) and below joint (and joint + rescale, t2i 0.5473). **DIAGNOSTIC**: the baseline does not beat joint.
- **H08** (IVF residual coding, exhaustive scoring). t2i: large gain for every method. joint 2b 0.5804 vs 0.5087 (+0.072, val +0.072); iso 2b +0.093; joint 1b +0.103. dbp: joint +0.0015 (2b) / +0.003 (1b), iso 2b 0; rand 1b −0.067 and iso 1b −0.060. **MIXED** (strong on t2i). The cost of a centroid id per vector is not stated.
- **H09** (IVF nprobe × tiers). t2i: tiers +0.094 to +0.125 r10 at nprobe 8/32/128, but rr100 is lower (0.769 vs 0.833 at nprobe 32). dbp: tiers −0.18 to −0.21 at every nprobe. **MIXED** (same as D01).
- **H10** (SimHash, t2i). 1b: 0.0463 vs iso 0.1951; 2b: 0.1132. **POSITIVE for SA** (SimHash is a weak baseline). dbp **MISSING at snapshot → see addenda**.

## I. Stacking and ablation

- **I01** (full stack: joint + κ* + empirical tiers). t2i 2b: 0.5833 vs best single component (iso_tiers 0.5482) +0.035, and vs joint κ* uniform 0.5087 +0.075. t2i 3b: 0.7470 vs 0.7017 (+0.045). But rr100 is lower (0.9052 vs 0.9518). dbp 2b: 0.8982 vs joint 0.9477 (−0.050); 3b: 0.9536 vs 0.9720. **MIXED**.
- **I02** (stack + 4-bit iso rerank, 6 bpd total). t2i: 0.7323 (top100) vs uniform iso 6b 0.9237. dbp: 0.9599 vs 0.9880. **NEGATIVE** (both): spending the bits uniformly is better.
- **I03** (2³ factorial at 2b). t2i: basis +0.095 (uniform); tiers +0.13 (rand) and +0.10 (joint κ=1). κ* *hurts* inside tiers (joint emp: κ=1 0.6107 vs κ* 0.5833), so the best cell is joint + κ=1 + tiers, not the I01 stack. dbp: basis +0.056; κ* +0.0056 (uniform) / +0.030 (tiers); tiers −0.05 to −0.21. **MIXED**. rand κ* = 1, so its rows are identical by construction.
- **I04** (tiers + per-vector rescale). dbp: "unbiased" rescues tiers (0.6773 → 0.8915), but uniform + unbiased (0.9007) is still best. t2i: "unbiased" **destroys** tiers (0.5482 → 0.2894), while LS helps (0.5760, +0.028). **MIXED / SUSPICIOUS** (opposite signs; Suspicious #7).
- **I05** (κ per tier, chosen on val). dbp joint: 0.9168 vs shared 0.9052 (+0.012), with κ_lo = 2.0 at the grid edge; it remains far below uniform joint 0.9477. t2i joint: 0.6138 vs 0.6107 (+0.003, noise); pca +0.005. **NEGATIVE** for the method claim. The dbp gain only repairs tiers that should not be used there.
- **I06** (propensity-weighted moments). t2i emp1/3: +0.007 to +0.008 (val +0.014); uniform2 ≤ +0.003. dbp ≤ +0.0016 or negative. **NEGATIVE / within noise**.
- **I07** (per-tier encoders). t2i joint +0.012 (0.6223 vs 0.6107; val +0.015), pca +0.007. dbp joint +0.005, pca +0.003. iso is identical by construction. **weak POSITIVE** (consistent sign, magnitudes at the noise edge).
- **I08** (memory Pareto counting side info). joint_kstar dominates iso and rand at every byte budget on both datasets (t2i 50 B: 0.5087 vs 0.4225 for iso at 54 B). t2i stack_tiers is on the frontier at 37.6 B (0.4489) and 50.1 B (0.5833). dbp stack_tiers is below joint. **POSITIVE for joint (both); stack t2i-only**.
- **I09** (IVF residual + joint + tiers). t2i joint emp1/3: **0.6613**, vs residual uniform 0.5803 and direct joint 0.5087. That is the highest 2-bit no-rerank t2i number in round 1, but rr100 is 0.9145 vs 0.9728. dbp: tiers −0.054. **MIXED**.
- **I10** (oracle routing; uses test labels). Upper bound only. dbp: 0.9663 vs best single 0.9404 (val-chosen pca) / 0.9422 (joint). t2i: 0.6317 vs 0.5482. **DIAGNOSTIC (labelled)**.

## J. Methodology

- **J01** (item bootstrap, 5×50%). joint − rand: dbp 0.053–0.057; t2i 0.090–0.099 (stable). pca κ1.25 − κ1: dbp +0.0015 to +0.0044 (all >0); t2i −0.0035 to −0.0099 (all <0). **DIAGNOSTIC**: the dataset-dependent sign of the clip effect is robust.
- **J02** (per-query routing joint vs iso from features). dbp routes 100% to joint (0.9422 = joint); t2i 0.5085 vs joint 0.5087. Oracle (labels): 0.9529 / 0.5486. **NEGATIVE**.
- **J03** (κ* stability over 5 rotation seeds). dbp 2b: κ* = 1.25 in 8/10 cases; test gain +0.0026 to +0.0060 (all positive, mean ≈ +0.004). dbp 3b: −0.0008 to +0.0019. t2i: κ* = 1.0 in 18/20 cases; gain 0, or −0.0003 / −0.0044 when κ*≠1. **DIAGNOSTIC**: the dbp clip gain is real but small (~0.004); t2i has none.
- **J04** (statistical power, t2i). Per-query paired SD is 0.14–0.19. Detecting 0.005 at 80% power needs 6k–11k queries. The CI95 full width at 2000 queries is 0.012–0.017. **DIAGNOSTIC**. dbp **MISSING at snapshot → see addenda**.
- **J05** (cold start: moments from a fraction of items). 10% of items ≈ full: dbp joint 0.9419 vs 0.9422; t2i 0.5064 vs 0.5087. 1% of items: dbp −0.012 (joint) / −0.019 (pca); t2i −0.008. **POSITIVE (robustness)**, both.
- **J06** (new items in tiers). The analytic tier for new items is the best non-oracle policy: dbp 0.6530 vs oracle 0.6773; t2i 0.5238 vs 0.5482. "new_hi" is worst. **DIAGNOSTIC**.
- **J07** (tail, t2i). CVaR10: joint 0.2180 vs rand 0.0955 / iso 0.1035 (2b); 3b 0.4465 vs 0.3060. Hard-gap decile: 0.475 vs 0.363. **POSITIVE** (joint improves the tail more than the mean). dbp **MISSING at snapshot → see addenda**.
- **J08** (tiny validation sets; regret is labelled). Mean regret ≤ 0.0023 even with 50 queries; p90 up to 0.017 (t2i rand, 50 queries); ≤ 0.0004 at ≥ 200 queries (except pca dbp ~0.001). **DIAGNOSTIC**: 100–200 val queries suffice to pick κ.
- **J09** (kp × calibration size, dbp). More calibration queries are monotonically better; kp=30–100 is best at 90k (0.6740 / 0.6766). Every setting is far below uniform 0.887. **DIAGNOSTIC**. t2i **MISSING at snapshot → see addenda**.
- **J10** (GT integrity). agree10 = agree100 = 1.0 on both; tie at rank 10 for 0.05% of t2i queries. **DIAGNOSTIC (pass)**.

Extra key outside A–J: **M02|msm** (score shrinkage per tier). At κ=1, 1-bit estimates are shrunk (iso slope 0.88, bias −0.04; rand slope 0.87). joint has slope > 1 that grows with bits (1.07 → 1.18). At κ=2, slopes are ≈ 1.0–1.09. **DIAGNOSTIC**: it is consistent with tier mixing needing per-tier score calibration (see I04).

---

## (1) Ten strongest positive results

1. **Joint query-aware basis (joint_qaware) at equal bits.** t2i 2b: 0.5087 vs rand 0.4139 / iso 0.4223 (+0.087 to +0.095). dbp 2b: 0.9422 vs 0.8860 (+0.056). It is stable under item bootstrap (J01) and constant across n = 100k–1M (G01). It doubles worst-10% recall (J07, 0.218 vs 0.096). It survives rerank on t2i (F01: rr100 0.9525 vs 0.869) and dominates the memory Pareto even with side info counted (I08). Caveat: on dbp at ≤ 32 dims, iso wins (G02).
2. **Per-vector rescale (one float per vector), E02/E03, val-chosen.** t2i joint 2b 0.5087 → 0.5473 (+0.039); iso 2b +0.029; iso 3b +0.037. dbp iso 2b +0.013, but joint only +0.001.
3. **E09 learned per-dimension gains** (ridge 1e-3, val-chosen; both datasets). dbp joint 2b 0.9513 vs 0.9422 (+0.009), pca +0.009. t2i joint 0.5213 vs 0.5087 (+0.013), pca +0.016. The side info is negligible. The ridge sits at the grid edge.
4. **IVF residual coding, H08 (t2i).** joint 2b 0.5804 vs 0.5087 (+0.072); iso +0.093. Combined with tiers (I09) it reaches 0.6613, the best 2-bit no-rerank t2i number. It does nothing on dbp (joint +0.0015) and hurts at 1 bit for rand/iso.
5. **Empirical item tiers on t2i** (D01/D08/I01/I03). iso 2b 0.4225 → 0.5792 (D01 val-chosen); D08 0.5755; I01 stack 0.5833 (+0.035 over the best component). It is **t2i-only** (dbp −0.05 to −0.21), and rr100 drops by 0.05–0.10.
6. **A05 σ∂ proxy ranks configurations.** Spearman 0.9865 (dbp) / 0.9869 (t2i), vs MSE 0.900 / 0.756 and a cheap r10 proxy 0.972 / 0.977.
7. **A03 universal z = σ∂/gap curve.** Spearman −0.9955 (dbp) and −0.9910 (t2i) across 20 method×B×κ configurations. The per-query signal is mostly the local gap.
8. **C04 shrinkage of Σ_q** makes small query logs usable. dbp with 100 queries: 0.0001 → 0.9335 (vs 0.9422 with 90k). dbp with 1k: 0.9403 ≈ 0.9422. t2i with 100 queries: 0.199 → 0.457.
9. **C08 allowing 0-bit dimensions at 1 bit.** dbp 0.8671 vs 0.4910; t2i 0.2032 vs 0.1231.
10. **J05 cold start.** Moments from 10% of items lose ≤ 0.0023 (dbp 0.9419 vs 0.9422; t2i 0.5064 vs 0.5087).

Next in line: C02 fractional rates (+0.003 to +0.0075, consistent but within noise); F01/F07 joint halves the rerank depth on t2i; H01/H06/H10 SA beats PQ, LVQ and SimHash at equal bits (but OPQ-lite beats joint at 1 bit on t2i, H02); E01 8-bit queries are free; I07 per-tier encoders +0.012 on t2i.

## (2) Ten most important negative results

1. **Item tiers fail on dbp** wherever they are tried. D01 best 0.7780 vs uniform 0.8871. I01 stack 0.8982 vs joint 0.9477. H09 −0.18 to −0.21 at every nprobe. I09 −0.054. Even on t2i, tiers lower rr100 (0.95 → 0.83–0.91). Synthetic G06 says tiers should help, so real data contradicts the model.
2. **Query drift breaks propensity (D07).** Unseen-cluster queries: t2i 0.18–0.33 vs uniform 0.40; dbp 0.49 vs 0.89.
3. **No-query-log substitutes fail cross-modally.** C05 items-as-queries on t2i: 0.4044 < identity 0.4319 < true queries 0.5087. D05 pseudo-queries: 0.3967 < uniform 0.4225. D02 cell propensity and D04 mixture analytic: ≤ uniform. On dbp, items-as-queries works (0.9416).
4. **Clip refinements beyond one global κ give nothing.** B01 (≤ +0.0026), B04 (≤ table), B05 Lloyd-Max (−0.002 to −0.006), B06 (λ dead), B07 (≤ +0.0016), B10 (MSE picks 1.0). On t2i, κ* = 1 at B ≥ 2 (J03: gain 0). The dbp κ gain is only ~+0.004 (J03).
5. **Cheap or partial reranks lose to float rerank or to uniform bits.** F06 4-bit rerank 0.8099 vs float 0.9525. F10 half-dim rerank 0.3115 vs 0.8782. I02 stack + 4-bit rerank at 6 bpd: 0.7323 vs uniform iso 6b 0.9237 (dbp 0.960 vs 0.988).
6. **Splitting a 2-bit budget into two 1-bit codes always loses.** E05 0.1883, E06 0.2893 and F04 0.3785, vs 2-bit 0.4139 (rand) / 0.5087 (joint). F03 1b filter + 3b refine 0.6499 vs single 3b 0.7016.
7. **Per-query recall law (A01/A02) fails its own criterion.** Per-query MAE is 0.11–0.14 on t2i (criterion < 0.05) and per-query corr ≤ 0.63; heteroscedastic noise does not help.
8. **Metric-aware PQ variants hurt.** H04 query-metric PQ on dbp: 0.5663 vs 0.8068 (1b). H05 anisotropic PQ: 0.4465 → 0.2756 as η goes from 0 to 9.
9. **Exact float cache tier (D09).** t2i 0.2401 vs tiers 0.5482; dbp 0.3555 vs uniform 0.887.
10. **Routing and skip heuristics have no value.** J02 learned routing: 0.5085 vs joint 0.5087 (dbp routes 100% to joint), against an oracle +0.04 (labels). F08 skipping 10% of reranks: 0.9525 → 0.9135. F02 adaptive depth −0.016 to −0.024 at L=20. D10 online counts ≤ the calibration log.

Also negative: C09/C10 ITQ (noise), C06 boundary basis (noise), D06 Bayesian shrink (dead knob), E07 boundary centring, H03 propensity-weighted PQ (noise), I05/I06 (noise or repairs tiers only).

## (3) Suspicious outputs

1. **A09: tie-aware recall at ε=0 is below strict recall** on every row, which is impossible by definition. dbp rand 2b: 0.8627 vs 0.8851; t2i: 0.4070 vs 0.4177; gaps of 0.01–0.03. Likely cause: a float-precision mismatch between `C.ex[1]` (exact top-300 scores) and `gather_scores` in `ok = s_true >= Vex[:, 9] - eps`, so true top-10 items fail the test. All A09 tie-aware values are biased low.
2. **F07 pareto flags are wrong at equal byte cost.** `if r > best` is applied in sort order, so dominated points at the same bytes get flagged (t2i rand B1 L10 = 0.1791 flagged alongside joint 0.2032 at 25,008,000 bytes). The md "pareto" column is empty because the flags are stored in separate appended rows.
3. **G01 dbp "full" = 300k.** dbp is capped at 300k, so 11 rows duplicate exactly and there is no full-n point. **G03 dbp**: cosine and raw IP are bit-identical (the embeddings are unit-norm), so the test is uninformative there.
4. **Dead or near-dead knobs.** D06 λ = 0.3/1/3 give identical rows (prior = an/Σan·Σcnt is too small to reorder counted vs uncounted items). D03 t2i m=1000 gives identical rows for r = 50/100/200. B06 λ moves r10 by ≤ 0.004. Identical by construction (expected): G07/I03 rand across κ (sign codes, κ*=1), I07 iso per-tier = shared, D01 plans with f_mid=0, E02 1-bit none = norm, B09/B10 t2i where κ*=1, and D09 "1/3 tiers" at budget 3 = uniform 3b.
5. **C03/C04 dbp with 100 calibration queries: r10 = 0.0000–0.0001.** A rank-deficient Σ_q (100 < d=1536) gives zero bits to almost all dimensions. It is a real failure mode, but the number looks like a crash; t2i gives 0.199 in the same setting.
6. **G04 Student-t3 (synthetic MIPS).** rand ≈ 0.0001–0.005 at every κ while iso_identity reaches 0.24–0.29 and joint 0.70; joint's κ* is at the grid edge (3.0). The top-10 is probably dominated by extreme-norm items. Check rand's scale estimate under heavy tails before interpreting.
7. **I04 contradiction.** The "unbiased" rescale inside tiers gives +0.214 on dbp (0.6773 → 0.8915) but −0.259 on t2i (0.5482 → 0.2894), while LS helps t2i (+0.028). This points to cross-tier score-scale mismatch (M02: 1-bit slope 0.88 and bias −0.04 vs ≈1 at 3 bits).
8. **G05/G06 empirical ≈ analytic propensity by construction.** The empirical score is `pe + 1e-9·pa`, so the many zero-count items are ordered by the analytic score. G06 (1,3,0.5) rows are equal to 4 decimals, and the "analytic ≈ empirical" conclusion is not a real comparison.
9. **A-family numbers differ from the other families for the same config.** A uses test[:1000] as analysis queries: t2i joint 2b 0.5118 vs 0.5087; pca 0.4176 vs 0.4127. Not a bug, but the two sets must not be mixed in tables.
10. **E09 ridge.** ridge=10 collapses recall (t2i joint 0.0719, pca 0.0456), and the best ridge (1e-3) is the smallest grid value. The ridge scale is not normalised; the true optimum may be lower.
11. **D10 "both" ≈ "stream_first_half"**, not ≈ calibration (dbp 0.6519 vs stream 0.6516 vs calibration 0.6829). Adding 90k calibration counts should dominate 1000 stream queries, so check the weighting.
12. **D07**: seen-cluster-only propensity gives much *higher* recall on seen-cluster queries than all-cluster propensity (dbp 0.858 vs 0.669; t2i 0.673 vs 0.571 for 1/4). It is plausible (more concentrated) but large; worth a sanity check.
13. **H05** anisotropic PQ degrades monotonically with η, which contradicts ScaNN results. Possibly the sign or scale of the parallel penalty, or the "uncentred" variant.
14. **H06 LVQ** at 2 bits is far below plain iso (t2i 0.2823 vs 0.4223), suspiciously weak for a published baseline.
15. **Contradictions between datasets** (robust, not bugs, but they limit claims). κ*>1 helps dbp and hurts t2i (J01/J03). Tiers help t2i and hurt dbp (D01/H09/I01). Items-as-queries works on dbp and fails on t2i (C05). On dbp at ≤ 32 dims, iso beats joint (G02).
16. **Missing full-data results** (updated): only B02 and B03 (both datasets), H05 dbp and J09 t2i are still running. The other DBpedia directions arrived later; see the addendum.

No NaN or inf values, and no recall > 1 or < 0 anywhere in the full-data rows (automated scan).

---

## Addendum: DBpedia results that arrived after the snapshot (300k items)

- **E01** (query precision). 8-bit queries are free (joint 2b 0.9411 vs float 0.9422; iso/rand ±0.0003). 4-bit queries cost joint −0.038 (0.9042), iso −0.003, rand −0.005. **DIAGNOSTIC**: same as t2i, and the joint code is the most sensitive to coarse queries.
- **E05** (stochastic 1-bit). rand 2× stochastic 1-bit 0.8007 ≈ deterministic 1-bit 0.8022, far below 2-bit 0.8860; pca 0.8635 vs 2-bit 0.9404. **NEGATIVE** (both datasets).
- **E06** (two rotations × 1 bit). 0.8508 vs one 2-bit code 0.8860 (iso 0.8606 vs 0.8871). Averaging two 1-bit codes beats one 1-bit code (+0.049) but loses to 2 bits. **NEGATIVE** (both).
- **E08** (1-bit thresholds/levels). rand: no change (±0.002). **pca: conditional-mean levels collapse** (0.6250 vs default 0.8654, with both thresholds). **INVALID for pca** (cause found in `dirs_e.py` e08): the variant puts a 1-bit threshold on every dimension, ignoring pca_qaware's mixed allocation (some dimensions 0 bits, others 2–3), so it is a different code, not a different threshold. The t2i pca row (+0.02) is invalid for the same reason. Only the rand rows (uniform 1 bit) are a valid test: no effect on either dataset.
- **E10** (norm-decile correction). Factors are almost constant (iso 1.566–1.569), so r10 changes by ≤ 0.0003. **NEGATIVE / dead knob on dbp** (t2i was +0.008 at most).
- **F03** (1-bit filter + 3-bit refine). r10 equals single 3-bit exactly (rand 0.9328, joint 0.9700) at L = 100 and 400, while scanning 1/3 of the bytes; at the same 4 bits of memory, single 4-bit is better (joint 0.9846). **MIXED**: a bytes-scanned win, a memory loss (t2i: loss on both).
- **F04** (residual bit-planes). joint 0.8914 vs 2-bit 0.9422; pca 0.8878 vs 0.9404. **NEGATIVE** (both).
- **F06** (4-bit rerank). joint 0.9846 vs float 1.0 (no rerank 0.9422); rand 0.9604. **NEGATIVE** vs float rerank (both).
- **F08** (skip rerank when confident). On dbp the confidence signal works: skipping 10% of reranks keeps 0.9990 (skipped queries 0.9905); 50% keeps 0.9818. On t2i it failed (0.9525 → 0.9135). **MIXED**.
- **G09** (calibration queries from another file). 2b 0.9404 vs learn 0.9419; 1b 0.8632 vs 0.8617. **DIAGNOSTIC**: no difference (both).
- **H01** (PQ vs SA at equal bits). joint 0.8671 vs PQ 0.8105 (1b), 0.9422 vs 0.8979 (2b); PQ beats iso by ≈ +0.001–0.011. **POSITIVE for joint** (both datasets).
- **H02** (OPQ-lite). 1b 0.6454, 2b 0.7866, far below PQ with a random rotation (0.8105 / 0.8979) and joint. The t2i 1-bit OPQ win (H02 t2i) does **not** transfer. **NEGATIVE** on dbp; the OPQ-lite implementation is suspicious on d=1536.
- **H10** (SimHash). 1b 0.6639 vs iso 0.8089. **POSITIVE for SA** (weak baseline).
- **J04** (power, dbp). Per-query paired SD 0.088 (joint − rand) and 0.055 (κ 1.25 − 1); CI95 full width at 2000 queries 0.0075 / 0.0050. dbp comparisons are about twice as precise as t2i.
- **J07** (tail, dbp). CVaR10 joint 0.828 vs rand 0.7415 / iso 0.738 (2b); 3b joint 0.887 vs rand 0.8035. **POSITIVE** (both datasets): joint improves the worst 10% more than the mean.


## Addendum (11/12/2026): B02 on dbp, the last round-1 job
- B02 (per-bit-level κ vs one global κ, both chosen on Q_val), `B02|dbp_n300000|0`:
  - joint 2 b: 0.9491 per-level vs 0.94765 global; 3 b: 0.9705 vs 0.97195.
  - pca_qaware: 0.9461 vs 0.943 at 2 b; 0.97095 vs 0.972 at 3 b.
  - All differences are within dbp noise (±0.004), so this is a dead knob. Round 1 now has all 160 jobs collected.


## Addendum (11/12/2026, audit): B03, H05 dbp, J09 t2i — collected long ago but never written up
Found by a mechanical cross-check of every "MISSING" marker against `results_data/r1.json`. Every "MISSING" marker in this file is now covered by one of the addenda.
- **B03** (per-dimension-group κ, 8 groups by variance rank, coordinate search on val), 2 b:
  - t2i (1M): joint 0.5087 → 0.5084; pca 0.4127 → 0.4153; rand 0.4139 → 0.4091.
  - dbp (300k): joint 0.9422 → 0.9459 (+0.0037); pca 0.9404 → 0.9457 (+0.0053); rand 0.8860 → 0.8802 (−0.0058).
  - All within or at the edge of noise (t2i ±0.007, dbp ±0.004), mixed in sign. **NEGATIVE / dead knob**, the same as B01 and B02.
  - The dbp joint/pca +0.004–0.005 equals the global-κ gain that J03 already found on dbp (κ = 1.25). Per-group κ adds nothing beyond one global κ.
- **H05 dbp** (anisotropic PQ, uncentred, η sweep): r10 falls monotonically with η, the same as on t2i.
  - 1 b: 0.8101 (η=0) → 0.8103 → 0.8017 → 0.7872 (η=9).
  - 2 b: 0.8982 → 0.8971 → 0.8815 → 0.8505.
  - **NEGATIVE on both datasets.** The contradiction with ScaNN still stands (Suspicious #13): the implementation is still under suspicion. It should not be presented as evidence against anisotropic PQ. The faithful AVQ-PQ baseline (`baselines.py`, V01) is the reference.
- **J09 t2i** (kp × calibration size): the same pattern as dbp. More calibration queries are better, and kp = 30–100 is best: 90k/kp30 r10 0.5521 vs 10k/kp10 0.4478. frac_zero falls from 0.91 to 0.005 as calibration grows. **DIAGNOSTIC**: empirical propensities need ≥ 90k calibration queries.
  - On dbp every setting is far below uniform 0.887.
  - On t2i, J09 does not report a matched baseline, i.e. analytic-propensity tiers in the same `Tiers(levels=(1,3))` / `tier_assign(p, n, (1,3,0.5))` setting. J06 (analytic tier 0.5238, oracle 0.5482) uses a different setting, so the two cannot be compared directly.
  - **Open question:** the best J09 t2i result (0.5521) is not below the J06 numbers. A matched run (analytic vs empirical p in the same config) is needed before concluding anything.
