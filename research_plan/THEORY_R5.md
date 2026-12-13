# THEORY_R5: proofs for round 5 (W1-05 THEORY-PROOF) and the assumption checklist

Scope. This file proves the statements that PIPELINE_R5 §2.1 (MSRQ) and §2.2 (DRQP) rely on, states every assumption,
and lists counterexamples. Each identity or inequality has a numerical check in
`experiments/vector_search/qvs/tests/test_theory_r5.py` (26 tests, numpy/scipy only, ~4 s). The check is cited as
`[T: test_name]`. The real-data tests of the assumptions are family TH (`experiments/vector_search/sa_runs/dirs_th.py`,
TH01–TH05, gate `gate_th`). §7 describes them.

Status words used below:
- **PROVED**: complete proof here, no extra assumption.
- **PROVED under X**: complete proof given assumption X.
- **MODEL**: an assumption that is not provable for the deterministic code. It is tested on data (TH).
- **OPEN**: no proof and no counterexample.
- **FALSE**: a counterexample is given.

Novelty (honesty rule). Every lemma below is standard:
- trace identities;
- duality of Schatten norms (support function of a nuclear-norm ball);
- Chernoff and union bounds;
- subtractive dither (Schuchman 1964; Gray & Stockham 1993);
- marginal analysis for separable convex allocation (Fox 1966; Ibaraki & Katoh 1988);
- matrix Bernstein (Tropp 2015).

None of them is claimed as new. What is specific to this project is the assembly into a selection-risk objective for
scalar codes, and the measured status of the assumptions on real data (TH, not run yet on real data).

---

## 0. Setting and notation

- Database: $x_1,\dots,x_n\in\mathbb R^d$ (fixed), mean $\mu$.
- Code coordinates: $y=A(x-\mu)$ with $A$ invertible. In code, `y = (x - mu) @ A.T` and $A$ = `enc.T`, which includes the random rotations inside equal-bit blocks.
- Quantiser: $\hat y=Q(y)$, applied per coordinate, possibly randomised. Error $\varepsilon=\hat y-y$.
- Estimated score: $\hat s=q^\top\mu+q'^\top\hat y$ with $q'=A^{-\top}q$ (`enc.qmap`).
  Since $q^\top x=q^\top\mu+q^\top A^{-1}y=q^\top\mu+q'^\top y$, the score error is exactly
  $$\eta:=\hat s-q^\top x=q'^\top\varepsilon .$$
- Second moments:
  - $\Sigma_q=\mathbb E[qq^\top]$, uncentred (as `Ctx.Sq`);
  - $M=\mathbb E[\varepsilon\varepsilon^\top]$, the full error second moment;
  - $b=\mathbb E\varepsilon$, the bias;
  - $\mathrm{Cov}=M-bb^\top$.
- Query metric in code coordinates: $G=A^{-\top}\Sigma_qA^{-1}$, with $a_k=G_{kk}$.
- Data variance per coordinate: $s_k=(A\Sigma_xA^\top)_{kk}$.
- Boundary pair of query $q$: items $i,j$ with $s_i>s_j$, margin $m=s_i-s_j$. The estimated order is
  $\hat s_i-\hat s_j=m+\xi$ with $\xi=\eta_i-\eta_j$. An inversion is the event $\xi\le-m$; ties count as inversions,
  which is conservative.

---

## 1. Exact expected score-MSE identity

**Theorem 1.1 (score-MSE identity). PROVED.**

Let $q\sim P_q$ with $\mathbb E\|q\|^2<\infty$. Let $J$ be an item index drawn from any law on $\{1..n\}$ (uniform = "a
random database item"). Let the quantiser's internal randomness be independent of $q$, and let $J$ be independent of $q$.
With $M=\mathbb E[\varepsilon_J\varepsilon_J^\top]$:
$$\mathbb E[\eta^2]=\operatorname{tr}(\Sigma_qA^{-1}MA^{-\top})=\sum_{k,l}G_{kl}M_{kl}.$$

Moreover,
$$\mathbb E_q\operatorname{Var}_J(\eta\mid q)=\operatorname{tr}(\Sigma_qA^{-1}\mathrm{Cov}\,A^{-\top}).$$
The difference is $\mathbb E_q(q'^\top b)^2$. For each query it adds the same constant to every item, so it changes no
ranking.

*Proof.*
1. $\eta^2=q^\top A^{-1}\varepsilon\varepsilon^\top A^{-\top}q$.
2. By independence, $\mathbb E[\varepsilon\varepsilon^\top\mid q]=M$.
3. So $\mathbb E[\eta^2\mid q]=q^\top A^{-1}MA^{-\top}q=\operatorname{tr}(A^{-1}MA^{-\top}qq^\top)$.
4. Take $\mathbb E_q$ and use linearity of the trace.
5. For the second claim: given $q$, $\mathbb E_J\eta=q'^\top b$, so $\operatorname{Var}_J(\eta\mid q)=q'^\top(M-bb^\top)q'$. Average over $q$. $\square$

What it does **not** need:
- no Gaussianity;
- no high-resolution approximation;
- no independence between coordinates.

What it **does** need: $q$ independent of the item. This fails for the items a query selects (its true top-$K$), which is
the selection coupling of HANDOFF §1.2. See §1.6 and TH01 (`mse_top10_ratio`, `sel_shift_top10`).

Checks:
- on empirical measures the identity is algebraic: relative error $<10^{-10}$ [T: test_identity_full_M_exact_empirical];
- population form, by Monte Carlo [T: test_identity_population_mc];
- on synthetic data via the real encoders, `identity_relerr = 0.0` at 6 decimals (TH01 smoke).

**Corollary 1.2 (diagonal case). PROVED.** If $M$ is diagonal, $\mathbb E\eta^2=\sum_ka_kM_{kk}$.

When the off-diagonal terms vanish:
- (i) $y_k$ and $y_l$ are independent, the quantiser is deterministic per coordinate ($\varepsilon_k=f_k(y_k)$), and at least one of $\varepsilon_k,\varepsilon_l$ has mean 0. Then $\mathbb E\varepsilon_k\varepsilon_l=\mathbb E\varepsilon_k\,\mathbb E\varepsilon_l=0$.
- (ii) Subtractive dither without overload (Prop. 1.4), whatever the dependence of $y$.

Uncorrelated coordinates are **not** enough. **FALSE** in general; two counterexamples
[T: test_diag_model_gap_and_offdiag_mechanisms]:
- **Uncorrelated but dependent coordinates.** $y_1=E-1$ with $E\sim\mathrm{Exp}(1)$, and $y_2=y_1^2-1-2y_1$. Then $\operatorname{Cov}(y_1,y_2)=0$. The quantisation errors have correlation $>0.5$ at 1 and 2 bits.
- **Correlated Gaussian coordinates.** These are what the encoder's random rotation inside an equal-bit block produces when the block's variances differ. With variances $(4,1/4)$ rotated by $45^\circ$ at 2 bits, the error correlation is 0.28. For $q'=(1,1)$ the diagonal model misses more than 10% of $\mathbb E\eta^2$.

**Remark (joint basis).** For `joint_qaware`, $A=RW$ with $W=U^\top\Sigma_q^{1/2}$ and $R$ orthogonal. Then
$W^{-\top}\Sigma_qW^{-1}=U^\top\Sigma_q^{-1/2}\Sigma_q\Sigma_q^{-1/2}U=I$, so $G=RR^\top=I$ (exactly when $\Sigma_q\succ0$;
`psd_sqrt` floors eigenvalues). Hence:
- Averaged over the **same** $\Sigma_q$, the off-diagonal part of $M$ contributes **exactly 0**. TH01 reports
  `offdiag_score_share = 0.0` for joint by construction, so that number is not evidence.
- The off-diagonals still matter per query, through $v(q)$ (§3), and under any change of $\Sigma_q$. TH01 therefore also
  reports the per-query share $\operatorname{median}_q|q'^\top(M-\mathrm{diag}M)q'|/q'^\top Mq'$
  (`offdiag_query_share_absmed`).

### 1.3 When is the repository proxy $c\sum_ka_ks_k2^{-2b_k}$ exact?

The code (`qvs.methods.predicted_mse`, `allocate_bits` weights) uses $\sum_k a_k s_k\delta(b_k)$, where $\delta(b)$ is the
MSE of the uniform midrise quantiser with MSE-optimal clip $\alpha_b\sigma$ on $\mathcal N(0,1)$ (`clip_table.json`).

It equals $\mathbb E\eta^2$ **exactly** if the following three conditions hold (sufficient, not necessary: errors in (a) and (b) can cancel):
- (a) $\sum_{k\ne l}G_{kl}M_{kl}=0$, for example $M$ diagonal (Cor. 1.2);
- (b) $M_{kk}=s_k\delta(b_k)$ for every coordinate. This holds when $y_k/\sigma_k\sim\mathcal N(0,1)$ exactly and the clip is $\alpha_{b_k}\sigma_k$, i.e. $\kappa=1$. For $b=0$, $\delta(0)=1$ is exact for centred $y_k$;
- (c) the queries and items are independent (Thm 1.1).

The table $\delta(b)$ is **not** a high-resolution approximation: it is the exact Gaussian MSE at every $b$. The
high-resolution form $c\,4^{-b}$ with a fixed $c$ is an approximation of the table. From the stored table,
$\delta(b)4^b$ for $b=1..8$ is

| $b$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| $\delta(b)4^b$ | 1.454 | 1.904 | 2.396 | 2.957 | 3.579 | 4.270 | 5.035 | 5.877 |

[T: test_gaussian_table_not_high_resolution_constant]. This grows roughly linearly in $b$. That matches the known
$\Theta(b\,4^{-b})$ distortion of optimally clipped uniform quantisation of a Gaussian (Hui & Neuhoff, IEEE Trans. IT,
2001). For comparison, the Panter–Dite high-resolution constant of the optimal non-uniform quantiser is
$\sqrt3\pi/2\approx2.72$.

Consequences:
- Closed forms that assume a constant $c$ are approximate, for example the gain $\tfrac12\log_2(\mathrm{AM}/\mathrm{GM})$.
- `allocate_bits` on the $\delta$ table is exact for the Gaussian-table model (Thm 5.1).
- The model itself is approximate on real data. Synthetic smoke: the measured/model ratio `pred_model_ratio` is 0.48–0.67 for joint and rand at 2–3 bits (synth d=200, heavier-than-Gaussian norms).

### 1.4 Deterministic clipped vs subtractive-dithered quantiser

**Proposition 1.4 (subtractive dither). PROVED.**

Setup:
- $Q$ is the midrise quantiser of `qvs.core.uq`: $2^b$ levels on $[-c,c)$, step $\Delta=2c/2^b$.
- $U\sim\mathrm{Unif}[-\Delta/2,\Delta/2)$, independent of $y$.
- $\hat y=Q(y+U)-U$.

If $|y|\le c-\Delta/2$ (no overload), then $\varepsilon=\hat y-y\sim\mathrm{Unif}[-\Delta/2,\Delta/2)$, and $\varepsilon$ is
independent of $y$.

*Proof.*
1. Let $z=y+U$. Since $z\in[-c,c)$, $Q(z)=\Delta(\lfloor z/\Delta\rfloor+\tfrac12)$, so $\varepsilon=Q(z)-z=\Delta(\tfrac12-\{z/\Delta\})$.
2. For fixed $y$, $z/\Delta$ is uniform on an interval of length 1. So $\{z/\Delta\}\sim\mathrm{Unif}[0,1)$, whatever $y$ is.
3. The conditional law of $\varepsilon$ given $y$ therefore does not depend on $y$. $\square$

Consequences, with independent dithers across items and coordinates, **and every coordinate coded with $b_k\ge1$**:
- $M=\mathrm{diag}(\Delta_k^2/12)$ exactly, and $b=0$.
- A zero-bit coordinate decodes to 0 (also in `dirs_th.dither_decode`), so its error $-y_k$ is a deterministic function of the item and keeps the full selection coupling. With zero-bit coordinates the statements below hold only for the coded part $\sum_{k:b_k\ge1}q'_k\varepsilon_k$ (review 13/12; deep 50k smoke: `zero_bit_coords` = 18 at $B=2$, 3 at $B=3$ for joint_qaware).
- $\varepsilon$ is independent of $x$ and of $q$. So Theorem 1.1 holds **also for items selected by their true scores**: the selection coupling disappears.
- This is the only setting in which §3 is a theorem without a model assumption.

Checks [T: test_dither_error_uniform_independent_and_overload]:
- In range, the conditional mean and variance of $\varepsilon$ do not depend on $y$, and $\mathrm{corr}(y,\varepsilon)\approx0$.
- The deterministic quantiser has $|\mathbb E[\varepsilon\mid y]|>0.1\Delta$ in some bins.
- With overload (heavy-tailed $y$), the dithered error is no longer $\mathrm{Unif}$: its variance exceeds $1.5\,\Delta^2/12$.

Deterministic clipped quantiser:
- $\varepsilon=f(y)$, so the bias is $b_k=\mathbb E f_k(y_k)$. It is 0 for symmetric $y_k$ and non-zero otherwise.
- $\varepsilon$ is a deterministic function of the item, so no probability statement about a fixed pair exists (§3).
- Clipping makes $\mathbb E[\varepsilon_k\mid y_k]$ anti-monotone in $y_k$ in the overload region. This is the mechanism behind $\mathrm{corr}(s,e)<0$ (HANDOFF §1.6).

Costs of dither:
- **Memory.** A 64-bit seed per database; the dither of item $j$ is regenerated from (seed, $j$).
- **Search.** Per-item dither adds $q'^\top u_j$ to every score: $d$ extra multiply-adds per item, which breaks LUT / ADC scanning.
- **Shared dither** (one $u$ for all items) keeps the scan cost, because $q'^\top u$ is a per-query constant. The price is that errors of different items become dependent (Remark 1.5).

**Remark 1.5 (shared dither correlates items). PROVED.**

Take one $u$ per coordinate for all items, both items in range, and $c=\{(y_j-y_i)/\Delta\}$. Then
$$\operatorname{Cov}(\varepsilon_i,\varepsilon_j)=\Delta^2\Big(\tfrac1{12}-\tfrac{c(1-c)}2\Big),\qquad \operatorname{Var}(\varepsilon_i-\varepsilon_j)=\Delta^2c(1-c).$$

*Proof.* Let $V=\{(y_i+u)/\Delta\}\sim\mathrm{Unif}[0,1)$. Then $\varepsilon_i=\Delta(\tfrac12-V)$ and
$\varepsilon_j=\Delta(\tfrac12-\{V+c\})$. Also
$\mathbb E[V\{V+c\}]=\int_0^1v(v+c)\,dv-\int_{1-c}^1v\,dv=\tfrac13-\tfrac c2+\tfrac{c^2}2$. Subtract $\tfrac14$. $\square$

[T: test_shared_dither_cross_covariance]

### 1.6 Smoke observation (synthetic only, not a result)

On `synth:d=200,n=50000` (TH01, seed 0), the mean squared score error of the true top-10 items of each test query is
**260× (2 bits) and 500× (3 bits)** that of random items for `joint_qaware`. The standardised mean shift is −9.7 and −14
error-sd. The top-10 items exceed the clip range on 18.5% (2 bits) and 14.6% (3 bits) of their coded coordinates, vs 5.9% and
4.1% for random items (TH01 `clip_frac_top10_items`, `clip_frac_rand_items`).

The per-item dither does **not** remove this (TH04: top-10/random MSE ratio 248× / 480×), because the top items are the
**overloaded** ones, which is exactly where Prop. 1.4 does not apply.

Review check (13/12, `synth:d=96,n=30000`, joint_qaware $B=3$, per-item dither): split by entry, the in-range part of the
top-10 error has standardised shift −0.01 and MSE ratio 0.85 (as Prop. 1.4 predicts); the overloaded entries carry the
whole shift (−5.7). Kaggle smoke on **deep 50k** (real data, smoke only): the top-10 items are *not* clipped more often than
random items (4.0% vs 4.8% at $B=2$), yet `mse_top10_ratio` is 8.7 / 7.6 and the dither leaves it unchanged. So the
clip *frequency* is not the right diagnostic: what matters is overload in the directions where $q'$ is large (and, with
zero-bit coordinates, their deterministic error). Treat the §1.6 explanation as a hypothesis on real data until TH04 reports
the in-range / overload / zero-bit split of `sel_shift_top10`.

Real-data values are pending (TH on Kaggle). If they look similar, the paper may state §3 as a theorem only for the
dithered, non-overloaded part and must model the boundary errors with the measured selection shift.

---

## 2. Robust query second moment (DRQP)

Throughout, $\|\cdot\|_*$ is the nuclear norm, $\|\cdot\|_{op}$ the spectral norm, and $C\succeq0$.

**Proposition 2.1 (support function of the nuclear ball). PROVED.**

Let $\hat S\succeq0$, possibly singular, $\rho\ge0$, and $U_\rho=\{S\succeq0:\|S-\hat S\|_*\le\rho\}$.
- (a) $\sup_{S\in U_\rho}\operatorname{tr}(SC)=\operatorname{tr}(\hat SC)+\rho\lambda_{\max}(C)$. It is attained at $S^\star=\hat S+\rho vv^\top$, with $v$ a unit top eigenvector of $C$.
- (b) If $\lambda_{\max}(C)>0$, the maximisers are exactly $\hat S+\rho P$ with $P\succeq0$, $\operatorname{tr}P=1$, and $\operatorname{range}P$ inside the top eigenspace of $C$.
- (c) The value is unchanged if the constraint $S\succeq0$ is dropped. Intersecting with the psd cone changes nothing even when $\hat S$ is singular, because $S^\star$ is psd.

*Proof.*
1. Write $\Delta=S-\hat S=\Delta_+-\Delta_-$ (Jordan decomposition: $\Delta_\pm\succeq0$, orthogonal ranges). Then $\|\Delta\|_*=\operatorname{tr}\Delta_++\operatorname{tr}\Delta_-$.
2. Bound the gain:
   $$\operatorname{tr}(\Delta C)=\operatorname{tr}(\Delta_+C)-\operatorname{tr}(\Delta_-C)\le\lambda_{\max}(C)\operatorname{tr}\Delta_+\le\rho\lambda_{\max}(C).$$
   Here $\operatorname{tr}(\Delta_-C)\ge0$ because both factors are psd, and $\operatorname{tr}(\Delta_+C)\le\lambda_{\max}(C)\operatorname{tr}\Delta_+$.
3. This bound does not use $S\succeq0$, which gives (c). $S^\star$ is feasible (psd, distance $\rho$) and attains it, which gives (a).
4. For (b): equality needs $\operatorname{tr}\Delta_+=\rho$, hence $\Delta_-=0$. It also needs $\operatorname{tr}(\Delta_+C)=\lambda_{\max}\operatorname{tr}\Delta_+$, i.e. $\operatorname{range}\Delta_+\subseteq E_{\max}(C)$. $\square$

[T: test_support_function_nuclear_ball]: 30 random instances, singular $\hat S$ and rank-deficient $C$ included; 6000 random
feasible points never exceed the value; bottom-eigenvector perturbations are strictly worse.

If $\hat S$ is not psd (for example a debiased estimator), the psd-constrained supremum can be smaller and has no closed
form. **OPEN** in closed form; it is an SDP.

**Proposition 2.2 (other uncertainty sets).**
- (i) **Operator ball** $\|S-\hat S\|_{op}\le\rho$: $\sup=\operatorname{tr}(\hat SC)+\rho\operatorname{tr}C$, attained at $\hat S+\rho I$. **PROVED**: $\operatorname{tr}(\Delta C)=\operatorname{tr}(C^{1/2}\Delta C^{1/2})\le\lambda_{\max}(\Delta)\operatorname{tr}C$. So the robust objective is $\operatorname{tr}((\hat S+\rho I)C)$: the `Sq + rho I` shrinkage of round-4 X17 is exactly the robust counterpart for the **operator-norm** ball, not the nuclear ball [T: test_support_function_operator_ball_and_trace_constraint].
- (ii) **Frobenius ball**: $\sup=\operatorname{tr}(\hat SC)+\rho\|C\|_F$, attained at $\hat S+\rho C/\|C\|_F$. **PROVED** by Cauchy–Schwarz; the maximiser is psd.
- (iii) **Trace-preserving nuclear ball** ($\operatorname{tr}S=\operatorname{tr}\hat S$). Then $\operatorname{tr}\Delta_+=\operatorname{tr}\Delta_-=t\le\rho/2$ and $\sup\le\operatorname{tr}(\hat SC)+\tfrac\rho2(\lambda_{\max}-\lambda_{\min})$. Equality is attained by $\hat S+\tfrac\rho2(v_{\max}v_{\max}^\top-v_{\min}v_{\min}^\top)$ when that matrix is psd, i.e. iff $\tfrac\rho2v_{\min}^\top(\hat S+\tfrac\rho2v_{\max}v_{\max}^\top)^{-1}v_{\min}\le1$ for $\hat S\succ0$ (Schur complement). The simpler condition $\tfrac\rho2v_{\min}^\top\hat S^{-1}v_{\min}\le1$ is sufficient but **not** necessary (review 13/12: $\hat S=\begin{psmallmatrix}1&0.9\\0.9&1\end{psmallmatrix}$, $v_{\max}=e_1$, $v_{\min}=e_2$, $\rho/2=0.2$ fails it, value 1.05, yet the matrix is psd, min eigenvalue 0.078). Whether a non-psd candidate still leaves the bound attained by another maximiser is not settled here. Otherwise, in particular for singular $\hat S$ with $v_{\min}\notin\operatorname{range}\hat S$, the value is an SDP. A feasible lower bound for $\rho\le2\operatorname{tr}\hat S$ is $(1-\tfrac{\rho}{2\operatorname{tr}\hat S})\operatorname{tr}(\hat SC)+\tfrac\rho2\lambda_{\max}(C)$, from $S=(1-\tfrac\rho{2\operatorname{tr}\hat S})\hat S+\tfrac\rho2vv^\top$. Status: **PROVED** (bound, and closed form under the psd condition); closed form in general **OPEN** [T: same test].
- (iv) **Mean shift.** $\Sigma=\Sigma_c+mm^\top$ with $\Sigma_c$ fixed and $\|m-\hat m\|\le r$. **PROVED**:
  - $\sup=\operatorname{tr}(\Sigma_cC)+\max_{\|m-\hat m\|\le r}m^\top Cm\le\operatorname{tr}(\Sigma_cC)+(\|C^{1/2}\hat m\|+r\sqrt{\lambda_{\max}(C)})^2$, by the triangle inequality for $\|C^{1/2}\cdot\|$.
  - Equality holds when $\hat m$ is a top eigenvector of $C$ or $\hat m=0$. The exact maximum is a trust-region subproblem: no closed form, solvable by a 1-D secular equation.
  - The mean-shift set lies inside the nuclear ball of radius $r(2\|\hat m\|+r)$, because $mm^\top-\hat m\hat m^\top=(m-\hat m)m^\top+\hat m(m-\hat m)^\top$ [T: test_mean_shift_inside_nuclear_ball].
- (v) **Condition-number constraint** $\kappa(S)\le\kappa_0$. The set $\{S:\exists t\ge0,\ tI\preceq S\preceq\kappa_0tI\}$ is a convex cone, so the supremum is an SDP. The rank-one maximiser of 2.1 violates the constraint once $\hat S+\rho vv^\top$ is ill-conditioned. The value of 2.1 is an upper bound. Closed form **OPEN** (not attempted).

**Corollary 2.3 (robust score-MSE proxy). PROVED.**

Fix $A$ and the quantiser, and let $C=A^{-1}MA^{-\top}$. Then $C=\mathbb E[(\hat x-x)(\hat x-x)^\top]\succeq0$ is the
reconstruction-error second moment in the original coordinates. By Theorem 1.1 and Prop. 2.1,
$$\sup_{\Sigma\in U_\rho}\mathbb E\eta^2=\operatorname{tr}(\hat\Sigma_qC)+\rho\lambda_{\max}(C).$$
The robust term penalises the worst direction of reconstruction error. Under the diagonal model $M=\mathrm{diag}(D)$:
- (a) $A$ orthogonal: $\lambda_{\max}(C)=\max_kD_k$.
- (b) $A=RW$ with $R$ orthogonal on blocks where $D$ is constant: $R^\top DR=D$, so $C=W^{-1}DW^{-\top}$. The block rotation does not change the robust term.
- (c) General $A$: $\max_kD_k/\sigma_{\max}(A)^2\le\lambda_{\max}(C)\le\max_kD_k/\sigma_{\min}(A)^2=\|A^{-1}\|^2\max_kD_k$.

Caveat for (c): $C$ is invariant under row scaling of $A$ (Prop. 2.4), but the bound $\|A^{-1}\|^2\max D$ is not. Its quality
depends on an arbitrary normalisation of the joint basis. Prefer the exact $\lambda_{\max}(W^{-1}DW^{-\top})$, a cheap
$d\times d$ eigenproblem, and use the bound only as a label.

[T: test_orthogonal_lambda_max_and_nonorthogonal_bounds]

**Proposition 2.4 (scale invariance). PROVED.**
- (a) Take the per-coordinate encoder with clip proportional to the coordinate sd (`qvs.core.Encoder`, non-isotropic, with $A$ the final axes, block rotation included). Replacing $A$ by $\Lambda A$, $\Lambda$ positive diagonal, leaves the reconstruction $\hat x$ unchanged. Reason: $y\mapsto\Lambda y$, $\sigma_k\mapsto\lambda_k\sigma_k$, clip and step scale by $\lambda_k$, and $Q_{\lambda c}(\lambda y)=\lambda Q_c(y)$ because $\lfloor\lambda y/(\lambda\Delta)\rfloor=\lfloor y/\Delta\rfloor$. Hence $\hat x=\mu+(\Lambda A)^{-1}\Lambda\hat y$ is the same. Sign flips also leave $\hat x$ unchanged except on cell boundaries (measure 0), by the odd symmetry of the midrise quantiser.
- (b) Every objective that depends on $A$ only through $\hat x$ is invariant under $A\mapsto\Lambda A$: score MSE, recall, margin risk, and $C$ itself. Minimisers come in orbits. A canonical representative is $a_k=1$, i.e. unit diagonal of $A^{-\top}\Sigma_qA^{-1}$, which the joint basis already satisfies.
- (c) $\operatorname{tr}(\hat\Sigma C)+\rho\lambda_{\max}(C)$ is jointly 1-homogeneous in $(\hat\Sigma,\rho)$, and 1-homogeneous in $D$. So the arg-min is unchanged under $(\hat\Sigma,\rho)\mapsto(t\hat\Sigma,t\rho)$ and under $D\mapsto tD$. **$\rho$ must be specified relative to the scale of $\hat\Sigma$**, for example $\rho=\rho_{\rm rel}\operatorname{tr}\hat\Sigma$; otherwise rescaling the embedding changes the solution.

[T: test_scale_invariance_and_nonconvexity_in_A]: max reconstruction difference $<10^{-9}$ under random $\Lambda$.

**Proposition 2.5 (convexity).**
- (a) **Bits, fixed $A$, continuous relaxation. PROVED.** Let $b\in[0,b_{\max}]^d$ and each $D_k$ convex nonincreasing, for example $s_kc4^{-b}$ or the piecewise-linear interpolation of a convex table. Then
  $$F(b)=\sum_k\hat a_kD_k(b_k)+\rho\lambda_{\max}(A^{-1}\mathrm{diag}(D(b))A^{-\top})$$
  is convex. Proof: $\varphi(D)=\lambda_{\max}(A^{-1}\mathrm{diag}(D)A^{-\top})=\max_{\|u\|=1}\sum_k(A^{-\top}u)_k^2D_k$ is a maximum of linear functions with non-negative coefficients, hence convex and nondecreasing in each $D_k$. A convex, coordinatewise nondecreasing function composed with convex functions is convex; $\hat a_k\ge0$.
- (b) **Integer bits.** For $\rho>0$ the problem is not separable, so Theorem 5.1 does not apply. For orthogonal $A$, Prop. 2.6 is exact. For general $A$, rounding the convex relaxation has no guarantee: **OPEN**.
- (c) **In $A$: FALSE.**
  - The domain $GL(d)$ is not convex: $A$ and $-A$ are invertible, their midpoint is not.
  - The objective is invariant under diagonal scalings and sign flips, a non-convex set of symmetries.
  - $O(d)$ is not convex either.
  - Explicit midpoint violations of the diagonal-model objective are found in random instances [T: test_scale_invariance_and_nonconvexity_in_A].

**Proposition 2.6 (threshold sweep + constrained greedy is exact for orthogonal $A$). PROVED.**

Problem
$$\mathrm{(P)}\quad\min\Big\{F(b)=\sum_ka_kT_k(b_k)+\rho\max_kT_k(b_k)\ :\ b_k\in\{0..b_{\max}\},\ \textstyle\sum_kb_k=B\Big\},$$
with $a_k\ge0$ and each table $T_k$ nonincreasing and discretely convex. Algorithm:
1. Let $\Theta=\{T_k(\beta)\}$, a finite set.
2. For $t\in\Theta$, let $\ell_k(t)=\min\{\beta:T_k(\beta)\le t\}$. Monotonicity makes $\{T_k(b_k)\le t\}=\{b_k\ge\ell_k(t)\}$.
3. Let $b^t$ solve $\mathrm{(P_t)}$: $\min\sum_ka_kT_k(b_k)$ subject to $\sum b=B$ and $\ell_k(t)\le b_k\le b_{\max}$. Solve it by greedy started at $\ell(t)$. This is exact by Thm 5.1 applied to the shifted tables $T_k(\ell_k+\cdot)$, which are still convex.
4. Return $\hat b=\arg\min_tF(b^t)$ over feasible $t$.

*Proof.*
- Let $b^*$ be optimal and $t^*=\max_kT_k(b^*_k)\in\Theta$. Then $b^*$ is feasible for $\mathrm{(P_{t^*})}$, so $V(t^*)+\rho t^*\le F(b^*)$, where $V(t)$ is the value of $\mathrm{(P_t)}$.
- For every $t$, $\max_kT_k(b^t_k)\le t$, so $F(b^t)\le V(t)+\rho t$.
- Hence $\min_tF(b^t)\le V(t^*)+\rho t^*\le F(b^*)\le\min_tF(b^t)$. $\square$

Cost is $O(|\Theta|\,B\log d)$ with $|\Theta|\le d(b_{\max}+1)$. [T: test_threshold_sweep_exact]: 150 random instances, equal to
brute force.

**Proposition 2.7 (generalisation: empirical vs population risk).**
- (i) **Deterministic. PROVED.** For all $C\succeq0$ and any symmetric $\Delta=\hat\Sigma-\Sigma$:
  $$|\operatorname{tr}(\Delta C)|\le\|\Delta\|_{op}\operatorname{tr}C\quad\text{and}\quad|\operatorname{tr}(\Delta C)|\le\|\Delta\|_*\lambda_{\max}(C).$$
  So the empirical score-MSE of **every** code (any $A$, $b$, quantiser) is within $\|\Delta\|_{op}\operatorname{tr}C$ of the population value. If $\rho\ge\|\hat\Sigma-\Sigma\|_*$, the DRQP objective upper-bounds the population risk of every code simultaneously (a certificate). The same holds for covariance **drift** $\Sigma_{\rm test}\ne\Sigma_{\rm cal}$ if $\rho$ bounds the drift in nuclear norm.
- (ii) **Concentration. PROVED under bounded queries**, via matrix Bernstein (Tropp, *An Introduction to Matrix Concentration Inequalities*, 2015). Let the queries be i.i.d. with $\|q\|^2\le L$ a.s. Put $X_i=(q_iq_i^\top-\Sigma)/m$. Then $\|X_i\|\le L/m$ (both terms are psd with norm $\le L$) and $\|\sum\mathbb EX_i^2\|\le L\|\Sigma\|/m$. With probability $\ge1-\delta$,
  $$\|\hat\Sigma-\Sigma\|_{op}\le\sqrt{\frac{2L\|\Sigma\|\ell}{m}}+\frac{2L\ell}{3m},\qquad\ell=\log\frac{2d}{\delta}.$$
  Since $L\ge\operatorname{tr}\Sigma=r(\Sigma)\|\Sigma\|$, this bound on the relative error is at least of order $\sqrt{r(\Sigma)\ell/m}$: the number of calibration queries must exceed the effective rank times $\log d$. For unit-norm embeddings, $L=1$. Tropp's intrinsic-dimension version replaces $2d$ by a multiple of an intrinsic dimension; it is not restated here. For Gaussian queries, effective-rank bounds of order $\|\Sigma\|(\sqrt{r/m}+r/m)$ in expectation are known (Koltchinskii & Lounici, Bernoulli 2017). [T: test_matrix_bernstein_generalisation]: the bound held in 40/40 trials, $d=20$, $m=400$.
- (iii) **Looseness.** $\|\Delta\|_*\le\operatorname{rank}(\Delta)\|\Delta\|_{op}\le d\|\Delta\|_{op}$, so a nuclear radius from concentration is loose by up to a factor $d$. This is why PIPELINE_R5 calibrates $\rho$ by bootstrap and selects it on $Q_{val}$. Then **no certificate** holds; say so in the paper.
- (iv) **Counterexample: the relative error is unbounded.** Water-filling deliberately puts error where queries do not look. With $\Sigma=\mathrm{diag}(1,\epsilon)$ and $C=\mathrm{diag}(0,c)$, $\operatorname{tr}(\Sigma C)=\epsilon c$. If $\hat\Sigma_{22}=0$ (for example $m<d$, or a sparse second coordinate that is 0 in all $m$ calibration queries), a code chosen on $\hat\Sigma$ can put any error $c$ there: empirical risk $0$, population risk $\epsilon c>0$. For Gaussian queries with $\hat\Sigma_{22}>0$ the deviation is only of order $\epsilon c/\sqrt m$, so the unbounded ratio needs the singular or sparse case (corrected at review 13/12; the earlier text claimed a deviation of order $c/\sqrt m$ without proof). Low-rank or singular $\Sigma_q$ makes the population risk of the chosen code arbitrarily larger than its empirical risk in relative terms.

---

## 3. Pairwise inversion

**Lemma 3.1 (Chernoff). PROVED under sub-Gaussianity.**

Suppose that, conditionally on what is held fixed, $\xi$ has mean $\mu_\xi$ and
$\mathbb E e^{\lambda(\xi-\mu_\xi)}\le e^{\lambda^2v/2}$ for all $\lambda$. Then for $m+\mu_\xi\ge0$:
$$P(m+\xi\le0)\le\exp\!\big(-(m+\mu_\xi)^2/(2v)\big).$$
With $\mu_\xi=0$ this is $\exp(-m^2/2v)$.

*Proof.* By Markov, $P(\xi-\mu_\xi\le-(m+\mu_\xi))\le e^{-\lambda(m+\mu_\xi)}e^{\lambda^2v/2}$. Take $\lambda=(m+\mu_\xi)/v$. $\square$

Which randomness makes this a statement?
- **Dithered code, no overload, independent dithers per item.** Then $\xi=\sum_kq'_k(U_{ik}-U_{jk})$, with independent centred uniforms. The uniform law is *strictly* sub-Gaussian: $\mathbb E e^{\lambda U}=\sinh(\lambda a)/(\lambda a)\le e^{\lambda^2a^2/6}$ for $U\sim\mathrm{Unif}[-a,a]$, because $(2n+1)!\ge6^nn!$. Its proxy therefore equals its variance $a^2/3$. So $\xi$ is sub-Gaussian with proxy exactly $v=\operatorname{Var}\xi=2\sum_kq'^2_k\Delta_k^2/12$. Lemma 3.1 is then a **theorem with data, query and pair fixed**; the probability is over the dither [T: test_pair_bound_gaussian_and_dither_sums].
- **Deterministic code.** Given $(q,x_i,x_j)$, $\xi$ is a constant, so a probability exists only under a **model** where items are random given their scores. Sub-Gaussianity with $v=v_{\rm full}(q)=2q'^\top\mathrm{Cov}\,q'$ is assumption **A-SG (MODEL)**. Selection coupling enters as $\mu_\xi<0$: clipping shrinks large scores, so the truly higher item is pushed down. TH02 and TH03 test this.
- **The random rotation inside equal-bit blocks** adds randomness, but it acts identically on all items and depends on the data. It does not give a proof.

**Theorem 3.2 (top-K loss and set change). PROVED (no independence needed).**

Assume no tie at the boundary, $s_{(K)}>s_{(K+1)}$. Let $T_K$ be the true top-$K$ set and $\hat T_K$ the estimated one, with any
tie-breaking.
- (a) For $i\in T_K$: $\mathbf 1\{i\notin\hat T_K\}\le\min\big(1,\sum_{j\notin T_K}\mathbf 1\{\hat s_j\ge\hat s_i\}\big)$. If $i$ is dropped, at least $K$ items $l\ne i$ have $\hat s_l\ge\hat s_i$. At most $K-1$ of them lie in $T_K$, so at least one lies outside.
- (b) Taking expectations, with $\mathbb E\min(1,X)\le\min(1,\mathbb EX)$:
  $$K(1-\mathrm{recall@}K)=\mathbb E|T_K\setminus\hat T_K|\le\sum_{i\in T_K}\min\Big(1,\sum_{j\notin T_K}P(\xi_{ij}\le-m_{ij})\Big)\le\sum_{i}\min\Big(1,\sum_je^{-m_{ij}^2/2v_{ij}}\Big),$$
  where the last step uses Lemma 3.1.
- (c) $P(\hat T_K\ne T_K)\le\min(1,\sum_{i,j}P(\text{inv}_{ij}))$, because the set changes iff some $i$ is dropped.
- (d) **Truncation.** If only ranks $\le L$ are enumerated, every unseen $j$ has $m_{ij}\ge s_i-s_{(L)}$. Add $(n-L)\,e^{-(s_i-s_{(L)})^2/2v}$ inside the $\min$ (common $v$), and the bound stays valid. TH03 reports both the truncated and the tail-corrected bound.

**Lemma 3.3 (correlated errors: corrected pair variance). PROVED.**

$\operatorname{Var}\xi_{ij}=q'^\top(\mathrm{Cov}_i+\mathrm{Cov}_j-\mathrm{Cov}_{ij}-\mathrm{Cov}_{ji})q'$, with $\mathrm{Cov}_{ij}=\operatorname{Cov}(\varepsilon_i,\varepsilon_j)$. The
sub-Gaussian proxy is at least this; for Gaussian $\xi$ it is equal. Cases:
- (i) **Independent items, same law.** $v=2q'^\top\mathrm{Cov}\,q'$, with $\mathrm{Cov}$ and **not** $M$: the bias cancels in a difference. Using $M$ adds $2(q'^\top b)^2$, which is conservative but not the right model. Flag: `qvs/objectives/margin_risk.pair_var` takes `M = E e e^T`, bias included; for a full $M$ callers should pass the covariance.
- (ii) **Shared components.**
  - Shared dither (Remark 1.5) correlates the errors of different items.
  - A quantised query $\tilde q'=q'+\delta$ adds $\delta^\top(\hat y_i-\hat y_j)$, which is common to all pairs of the query. The pair variance gains $(\hat y_i-\hat y_j)^\top\mathrm{Cov}_\delta(\hat y_i-\hat y_j)$, and the pairs are no longer independent.
  - Repository queries are float32, so this term is round-off only.
- (iii) **Correlated coordinates inside an item.** Use the full $\mathrm{Cov}$, not its diagonal. TH01 and TH02 measure the gap.
- Effect of the sign of correlation:
  - Positive cross-item correlation lowers $\operatorname{Var}\xi$: the naive (independent) bound stays valid but becomes loose.
  - Negative correlation raises it: the naive bound can be **violated**. Example: $\rho=-0.6$, $m=6$. The measured rate is above $1.5\times$ the naive bound and below the corrected one [T: test_correlated_errors_corrected_variance].

**Proposition 3.4 (split bound: marginal tails only, any dependence across items). PROVED.**

For any $u\in[0,\min_jm_{ij}]$ and any per-query constant $c$:
$$\{\exists j:\hat s_j\ge\hat s_i\}\subseteq\{\eta_i-c\le-u\}\cup\textstyle\bigcup_j\{\eta_j-c\ge m_{ij}-u\}.$$
If $\eta_i-c\le-u$ fails and $\eta_j-c\ge m_{ij}-u$ fails, then $\hat s_j-\hat s_i=-m_{ij}+(\eta_j-c)-(\eta_i-c)<0$. Hence
$$P(i\text{ dropped})\le e^{-u^2/2v_i}+\sum_je^{-(m_{ij}-u)^2/2v_j}$$
when each centred $\eta$ is sub-Gaussian with proxy $v_\cdot$.

Comparison with the pair-union bound:
- Setting: $N$ competitors at margin $m$, per-item proxy 1, pair proxy 2, $\ell=\ln N$.
- Exponents: split $(m^2-2\ell)^2/(8m^2)$; pair $m^2/4-\ell$.
- The split bound is better **only near the threshold** $m^2\approx4\ell$, where the capped pair-union bound is about 1.
- For larger margins the pair-union bound wins, because splitting a single pair loses a factor 2 in the exponent.

[T: test_split_vs_pair_exponents]. *Correction of an earlier draft claim that the split bound is always better in exponent:
it is not.*

**Proposition 3.5 (conditional union bound). PROVED under independent Gaussian errors.**

Assume the $\eta_l$ are independent with $\eta_l\sim\mathcal N(0,\sigma_l^2)$ after per-query centring. Then
$$P(i\text{ dropped})\le\mathbb E_Z\Big[\min\Big(1,\sum_{j\notin T_K}\bar\Phi\big((m_{ij}+\sigma_iZ)/\sigma_j\big)\Big)\Big],\qquad Z\sim\mathcal N(0,1).$$
*Proof.* Condition on $\eta_i=\sigma_iZ$, apply the union bound over $j$ conditionally, cap at 1, then take the expectation.

This bound is never above the capped Gaussian pair-union bound: by Jensen, and because
$\mathbb E_Z\bar\Phi((m+\sigma_iZ)/\sigma_j)=\bar\Phi(m/\sqrt{\sigma_i^2+\sigma_j^2})$.

It **uses the number of competitors**: the sum saturates only on unfavourable draws of $\eta_i$. Heuristically, with $N$
competitors at margin $m$, an item is safe once $m\gtrsim\sigma_j\sqrt{2\ln N}+O(\sigma_i)$ (Gaussian maxima).

[T: test_union_split_conditional_bounds_hold]: measured loss ≤ conditional ≤ pair-union; conditional < 0.6× pair-union
in a dense boundary.

### 3.6 Tightness

1. **Single pair.** $e^{-x^2/2}/\bar\Phi(x)$ is $\ge2$ for $x\ge0$: 2.9 at 0.5, 3.8 at 1, 5.9 at 2, 8.2 at 3, 10.6 at 4 (Mills ratio). The constant cannot be improved for general sub-Gaussian $\xi$. For a Rademacher variable with proxy 1, $P(\xi\ge1)=\tfrac12>\tfrac12e^{-1/2}$, so a factor $\tfrac12$ would be invalid.
2. **Dense boundary** (continuum heuristic; competitor density $\rho$ items per unit score; common $v$; labelled heuristic):
   - For an item at the threshold, $\sum_j\bar\Phi(m_{ij}/\sqrt v)\approx\rho\sqrt v\int_0^\infty\bar\Phi=\rho\sqrt v/\sqrt{2\pi}$.
   - The Chernoff version gives $\rho\sqrt v\sqrt{\pi/2}$, a factor $\pi$ larger.
   - The double sum over pairs is $\approx\rho^2v/4$, since $\int_0^\infty u\bar\Phi(u)du=\tfrac14$ [T: test_dense_boundary_integrals].
   - The expected number of dropped items is only $\approx\rho\sigma/\sqrt{2\pi}$. So the pair-union bound over-counts by a factor proportional to $\rho\sigma$, the number of competitors within one noise sd. Prop. 3.5 removes this.
   - The linear-in-$\sigma$ form agrees in shape with the $\sigma_\partial$ law ($1-\mathrm{recall}\approx c\rho_\tau\tilde\sigma/k$, HANDOFF §1.4). This is consistency in form only, not a proof of that law.
3. **Heavy tails: FALSE.** Scale $\xi$ to variance $v$.
   - Student-$t_3$ is not sub-Gaussian. At $m=4\sqrt v$: $P=3.1\cdot10^{-3}$ vs bound $3.4\cdot10^{-4}$, i.e. $9.2\times$.
   - Laplace is only sub-exponential. At $m=6\sqrt v$: $P=1.0\cdot10^{-4}$ vs $1.5\cdot10^{-8}$, i.e. $6800\times$.
   - [T: test_pair_bound_fails_heavy_tails]
4. **Tiny margins.** As $m\to0$ every bound tends to 1. It is vacuous for ties and near-ties, which dominate when $\rho\sigma\gg1$.
5. **Synthetic smoke** (TH02/TH03, synth d=200; not real data).
   - Standardised by $v_{\rm full}$, joint pair errors have mean −5.5 (2 bits) and −8.2 (3 bits). Calibration bins exceed $e^{-x^2/2}$ (4 violations). Spearman(bound, loss) is negative.
   - With the oracle per-query variance $v_{\rm emp}$, the mean shift is about −1 sd and the excess kurtosis is ≤ 0.5.
   - Reading: on this data the boundary errors are shifted (selection coupling) and inflated relative to the random-item model. The variance-model part of A-SG fails, not mainly the Gaussian shape.

---

## 4. MSRQ objective

Setting:
- $A$ fixed. Diagonal model $D_k(b_k)$, convex nonincreasing in $b_k$.
- Boundary pairs $\mathcal B(q)$, margins $m_p$ and weights $w_p\ge0$ come from exact scores on $Q_{cal}$, so they do not depend on $b$.
- $v_q(D)=2\sum_kq'^2_kD_k$ (Lemma 3.3(i)), and
  $$L(D)=\mathbb E_q\sum_{p\in\mathcal B(q)}w_p\,\Phi\big(-m_p/\sqrt{v_q(D)}\big).$$

**Lemma 4.1. PROVED.** Let $f(v)=\Phi(-m/\sqrt v)$ and $x=m/\sqrt v$. Then
$$f'(v)=\frac{\phi(x)x}{2v}>0,\qquad f''(v)=\frac{\phi(x)\,x(x^2-3)}{4v^2}.$$
So $f$ is convex in $v$ for $x\ge\sqrt3$ (rare inversions) and concave for $x\le\sqrt3$.
*Proof.* Differentiate, using $dx/dv=-x/(2v)$ and $\phi'(x)=-x\phi(x)$. [T: test_phi_curvature_in_v]

**Proposition 4.2 (first-order conditions = reweighted water-filling). PROVED for fixed $A$.**
- **Gradient.** $\partial L/\partial D_k=2\,\mathbb E_q[g_qq'^2_k]$ with $g_q=\sum_pw_pf'(v_q)=\sum_pw_p\phi(x_p)x_p/(2v_q)\ge0$. Hence
  $$\nabla_DL=2\bar g\,\mathrm{diag}(A^{-\top}\Sigma_wA^{-1}),\qquad\Sigma_w=\frac{\mathbb E[g_qqq^\top]}{\mathbb E g_q},\quad\bar g=\mathbb E g_q.$$
  [T: test_gradient_is_reweighted_second_moment]
- **IRLS step.** The linearisation at $D^0$ is $L(D^0)+2\bar g\sum_k\tilde a_k(D_k-D^0_k)$, with $\tilde a=\mathrm{diag}(A^{-\top}\Sigma_wA^{-1})$. This is the diagonal score-MSE objective of Thm 1.1 with $\Sigma_q$ replaced by $\Sigma_w$. So "recompute $\Sigma_w$, re-allocate bits by water-filling on $\tilde a_ks_k$" is the **exact** integer minimiser of the linearisation (Thm 5.1; $\tilde a_k\ge0$).
- **Rebuilding the basis** from $(\Sigma_x,\Sigma_w)$ in the same step is a heuristic. The pairs' $q'$ change with $A$, and no derivative in $A$ is taken.
- **KKT conditions** (continuous relaxation, $\sum b=B$, $0\le b\le b_{\max}$, differentiable $D_k$). $b^*$ is stationary iff there is $\lambda$ with $\tilde a_k(b^*)(-D'_k(b^*_k))=\lambda$ on interior coordinates, $\le\lambda$ where $b_k=0$, and $\ge\lambda$ where $b_k=b_{\max}$. These are exactly the fixed points of continuous reweighted water-filling. For $D_k=s_kc4^{-b}$ this means $\tilde a_ks_k4^{-b_k}$ is constant on active coordinates.
- **Convex regime.** If every pair has $x_p\ge\sqrt3$ on the whole feasible set, then $L\circ D$ is convex in $b$: $L$ is convex and nondecreasing in $D$ by Lemma 4.1 and linearity of $v$ with non-negative coefficients, and the $D_k$ are convex. KKT points are then global minimisers of the relaxation.
- **CVaR.** $\mathrm{CVaR}_\alpha$ of the per-query risks is convex and nondecreasing in the vector of risks. The same holds with $g_q$ replaced by the CVaR subgradient weights (the top-$\alpha$ tail indicator).

**Proposition 4.3 (monotone MM in the concave regime). PROVED.**

If $x_p\le\sqrt3$ for every pair and every feasible $b$ (high-noise regime), then $L$ is concave in $D$. Its tangent majorises
it, so the exact IRLS step satisfies
$$L(b_{\rm new})\le\mathrm{lin}(b_{\rm new})\le\mathrm{lin}(b_{\rm old})=L(b_{\rm old}).$$
The value sequence is nonincreasing. The feasible set is finite, so values become constant after finitely many steps. With
the rule "keep $b_{\rm old}$ unless strictly better", the iteration stops.
[T: test_irls_monotone_in_concave_regime]: 300 random instances × 5 steps.

**Proposition 4.4 (no guarantee in general: counterexample). FALSE that IRLS is monotone or convergent.**

Instance:
- $d=2$; two equally likely queries with $q'=e_1$ and $q'=e_2$; one pair each, with margins $(0.8,1.5)$.
- $D(b)=4^{-b}$, $B=4$, $b_{\max}=4$.

Behaviour:
- The joint start $(2,2)$ is the global optimum, $L=0.00592$.
- There $x=(2.26,4.24)$ and $g_1/g_2=334$, so the IRLS step moves to $(4,0)$ ($L=0.0722$), then to $(0,4)$ ($L=0.1429$), and then cycles.
- The undamped iteration loses 12–24× relative to its start. This is the convex regime, where the linearisation is a *minorant*.

[T: test_irls_counterexample_cycles_and_increases_loss]

Remedies:
- (a) **Safeguard.** Accept a step only if $L$ decreases on $Q_{cal}$. This is monotone and finite (trivially).
- (b) **Damping** $\lambda\Sigma_q+(1-\lambda)\Sigma_w$ chosen on $Q_{val}$, as in the plan. Heuristic, **no guarantee**.
- (c) **Proximal MM.** $f''$ is bounded on the feasible box because $v\ge v_{\min}>0$. So $L\le$ linearisation $+\tfrac{\Lambda}{2}\|D-D^0\|^2$, which is separable in $b$ but non-convex per coordinate. Solve it exactly by DP (Remark 5.2). The result is monotone. **PROVED** in principle; not implemented.

**4.4 Separability is lost. FALSE that greedy on $L$ is exact.** $v_q$ couples all coordinates inside $\Phi$, so
Theorem 5.1 does not apply to $L$ itself. Explicit instance: greedy marginal allocation on $L$ gives $(1,2,3)$ with
$L=0.4022$; the optimum is $(2,1,3)$ with $L=0.3797$ [T: test_greedy_on_margin_risk_not_exact]. Greedy stays exact only for
each linearised subproblem.

---

## 5. Bit allocation

**Theorem 5.1 (greedy marginal allocation). PROVED.**

Problem: minimise $\sum_kf_k(b_k)$ subject to $\sum_kb_k=B$ and $b_k\in\{0..b_{\max}\}$, where each marginal gain
$g_k(t)=f_k(t)-f_k(t+1)$ is nonincreasing in $t$ (discrete convexity). Greedy: $B$ times, increment a coordinate with the
largest current gain (any tie rule). Greedy is optimal.

*Proof.*
1. $\sum_kf_k(b_k)=\sum_kf_k(0)-\sum_k\sum_{t<b_k}g_k(t)$. So minimising is choosing $B$ elements of the multiset $\{g_k(t)\}$ that are *prefix-closed* in each chain $k$, with maximum total.
2. Any prefix-closed $B$-set has total at most the sum of the $B$ largest elements.
3. In each chain the frontier element dominates all later ones. So the maximum over the frontier equals the maximum over all unchosen elements, and greedy picks, step by step, the largest remaining element.
4. Hence greedy attains the sum of the $B$ largest. $\square$

Remarks:
- With "$\le B$" instead of "$=B$", stop when the best gain is $\le0$.
- `qvs.core.allocate_bits` uses $f_k(b)=w_k\delta(b)$. It needs $w_k\ge0$, because $w_k\times$(nonincreasing) is nonincreasing only then. It needs $\delta$ convex, which the code checks and raises otherwise; the stored gains are 0.637, 0.244, 0.082, 0.026, … The repository greedy is therefore exact.
- Classical references: marginal analysis (Fox, Management Science 1966); Ibaraki & Katoh, *Resource Allocation Problems* (1988).

[T: test_greedy_exact_vs_bruteforce]: 200 random instances; `allocate_bits` and general convex tables both equal brute force.

**Remark 5.2 (non-convex tables). FALSE that greedy works; DP is exact. PROVED.**

Empirical per-coordinate distortion tables can be non-convex: real coordinates, RC-clip $\kappa\ne1$, companding.
- Greedy can fail. For $T_0=(1,0.95,0)$, $T_1=(1,0.5,0.45)$, $B=2$, greedy costs 1.45 ($(1,1)$ or $(0,2)$, depending on the tie rule) vs the optimum $(2,0)$ with cost 1.0.
- `allocate_bits` refuses such a table.
- Dynamic programming over the budget is exact for **any** separable tables, in $O(d\,B\,b_{\max})$ (for example $1536\cdot6144\cdot9\approx8.5\cdot10^7$).

[T: test_greedy_fails_nonconvex_and_repo_guard]

**Open.** Whether measured (non-Gaussian) tables $D_k(b)$ on the 5 datasets are convex has not been checked.

---

## 6. Proof checklist (master plan requirements) with status

| # | Item | Status | Where / check |
|---|---|---|---|
| 1 | Score-MSE identity, random item, full $M$ (bias included) | PROVED | Thm 1.1; [T] ×2; TH01 `identity_relerr` |
| 2 | Bias part does not change ranking; ranking-relevant MSE uses Cov | PROVED | Thm 1.1 |
| 3 | Diagonal $M$ ⇒ $\sum a_kM_{kk}$ | PROVED | Cor 1.2 |
| 4 | Diagonal model exact in general / for uncorrelated coordinates | FALSE (counterexamples) | Cor 1.2, [T] |
| 5 | Joint basis: off-diagonal contribution averaged over the same $\Sigma_q$ | PROVED = 0 (not evidence); per query: measured | §1.2 remark; TH01 `offdiag_query_share_absmed` |
| 6 | $\sum a_ks_k\delta(b_k)$ exact | PROVED under Gaussian coordinates, $\kappa=1$, diagonal $M$, independence; real data: MODEL | §1.3; TH01 `pred_model_ratio` |
| 7 | $c\,4^{-b}$ with constant $c$ | FALSE as an identity (high-resolution only; $\delta(b)4^b$ grows 1.45→5.88) | §1.3 [T] |
| 8 | Identity for selected (top-K) items | FALSE for the deterministic code (synthetic: 250–500×); PROVED for dither without overload | §1.4–1.6; TH01, TH04 |
| 9 | Dither: uniform, independent error; deterministic vs randomised | PROVED (no overload, all $b_k\ge1$); FALSE with overload or zero-bit coordinates | Prop 1.4 [T]; TH04 |
| 10 | Shared dither independence across items | FALSE (exact cross-covariance) | Rem 1.5 [T] |
| 11 | Support function of the nuclear ball, attainment, all maximisers, psd intersection | PROVED | Prop 2.1 [T] |
| 12 | Trace / mean / condition-number constraints | Trace: PROVED under psd condition, bounds otherwise. Mean: PROVED bound + inclusion, exact = trust region. Condition number: SDP, OPEN closed form | Prop 2.2 |
| 13 | Operator-ball robustness = $\Sigma+\rho I$ (X17 form) | PROVED | Prop 2.2(i) [T] |
| 14 | Robust score-MSE proxy; orthogonal $\lambda_{\max}=\max D$; non-orthogonal bounds | PROVED | Cor 2.3 [T] |
| 15 | Scale invariance in $A$ and in $(\Sigma,\rho)$, $D$ | PROVED | Prop 2.4 [T] |
| 16 | Convexity in bits (continuous, fixed $A$) | PROVED | Prop 2.5(a) |
| 17 | Integer robust allocation, general $A$ | OPEN (non-separable) | Prop 2.5(b) |
| 18 | Convexity in $A$ | FALSE | Prop 2.5(c) [T] |
| 19 | Threshold sweep + constrained greedy exact (orthogonal $A$) | PROVED | Prop 2.6 [T] |
| 20 | Generalisation vs sample size / effective rank | PROVED under bounded $\|q\|^2$ (matrix Bernstein, cited). Nuclear certificate loose by ≤ $d$. Relative error unbounded for ill-conditioned $\Sigma_q$ (counterexample) | Prop 2.7 [T] |
| 21 | Covariance drift | PROVED: the robust objective upper-bounds the test risk of every code if $\rho\ge\|\Sigma_{test}-\Sigma_{cal}\|_*$. Not iff: for all $C\succeq0$ simultaneously the exact condition is $\rho\ge\operatorname{tr}(\Sigma_{test}-\Sigma_{cal})_+$ (take $C$ = projector on the positive part; review 13/12). $\rho$ is not identifiable from $Q_{cal}$, so it is measured | Prop 2.7(i); TH01 `pred_full_cal_ratio` (K2) |
| 22 | Pair lemma $e^{-m^2/2v}$ | PROVED under sub-Gaussianity. THEOREM for the dithered code (no overload). MODEL for the deterministic code | Lemma 3.1 [T]; TH02/TH03 |
| 23 | Heavy tails | FALSE (t3 ×9.2, Laplace ×6800) | §3.6 [T] |
| 24 | Tiny margins / ties | Bound vacuous (→ 1) | §3.6 |
| 25 | Top-K union bound, set change, truncation with tail term | PROVED (no independence) | Thm 3.2 |
| 26 | Correlated errors: corrected $v_{ij}$; shared query-side error | PROVED (formula); repository queries float32 ⇒ round-off only | Lemma 3.3 [T] |
| 27 | Sharper alternatives | Split bound PROVED (better only near threshold). Conditional union PROVED under independent Gaussian errors. Gaussian $\Phi(-m/\sqrt v)$: prediction only; a Berry–Esseen error is additive and useless in the tail | Prop 3.4–3.5 [T] |
| 28 | MSRQ gradient = reweighted second moment; IRLS step = water-filling on $\Sigma_w$ | PROVED (fixed $A$, diagonal model, fixed pairs) | Prop 4.2 [T] |
| 29 | KKT ⇔ reweighted water-filling fixed point; global in convex regime | PROVED (continuous relaxation) | Prop 4.2 |
| 30 | IRLS monotone / convergent | PROVED in concave regime ($x\le\sqrt3$); FALSE in general (2-cycle, 12–24× loss) | Prop 4.3–4.4 [T] |
| 31 | Greedy exact on $L$ | FALSE | §4.4 [T] |
| 32 | Greedy exact, separable convex decreasing tables | PROVED | Thm 5.1 [T] |
| 33 | Non-convex tables | Greedy FALSE; DP PROVED | Rem 5.2 [T] |
| 34 | Singular $\Sigma_q$ | Prop 2.1 holds. Joint basis needs $\Sigma_q^{-1/2}$ (eigenvalue floor in `psd_sqrt`), and $G=I$ fails in the floored directions. Relative generalisation unbounded | Prop 2.7(iv) |
| 35 | Metadata / transform cost in BPE | Accounting rule, not a theorem: see below | — |

**Metadata accounting (item 35).** Bits per item:

| Item | Bits per item | Note |
|---|---|---|
| Query map $A^{-\top}$ (needed at search) | $32d^2/n$ | |
| $A$ as well (needed to add items) | another $32d^2/n$ | |
| Clip table, mean $\mu$ | $32d/n$ each | |
| Dither seed | $64/n$ | |
| Per-vector float (iso norm, factors) | 32 | not amortised |

Example, dbp ($d=1536$, $n=300$k): 252 bits/item for one matrix, 503 for both. This matches the +504 of R4 S2. Break-even is
at the $n$ where $32d^2/n$ drops below the per-item gain. Every table must carry `bits_total` with and without amortised
matrices (PIPELINE_R5 §2.3).

**Global assumptions.** Each result above says which of these it uses.
- **A1.** Query independent of the item index (Thm 1.1); fails for selected items.
- **A2.** Finite second moments.
- **A3.** Per-coordinate quantiser in code coordinates (Encoder; the isotropic per-vector scaling is not covered by the diagonal model).
- **A4.** Diagonal $M$ (water-filling proxy).
- **A5.** Gaussian coordinates with $\kappa=1$ (the $\delta$ table).
- **A-SG.** Sub-Gaussian pair errors with proxy $v_{\rm full}$, deterministic code.
- **A7.** Independence across items (Prop 3.5 only).
- **A8.** Stationary $\Sigma_q$ from cal to test (Prop 2.7(i) covers sampling, not drift).
- **A9.** No tie at rank $K$.

---

## 7. Family TH (real-data assumption checks) and gate

Code: `experiments/vector_search/sa_runs/dirs_th.py`. Run with
`python -m experiments.vector_search.sa_runs.directions --data <ds> --dir TH0x --seed s`.

| id | What | Theory item |
|---|---|---|
| TH01 | Full vs diagonal $M$, bias share, identity check, $Q_{cal}\to Q_{test}$ transfer, selected-item error ratio and shift, clip exceedance top-10 vs random (joint_qaware, rand, iso_identity; $B=2,3$) | 1–9, 21 |
| TH02 | Boundary-pair errors $\xi$ standardised by $v_{\rm full}$, $v_{\rm model}$ and $v_{\rm emp}$ (oracle): mean shift, excess kurtosis, tail quantiles, $P(z\le-3)$ vs Gauss / Chernoff | 22, 23 |
| TH03 | Pair-Chernoff / Gaussian / split / conditional-union bounds vs measured top-10 loss per query (truncated L=300 + tail term); inversion-rate calibration by $x=m/\sqrt v$ (violations of $e^{-x_{lo}^2/2}$ at 99%) | 22, 25, 27 |
| TH04 | Deterministic vs per-item and shared subtractive dither on joint_qaware: moments, overload, independence, bound validity, recall with paired CI at equal bits | 8–10, 22 |
| TH05 | Ablations with existing builders: joint_qaware vs no block rotation / pca_qaware / rand (paired CI) | W2-04 part |

"No margin term", "no robust term" and "$M$ exact vs diagonal in the allocation" need the MS/DR builders. TH05 writes
`skipped` rows for them.

The pre-registered gate `gate_th` (K1–K6) is defined in the module docstring before any real-data run. The synthetic smoke
fails K1, K3, K4, K5 and K6 and passes K2. This is expected from §1.6 and is not a real-data verdict.
