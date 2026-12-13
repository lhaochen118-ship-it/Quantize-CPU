"""Family TH (round 5, W1-05 THEORY-PROOF diagnostics + the measurable part of W2-04 THEORY-ABLATION).

Real-data checks of the ASSUMPTIONS behind research_plan/THEORY_R5.md (the proofs themselves are checked numerically in
qvs/tests/test_theory_r5.py). Nothing here is a new method: every arm reuses an existing builder (C.enc / joint_basis +
Encoder); the dithered arms only replace the scalar quantiser by its subtractive-dither version (THEORY_R5 Prop 1.4).

Directions
  TH01  error second moments: full M_e vs diagonal model, bias share, Thm 1.1 identity (algebraic check), predicted vs
        measured score-MSE (Q_cal -> Q_test transfer), and q-e independence on SELECTED items (top-10 / ranks 11-100).
  TH02  distribution of boundary-pair score errors xi = eta_i - eta_j (i in true top-10, j in ranks 11..100),
        standardised by sqrt(v(q)) for three variance models: mean shift, excess kurtosis, tail quantiles vs Gauss.
  TH03  tightness of the pair bound exp(-m^2/2v), the Gaussian pair sum, the split bound and the Gaussian conditional
        union bound vs the measured top-10 loss per query; calibration table of inversion rates by x = m / sqrt(v).
  TH04  deterministic vs subtractive dither (per item / shared): moments, independence, pair-bound validity, recall
        (paired bootstrap CI, equal bits_total).
  TH05  ablations that reuse existing builders: no joint transform (pca_qaware), no block rotation (joint basis without
        the random rotation inside equal-bit blocks), no transform/allocation (rand). The 'no margin term' / 'no robust
        term' ablations need the MSRQ / DRQP builders: they are NOT run here (rows with skipped=...), see PIPELINE_R5.

Conventions
* Methods joint_qaware (deterministic, kappa = 1), rand (Haar rotation, uniform bits), iso_identity (RaBitQ-like,
  per-vector norm: +32 bits per item); B in {2, 3}. Code coordinates y = (x - mu) A^T (block rotations included in A =
  enc.T), error e = y_hat - y, mapped query q' = A^-T q, score error eta = q'^T e (the q^T mu part is exact).
* 'Random items': a fixed random subset (seed 1) of NR = min(n, 50000, 3e7/d) items; 'test queries': Q_test[:1000] (the
  analysis queries C.ex, exact top-300). Q_cal moments (C.Sq) give the out-of-sample predictions; Q_test moments only
  the algebraic identity check.
* Variance models for a pair (independent items, same error law): v_full(q) = 2 q'^T Cov_e q' (empirical covariance of
  the random items: the bias cancels in a difference), v_model(q) = 2 sum_k q'_k^2 s_k delta(b_k) (the repository's
  Gaussian-table diagonal model; not defined for iso codes), v_emp(q) = 2 Var_j(eta_j, true top-300 of q) (uses the
  test errors of the same query: an oracle-variance diagnostic, labelled oracle=1).
* Nothing is selected on Q_test: TH rows are diagnostics; TH04/TH05 recall contrasts are paired bootstrap over test
  queries at equal bits_total (no knob chosen).

Pre-registered gate (gate_th; written BEFORE any run). A 'cell' = (data, seed, B) for joint_qaware unless stated.
  K1 diagonal model usable (Thm 1.1 -> the diagonal water-filling proxy): TH01 |offdiag_score_share| <= 0.10,
     median_q |q'^T (M - diag M) q'| / q'^T M q' <= 0.10 (offdiag_query_share_absmed; needed because in the joint basis
     A^-T Sq A^-1 = I, so the Q_cal-averaged share is 0 by construction) and 2/3 <= pred_model_ratio <= 3/2.
  K2 Q_cal -> Q_test transfer of the second-moment prediction: TH01 0.8 <= pred_full_cal_ratio <= 1.25.
  K3 q-e independence on selected items (needed to use v(q) from random items at the boundary): TH01
     2/3 <= mse_top10_ratio <= 3/2 and |sel_shift_top10| <= 0.25.
  K4 sub-Gaussian pair model for the deterministic code (Lemma 3.1 used as a model): TH03 vkind=full has no
     calibration bin whose inversion rate exceeds exp(-x_lo^2/2) beyond binomial noise (chern_bin_violations == 0).
  K5 bound/prediction usefulness (mirrors G1-MA): TH03 vkind=full: Spearman(cond_union, measured loss) >= 0.5 and
     median over queries with loss > 0 of cond_union / loss <= 10.
  K6 dither makes the lemma's assumptions hold (Prop 1.4): TH04 arm dither_item: |sel_shift_top10| <= 0.10,
     0.8 <= mse_top10_ratio <= 1.25 and chern_bin_violations == 0.
  A claim is evaluable if >= 1 cell exists; it passes if >= 80% of its cells pass. gate passed = every evaluable claim
  passes; gate evaluable = K1, K3 and K4 are all evaluable AND the row set is complete (added at review, before any
  real-data run): for every data set (data, n) given (default: present in the rows) and seed, each of TH01-TH05 must
  have its cost row (written last) and every expected row (TH01: METHODS x BS; TH02/TH03: METHODS x BS x vkind, 'model'
  only for non-isotropic codes; TH04: 3 arms x BS + 2 contrasts x BS; TH05: 4 methods x BS + 3 contrasts x BS), and
  every contrast must have equal bits_total. Otherwise evaluable = passed = False, missing keys in details['missing']. Failing K1/K3/K4 means: keep the theorems, but state on
  real data only the claims for the dithered code (or with the measured full M_e), never 'the diagonal model is exact'.
"""
import time
import numpy as np
from scipy.special import ndtr
from scipy.stats import kurtosis, spearmanr
from .directions import D
from qvs.core import Encoder, allocate_bits, quantize_codes
from qvs.methods import joint_basis
from qvs.sa import topk, recall_rows

F32, F64 = np.float32, np.float64
BS = (2, 3)
METHODS = ("joint_qaware", "rand", "iso_identity")
K = 10
EDGES = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, np.inf)      # calibration bins of x = m / sqrt(v)
Z99 = 2.576


# ---------------------------------------------------------------- helpers
def nrand(C):
    return int(min(C.n, 50_000, max(5_000, int(3e7 / C.d))))


def rsample(C, m, seed=1):
    return np.sort(np.random.default_rng(seed).choice(C.n, m, replace=False))


def bits_total(enc):
    return float(np.sum(enc.bits) + (32 if enc.isotropic else 0))


def enc_of(C, method, B):
    """Existing builders only. joint_norot = joint_qaware's basis and bits without the block rotation (TH05)."""
    if method == "joint_norot":
        W, _ = joint_basis(C.Sx, C.Sq)
        s = np.diag(W @ C.Sx @ W.T); Wi = np.linalg.inv(W); a = np.diag(Wi.T @ C.Sq @ Wi)
        bits = allocate_bits(a * s, int(round(B * C.d)), C.deltas, 8)
        return Encoder(W, bits, C.mu, W @ C.Sx @ W.T, C.alphas, block_rotate=False)
    return C.enc(method, B)


def dither_decode(enc, X, kind, seed, chunk=None):
    """Subtractive dither on the encoder's own grid (clip range enc.scale, 2^b levels): y_hat = Q(y + u) - u.
    kind 'item': u ~ U(-D/2, D/2) i.i.d. per item and coordinate (regenerated from (seed, chunk) at decode: 0 stored bits,
    but q'^T u costs d extra flops per item at query time); kind 'shared': one u per coordinate for all items (q'^T u
    is a per-query constant, ranking-free). Zero-bit coordinates decode to 0. Returns (Y_hat, overload fraction)."""
    n, d = X.shape; bits = np.asarray(enc.bits); sc = np.asarray(enc.scale, F64)
    chunk = chunk or min(131072, max(4096, int(2e7 / d)))          # ~160 MB float64 per temporary (d=1536: 13k rows)
    act = bits > 0; step = np.where(act, 2.0 * sc / np.where(act, 1 << bits, 1), 0.0)
    Yh = np.empty((n, d), F32); over = 0; tot = 0
    ush = (np.random.default_rng([seed, 999]).random(d) - 0.5) * step
    for s in range(0, n, chunk):
        Y = enc.transform(X[s:s + chunk]).astype(F64)
        U = ush[None, :] if kind == "shared" else (np.random.default_rng([seed, s]).random(Y.shape) - 0.5) * step
        Z = Y + U
        _, Q = quantize_codes(Z.astype(F32), bits, sc)
        Yh[s:s + chunk] = (Q - np.where(act, U, 0.0)).astype(F32)
        over += int((np.abs(Z[:, act]) > sc[act]).sum()); tot += int(act.sum() * len(Y))
    return Yh, over / max(tot, 1)


def errs_rows(C, enc, idx, Yh_full=None):
    """e = y_hat - y (float64) of items idx; y_hat from the deterministic encoder or from a precomputed full decode."""
    X = C.X[idx]; Y = enc.transform(X).astype(F64)
    Yh = enc.encode(X) if Yh_full is None else Yh_full[idx]
    return np.asarray(Yh, F64) - Y


def top_errors(C, enc, Q, I, Yh_full=None):
    """eta[q, r] = q'^T e_{I[q, r]} for each query's listed items. Errors are computed once per UNIQUE item (lists of
    different queries overlap a lot), stored float32, and gathered per query chunk (float64 dot products)."""
    m, L = I.shape; d = C.d
    u, inv = np.unique(I, return_inverse=True); inv = inv.reshape(I.shape)
    Eu = np.empty((len(u), d), F32)
    for a in range(0, len(u), 32768):
        Eu[a:a + 32768] = errs_rows(C, enc, u[a:a + 32768], Yh_full)
    Qm = enc.qmap(Q).astype(F64); out = np.empty((m, L), F64); qc = max(1, int(2e7 / (L * d)))
    for a in range(0, m, qc):
        out[a:a + qc] = np.einsum("md,mld->ml", Qm[a:a + qc], Eu[inv[a:a + qc]].astype(F64), optimize=True)
    return out


def moments(E):
    n = len(E); b = E.mean(0); M = E.T @ E / n
    return M, b, M - np.outer(b, b)


def qmetric(enc, S):
    Ai = np.asarray(enc.Ainv, F64); G = Ai.T @ np.asarray(S, F64) @ Ai
    return (G + G.T) / 2


def model_D(C, enc):
    """Repository diagonal model D_k = s_k delta(b_k) (kappa = 1, Gaussian table); None for isotropic codes."""
    if enc.isotropic:
        return None
    T = np.asarray(enc.T, F64); s = ((T @ C.Sx) * T).sum(1)
    return s * np.asarray(C.deltas)[enc.bits]


def mse_meas(Qm, E, chunk=8192):
    tot = 0.0
    for a in range(0, len(E), chunk):
        tot += float(((Qm @ E[a:a + chunk].T) ** 2).sum())
    return tot / (len(Qm) * len(E))


def inblock_share(M, bits):
    """Share of the off-diagonal Frobenius energy of M that lies inside equal-bit blocks."""
    off = M - np.diag(np.diag(M)); same = bits[:, None] == bits[None, :]
    tot = float((off ** 2).sum())
    return float((off[same] ** 2).sum()) / tot if tot > 0 else 0.0


def zstats(z):
    z = z[np.isfinite(z)]; q = np.quantile(z, [0.001, 0.01, 0.5, 0.99, 0.999])
    p3 = float(np.mean(z <= -3))
    return dict(z_mean=float(z.mean()), z_sd=float(z.std()), z_exkurt=float(kurtosis(z)), z_q001=float(q[0]),
                z_q01=float(q[1]), z_med=float(q[2]), z_q99=float(q[3]), z_q999=float(q[4]), p_z_le_m3=p3,
                p_z_le_m3_over_gauss=p3 / float(ndtr(-3.0)), p_z_le_m3_over_chernoff=p3 / float(np.exp(-4.5)),
                n_pairs=int(z.size))


def vkinds(C, enc, Qm, Cov, eta_top):
    """Per-query pair variances {full, model, emp} (see module docstring)."""
    out = dict(full=2 * ((Qm @ Cov) * Qm).sum(1))
    Dm = model_D(C, enc)
    if Dm is not None:
        out["model"] = 2 * (Qm ** 2) @ Dm
    out["emp"] = 2 * eta_top.var(1)
    return {k: np.maximum(v, 1e-300) for k, v in out.items()}


def calib_bins(x, inv):
    """Inversion rate per bin of x = m / sqrt(v) vs exp(-x^2/2) (evaluated at the bin's lower edge: a valid upper bound
    for the whole bin) and the mean Gaussian Phi(-x). Violation: rate - 2.576 SE > exp(-x_lo^2/2)."""
    out = []; viol = 0
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = (x >= lo) & (x < hi); n = int(s.sum())
        if n == 0:
            out.append([lo, 0, None, None, None]); continue
        r = float(inv[s].mean()); ch = float(np.exp(-lo * lo / 2)); ga = float(ndtr(-x[s]).mean())
        se = np.sqrt(max(r * (1 - r), 1.0 / n) / n)
        viol += int(r - Z99 * se > ch)
        out.append([lo, n, round(r, 6), round(ch, 6), round(ga, 6)])
    return out, viol


def bounds_per_query(Vex, eta, v, n_items, k=K, ugrid=16, nodes=32):
    """Per query (rows of Vex: exact top-L scores desc; eta: score errors of the same items; v: pair variance):
    measured loss, pair-union (Chernoff / Gaussian, capped per top item), split and Gaussian conditional-union bounds,
    each truncated at rank L plus an explicit tail term for the n - L unseen items (margin >= s_i - s_L)."""
    m_q, L = Vex.shape; s = Vex.astype(F64)
    M = s[:, :k, None] - s[:, None, k:]                                   # (m, k, L-k) margins >= 0
    Mt = s[:, :k] - s[:, L - 1:L]                                         # tail margins (m, k)
    ntail = max(n_items - L, 0)
    vv = v[:, None, None]; v1 = v[:, None] / 2                            # per-item proxy v/2
    ch = np.exp(-M * M / (2 * vv)); ga = ndtr(-M / np.sqrt(vv))
    cht = ntail * np.exp(-Mt * Mt / (2 * v[:, None])); gat = ntail * ndtr(-Mt / np.sqrt(v[:, None]))
    pair_ch = np.minimum(1, ch.sum(2) + cht).sum(1); pair_ch_tr = np.minimum(1, ch.sum(2)).sum(1)
    pair_ga = np.minimum(1, ga.sum(2) + gat).sum(1)
    best = np.ones((m_q, k))                                              # split bound, u on a grid in [0, min margin]
    for f in np.linspace(0, 1, ugrid):
        u = f * M.min(2)
        val = np.exp(-u * u / (2 * v1)) + np.exp(-(M - u[:, :, None]) ** 2 / (2 * v1[:, :, None])).sum(2) \
            + ntail * np.exp(-np.maximum(Mt - u, 0) ** 2 / (2 * v1))
        best = np.minimum(best, val)
    split = best.sum(1)
    z, w = np.polynomial.hermite_e.hermegauss(nodes); w = w / w.sum(); sd = np.sqrt(v1)        # (m, 1)
    cond = np.zeros(m_q)
    for zz, ww in zip(z, w):
        t = ndtr(-(M + sd[:, :, None] * zz) / sd[:, :, None]).sum(2) + ntail * ndtr(-(Mt + sd * zz) / sd)
        cond += ww * np.minimum(1, t).sum(1)
    inv = (M + eta[:, :k, None] - eta[:, None, k:]) <= 0                 # measured pair inversions (i above j truly)
    x = M / np.sqrt(vv)
    return dict(pair_chern=pair_ch, pair_chern_trunc=pair_ch_tr, pair_gauss=pair_ga, split=split, cond_union=cond,
                inv=inv, x=x)


def summarise_bounds(lost, bd):
    out = dict(lost_mean=float(lost.mean()), frac_q_changed=float(np.mean(lost > 0)))
    pos = lost > 0
    for k in ("pair_chern", "pair_chern_trunc", "pair_gauss", "split", "cond_union"):
        b = bd[k]
        out[f"{k}_mean"] = float(b.mean())
        out[f"{k}_ratio_means"] = float(b.mean() / max(lost.mean(), 1e-12))
        out[f"{k}_median_ratio_pos"] = float(np.median(b[pos] / lost[pos])) if pos.any() else None
        sp = spearmanr(b, lost).correlation if np.std(lost) > 0 and np.std(b) > 0 else None
        out[f"{k}_spearman"] = None if sp is None or not np.isfinite(sp) else float(sp)
        out[f"{k}_frac_q_below_loss"] = float(np.mean(b < lost - 1e-12))
    bins, viol = calib_bins(bd["x"].ravel(), bd["inv"].ravel())
    out.update(pair_inv_rate=float(bd["inv"].mean()), calib_bins=bins, chern_bin_violations=int(viol))
    return out


def actual_lost(C, enc, Yh, Qa):
    I, _ = topk(enc.qmap(Qa), Yh, K, Qa @ enc.muf)
    return K - recall_rows(I, C.ex[0][:, :K], K).astype(F64)


def cost_row(C, t0):
    C.row(summary="cost", minutes=float((time.time() - t0) / 60))


# ---------------------------------------------------------------- shared measurement blocks
def second_moment_block(C, enc, R, Qa, Iex, Yh_full=None):
    """TH01 metrics for one code (also reused by TH04 / TH05)."""
    E = errs_rows(C, enc, R, Yh_full); M, b, Cov = moments(E)
    Qm = enc.qmap(Qa).astype(F64)
    meas = mse_meas(Qm, E)
    St = Qa.astype(F64).T @ Qa.astype(F64) / len(Qa)
    Gt, Gc = qmetric(enc, St), qmetric(enc, C.Sq)
    ident = float((Gt * M).sum()); full = float((Gc * M).sum()); diag = float(np.diag(Gc) @ np.diag(M))
    var = float((Gc * Cov).sum()); var_t = float((Gt * Cov).sum())
    Dm = model_D(C, enc); model = None if Dm is None else float(np.diag(Gc) @ Dm)
    eta = top_errors(C, enc, Qa, Iex[:, :100], Yh_full)
    rnd_mean = Qm @ b                                                      # E_random-item eta for each query
    S = C.ex[1][:, :100].astype(F64); Sc = S - S.mean(1, keepdims=True); Ec = eta - eta.mean(1, keepdims=True)
    cse = (Sc * Ec).sum(1) / np.sqrt((Sc ** 2).sum(1) * (Ec ** 2).sum(1) + 1e-300)
    act = enc.bits > 0
    sc = np.asarray(enc.scale, F64)
    if enc.isotropic:
        clipf = lambda Yr: float(np.mean(np.abs(Yr / np.maximum(np.linalg.norm(Yr, axis=1, keepdims=True), 1e-30))[:, act] > sc[act]))
    else:
        clipf = lambda Yr: float(np.mean(np.abs(Yr[:, act]) > sc[act])) if act.any() else 0.0
    top = np.unique(Iex[:, :K]); top = top[np.random.default_rng(3).permutation(len(top))[:20000]]
    clip_top, clip_rand = clipf(enc.transform(C.X[np.sort(top)]).astype(F64)), clipf(enc.transform(C.X[R[:20000]]).astype(F64))
    Moff = M - np.diag(np.diag(M)); offq = ((Qm @ Moff) * Qm).sum(1) / np.maximum(((Qm @ M) * Qm).sum(1), 1e-300)
    return dict(
        bits_total=bits_total(enc), n_rand_items=int(len(R)), n_queries=int(len(Qa)), mse_meas=meas,
        identity_relerr=abs(meas - ident) / max(meas, 1e-300),
        pred_full_cal_ratio=full / meas, pred_diag_emp_ratio=diag / meas,
        pred_model_ratio=None if model is None else model / meas,
        bias_share=1 - var / full if full > 0 else None,
        offdiag_score_share=(full - diag) / full if full > 0 else None,
        offdiag_query_share_med=float(np.median(offq)), offdiag_query_share_absmed=float(np.median(np.abs(offq))),
        offdiag_fro_share=float(((M - np.diag(np.diag(M))) ** 2).sum() / max((M ** 2).sum(), 1e-300)),
        offdiag_inblock_share=inblock_share(M, np.asarray(enc.bits)),
        mse_top10_ratio=float((eta[:, :K] ** 2).mean() / meas), mse_r11_100_ratio=float((eta[:, K:] ** 2).mean() / meas),
        sel_shift_top10=float(np.mean(eta[:, :K].mean(1) - rnd_mean) / np.sqrt(max(var_t, 1e-300))),
        sel_shift_r11_100=float(np.mean(eta[:, K:].mean(1) - rnd_mean) / np.sqrt(max(var_t, 1e-300))),
        sel_var_ratio_top100=float(np.mean(eta.var(1)) / max(var_t, 1e-300)),
        corr_s_e_top100=float(np.mean(cse)), clip_frac_top10_items=clip_top, clip_frac_rand_items=clip_rand,
        corr_e_y_weighted=float(corr_ey(C, enc, R, E, Gc)), zero_bit_coords=int((~act).sum()),
        model_applicable=Dm is not None), (Qm, Cov)


def corr_ey(C, enc, R, E, Gc):
    """sum_k w_k |corr(e_k, y_k)| with w_k = G_kk M_kk / sum (coordinates weighted by their score-MSE contribution)."""
    Y = enc.transform(C.X[R]).astype(F64)
    Yc, Ec = Y - Y.mean(0), E - E.mean(0)
    c = (Yc * Ec).sum(0) / np.sqrt((Yc ** 2).sum(0) * (Ec ** 2).sum(0) + 1e-300)
    w = np.diag(Gc) * (E ** 2).mean(0); w = w / max(w.sum(), 1e-300)
    return float(w @ np.abs(c))


def paired_ci(a, b, rng, nb=2000):
    d = np.asarray(a, F64) - np.asarray(b, F64); bs = d[rng.integers(0, len(d), (nb, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def contrast(C, B, name, a, b, rng):
    """a, b = (metrics, per-test-query r10 in [0,1], bits_total); same schema as dirs_w.contrast_rows."""
    eq = abs(a[2] - b[2]) < 1e-9
    md, lo, hi = paired_ci(a[1], b[1], rng)
    C.row(B=B, contrast=name, bits_total_a=a[2], bits_total_b=b[2], bits_equal=bool(eq), r10_a=a[0]["r10"], r10_b=b[0]["r10"],
          r10_ratio_a_over_b=float(a[0]["r10"] / max(b[0]["r10"], 1e-12)), mean_delta=md, ci_lo=lo, ci_hi=hi,
          significant=bool(lo > 0 or hi < 0), verdict="a>b" if lo > 0 else ("a<b" if hi < 0 else "tie"))
    assert eq, (name, a[2], b[2])                       # row written first (experiences_code: rows before asserts)


def arm_eval(C, enc, Yh, name):
    m, _ = C.eval_enc(enc, Yh=Yh, name=name)
    return m, C.arrs[f"{name}_rt"].astype(F64) / 10.0


# ---------------------------------------------------------------- directions
@D("TH01", "theory check: full vs diagonal error second moment, bias share, score-MSE identity, Q_cal->Q_test transfer, q-e independence on selected items")
def th01(C):
    t0 = time.time(); R = rsample(C, nrand(C)); Qa = C.Qt[:C.nana]; Iex = C.ex[0]
    for meth in METHODS:
        for B in BS:
            enc = enc_of(C, meth, B)
            r, _ = second_moment_block(C, enc, R, Qa, Iex)
            C.row(method=meth, B=B, quantiser="det", **r)
    cost_row(C, t0)


@D("TH02", "theory check: boundary-pair score-error distribution standardised by v(q) (full / model / oracle-emp): mean shift, kurtosis, tails vs Gauss")
def th02(C):
    t0 = time.time(); R = rsample(C, nrand(C)); Qa = C.Qt[:C.nana]; Iex = C.ex[0]
    for meth in METHODS:
        for B in BS:
            enc = enc_of(C, meth, B)
            _, _, Cov = moments(errs_rows(C, enc, R))
            Qm = enc.qmap(Qa).astype(F64)
            eta = top_errors(C, enc, Qa, Iex[:, :100])
            xi = (eta[:, :K, None] - eta[:, None, K:]).reshape(len(Qa), -1)     # inversion iff xi <= -margin
            V = vkinds(C, enc, Qm, Cov, eta)
            ez = (eta - eta.mean(1, keepdims=True)) / np.sqrt(np.maximum(eta.var(1, keepdims=True), 1e-300))
            for vk, v in V.items():
                C.row(method=meth, B=B, quantiser="det", vkind=vk, oracle=int(vk == "emp"), bits_total=bits_total(enc),
                      **zstats((xi / np.sqrt(v)[:, None]).ravel()),
                      eta_exkurt_within_query=float(kurtosis(ez.ravel())),
                      v_ratio_median_to_emp=float(np.median(v / V["emp"])),
                      spearman_v_vs_emp=float(spearmanr(v, V["emp"]).correlation) if vk != "emp" else None,
                      spearman_v_vs_full=float(spearmanr(v, V["full"]).correlation) if vk != "full" else None)
    cost_row(C, t0)


@D("TH03", "theory check: tightness of pair / Gaussian / split / conditional-union bounds vs measured top-10 loss per query; inversion-rate calibration by m/sqrt(v)")
def th03(C):
    t0 = time.time(); R = rsample(C, nrand(C)); Qa = C.Qt[:C.nana]; Iex, Vex = C.ex
    for meth in METHODS:
        for B in BS:
            enc = enc_of(C, meth, B)
            _, _, Cov = moments(errs_rows(C, enc, R))
            Qm = enc.qmap(Qa).astype(F64)
            eta = top_errors(C, enc, Qa, Iex)                                     # exact top-300
            Yh = enc.encode(C.X); lost = actual_lost(C, enc, Yh, Qa); del Yh
            for vk, v in vkinds(C, enc, Qm, Cov, eta).items():
                bd = bounds_per_query(Vex, eta, v, C.n)
                C.row(method=meth, B=B, quantiser="det", vkind=vk, oracle=int(vk == "emp"), bits_total=bits_total(enc),
                      L=int(Vex.shape[1]), **summarise_bounds(lost, bd))
    cost_row(C, t0)


@D("TH04", "theory ablation: deterministic vs subtractive dither (per item / shared) on joint_qaware: moments, independence, pair-bound validity, recall (paired CI, equal bits)")
def th04(C):
    t0 = time.time(); R = rsample(C, nrand(C)); Qa = C.Qt[:C.nana]; Iex, Vex = C.ex; rng = np.random.default_rng(C.seed)
    for B in BS:
        enc = enc_of(C, "joint_qaware", B); arms = {}
        for arm in ("det", "dither_item", "dither_shared"):
            if arm == "det":
                Yh = enc.encode(C.X); over = float(np.mean(np.abs(enc.transform(C.X[R]))[:, enc.bits > 0] > enc.scale[enc.bits > 0]))
            else:
                Yh, over = dither_decode(enc, C.X, arm.split("_")[1], seed=1000 + C.seed)
            r, (Qm, Cov) = second_moment_block(C, enc, R, Qa, Iex, Yh_full=Yh)
            eta = top_errors(C, enc, Qa, Iex, Yh_full=Yh)
            v = 2 * ((Qm @ Cov) * Qm).sum(1)
            bd = bounds_per_query(Vex, eta, np.maximum(v, 1e-300), C.n)
            sb = summarise_bounds(actual_lost(C, enc, Yh, Qa), bd)
            xi = (eta[:, :K, None] - eta[:, None, K:100]).reshape(len(Qa), -1)
            zs = zstats((xi / np.sqrt(np.maximum(v, 1e-300))[:, None]).ravel())
            m, rt = arm_eval(C, enc, Yh, f"{arm}_B{B}"); arms[arm] = (m, rt, r["bits_total"])
            keep = ("lost_mean", "pair_chern_ratio_means", "cond_union_ratio_means", "cond_union_spearman",
                    "cond_union_median_ratio_pos", "chern_bin_violations", "pair_inv_rate", "calib_bins")
            C.row(method="joint_qaware", B=B, quantiser=arm, overload_frac=over, extra_query_flops_per_item=C.d if arm == "dither_item" else 0,
                  dither_seed_bits=64 if arm != "det" else 0, **r, **{k: sb[k] for k in keep},
                  z_exkurt=zs["z_exkurt"], z_mean=zs["z_mean"], p_z_le_m3_over_chernoff=zs["p_z_le_m3_over_chernoff"], **m)
            del Yh
        for arm in ("dither_item", "dither_shared"):
            contrast(C, B, f"{arm} - det (joint_qaware)", arms[arm], arms["det"], rng)
    cost_row(C, t0)


@D("TH05", "theory ablation with existing builders: joint_qaware vs no block rotation / no joint transform (pca_qaware) / rand; MSRQ-DRQP term ablations deferred")
def th05(C):
    t0 = time.time(); R = rsample(C, nrand(C)); Qa = C.Qt[:C.nana]; Iex = C.ex[0]; rng = np.random.default_rng(C.seed)
    for B in BS:
        arms = {}
        for meth in ("joint_qaware", "joint_norot", "pca_qaware", "rand"):
            enc = enc_of(C, meth, B); Yh = enc.encode(C.X)
            r, _ = second_moment_block(C, enc, R, Qa, Iex, Yh_full=Yh)
            m, rt = arm_eval(C, enc, Yh, f"{meth}_B{B}"); arms[meth] = (m, rt, r["bits_total"]); del Yh
            keep = ("bits_total", "mse_meas", "pred_model_ratio", "offdiag_score_share", "offdiag_query_share_absmed", "offdiag_inblock_share",
                    "bias_share", "mse_top10_ratio", "sel_shift_top10", "clip_frac_top10_items", "zero_bit_coords")
            C.row(method=meth, B=B, quantiser="det", ablation={"joint_qaware": "full", "joint_norot": "no block rotation",
                  "pca_qaware": "no joint transform", "rand": "no transform, no allocation"}[meth], **{k: r[k] for k in keep}, **m)
        for meth in ("joint_norot", "pca_qaware", "rand"):
            contrast(C, B, f"joint_qaware - {meth}", arms["joint_qaware"], arms[meth], rng)
    for ab in ("no margin term (MSRQ -> joint_qaware)", "no robust term (DRQP rho = 0)", "M_e exact vs diagonal in the allocation"):
        C.row(ablation=ab, skipped="needs the MSRQ / DRQP builders (families MS / DR); run in W2-04 after they pass review")
    cost_row(C, t0)


# ---------------------------------------------------------------- pre-registered gate
def _did(r):
    t = str(r.get("tag") or ""); p = t.split("_")
    return p[1] if len(p) > 1 else ""


def _rng(x, lo, hi):
    return x is not None and lo <= x <= hi


TH_DIRS = ("TH01", "TH02", "TH03", "TH04", "TH05")


def expected_keys(did, Bs=BS):
    """Row keys a complete job of direction did writes (besides its cost row)."""
    vk = lambda m: ("full", "emp") if m == "iso_identity" else ("full", "model", "emp")
    if did == "TH01":
        return {("m", m, B) for m in METHODS for B in Bs}
    if did in ("TH02", "TH03"):
        return {("m", m, B, v) for m in METHODS for B in Bs for v in vk(m)}
    if did == "TH04":
        return {("q", a, B) for a in ("det", "dither_item", "dither_shared") for B in Bs} | \
               {("c", f"{a} - det (joint_qaware)", B) for a in ("dither_item", "dither_shared") for B in Bs}
    if did == "TH05":
        return {("m", m, B) for m in ("joint_qaware", "joint_norot", "pca_qaware", "rand") for B in Bs} | \
               {("c", f"joint_qaware - {m}", B) for m in ("joint_norot", "pca_qaware", "rand") for B in Bs}
    raise KeyError(did)


def row_key(did, r):
    if r.get("contrast"):
        return ("c", r["contrast"], r.get("B"))
    if did == "TH04":
        return ("q", r.get("quantiser"), r.get("B"))
    if did in ("TH02", "TH03"):
        return ("m", r.get("method"), r.get("B"), r.get("vkind"))
    return ("m", r.get("method"), r.get("B"))


def completeness(rows, datas=None, seeds=None, dirs=TH_DIRS, Bs=BS):
    """Missing / bad keys of the expected TH row set (see module docstring)."""
    ds = lambda r: (r.get("data"), r.get("n"))
    th = [r for r in rows if _did(r) in dirs]
    dsets = sorted({ds(r) for r in th}, key=str) if datas is None else [tuple(x) for x in datas]
    missing, bad = [], []
    if not dsets:
        missing.append("no TH rows")
    for dt in dsets:
        sds = sorted({r.get("seed") for r in th if ds(r) == dt}, key=str) if seeds is None else list(seeds)
        if not sds:
            missing.append(f"{dt}|no rows")
        for sd in sds:
            for did in dirs:
                R = [r for r in th if ds(r) == dt and r.get("seed") == sd and _did(r) == did]
                if not any(r.get("summary") == "cost" for r in R):
                    missing.append(f"{dt}|s{sd}|{did}|cost")
                have = {row_key(did, r) for r in R if not r.get("summary") and not r.get("skipped")}
                missing += [f"{dt}|s{sd}|{did}|{k}" for k in sorted(expected_keys(did, Bs) - have, key=str)]
                bad += [f"{dt}|s{sd}|{did}|unequal bits_total {r['contrast']} B={r.get('B')}" for r in R
                        if r.get("contrast") and abs(float(r.get("bits_total_a", np.nan)) - float(r.get("bits_total_b", np.nan))) >= 1e-9]
    return missing, bad


def gate_th(rows, datas=None, seeds=None, dirs=TH_DIRS):
    """Pre-registered gate of family TH (criteria K1-K6 in the module docstring, fixed before any run).
    rows: list of row dicts from TH01-TH05 jobs (any datasets / seeds). datas: list of (data, n) pairs that must be
    complete (default: those present); seeds: default those present per data set. Returns dict(passed, evaluable,
    complete, missing, bad, details)."""
    missing, bad = completeness(rows, datas, seeds, dirs)
    cells = {k: [] for k in ("K1", "K2", "K3", "K4", "K5", "K6")}
    for r in rows:
        did = _did(r); key = (r.get("data"), r.get("n"), r.get("seed"), r.get("B"))
        if r.get("summary") or r.get("contrast") or r.get("skipped"):
            continue
        if did == "TH01" and r.get("method") == "joint_qaware":
            off, oq, pm = r.get("offdiag_score_share"), r.get("offdiag_query_share_absmed"), r.get("pred_model_ratio")
            cells["K1"].append((key, off is not None and abs(off) <= 0.10 and oq is not None and oq <= 0.10 and _rng(pm, 2 / 3, 1.5),
                                dict(off=off, off_q=oq, pm=pm)))
            cells["K2"].append((key, _rng(r.get("pred_full_cal_ratio"), 0.8, 1.25), dict(ratio=r.get("pred_full_cal_ratio"))))
            ss = r.get("sel_shift_top10")
            cells["K3"].append((key, _rng(r.get("mse_top10_ratio"), 2 / 3, 1.5) and ss is not None and abs(ss) <= 0.25,
                                dict(ratio=r.get("mse_top10_ratio"), shift=ss)))
        if did == "TH03" and r.get("method") == "joint_qaware" and r.get("vkind") == "full":
            cells["K4"].append((key, r.get("chern_bin_violations") == 0, dict(viol=r.get("chern_bin_violations"))))
            sp, mr = r.get("cond_union_spearman"), r.get("cond_union_median_ratio_pos")
            cells["K5"].append((key, sp is not None and sp >= 0.5 and mr is not None and mr <= 10, dict(spearman=sp, med_ratio=mr)))
        if did == "TH04" and r.get("quantiser") == "dither_item":
            ss = r.get("sel_shift_top10")
            cells["K6"].append((key, ss is not None and abs(ss) <= 0.10 and _rng(r.get("mse_top10_ratio"), 0.8, 1.25)
                                and r.get("chern_bin_violations") == 0,
                                dict(shift=ss, ratio=r.get("mse_top10_ratio"), viol=r.get("chern_bin_violations"))))
    details = {}
    for k, cs in cells.items():
        n = len(cs); npass = sum(bool(p) for _, p, _ in cs)
        details[k] = dict(evaluable=n > 0, n_cells=n, n_pass=npass, frac=npass / n if n else None,
                          passed=bool(n > 0 and npass >= 0.8 * n), cells=[dict(cell=list(c), ok=bool(p), **v) for c, p, v in cs])
    complete = not missing and not bad
    evaluable = complete and all(details[k]["evaluable"] for k in ("K1", "K3", "K4"))
    passed = evaluable and all(d["passed"] for d in details.values() if d["evaluable"])
    return dict(passed=bool(passed), evaluable=bool(evaluable), complete=bool(complete), missing=missing[:200],
                n_missing=len(missing), bad=bad, details=details)
