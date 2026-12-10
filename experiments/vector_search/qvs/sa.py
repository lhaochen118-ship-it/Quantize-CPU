"""Selection-aware quantization (research_plan Part II-VII): boundary statistics, recall decomposition, recall-optimal
clipping, item-level bit allocation (BTQ-item), boundary-weighted dimension allocation (Pair-DP analogue).

All score arrays are float32, rows = queries. Exact / estimated top-K use chunked GEMM + argpartition (no faiss).
Nothing here changes the behaviour of qvs.core / qvs.methods: clip scaling multiplies Encoder.scale after build()."""
from __future__ import annotations
import numpy as np
from scipy.special import ndtr

from .core import Encoder, allocate_bits, random_orthogonal
from .methods import build, joint_basis, geomean, psd_sqrt


# ---------------------------------------------------------------- fast top-K
def topk(Qm, Y, K, off=None, qchunk=512, xchunk=1 << 18):
    """Top-K (indices, scores) of Qm @ Y.T (+ off[:, None]) sorted desc. Qm (m,d) float32, Y (n,d) float32 (memmap ok)."""
    m, n = Qm.shape[0], Y.shape[0]
    I = np.empty((m, K), np.int64); V = np.empty((m, K), np.float32)
    for s in range(0, m, qchunk):
        q = np.ascontiguousarray(Qm[s:s + qchunk], dtype=np.float32)
        bv = None; bi = None
        for t in range(0, n, xchunk):
            S = q @ np.asarray(Y[t:t + xchunk], dtype=np.float32).T
            kk = min(K, S.shape[1])
            p = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            v = np.take_along_axis(S, p, 1); p = p + t
            if bv is None: bv, bi = v, p
            else:
                bv = np.concatenate([bv, v], 1); bi = np.concatenate([bi, p], 1)
                if bv.shape[1] > K:
                    p2 = np.argpartition(-bv, K - 1, axis=1)[:, :K]
                    bv = np.take_along_axis(bv, p2, 1); bi = np.take_along_axis(bi, p2, 1)
        o = np.argsort(-bv, axis=1, kind="stable")
        I[s:s + len(q)] = np.take_along_axis(bi, o, 1); V[s:s + len(q)] = np.take_along_axis(bv, o, 1)
    if off is not None:
        V += np.asarray(off, np.float32)[:, None]
    return I, V


def recall_rows(found, gt, k):
    """Per-query |found[:, :k] ∩ gt[:, :k]| (int array)."""
    f = np.sort(found[:, :k], 1); g = np.sort(gt[:, :k], 1)
    return np.array([np.intersect1d(a, b, assume_unique=True).size for a, b in zip(f, g)], np.int32)


def gather_scores(Qm, Y, idx, off=None):
    """s[q, r] = Qm[q] . Y[idx[q, r]] (+ off[q]) for an index matrix idx (m, L)."""
    m, L = idx.shape
    out = np.empty((m, L), np.float32)
    for s in range(0, m, 256):
        ii = idx[s:s + 256]
        Z = np.asarray(Y[ii.reshape(-1)], np.float32).reshape(ii.shape[0], L, -1)
        out[s:s + 256] = np.einsum("md,mld->ml", np.asarray(Qm[s:s + 256], np.float32), Z, optimize=True)
    if off is not None:
        out += np.asarray(off, np.float32)[:, None]
    return out


# ---------------------------------------------------------------- encoders with clip scale
def scaled(enc: Encoder, kappa: float) -> Encoder:
    """Recall-optimal clipping knob (RC-Clip): multiply every clip range by kappa (kappa = 1: unchanged)."""
    if kappa != 1.0:
        enc.scale = np.asarray(enc.scale, np.float64) * float(kappa)
    return enc


def inv_floor(S, eps=1e-9):
    """Inverse of a PSD matrix through its eigen-decomposition with an eigenvalue floor eps * max (X7.4)."""
    w, V = np.linalg.eigh((S + S.T) / 2)
    w = np.maximum(w, eps * w.max())
    return (V / w) @ V.T


def build_any(method, Sx, Sq, mu, B, alphas, deltas, rng, extra=None):
    """methods.build plus: iso_geomean_ridge (eigen-floored inverse of Sx) and joint_bnd (boundary-weighted dims)."""
    d = Sx.shape[0]
    if method == "iso_geomean_ridge":
        Gh = psd_sqrt(geomean(inv_floor(Sx), Sq))
        A = random_orthogonal(d, rng) @ Gh
        return Encoder(A, np.full(d, int(B)), mu, A @ Sx @ A.T, alphas, block_rotate=False, isotropic=True)
    if method == "joint_bnd":
        W, _ = joint_basis(Sx, Sq)
        u = extra["joint_bnd_weights"](W)
        bits = allocate_bits(u, int(round(B * d)), deltas, 8)
        return Encoder(W, bits, mu, W @ Sx @ W.T, alphas, block_rotate=True, rng=rng)
    return build(method, Sx, Sq, mu, B, alphas, deltas, rng)


def boundary_dim_weights(Qc, Xs, mu, k=10, L=100, m0_frac=0.05):
    """Pair-DP analogue (V1.0 M3 / X7.1 dimension axis): for basis W, weight u_i = E_w[z_i^2] * E_bnd[y_i^2] over
    boundary pairs (true top-k vs ranks k+1..k+L) of calibration queries, w = 1/max(margin, m0)^2.
    Returns a function W -> u (so the same pairs serve any basis)."""
    I, V = topk(Qc, Xs, k + L)
    marg = V[:, :k, None] - V[:, None, k:]                    # (m, k, L)
    m0 = m0_frac * float(np.median(V[:, 0] - V[:, -1]) + 1e-12)
    w = 1.0 / np.maximum(marg, m0) ** 2
    wq = w.sum((1, 2)); wq = wq / wq.sum()                     # per-query weight
    bnd = np.unique(I[:, max(0, k - 5): k + 5].reshape(-1))     # items near the threshold

    def f(W):
        Z = np.asarray(Qc, np.float64) @ np.linalg.inv(W)       # z = W^{-T} q (row form)
        a = (wq[:, None] * Z ** 2).sum(0)
        Y = (np.asarray(Xs[bnd], np.float64) - mu) @ W.T
        s = (Y ** 2).mean(0)
        return a * s
    return f


# ---------------------------------------------------------------- boundary statistics
def boundary_sigma(S_top, E_top, nfit=200, nres=50):
    """sigma_b per query (sim1b definition): fit e = a + beta*s on the true top-nfit, residual std on the top-nres,
    divided by (1 + beta). S_top / E_top: true scores and errors of each query's exact top-nfit (sorted desc).
    Returns (sigma_tilde, beta, resid_std)."""
    s = S_top[:, :nfit].astype(np.float64); e = E_top[:, :nfit].astype(np.float64)
    sm, em = s.mean(1, keepdims=True), e.mean(1, keepdims=True)
    beta = ((s - sm) * (e - em)).sum(1) / np.maximum(((s - sm) ** 2).sum(1), 1e-30)
    res = (e - em) - beta[:, None] * (s - sm)
    rs = res[:, :nres].std(1)
    return rs / np.maximum(1.0 + beta, 1e-3), beta, rs


def union_bounds(S_top, E_top, k=10, L=100, nbins=20):
    """X7.2: per-query E[1-recall@k] bounds from pairs (true top-k i, ranks k+1..k+L j), margin m = s_i - s_j,
    d = e_j - e_i. Cantelli with bin-level (beta, var) of d, and Markov with bin-level E[d^2]; plus the observed
    number of inversions among these pairs. Truncated at rank k+L (an approximation of the full union bound)."""
    s = S_top[:, :k + L]; e = E_top[:, :k + L]
    m = (s[:, :k, None] - s[:, None, k:]).reshape(len(s), -1)
    dd = (e[:, None, k:] - e[:, :k, None]).reshape(len(s), -1)
    edges = np.quantile(m, np.linspace(0, 1, nbins + 1)); edges[-1] += 1e-9
    b = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, nbins - 1)
    cnt = np.bincount(b.ravel(), minlength=nbins).astype(np.float64)
    mu_b = np.bincount(b.ravel(), dd.ravel(), nbins) / np.maximum(cnt, 1)
    m2_b = np.bincount(b.ravel(), (dd ** 2).ravel(), nbins) / np.maximum(cnt, 1)
    var_b = np.maximum(m2_b - mu_b ** 2, 0)
    bet, var, m2 = mu_b[b], var_b[b], m2_b[b]
    cant = np.where(m > bet, var / np.maximum(var + (m - bet) ** 2, 1e-30), 1.0)
    mark = np.minimum(1.0, m2 / np.maximum(m, 1e-30) ** 2)
    inv = (dd >= m).sum(1)
    return dict(cantelli=float(np.mean(np.minimum(1, cant.sum(1) / k))), markov=float(np.mean(np.minimum(1, mark.sum(1) / k))),
                inversions_per_k=float(np.mean(inv / k)))


def decomposition(S, Sh, k, rng):
    """X2.2 on a full (m, n_sub) score block: recall@k of (i) S + iid Gaussian with the same global MSE,
    (ii) S + per-query-MSE Gaussian, (iii) S + errors permuted within each query (shape kept, coupling broken),
    (iv) actual. Also corr(s, e) globally and on each query's true top-100."""
    gt = np.argpartition(-S, k - 1, 1)[:, :k]
    E = Sh - S
    mse = float(np.mean(E.astype(np.float64) ** 2)); msq = np.mean(E.astype(np.float64) ** 2, 1, keepdims=True)

    def r(M):
        p = np.argpartition(-M, k - 1, 1)[:, :k]
        return float(recall_rows(p, gt, k).mean() / k)
    Z = rng.standard_normal(S.shape, dtype=np.float32)
    out = dict(r_gauss=r(S + np.float32(np.sqrt(mse)) * Z), r_gauss_q=r(S + np.sqrt(msq).astype(np.float32) * Z),
               r_perm=r(S + rng.permuted(E, axis=1)), r_act=r(Sh))
    sc = S - S.mean(1, keepdims=True); ec = E - E.mean(1, keepdims=True)
    out["corr_se"] = float((sc * ec).sum() / np.sqrt((sc ** 2).sum() * (ec ** 2).sum()))
    t100 = np.argpartition(-S, 99, 1)[:, :100]
    st = np.take_along_axis(S, t100, 1); et = np.take_along_axis(E, t100, 1)
    st = st - st.mean(1, keepdims=True); et = et - et.mean(1, keepdims=True)
    out["corr_se_top100"] = float(np.mean((st * et).sum(1) / np.sqrt((st ** 2).sum(1) * (et ** 2).sum(1) + 1e-30)))
    return out


def clip_fraction(enc: Encoder, Xrows):
    """Fraction of coordinates beyond the clip range for the given database rows."""
    Y = enc.transform(Xrows)
    if enc.isotropic:
        nr = np.linalg.norm(Y, axis=1, keepdims=True); nr[nr == 0] = 1; Y = Y / nr
    sc = np.asarray(enc.scale, np.float32)
    act = enc.bits > 0
    return float(np.mean(np.abs(Y[:, act]) > sc[act]))


# ---------------------------------------------------------------- item propensity (BTQ-item)
def propensities(X, Qcal, mu_q=None, Sq_c=None, tau=None, kp=100, sigma0=0.0, chunk=1 << 18):
    """Analytic selection propensity of every item under q ~ N(qbar, Sigma_q):
    m_j = qbar.x_j, r_j^2 = x_j^T Sigma_q x_j, pi_j = Phi((m_j - tau)/r_j), w_j = phi((tau-m_j)/s)/s, s^2 = r_j^2 + sigma0^2.
    tau = median over calibration queries of the kp-th largest true score."""
    qbar = Qcal.mean(0).astype(np.float64) if mu_q is None else mu_q
    Sc = np.cov(np.asarray(Qcal, np.float64).T) if Sq_c is None else Sq_c
    if tau is None:
        _, V = topk(np.asarray(Qcal[:2000], np.float32), X, kp)
        tau = float(np.median(V[:, -1]))
    n = X.shape[0]; pi = np.empty(n); w = np.empty(n)
    L = np.linalg.cholesky(Sc + 1e-6 * np.trace(Sc) / len(Sc) * np.eye(len(Sc)))
    for s in range(0, n, chunk):
        x = np.asarray(X[s:s + chunk], np.float64)
        m = x @ qbar; r2 = ((x @ L) ** 2).sum(1)
        sd = np.sqrt(r2 + sigma0 ** 2)
        z = (tau - m) / np.maximum(sd, 1e-30)
        pi[s:s + chunk] = ndtr(-z)
        w[s:s + chunk] = np.exp(-0.5 * z * z) / np.maximum(sd, 1e-30)
    return pi, w, tau


def empirical_propensity(X, Qcal, kp=100):
    I, _ = topk(np.asarray(Qcal, np.float32), X, kp)
    return np.bincount(I.ravel(), minlength=X.shape[0]).astype(np.float64)


def tier_assign(score, n, plan, rng=None):
    """plan = (lo, hi, frac): the frac*n items with the highest score get hi bits, the rest lo (ties broken randomly)."""
    lo, hi, f = plan
    jit = (rng or np.random.default_rng(0)).random(n) * 1e-12
    o = np.argsort(-(np.asarray(score, np.float64) / (np.abs(score).max() + 1e-300) + jit), kind="stable")
    bits = np.full(n, lo, np.int8); bits[o[: int(round(f * n))]] = hi
    return bits
