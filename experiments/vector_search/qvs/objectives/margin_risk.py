"""Margin risk of a scalar code (PIPELINE_R5 §2.1).

Notation. A code y = (x - mu) A^T, y_hat = y + e (qvs.core.Encoder: rows of A = enc.T, A^-1 = enc.Ainv), mapped query
q' = A^-T q (enc.qmap). The score error of item i is eta_i(q) = q'^T e_i, so for a pair (i, j) the difference of errors
is q'^T (e_i - e_j). If the errors of different items are independent with second moment M_e (in the code coordinates),
Var[q'^T (e_i - e_j)] = 2 q'^T M_e q' =: v(q); with the diagonal model M_e = diag(D_k(b_k)), v(q) = 2 sum_k q'_k^2 D_k.
v depends on the query only. For a boundary pair with exact margin m = s_i - s_j > 0 (i ranked above j):
    P(inversion) ~ Phi(-m / sqrt(v))          (Gaussian approximation)
    P(inversion) <= exp(-m^2 / (2 v))         (sub-Gaussian tail bound; exact for Gaussian errors up to the factor 1/2)
Risk of a query: R(q) = sum_{pairs} w(m) Phi(-m / sqrt(v(q))), gradient g_q = dR/dv = sum w phi(z) z / (2 v), z = m/sqrt(v).
With v(q) = 2 tr(q q^T C), C = A^-1 M_e A^-T, the linearisation of E_q R(q) in C is tr(Sigma_w C) * const with
Sigma_w = sum_q g_q q q^T / sum_q g_q: one IRLS step = the score-MSE problem with Sq replaced by Sigma_w (qvs.msrq).

Assumptions (stated so that callers do not rely on hidden ones, rule A3):
* boundary_pairs takes each query's EXACT top-L scores sorted in decreasing order (qvs.sa.topk output); pairs are
  ranks (a, b) with a < K <= b < L, the `cap` smallest margins per query (ties: argpartition order).
* coord_var_model needs a non-isotropic Encoder (per-coordinate clip); isotropic codes (per-vector scale) are not
  covered by the model: use the empirical moments (coord_moments_empirical) instead.
* All probabilities are computed in float64; v is floored at 1e-12 * max(v) (relative floor, rule A2).
"""
from __future__ import annotations
import numpy as np
from scipy.special import ndtr

F64 = np.float64
_SQ2PI = np.sqrt(2.0 * np.pi)


def _phi(z):
    return np.exp(-0.5 * z * z) / _SQ2PI


# ---------------------------------------------------------------- boundary pairs
def boundary_pairs(V, K=10, cap=50, I=None):
    """Boundary pairs of each query from its exact top-L scores V (m, L), sorted desc.
    Pairs (a, b) of ranks with a < K <= b < L; keeps the `cap` smallest margins m = V[a] - V[b] per query (all pairs
    when cap >= K (L - K)). Returns dict ra, rb (m, P) int64 ranks, m (m, P) float64 margins (>= 0), and item ids
    ia, ib when the index matrix I (m, L) is given."""
    V = np.asarray(V)
    mq, L = V.shape
    if not 0 < K < L:
        raise ValueError(f"need 0 < K < L, got K={K}, L={L}")
    npair = K * (L - K); P = int(min(cap, npair))
    if P <= 0:
        raise ValueError("cap must be positive")
    M = (V[:, :K, None].astype(F64) - V[:, None, K:].astype(F64)).reshape(mq, npair)
    if P < npair:
        sel = np.argpartition(M, P - 1, axis=1)[:, :P]
    else:
        sel = np.broadcast_to(np.arange(npair), (mq, npair)).copy()
    marg = np.maximum(np.take_along_axis(M, sel, 1), 0.0)
    ra = sel // (L - K); rb = K + sel % (L - K)
    out = dict(ra=ra.astype(np.int64), rb=rb.astype(np.int64), m=marg, K=int(K), L=int(L))
    if I is not None:
        I = np.asarray(I)
        out["ia"] = np.take_along_axis(I, out["ra"], 1); out["ib"] = np.take_along_axis(I, out["rb"], 1)
    return out


# ---------------------------------------------------------------- per-coordinate error model of the Encoder
def gauss_qmse(c, b):
    """E[(z - Q(z))^2] for z ~ N(0, 1) and the uniform midrise quantiser of qvs.core.quantize_codes with 2^b levels on
    [-c, c] (cells [-c + k D, -c + (k+1) D), outer cells open to -inf / +inf, levels at cell centres, D = 2c / 2^b).
    Closed form: int_a^b (z - l)^2 phi = [(1 + l^2) Phi - z phi + 2 l phi]_a^b. c: array (> 0); b: int >= 1."""
    c = np.atleast_1d(np.asarray(c, F64)); b = int(b)
    if b < 1:
        raise ValueError("b >= 1")
    Lv = 1 << b; D = 2.0 * c / Lv
    k = np.arange(Lv, dtype=F64)
    lo = -c[:, None] + k[None] * D[:, None]; hi = lo + D[:, None]; lev = lo + 0.5 * D[:, None]
    lo[:, 0] = -np.inf; hi[:, -1] = np.inf

    def F(z, l):
        fin = np.isfinite(z); zz = np.where(fin, z, 0.0)
        fz = np.where(fin, _phi(zz), 0.0); zf = zz * fz
        return (1.0 + l * l) * ndtr(z) - zf + 2.0 * l * fz
    return (F(hi, lev) - F(lo, lev)).sum(1)


def coord_sigma2(enc, Sx):
    """Variance of each code coordinate: diag(T Sx T^T) with T = enc.T (block rotations included)."""
    T = np.asarray(enc.T, F64)
    return np.maximum(((T @ np.asarray(Sx, F64)) * T).sum(1), 0.0)


def coord_var_model(enc, Sx, kind="det", scale=None):
    """Model of D_k = E[e_k^2] per code coordinate of a NON-isotropic Encoder, Gaussian coordinates with variance
    diag(T Sx T^T): kind='det' (deterministic clipped quantiser, clip range enc.scale (kappa included) or `scale`):
    D_k = sigma_k^2 gauss_qmse(c_k / sigma_k, b_k); kind='dither' (subtractive uniform dither, no overload):
    D_k = step_k^2 / 12 with step = 2 c / 2^b. Zero-bit coordinates: D_k = sigma_k^2 (the estimate is 0)."""
    if getattr(enc, "isotropic", False):
        raise ValueError("isotropic (per-vector scaled) codes are not covered by the per-coordinate model")
    s2 = coord_sigma2(enc, Sx); sig = np.sqrt(np.maximum(s2, 1e-300))
    sc = np.asarray(enc.scale if scale is None else scale, F64); bits = np.asarray(enc.bits)
    D = s2.copy()
    for b in np.unique(bits):
        b = int(b)
        if b == 0:
            continue
        cols = np.nonzero(bits == b)[0]
        if kind == "det":
            D[cols] = s2[cols] * gauss_qmse(sc[cols] / sig[cols], min(b, 16))
        elif kind == "dither":
            D[cols] = (2.0 * sc[cols] / (1 << b)) ** 2 / 12.0
        else:
            raise ValueError(kind)
    return D


def coord_moments_empirical(Y, Yh, full=True):
    """Measured error moments in the code coordinates from Y (true) and Yh (decoded), rows = items:
    bias = E e, diag = E e^2; when full also M = E e e^T (second moment, bias included; the score-MSE identity uses it)
    and cov = M - bias bias^T (error covariance; the pair variance of pair_var uses it: a bias common to both items of
    a pair cancels in e_i - e_j)."""
    E = np.asarray(Yh, F64) - np.asarray(Y, F64); n = len(E)
    if n == 0:
        raise ValueError("no rows")
    out = dict(bias=E.mean(0), diag=(E * E).mean(0), n=int(n))
    if full:
        out["M"] = E.T @ E / n; out["cov"] = out["M"] - np.outer(out["bias"], out["bias"])
    return out


def within_group_cov(Y, Yh, L):
    """Pooled within-group error covariance: rows of Y / Yh (true / decoded code coordinates) come in consecutive groups
    of L items (the exact top-L of one calibration query each); errors are centred per group, so a component common to
    the items of one query (e.g. a clip overload shared by its top items) cancels exactly as in a pair difference
    e_i - e_j. Returns sum_groups sum_i (e_i - ebar_g)(e_i - ebar_g)^T / (n_groups (L - 1)), i.e. E[(e_i - e_j)(e_i -
    e_j)^T] / 2 over pairs i != j of one group."""
    E = np.asarray(Yh, F64) - np.asarray(Y, F64); n, d = E.shape; L = int(L)
    if L < 2 or n < L or n % L:
        raise ValueError(f"within_group_cov: {n} rows not a positive multiple of L = {L} >= 2")
    E = E.reshape(n // L, L, d); E = E - E.mean(1, keepdims=True); E = E.reshape(n, d)
    C = E.T @ E / ((n // L) * (L - 1))
    return (C + C.T) / 2.0


def dithered_quantize(Y, bits, scale, seed, row0=0, chunk=65536):
    """Subtractive-dither uniform quantiser (decoder regenerates the dither from the global seed, so the only metadata
    is one 64-bit seed per database). y_hat = Q(y + u) - u, u ~ U(-D/2, D/2) per item and coordinate, Q = the midrise
    quantiser of qvs.core.quantize_codes with range [-c, c]; zero-bit coordinates decode to 0. Unbiased with error
    U(-D/2, D/2) independent of y whenever y + u stays inside [-c, c] (no overload).
    Dither stream: rows are generated in order from default_rng(seed) (row0 > 0 skips that many rows, so a chunked
    call reproduces the full one). Returns (Yh float32, overload fraction over coded coordinates)."""
    Y = np.asarray(Y, np.float32); n, d = Y.shape; bits = np.asarray(bits); sc = np.asarray(scale, F64)
    rng = np.random.default_rng(seed)
    if row0:
        rng.random((row0, d))
    out = np.zeros((n, d), np.float32); over = 0; ncod = 0
    act = np.nonzero(bits > 0)[0]
    Lv = (1 << bits[act].astype(np.int64)).astype(F64); step = 2.0 * sc[act] / Lv
    for s in range(0, n, chunk):
        U = rng.random((min(chunk, n - s), d))[:, act] - 0.5
        y = Y[s:s + chunk, act].astype(F64); u = U * step
        k = np.floor((y + u) / step) + Lv // 2
        over += int(((k < 0) | (k > Lv - 1)).sum()); ncod += k.size
        k = np.clip(k, 0, Lv - 1)
        out[s:s + chunk, act] = ((k - Lv // 2 + 0.5) * step - u).astype(np.float32)
    return out, float(over / max(ncod, 1))


# ---------------------------------------------------------------- pair variance, risk, weights
def pair_var(Qm, M):
    """v(q) = 2 q'^T C q' = Var(q'^T (e_i - e_j)) for two items with independent errors of covariance C, mapped queries
    Qm (m, d): C (d,) diagonal model or (d, d) full error COVARIANCE. Pass the covariance, not the second moment
    E e e^T: a bias b common to both items cancels in the difference, and E e e^T would overestimate v by 2 (q'^T b)^2."""
    Qm = np.asarray(Qm, F64); M = np.asarray(M, F64)
    v = 2.0 * ((Qm * Qm) @ M if M.ndim == 1 else ((Qm @ M) * Qm).sum(1))
    if not np.isfinite(v).all():
        raise FloatingPointError("non-finite pair variance")
    return v


def _floor(v):
    v = np.asarray(v, F64); vmax = float(v.max()) if v.size else 0.0
    return np.maximum(v, max(1e-12 * vmax, 1e-300))


def risk(marg, v, w=None):
    """Per-query inversion risk of boundary pairs. marg (m, P) >= 0, v (m,) > 0 (relative floor), optional weights w
    (m, P). Returns dict R = sum w Phi(-z) (Gaussian approximation), bound = sum w exp(-z^2 / 2) (tail bound),
    g = dR/dv = sum w phi(z) z / (2 v), z = m / sqrt(v)."""
    m = np.asarray(marg, F64); v = _floor(v); z = m / np.sqrt(v)[:, None]
    w = np.ones_like(m) if w is None else np.asarray(w, F64)
    R = (w * ndtr(-z)).sum(1); bound = (w * np.exp(-0.5 * z * z)).sum(1); g = (w * _phi(z) * z).sum(1) / (2.0 * v)
    assert np.isfinite(R).all() and np.isfinite(g).all() and (g >= 0).all()
    return dict(R=R, bound=bound, g=g, z=z)


def cvar_mask(R, alpha):
    """Indicator of the ceil(alpha m) queries with the largest risk (CVaR_alpha tail; ties -> lower index)."""
    R = np.asarray(R, F64); m = len(R)
    if not 0 < alpha <= 1:
        raise ValueError("alpha in (0, 1]")
    k = int(np.ceil(alpha * m)); o = np.argsort(-R, kind="stable")[:k]
    mk = np.zeros(m); mk[o] = 1.0
    return mk


def cvar(x, alpha, lower=True):
    """Mean of the worst ceil(alpha m) values (lower tail when lower, else upper tail)."""
    x = np.sort(np.asarray(x, F64)); k = max(1, int(np.ceil(alpha * len(x))))
    return float(x[:k].mean() if lower else x[-k:].mean())


def sigma_w(Q, g):
    """Risk-reweighted second moment Sigma_w = sum g_q q q^T / sum g_q of RAW queries Q (m, d), weights g >= 0.
    Returns (Sigma_w, effective sample size (sum g)^2 / sum g^2). Raises when all weights vanish (rule A2)."""
    Q = np.asarray(Q, F64); g = np.asarray(g, F64)
    if (g < 0).any() or not np.isfinite(g).all():
        raise ValueError("weights must be finite and >= 0")
    s = float(g.sum())
    if not s > 1e-300:
        raise FloatingPointError("all risk weights vanish")
    S = (Q.T * (g / s)) @ Q
    return (S + S.T) / 2.0, float(s * s / float((g * g).sum()))


def mix_sigma(Sq, Sw, lam):
    """lam Sq + (1 - lam) Sw tr(Sq) / tr(Sw) (trace-normalised mixture)."""
    Sq = np.asarray(Sq, F64); Sw = np.asarray(Sw, F64); tw = float(np.trace(Sw))
    if not tw > 0:
        raise FloatingPointError("trace of Sigma_w is not positive")
    return lam * Sq + (1.0 - lam) * Sw * (float(np.trace(Sq)) / tw)
