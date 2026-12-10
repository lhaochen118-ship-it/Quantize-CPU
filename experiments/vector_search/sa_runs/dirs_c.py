"""Family C: bit allocation and basis (which directions deserve bits when the goal is selection, and from how little data?)."""
import numpy as np
from .directions import D
from qvs.core import Encoder, allocate_bits, random_orthogonal, second_moment
from qvs.methods import joint_basis
from qvs.sa import topk, empirical_propensity
from .dirs_b import transform_chunks


def joint_enc(C, Sx_basis, Sq, B, gamma=1.0, seed=0, Sx_scale=None, block_rotate=True, bmin=0):
    W, _ = joint_basis(Sx_basis, Sq); Sxs = C.Sx if Sx_scale is None else Sx_scale
    s_ = np.diag(W @ Sxs @ W.T); Wi = np.linalg.inv(W); a_ = np.diag(Wi.T @ Sq @ Wi)
    total = int(round(B * C.d))
    if bmin:
        bits = bmin + allocate_bits(a_ ** gamma * s_, total - bmin * C.d, C.deltas[bmin:], 8 - bmin)
    else:
        bits = allocate_bits(a_ ** gamma * s_, total, C.deltas, 8)
    return Encoder(W, bits, C.mu, W @ Sxs @ W.T, C.alphas, block_rotate=block_rotate, rng=np.random.default_rng(seed))


@D("C01", "allocation weight a^gamma * s in the PCA basis of Sx (gamma=1: pca_qaware); in the joint basis a = 1 by construction")
def c01(C):
    w, U = np.linalg.eigh(C.Sx); o = np.argsort(-w); W = U[:, o].T          # rows = PCA directions
    s_ = np.maximum(w[o], 1e-30); a_ = np.diag(W @ C.Sq @ W.T)
    for B in (1, 2, 3):
        for g in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            bits = allocate_bits(np.maximum(a_, 1e-30) ** g * s_, int(round(B * C.d)), C.deltas, 8)
            e = Encoder(W, bits, C.mu, W @ C.Sx @ W.T, C.alphas, block_rotate=True, rng=np.random.default_rng(C.seed))
            m, _ = C.eval_enc(e); C.row(B=B, gamma=g, basis="pca", n_dims_with_bits=int((bits > 0).sum()), **m)


def alpha_L(C, L):
    """Clip multiplier for L uniform levels: interpolate the Gaussian table in log2 L."""
    b = min(float(np.log2(L)), 8.0); lo = min(int(np.floor(b)), 8); hi = min(8, lo + 1)   # table covers 0..8 bits
    return float(C.alphas[lo] + (b - lo) * (C.alphas[hi] - C.alphas[lo])) if L > 1 else 0.0


@D("C02", "fractional rates: per-dimension level counts L_i (not powers of 2), mixed-radix packing")
def c02(C):
    W, _ = joint_basis(C.Sx, C.Sq); s_ = np.diag(W @ C.Sx @ W.T); Wi = np.linalg.inv(W); a_ = np.diag(Wi.T @ C.Sq @ Wi)
    w = a_ * s_
    for B in (1.0, 1.5, 2.0, 2.5, 3.0):
        L = np.ones(C.d, int); budget = B * C.d
        # greedy on distortion w * c(L) with c(L) ~ 1/L^2 (high-resolution), cost log2(L+1) - log2(L)
        while True:
            gain = w * (1 / L ** 2 - 1 / (L + 1) ** 2) / (np.log2(L + 1) - np.log2(L)); gain[L >= 256] = -np.inf; i = int(np.argmax(gain))
            if np.log2(L).sum() + np.log2(L[i] + 1) - np.log2(L[i]) > budget + 1e-9: break
            L[i] += 1
        e = Encoder(W, np.ones(C.d, int), C.mu, W @ C.Sx @ W.T, C.alphas, block_rotate=False)
        sig = np.sqrt(np.maximum(s_, 1e-30)); sc = np.array([alpha_L(C, l) for l in L]) * sig

        def f(Y):
            st = 2 * sc / np.maximum(L, 1)
            k = np.floor(np.clip(Y / np.maximum(st, 1e-30) + L / 2, 0, L - 1e-6))
            Z = (k - L / 2 + 0.5) * st; Z[:, L == 1] = 0; return Z.astype(np.float32)
        m, _ = C.eval_enc(e, transform_chunks(e, C.X, f))
        mi = C.eval_enc(C.enc("joint_qaware", B))[0] if float(B).is_integer() else {}
        C.row(B=B, rate=float(np.log2(L).sum() / C.d), r10_frac=m["r10"], r10_val_frac=m["r10_val"],
              r10_int_bits=mi.get("r10"), maxL=int(L.max()))


@D("C03", "sample efficiency: Sigma_q from 100 / 1k / 10k / 90k calibration queries")
def c03(C):
    for mq in (100, 1000, 10000, 90000):
        Sq = second_moment(C.Qc[:mq])
        for B in (1, 2, 3):
            m, _ = C.eval_enc(joint_enc(C, C.Sx, Sq, B, 1.0, C.seed)); C.row(n_queries=mq, B=B, **m)


@D("C04", "Ledoit-Wolf style shrinkage of Sigma_q when queries are few")
def c04(C):
    for mq in (100, 1000):
        S = second_moment(C.Qc[:mq]); mu_t = np.trace(S) / C.d
        for lam in (0.0, 0.1, 0.3, 0.6):
            Sq = (1 - lam) * S + lam * mu_t * np.eye(C.d)
            for B in (1, 2):
                m, _ = C.eval_enc(joint_enc(C, C.Sx, Sq, B, 1.0, C.seed)); C.row(n_queries=mq, shrink=lam, B=B, **m)


@D("C05", "no query log: Sigma_q replaced by the item second moment or identity")
def c05(C):
    Sx_unc = C.Sx + np.outer(C.mu, C.mu)
    for name, Sq in (("true_queries", C.Sq), ("items_as_queries", Sx_unc), ("identity", np.eye(C.d) * np.trace(C.Sq) / C.d)):
        for B in (1, 2, 3):
            m, _ = C.eval_enc(joint_enc(C, C.Sx, Sq, B, 1.0, C.seed)); C.row(sigma_q=name, B=B, **m)


@D("C06", "basis from boundary items: covariance of items that get selected")
def c06(C):
    I, _ = topk(C.Qc[:5000], C.X, 100); bi = np.unique(I.ravel())
    Sb = second_moment(C.X[bi], C.mu)
    for name, Sbasis in (("all_items", C.Sx), ("boundary_items", Sb), ("mix_0.5", 0.5 * C.Sx + 0.5 * Sb * np.trace(C.Sx) / np.trace(Sb))):
        for B in (1, 2, 3):
            m, _ = C.eval_enc(joint_enc(C, Sbasis, C.Sq, B, 1.0, C.seed)); C.row(basis=name, B=B, n_boundary=len(bi), **m)


@D("C07", "rotation inside equal-bit blocks: on vs off (joint basis); random full rotation vs identity (uniform bits)")
def c07(C):
    for B in (1, 2, 3):
        for br in (True, False):
            m, _ = C.eval_enc(joint_enc(C, C.Sx, C.Sq, B, 1.0, C.seed, block_rotate=br)); C.row(kind="joint", B=B, block_rotate=br, **m)
        for rot in ("random", "identity"):
            A = random_orthogonal(C.d, np.random.default_rng(C.seed)) if rot == "random" else np.eye(C.d)
            e = Encoder(A, np.full(C.d, B), C.mu, A @ C.Sx @ A.T, C.alphas, block_rotate=False)
            m, _ = C.eval_enc(e); C.row(kind="uniform_bits", B=B, rotation=rot, **m)


@D("C08", "dimension dropping: allow 0-bit dimensions vs force >= 1 bit everywhere")
def c08(C):
    for B in (1, 2, 3):
        m0, _ = C.eval_enc(joint_enc(C, C.Sx, C.Sq, B, 1.0, C.seed))
        e1 = joint_enc(C, C.Sx, C.Sq, B, 1.0, C.seed, bmin=1)
        m1, _ = C.eval_enc(e1)
        C.row(B=B, r10_allow0=m0["r10"], r10_min1=m1["r10"], r10_val_allow0=m0["r10_val"], r10_val_min1=m1["r10_val"],
              zero_dims_allow0=int((joint_enc(C, C.Sx, C.Sq, B, 1.0, C.seed).bits == 0).sum()))


def itq(V, iters=30, w=None, seed=0):
    """ITQ rotation for sign codes; w = optional item weights in the Procrustes step."""
    rng = np.random.default_rng(seed); R = random_orthogonal(V.shape[1], rng)
    w = np.ones(len(V)) if w is None else w
    for _ in range(iters):
        Bm = np.sign(V @ R); U, _, Vt = np.linalg.svd((V * w[:, None]).T @ Bm); R = U @ Vt
    return R


def sign_enc_eval(C, A, name):
    e = Encoder(A, np.ones(C.d, int), C.mu, A @ C.Sx @ A.T, C.alphas, block_rotate=False)
    m, _ = C.eval_enc(e); return m


@D("C09", "ITQ learned rotation for 1-bit codes (PCA-whitened space) vs random rotation")
def c09(C):
    rng = np.random.default_rng(3); ri = rng.choice(C.n, min(50000, C.n), replace=False)
    Xc = (C.X[ri] - C.mu).astype(np.float64)
    for basis in ("identity", "pca"):
        P = np.eye(C.d) if basis == "identity" else np.linalg.eigh(C.Sx)[1][:, ::-1].T
        R0 = random_orthogonal(C.d, np.random.default_rng(C.seed))
        m0 = sign_enc_eval(C, R0 @ P, "rand")
        R = itq(Xc @ P.T, seed=C.seed)
        m1 = sign_enc_eval(C, R.T @ P, "itq")
        C.row(basis=basis, r10_random_rot=m0["r10"], r10_itq=m1["r10"], rr_random=m0["r10_rerank100"], rr_itq=m1["r10_rerank100"])


@D("C10", "selection-aware ITQ: Procrustes step weighted by item selection propensity")
def c10(C):
    rng = np.random.default_rng(3); ri = rng.choice(C.n, min(50000, C.n), replace=False)
    pi = empirical_propensity(C.X, C.Qc[:20000])[ri]; Xc = (C.X[ri] - C.mu).astype(np.float64)
    for lam in (0.0, 1.0, 10.0, 100.0):
        w = 1 + lam * pi / max(pi.mean(), 1e-30)
        R = itq(Xc, w=w, seed=C.seed); m = sign_enc_eval(C, R.T, "itqw")
        C.row(lam=lam, **m)
