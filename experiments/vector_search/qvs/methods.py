"""Transforms + allocations compared in E1/E2. All share the same quantizer/estimator (core.Encoder)."""
import numpy as np
from .core import random_orthogonal, eig_desc, allocate_bits, Encoder

def leanvec_ood_projection(Sx, Sq, r, iters=60):
    """Re-implementation of the LeanVec-OOD idea: min_P tr((I-P) Sx (I-P) Sq) over rank-r projections,
    via Frank-Wolfe on the Fantope {0<=P<=I, tr P = r}, then rounding to the top-r eigenspace.
    Returns (d,d) orthogonal T whose first r rows span the chosen subspace."""
    d = Sx.shape[0]
    f = lambda P: np.trace((np.eye(d) - P) @ Sx @ (np.eye(d) - P) @ Sq)
    _, V = eig_desc(Sx)
    P = V[:r].T @ V[:r]
    for k in range(iters):
        G = -(Sx @ Sq + Sq @ Sx) + (Sq @ P @ Sx + Sx @ P @ Sq)   # grad of f (symmetric part)
        w, U = eig_desc(-G)
        S = U[:r].T @ U[:r]
        D = S - P
        # exact line search on quadratic f(P + t D)
        a = np.trace(D @ Sx @ D @ Sq)
        bcoef = np.trace(G @ D)
        t = 1.0 if a <= 0 else float(np.clip(-bcoef / (2 * a), 0.0, 1.0))
        P = P + t * D
    w, U = eig_desc(P)
    Ur = U[:r]
    # complete to an orthogonal basis: order the complement by data variance
    Pr = Ur.T @ Ur
    Sc = (np.eye(d) - Pr) @ Sx @ (np.eye(d) - Pr)
    _, Uc = eig_desc(Sc)
    T = np.vstack([Ur, Uc[: d - r]])
    return T, f(Pr)

def psd_sqrt(S, inv=False, eps=1e-12):
    w, V = np.linalg.eigh((S + S.T) / 2)
    w = np.maximum(w, eps * w.max())
    p = -0.5 if inv else 0.5
    return (V * w ** p) @ V.T

def joint_basis(Sx, Sq):
    """Non-orthogonal W with W Sx W^T = diag(s), W^{-T} Sq W^{-1} = diag(a), a_i s_i = mu_i = eig(Sq^1/2 Sx Sq^1/2).
    Construction: W = U^T Sq^{1/2}, U eigvecs of Sq^{1/2} Sx Sq^{1/2} (LeanVec-Sphering basis); rows sorted by mu desc."""
    H = psd_sqrt(Sq)
    mu_, U = eig_desc(H @ Sx @ H)
    return U @ H, mu_

def geomean(A, B):
    """Matrix geometric mean A # B = A^1/2 (A^-1/2 B A^-1/2)^1/2 A^1/2."""
    Ah, Aih = psd_sqrt(A), psd_sqrt(A, inv=True)
    return Ah @ psd_sqrt(Aih @ B @ Aih) @ Ah

def build(method, Sx, Sq, mu, B, alphas, deltas, rng, bmax=8, lv_bits=None):
    """method in {'rand','pca_recon','pca_sym','pca_qaware','leanvec_ood'}.
    Sx: centered data covariance; Sq: uncentered query second moment (both float64)."""
    d = Sx.shape[0]
    total = int(round(B * d))
    if method in ("iso_identity", "iso_whiten", "iso_geomean"):
        # RaBitQ/TurboQuant-like: x -> R G^{1/2} x, isotropic per-vector-scaled quantizer, uniform bits.
        if not float(B).is_integer():
            raise ValueError("isotropic methods need integer B")
        if method == "iso_identity":
            Gh = np.eye(d)
        elif method == "iso_whiten":      # VQ-bench precondition: x -> Sigma_q^{1/2} x, q -> Sigma_q^{-1/2} q
            Gh = psd_sqrt(Sq)
        else:                             # G = Sx^{-1} # Sq  minimises tr(G Sx) tr(G^{-1} Sq)
            Gh = psd_sqrt(geomean(np.linalg.inv(Sx), Sq))
        A = random_orthogonal(d, rng) @ Gh
        bits = np.full(d, int(B))
        return Encoder(A, bits, mu, A @ Sx @ A.T, alphas, block_rotate=False, isotropic=True)
    if method == "joint_qaware":
        W, mu_ = joint_basis(Sx, Sq)
        s_ = np.diag(W @ Sx @ W.T); a_ = np.diag(np.linalg.inv(W).T @ Sq @ np.linalg.inv(W))
        bits = allocate_bits(a_ * s_, total, deltas, bmax)
        return Encoder(W, bits, mu, W @ Sx @ W.T, alphas, block_rotate=True, rng=rng)
    if method == "rand":
        T = random_orthogonal(d, rng)
        bits = np.full(d, int(B)) if float(B).is_integer() else allocate_bits(np.ones(d), total, deltas, bmax)
        br = False
    else:
        if method == "leanvec_ood":
            b_keep = lv_bits or min(bmax, max(int(np.ceil(B)) * 2, 1))
            r = min(d, total // b_keep)
            T, _ = leanvec_ood_projection(Sx, Sq, r)
            bits = np.zeros(d, dtype=np.int64); bits[:r] = b_keep
            rem = total - r * b_keep
            if rem:
                bits[r:r + rem] = 1 if r + rem <= d else bits[r:r + rem]
            br = True
        else:
            _, T = eig_desc(Sx)
            s = np.diag(T @ Sx @ T.T)
            a = np.diag(T @ Sq @ T.T)
            w = {"pca_recon": s, "pca_sym": s * s, "pca_qaware": a * s}[method]
            bits = allocate_bits(w, total, deltas, bmax)
            br = True
    Sx_t = T @ Sx @ T.T
    enc = Encoder(T, bits, mu, Sx_t, alphas, block_rotate=br, rng=rng)
    return enc

def predicted_mse(enc, Sx, Sq, deltas):
    """Diagonal model: E_q E_x <q, T^T e>^2 = sum_i a_i * delta(b_i) * s_i (uses enc.T incl. block rotations)."""
    T = enc.T; Ti = enc.Ainv
    s = np.diag(T @ Sx @ T.T); a = np.diag(Ti.T @ Sq @ Ti)
    return float(np.sum(a * np.asarray(deltas)[enc.bits] * s))
