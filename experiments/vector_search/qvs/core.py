"""Query-aware transform + bit allocation for scalar/rotation vector quantizers.

Conventions
-----------
X : (n, d) float32 database, Q : (m, d) float32 queries, similarity = inner product.
A transform T is (d, d) orthogonal; transformed vector is x @ T.T  (rows of T = new axes).
Bits b_i per transformed coordinate; total bits/vector = sum(b).
"""
from __future__ import annotations
import numpy as np

# ---------------------------------------------------------------- io
def read_fbin(path, n=None, offset=0):
    """Big-ANN .fbin: int32 n, int32 d, then n*d float32. Supports a range-truncated file."""
    with open(path, "rb") as f:
        n_all, d = (int(v) for v in np.fromfile(f, dtype=np.int32, count=2))
    avail = (_filesize(path) - 8) // (4 * d)
    n_all = min(int(n_all), int(avail))
    if n is None:
        n = n_all - offset
    if offset + n > n_all:
        raise ValueError(f"requested {offset + n} rows, file has {n_all}")
    return np.memmap(path, dtype=np.float32, mode="r", offset=8 + 4 * d * offset, shape=(n, d))

def _filesize(p):
    import os
    return os.path.getsize(p)

# ---------------------------------------------------------------- linear algebra
def random_orthogonal(d, rng):
    """Haar-distributed orthogonal matrix (QR with sign correction)."""
    G = rng.standard_normal((d, d))
    Qm, R = np.linalg.qr(G)
    Qm *= np.sign(np.diag(R))[None, :]
    return Qm.T.astype(np.float64)  # rows are axes

def second_moment(Z, center=None, chunk=200_000):
    """E[(z-c)(z-c)^T] in float64, chunked."""
    d = Z.shape[1]
    S = np.zeros((d, d))
    n = Z.shape[0]
    for s in range(0, n, chunk):
        B = np.asarray(Z[s:s + chunk], dtype=np.float64)
        if center is not None:
            B = B - center
        S += B.T @ B
    return S / n

def eig_desc(S):
    w, V = np.linalg.eigh((S + S.T) / 2)
    o = np.argsort(w)[::-1]
    return w[o], V[:, o].T  # rows = eigenvectors

# ---------------------------------------------------------------- scalar quantizer
def gaussian_clip_table(bmax=8, nsamp=2_000_000, seed=0):
    """Optimal clipping multiplier alpha_b (range = +-alpha*sigma) and normalized MSE delta_b
    for a uniform midrise quantizer on N(0,1); b=0 -> estimate 0, delta=1."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(nsamp)
    alphas, deltas = [0.0], [1.0]
    for b in range(1, bmax + 1):
        grid = np.linspace(0.5, 6.0, 221)
        mse = [np.mean((z - uq(z, a, b)) ** 2) for a in grid]
        k = int(np.argmin(mse))
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        fine = np.linspace(lo, hi, 101)
        mse = [np.mean((z - uq(z, a, b)) ** 2) for a in fine]
        k = int(np.argmin(mse))
        alphas.append(float(fine[k])); deltas.append(float(mse[k]))
    return np.array(alphas), np.array(deltas)

def uq(x, c, b):
    """Uniform midrise quantize-dequantize with range [-c, c] and 2^b levels (deterministic)."""
    L = 1 << b
    step = 2.0 * c / L
    k = np.clip(np.floor(x / step) + L // 2, 0, L - 1)
    return (k - L // 2 + 0.5) * step

def quantize_codes(Y, bits, scale):
    """Per-column quantization. Y (n,d) centered transformed data, bits (d,), scale (d,) = clip range c_i.
    Returns uint8 codes (n,d) and dequantized float32 (n,d). b_i = 0 -> code 0, value 0."""
    n, d = Y.shape
    codes = np.zeros((n, d), dtype=np.uint8)
    Yh = np.zeros((n, d), dtype=np.float32)
    for b in np.unique(bits):
        if b == 0:
            continue
        cols = np.nonzero(bits == b)[0]
        L = 1 << int(b)
        step = (2.0 * scale[cols] / L).astype(np.float32)
        k = np.clip(np.floor(Y[:, cols] / step) + L // 2, 0, L - 1)
        codes[:, cols] = k.astype(np.uint8)
        Yh[:, cols] = ((k - L // 2 + 0.5) * step).astype(np.float32)
    return codes, Yh

# ---------------------------------------------------------------- bit allocation
def allocate_bits(w, total_bits, deltas, bmax=8):
    """Minimise sum_i w_i * delta[b_i] s.t. sum b_i = total_bits, 0<=b_i<=bmax (integers).
    Greedy on marginal gains; exact when delta is convex-decreasing (checked)."""
    w = np.asarray(w, dtype=np.float64)
    dlt = np.asarray(deltas[: bmax + 1])
    gains = dlt[:-1] - dlt[1:]
    if np.any(np.diff(gains) > 1e-12):
        raise ValueError("delta table is not convex; greedy not exact")
    import heapq
    d = len(w)
    if total_bits > bmax * d:
        raise ValueError("budget exceeds bmax*d")
    b = np.zeros(d, dtype=np.int64)
    heap = [(-w[i] * gains[0], i) for i in range(d)]
    heapq.heapify(heap)
    for _ in range(int(total_bits)):
        g, i = heapq.heappop(heap)
        b[i] += 1
        if b[i] < bmax:
            heapq.heappush(heap, (-w[i] * gains[b[i]], i))
    return b

# ---------------------------------------------------------------- encoder
class Encoder:
    """x -> y = (x - mu) A^T with A invertible (orthogonal or not); optional random rotation inside equal-bit
    blocks; per-dim uniform quantizer. Inner products: <q,x> = <q,mu> + <A^{-T} q, y>.
    isotropic=True: one clip range for all coords, scaled per vector by ||y|| (RaBitQ/TurboQuant-like)."""
    def __init__(self, A, bits, mu, Sx_t, alphas, block_rotate=True, rng=None, isotropic=False):
        self.mu = np.asarray(mu, dtype=np.float64)
        A = np.asarray(A, dtype=np.float64)
        bits = np.asarray(bits)
        if block_rotate:
            rng = rng or np.random.default_rng(0)
            R = np.eye(len(bits))
            for b in np.unique(bits):
                idx = np.nonzero(bits == b)[0]
                if len(idx) > 1 and b > 0:
                    R[np.ix_(idx, idx)] = random_orthogonal(len(idx), rng)
            A = R @ A
            Sx_t = R @ Sx_t @ R.T
        self.T = A
        self.Ainv = np.linalg.inv(A)
        self.bits = bits
        self.isotropic = isotropic
        d = len(bits)
        if isotropic:
            if len(np.unique(bits)) != 1:
                raise ValueError("isotropic mode needs uniform bits")
            self.scale = np.full(d, alphas[bits[0]] / np.sqrt(d))   # multiplied by ||y|| per vector
        else:
            sig = np.sqrt(np.maximum(np.diag(Sx_t), 1e-30))
            self.scale = np.asarray(alphas)[bits] * sig
        self.Tf = A.T.astype(np.float32)          # data map:  y = (x-mu) @ Tf
        self.Qf = self.Ainv.astype(np.float32)    # query map: q' = q @ Qf  (= A^{-T} q as row vector)
        self.muf = self.mu.astype(np.float32)

    def transform(self, Z):
        return (np.asarray(Z, dtype=np.float32) - self.muf) @ self.Tf

    def qmap(self, Qr):
        return np.asarray(Qr, dtype=np.float32) @ self.Qf

    def encode(self, X, chunk=200_000):
        n = X.shape[0]
        Yh = np.empty((n, len(self.bits)), dtype=np.float32)
        for s in range(0, n, chunk):
            Y = self.transform(X[s:s + chunk])
            if self.isotropic:
                nr = np.linalg.norm(Y, axis=1, keepdims=True).astype(np.float32)
                nr[nr == 0] = 1.0
                _, Z = quantize_codes(Y / nr, self.bits, self.scale)
                Yh[s:s + chunk] = Z * nr
            else:
                _, Yh[s:s + chunk] = quantize_codes(Y, self.bits, self.scale)
        return Yh

    def scores(self, Qr, Yh):
        """Estimated <q, x> = <q, mu> + <A^{-T} q, y_hat>."""
        Qr = np.asarray(Qr, dtype=np.float32)
        return self.qmap(Qr) @ Yh.T + (Qr @ self.muf)[:, None]

# ---------------------------------------------------------------- search eval
def topk_ip(Q, X, k, chunk_q=1000, chunk_x=250_000):
    """Exact top-k by inner product, returns indices (m,k) sorted desc."""
    m = Q.shape[0]
    out = np.empty((m, k), dtype=np.int64)
    for s in range(0, m, chunk_q):
        q = np.asarray(Q[s:s + chunk_q], dtype=np.float32)
        best_v = np.full((q.shape[0], 0), -np.inf, dtype=np.float32)
        best_i = np.zeros((q.shape[0], 0), dtype=np.int64)
        for t in range(0, X.shape[0], chunk_x):
            S = q @ np.asarray(X[t:t + chunk_x], dtype=np.float32).T
            kk = min(k, S.shape[1])
            p = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            v = np.take_along_axis(S, p, axis=1)
            best_v = np.concatenate([best_v, v], 1)
            best_i = np.concatenate([best_i, p + t], 1)
            if best_v.shape[1] > k:
                p2 = np.argpartition(-best_v, k - 1, axis=1)[:, :k]
                best_v = np.take_along_axis(best_v, p2, 1)
                best_i = np.take_along_axis(best_i, p2, 1)
        o = np.argsort(-best_v, axis=1)
        out[s:s + chunk_q] = np.take_along_axis(best_i, o, 1)
    return out

def topk_from_scores_fn(score_fn, m, n, k, chunk_q=500, chunk_x=250_000):
    out = np.empty((m, k), dtype=np.int64)
    for s in range(0, m, chunk_q):
        e = min(s + chunk_q, m)
        best_v = np.full((e - s, 0), -np.inf, dtype=np.float32)
        best_i = np.zeros((e - s, 0), dtype=np.int64)
        for t in range(0, n, chunk_x):
            S = score_fn(s, e, t, min(t + chunk_x, n))
            kk = min(k, S.shape[1])
            p = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            best_v = np.concatenate([best_v, np.take_along_axis(S, p, 1)], 1)
            best_i = np.concatenate([best_i, p + t], 1)
            if best_v.shape[1] > k:
                p2 = np.argpartition(-best_v, k - 1, axis=1)[:, :k]
                best_v = np.take_along_axis(best_v, p2, 1); best_i = np.take_along_axis(best_i, p2, 1)
        o = np.argsort(-best_v, axis=1)
        out[s:e] = np.take_along_axis(best_i, o, 1)
    return out

def recall_at(pred, gt, k):
    """|pred[:, :k] ∩ gt[:, :k]| / k averaged."""
    hits = [len(np.intersect1d(p[:k], g[:k], assume_unique=True)) for p, g in zip(pred, gt)]
    return float(np.mean(hits)) / k
