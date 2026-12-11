"""Family Z (round 3): the end-to-end CPU system.

The joint code (query-aware joint basis + reverse water-filling bits; "joint+" = joint + a 4-bit per-vector
least-squares coefficient) is put inside a complete search pipeline: IVF coarse partition with residual codes,
candidate generation, exact float rerank, cascades of codes, index build / update / delete, and compared with IVF-PQ,
IVF-AVQ (ScaNN anisotropic loss, baselines.py), IVF-OPQ, the RaBitQ-like isotropic code ("iso", one 32-bit norm per
vector) and the plain rotated code ("rand") with every byte counted.

Costs are reported two ways:
* bytes scanned per query (hardware independent): code bytes (incl. side info read during the scan) of every
  candidate + float centroid scan (IVF) + float rerank of the top-L;
* wall time of NUMPY PROXY kernels (rows carry numpy_proxy=1): a byte-LUT gather over a column-major packed layout
  (bit-planes for scalar codes, one byte per 8-bit or two 4-bit PQ sub-codes), BLAS GEMV/GEMM for floats. These are not
  SIMD fast-scan kernels and no SIMD speed is claimed. Every timed row records the BLAS thread setting (threads_*)
  and os.cpu_count(); Z15 varies the thread count in subprocesses.
Recall protocol: every knob (nprobe, rerank depth, cascade sizes, budget choice) is chosen on Q_val and reported on
Q_test. Recall columns: r10 (top-10 of the code), r10_rerank100 (true top-10 inside the code's top-100 = recall after an
exact float rerank of 100), *_val the same on Q_val. Memory: bits_total = code + side info (32 bits per stored float,
4 bits for the quantised coefficient) + ceil(log2 nlist) list id for IVF (spec); bits_total_ids adds a 32-bit item id
stored in the inverted lists; constants (basis, centroids, codebooks) are given separately as const_bytes."""
import os, sys, json, time, subprocess
import numpy as np
from scipy import sparse
from .directions import D
from qvs.core import quantize_codes, second_moment
from qvs.sa import topk, build_any
from .baselines import AVQPQ, OPQ, eta_of, _kmeans, _nearest
from .dirs_g import subctx

F32 = np.float32
SQ = {"joint": "joint_qaware", "joint+": "joint_qaware", "rand": "rand", "iso": "iso_identity", "pca": "pca_qaware"}
BITS8 = ((np.arange(256)[None, :] >> np.arange(8)[:, None]) & 1).astype(np.float64)    # (8, 256): bit j of byte c
NIB = ((np.arange(16)[None, :] >> np.arange(4)[:, None]) & 1).astype(np.float64)       # (4, 16)
NTR = 50_000           # training sample of PQ / OPQ / AVQ codebooks (V17 studies the sample size)
AVQ_T = 0.2            # ScaNN's recommended threshold (eta = (d-1) T^2 / (1 - T^2)); no tuning for either side
COEF_BITS = 4
Z04_NTR = 20_000     # Z04 times codebook training on 20k rows (cost ~ linear in the sample; train_n recorded)


# ----------------------------------------------------------------------------------------------------- small helpers
def thr():
    g = os.environ.get
    return dict(threads_omp=g("OMP_NUM_THREADS", "unset"), threads_blas=g("OPENBLAS_NUM_THREADS", g("MKL_NUM_THREADS", "unset")),
                cpus=os.cpu_count(), numpy_proxy=1, t_stat="min")


def put(C, **kw):
    """C.row with numpy scalars converted (json)."""
    C.row(**{k: (v.item() if isinstance(v, np.generic) else v) for k, v in kw.items()})


def tmed(f, reps=5, warm=1):
    """Throughput micro-benchmark: MIN over reps (robust to other processes on the machine; rows say t_stat=min).
    Latency distributions (Z19) use raw per-query times instead."""
    for _ in range(warm): f()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.min(ts))


def top100(S):
    """Top-100 selection (unsorted) along the last axis; part of every timed scan kernel (review fix, Z03)."""
    k = min(100, S.shape[-1]); return np.argpartition(-S, k - 1, -1)[..., :k]


def sidx(n, m, seed):
    return np.sort(np.random.default_rng(seed).choice(n, min(m, n), replace=False))


def unit(V):
    V = np.asarray(V, F32); return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-30)


def lg2(k):
    return int(np.ceil(np.log2(max(int(k), 2))))


# ----------------------------------------------------------------------------------------------------- recall from positions
def gpos(I, G, chunk=256):
    """Position of every G item inside each candidate row of I (I.shape[1] if absent; -1 entries never match)."""
    m, L = I.shape; out = np.full(G.shape, L, np.int64)
    for s in range(0, m, chunk):
        eq = I[s:s + chunk, :, None] == G[s:s + chunk, None, :]
        out[s:s + chunk] = np.where(eq.any(1), eq.argmax(1), L)
    return out


def pos_of(C, I):
    """Positions of the exact top-10 inside the ranked candidate lists I (rows = Qall: val then test)."""
    return gpos(I[:C.nv], C.gv[:, :10]), gpos(I[C.nv:], C.gt[:, :10])


def rec(pos, L):
    """Recall@10 after an exact rerank of the first L candidates (L = 10: the code's own top-10)."""
    return float((pos < L).sum(1).mean() / pos.shape[1])


def metrics(C, I):
    pv, pt = pos_of(C, I); Lr = min(100, I.shape[1])
    r100 = float((gpos(I[C.nv:, :Lr], C.gt[:, :100]) < Lr).sum(1).mean() / 100)
    m = dict(r10_val=rec(pv, 10), r10=rec(pt, 10), r10_rerank100_val=rec(pv, Lr), r10_rerank100=rec(pt, Lr), r100=r100,
             r1=float((I[C.nv:, 0] == C.gt[:, 0]).mean()))
    return m, pv, pt


def gscore(Qm, Y, idx, off=None):
    """s[q, r] = Qm[q] . Y[idx[q, r]] (+ off[q]), chunked to ~64 MB gathers."""
    m, L = idx.shape; d = Y.shape[1]; out = np.empty((m, L), F32); ch = max(1, (1 << 24) // max(1, L * d))
    for s in range(0, m, ch):
        ii = idx[s:s + ch]; Z = np.asarray(Y[ii.reshape(-1)], F32).reshape(len(ii), L, d)
        out[s:s + ch] = np.matmul(Z, np.asarray(Qm[s:s + ch], F32)[:, :, None])[..., 0]
    if off is not None: out += np.asarray(off, F32)[:, None]
    return out


def refine(Qm, Y, off, cand, Lout):
    S = gscore(Qm, Y, cand, off); o = np.argsort(-S, 1, kind="stable")[:, :Lout]
    return np.take_along_axis(cand, o, 1)


def boot_ci(a, b, nb=2000, seed=0):
    """Paired bootstrap CI95 of mean(a - b) over queries."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64); rng = np.random.default_rng(seed)
    ms = d[rng.integers(0, len(d), (nb, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


# ----------------------------------------------------------------------------------------------------- coarse quantiser
def assign_c(X, Cn):
    k = len(Cn); c2 = (Cn.astype(np.float64) ** 2).sum(1).astype(F32); ch = max(1024, (1 << 25) // k)
    out = np.empty(len(X), np.int64)
    for s in range(0, len(X), ch):
        out[s:s + ch] = np.argmin(c2[None] - 2 * (np.asarray(X[s:s + ch], F32) @ Cn.T), 1)
    return out


def kmeans_c(Xs, k, iters=10, seed=0):
    """Lloyd k-means, chunked distances, sparse one-hot centroid update (no n x k matrix)."""
    rng = np.random.default_rng(seed); Xs = np.ascontiguousarray(Xs, F32); n = len(Xs)
    Cn = Xs[rng.choice(n, k, replace=False)].copy()
    for _ in range(iters):
        a = assign_c(Xs, Cn); cnt = np.bincount(a, minlength=k)
        S = np.asarray(sparse.csr_matrix((np.ones(n, F32), (a, np.arange(n))), shape=(k, n)) @ Xs)
        ok = cnt > 0; Cn[ok] = (S[ok] / cnt[ok, None]).astype(F32)
        if (~ok).any(): Cn[~ok] = Xs[rng.choice(n, int((~ok).sum()), replace=False)]
    return Cn


class IVFx:
    """IVF partition: k-means on a sample of the training rows (default all items), every item assigned to its nearest
    centroid. nlist is capped at n // 8 (smoke sizes); the effective value is recorded."""
    def __init__(self, X, nlist, seed=0, train=None):
        n = len(X); self.nlist = int(min(nlist, max(16, n // 8)))
        rows = np.arange(n) if train is None else np.asarray(train)
        t = time.time(); tr = rows[sidx(len(rows), 64 * self.nlist, seed)]
        self.Cn = kmeans_c(X[tr], self.nlist, 10, seed); self.a = assign_c(X, self.Cn); self.t_build = time.time() - t
        self.sizes = np.bincount(self.a, minlength=self.nlist)

    def probe(self, Q):
        qc = np.asarray(Q, F32) @ self.Cn.T; order = np.argsort(-qc, 1)
        rank = np.empty(order.shape, np.int16 if self.nlist < 32767 else np.int32)
        np.put_along_axis(rank, order, np.arange(self.nlist, dtype=rank.dtype)[None], 1)
        return qc, rank, np.cumsum(self.sizes[order], 1)

    def residual(self, X, chunk=1 << 17):
        R = np.empty(X.shape, F32)
        for s in range(0, len(X), chunk): R[s:s + chunk] = X[s:s + chunk] - self.Cn[self.a[s:s + chunk]]
        return R


def ps_for(nlist):
    g = [p for p in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if p <= max(1, nlist // 4)]
    return sorted(set(g) | {nlist})


def ivf_topk(Qm, Y, qc, rank, a, Ps, L=100, qchunk=256, xchunk=1 << 16):
    """Top-L of score = <q, c_a(i)> + <Qm, Y_i> restricted to items in the query's P best lists, for every P at once.
    Implemented as a masked exhaustive scan (identical candidates and scores to an IVF scan; its wall time is NOT an
    IVF time). Entries beyond the candidate count are -1."""
    m, n = len(Qm), len(Y); L = min(L, n); out = {P: np.full((m, L), -1, np.int64) for P in Ps}
    for s in range(0, m, qchunk):
        q = Qm[s:s + qchunk]; qs, rs = qc[s:s + qchunk], rank[s:s + qchunk]; best = {P: None for P in Ps}
        for t0 in range(0, n, xchunk):
            t1 = min(n, t0 + xchunk); aa = a[t0:t1]; kk = min(L, t1 - t0)
            S = q @ Y[t0:t1].T; S += qs[:, aa]; Rk = rs[:, aa]
            for P in Ps:
                Sm = np.where(Rk < P, S, -np.inf).astype(F32, copy=False)
                p = np.argpartition(-Sm, kk - 1, 1)[:, :kk]; v = np.take_along_axis(Sm, p, 1); p += t0
                if best[P] is None: best[P] = (v, p)
                else:
                    bv = np.concatenate([best[P][0], v], 1); bi = np.concatenate([best[P][1], p], 1)
                    p2 = np.argpartition(-bv, L - 1, 1)[:, :L]; best[P] = (np.take_along_axis(bv, p2, 1), np.take_along_axis(bi, p2, 1))
        for P in Ps:
            bv, bi = best[P]; o = np.argsort(-bv, 1, kind="stable")
            bv = np.take_along_axis(bv, o, 1); bi = np.take_along_axis(bi, o, 1); bi[~np.isfinite(bv)] = -1
            out[P][s:s + len(q), :bi.shape[1]] = bi
    return out


# ----------------------------------------------------------------------------------------------------- codes ("arms")
class Arm:
    """A coded copy of the items. Float evaluation: score = off(q) [+ <q, c_a> in IVF] + <qmap(q), Y_i>, where Y already
    holds mult_i * decoded_i (mult = quantised coefficient for joint+, norm for iso). Packed evaluation (timing):
    score = base(q) + mult_i * (byte-LUT sum_i + c0(q))."""
    def __init__(self, name, B, qmap, Y, off=None, bits_code=0, bits_side=0, const_bits=0, **info):
        self.name, self.B, self.qmap, self.Y, self.off = name, B, qmap, Y, off
        self.bits_code, self.bits_side, self.const_bits, self.info = int(bits_code), int(bits_side), int(const_bits), info
        self.codes = self.mult = self.qlut = self.layout = None

    @property
    def bytes_scan(self):
        return (self.bits_code + self.bits_side) / 8.0

    def offv(self, Q):
        return None if self.off is None else self.off(Q)

    def top(self, Q, L):
        return topk(self.qmap(Q), self.Y, min(L, len(self.Y)), self.offv(Q))[0]

    def mem(self, list_bits=0):
        bt = self.bits_code + self.bits_side + list_bits
        return dict(bits_code=self.bits_code, bits_side=self.bits_side, bits_list=list_bits, bits_total=bt, bits_total_ids=bt + 32 * (list_bits > 0),
                    const_bytes=self.const_bits // 8)


def qcoef(f, nb):
    """Per-vector coefficient quantised to nb bits on a log-uniform grid over its [0.5, 99.5] percentile range."""
    if nb >= 32: return f.astype(F32)
    lf = np.log(np.maximum(f, 1e-3)); lo, hi = np.percentile(lf, [0.5, 99.5]); hi = max(hi, lo + 1e-6); K = (1 << nb) - 1
    k = np.clip(np.round((lf - lo) / (hi - lo) * K), 0, K)
    return np.exp(lo + k / K * (hi - lo)).astype(F32)


def sq_steps(e):
    b = np.asarray(e.bits); L = (1 << b).astype(np.float64)
    step = np.where(b > 0, 2.0 * np.asarray(e.scale, np.float64) / L, 0.0); Lh = np.where(b > 0, L / 2 - 0.5, 0.0)
    return step, Lh


def sq_arm(C, name, B, Z, Sx, mu, coef_bits=COEF_BITS, keep_codes=False, chunk=1 << 17, Sq=None):
    """Scalar code (joint / joint+ / rand / iso / pca) of the rows of Z with the moments (Sx, mu); mu = 0 for residuals."""
    t = time.time(); e = build_any(SQ[name], Sx, C.Sq if Sq is None else Sq, mu, B, C.alphas, C.deltas, np.random.default_rng(C.seed))
    t_build = time.time() - t; t = time.time()
    n, d = Z.shape; Y = np.empty((n, d), F32); codes = np.empty((n, d), np.uint8) if keep_codes else None
    mult = np.ones(n, F32) if (name == "joint+" or e.isotropic) else None
    for s in range(0, n, chunk):
        y = e.transform(Z[s:s + chunk])
        if e.isotropic:
            r = np.linalg.norm(y, axis=1, keepdims=True).astype(F32); r[r == 0] = 1.0
            c, yh = quantize_codes(y / r, e.bits, e.scale); mult[s:s + chunk] = r[:, 0]; Y[s:s + chunk] = yh * r
        else:
            c, yh = quantize_codes(y, e.bits, e.scale); Y[s:s + chunk] = yh
            if name == "joint+": mult[s:s + chunk] = (y * yh).sum(1) / np.maximum((yh * yh).sum(1), 1e-30)
        if keep_codes: codes[s:s + chunk] = c
    side = 0
    if name == "joint+": mult = qcoef(mult, coef_bits); Y *= mult[:, None]; side = coef_bits
    if e.isotropic: side = 32
    t_enc = time.time() - t
    zero_mu = not np.any(np.asarray(mu))
    a = Arm(name, B, e.qmap, Y, None if zero_mu else (lambda Q, e=e: np.asarray(Q, F32) @ e.muf), int(np.sum(e.bits)), side,
            32 * (d * d + 2 * d) + (32 << coef_bits if name == "joint+" and coef_bits < 32 else 0), t_build_s=t_build, t_encode_s=t_enc)
    a.e, a.mult, a.codes = e, mult, codes; step, Lh = sq_steps(e)

    def qlut(q, e=e, step=step, Lh=Lh):
        w = e.qmap(q[None])[0].astype(np.float64) * step
        return w, float(np.asarray(q, np.float64) @ e.muf.astype(np.float64)), float(-(w * Lh).sum())
    a.qw = qlut; a.layout = "bitplane"
    return a


class PQc:
    """Plain PQ: k-means (baselines._kmeans) per sub-space, 2^nbits centroids; B bits per dim -> sub-space width nbits / B."""
    def __init__(self, d, B, nbits=8, seed=0, iters=16):
        ds = nbits / B
        if ds != int(ds) or d % int(ds): raise ValueError(f"no PQ layout d={d} B={B} nbits={nbits}")
        self.ds = int(ds); self.nsub = d // self.ds; self.K = 1 << nbits; self.iters = iters; self.rng = np.random.default_rng(seed)
        self.sl = [slice(m * self.ds, (m + 1) * self.ds) for m in range(self.nsub)]

    def fit(self, Z):
        Z = np.asarray(Z, F32); self.cb = [_kmeans(np.ascontiguousarray(Z[:, sl]), self.K, self.iters, self.rng) for sl in self.sl]; return self

    def encode(self, Z, chunk=1 << 17):
        out = np.empty((len(Z), self.nsub), np.uint8)
        for s in range(0, len(Z), chunk):
            z = np.asarray(Z[s:s + chunk], F32)
            for m, sl in enumerate(self.sl): out[s:s + chunk, m] = _nearest(np.ascontiguousarray(z[:, sl]), self.cb[m])
        return out

    def decode(self, A):
        return np.concatenate([self.cb[m][A[:, m]] for m in range(self.nsub)], 1).astype(F32)


class AVQU(AVQPQ):
    """baselines.AVQPQ (unchanged) with the parallel direction given by a separate array V (u = V / |V|): for IVF residual
    coding ScaNN measures the parallel error along the full datapoint x, not along the residual. fit_u copies AVQPQ.fit
    with U supplied; for full-scan coding V = Y reproduces AVQPQ.fit exactly."""
    def fit_u(self, Y, V):
        Y = np.asarray(Y, F32); n, d = Y.shape; self.sl = self._split(d); U = unit(V)
        self.cb = [_kmeans(Y[:, sl], self.K, 10, self.rng) for sl in self.sl]
        A = np.stack([_nearest(Y[:, sl], self.cb[m]) for m, sl in enumerate(self.sl)], 1)
        w = self.eta - 1.0
        for _ in range(self.iters):
            A = self._assign(Y, U, A)
            s = self._par(Y, U, A)
            for m, sl in enumerate(self.sl):
                ym, um = Y[:, sl].astype(np.float64), U[:, sl].astype(np.float64); Cm = self.cb[m]
                t = s - ((ym - Cm[A[:, m]]) * um).sum(1) + (ym * um).sum(1)
                a = A[:, m]; k, ds = self.K, self.ds
                M = np.zeros((k, ds, ds)); b = np.zeros((k, ds)); cnt = np.bincount(a, minlength=k).astype(np.float64)
                np.add.at(M, a, w * um[:, :, None] * um[:, None, :]); np.add.at(b, a, ym + w * t[:, None] * um)
                M += cnt[:, None, None] * np.eye(ds)[None]
                ok = cnt > 0
                newC = Cm.astype(np.float64).copy(); newC[ok] = np.linalg.solve(M[ok], b[ok][..., None])[..., 0]
                self.cb[m] = newC.astype(F32)
                s = s - ((ym - Cm[a]) * um).sum(1) + ((ym - self.cb[m][a]) * um).sum(1)
        return self

    def encode_u(self, Y, V, chunk=1 << 16):
        out = np.empty((len(Y), self.nsub), np.uint8)
        for s0 in range(0, len(Y), chunk):
            y = np.asarray(Y[s0:s0 + chunk], F32); u = unit(V[s0:s0 + chunk])
            A = np.stack([_nearest(y[:, sl], self.cb[m]) for m, sl in enumerate(self.sl)], 1)
            out[s0:s0 + chunk] = self._assign(y, u, A)
        return out


def pq_arm(C, kind, B, Z, mu=None, V=None, ntr=NTR, keep_codes=False, chunk=1 << 17):
    """kind: pq (8-bit sub-codes), pq4 (4-bit sub-codes, fast-scan layout), avq (ScaNN loss, T = AVQ_T, 8-bit), opq
    (non-parametric OPQ, 10 outer iterations, 8-bit). Z: coordinates to code (centred items with mu given, residuals, or
    the uncentred items for full-scan AVQ = ScaNN's MIPS form). V: datapoints whose direction defines AVQ's parallel
    error (default Z)."""
    n, d = Z.shape; idx = sidx(n, ntr, C.seed); t = time.time(); R = None
    if kind in ("pq", "pq4"):
        nb = 8 if kind == "pq" else 4; q = PQc(d, B, nb, C.seed).fit(Z[idx]); t_fit = time.time() - t; t = time.time()
        A = q.encode(Z); Y = q.decode(A); K, nsub, cbits = q.K, q.nsub, 32 * q.K * d
        cb = q.cb; sl = q.sl
    elif kind == "avq":
        if (8 / B) != int(8 / B) or d % int(8 / B): raise ValueError(f"no AVQ layout d={d} B={B}")
        nsub = B * d // 8; m = AVQU(nsub, 8, eta_of(AVQ_T, d), seed=C.seed)
        Vv = Z if V is None else V
        m.fit_u(Z[idx], Vv[idx]); t_fit = time.time() - t; t = time.time()
        A = m.encode_u(Z, Vv); Y = m.decode(A); K, cbits, cb, sl = 256, 32 * 256 * d, m.cb, m.sl
    elif kind == "opq":
        if (8 / B) != int(8 / B) or d % int(8 / B): raise ValueError(f"no OPQ layout d={d} B={B}")
        nsub = B * d // 8; o = OPQ(nsub, 8, outer=10, inner=4, init="random", seed=C.seed).fit(Z[idx]); t_fit = time.time() - t; t = time.time()
        R = o.R; A = np.empty((n, nsub), np.uint8)
        for s in range(0, n, chunk): A[s:s + chunk] = o.encode_rot(np.asarray(Z[s:s + chunk], F32) @ R)
        Y = o.decode(A); K, cbits, cb, sl = 256, 32 * 256 * d + 32 * d * d, o.cb, o.sl
    else:
        raise ValueError(kind)
    t_enc = time.time() - t
    qmap = (lambda Q: np.asarray(Q, F32)) if R is None else (lambda Q, R=R: np.asarray(Q, F32) @ R)
    off = None if mu is None else (lambda Q, mu=np.asarray(mu, F32): np.asarray(Q, F32) @ mu)
    a = Arm(kind, B, qmap, Y, off, A.shape[1] * lg2(K), 0, cbits, t_fit_s=t_fit, t_encode_s=t_enc, train_n=len(idx),
            avq_T=AVQ_T if kind == "avq" else None)
    a.codes = A if keep_codes else None; a.K = K; a.layout = "pq"

    def qlut(q, cb=cb, sl=sl, qmap=qmap, off=off):
        qm = qmap(q[None])[0]; Tsub = np.stack([cb[m] @ qm[s] for m, s in enumerate(sl)])
        return Tsub.astype(np.float64), (0.0 if off is None else float(off(q[None])[0])), 0.0
    a.qw = qlut
    return a


def full_sq(C, name, B, **kw):
    return sq_arm(C, name, B, C.X, C.Sx, C.mu, **kw)


def full_arm(C, name, B, **kw):
    """Full-scan (no IVF) code of the items: SQ codes centred at mu; PQ/OPQ on centred items (+ <q, mu>); AVQ in
    ScaNN's uncentred MIPS form."""
    if name in SQ: return full_sq(C, name, B, **kw)
    if name == "avq": return pq_arm(C, "avq", B, C.X, None, keep_codes=kw.get("keep_codes", False))
    Xc = (C.X - C.mu.astype(F32)).astype(F32)
    a = pq_arm(C, name, B, Xc, C.mu, keep_codes=kw.get("keep_codes", False)); del Xc; return a


def res_arm(C, name, B, R, Sr, X=None, **kw):
    """Residual code for IVF (moments of the residuals, zero centre); AVQ's parallel direction from the datapoint x."""
    if name in SQ: return sq_arm(C, name, B, R, Sr, np.zeros(C.d), **kw)
    return pq_arm(C, name, B, R, None, V=X if name == "avq" else None, keep_codes=kw.get("keep_codes", False))


# ----------------------------------------------------------------------------------------------------- packed layout (timing)
class Packed:
    """Column-major byte layout (nbytes, n) + a 256-entry LUT per stored byte; scan = sum_j T[j, byte_j] (numpy gather).
    Scalar codes: bit-planes (plane p holds bit p of every dim with b_i > p, 8 dims per byte, little-endian) ->
    sum(b_i)/8 bytes per item (+ byte padding per plane). PQ: one byte per 8-bit sub-code, two 4-bit sub-codes per byte."""
    def __init__(self, arm, rows=None):
        A = arm.codes if rows is None else arm.codes[rows]; self.kind = arm.layout; self.arm = arm
        if self.kind == "bitplane":
            bits = np.asarray(arm.e.bits); cols = []; self.groups = []
            for p in range(int(bits.max())):
                dims = np.nonzero(bits > p)[0]
                cols.append(np.packbits(((A[:, dims] >> p) & 1).astype(np.uint8), axis=1, bitorder="little")); self.groups.append((p, dims))
            self.CT = np.ascontiguousarray(np.concatenate(cols, 1).T)
        else:
            if arm.K == 256: self.CT = np.ascontiguousarray(A.T)
            else:
                A2 = A if A.shape[1] % 2 == 0 else np.concatenate([A, np.zeros((len(A), 1), np.uint8)], 1)
                self.CT = np.ascontiguousarray((A2[:, 0::2] | (A2[:, 1::2] << 4)).T)
        self.nbytes, self.n = self.CT.shape
        self.mult = None if arm.mult is None else (arm.mult if rows is None else arm.mult[rows])

    def lut(self, q):
        """(T (nbytes, 256) float32, base, c0) for query q: score = base + mult * (scan + c0)."""
        w, base, c0 = self.arm.qw(q)
        if self.kind == "bitplane":
            Ts = []
            for p, dims in self.groups:
                v = np.zeros(-(-len(dims) // 8) * 8); v[:len(dims)] = w[dims] * (1 << p); Ts.append(v.reshape(-1, 8) @ BITS8)
            return np.concatenate(Ts).astype(F32), base, c0
        if self.arm.K == 256: return w.astype(F32), base, c0
        Tw = w if w.shape[0] % 2 == 0 else np.concatenate([w, np.zeros((1, 16))]); c = np.arange(256)
        return (Tw[0::2][:, c & 15] + Tw[1::2][:, c >> 4]).astype(F32), base, c0

    def scores(self, q, cols=None, extra=None):
        T, base, c0 = self.lut(q); CT = self.CT if cols is None else self.CT[:, cols]
        s = T[0][CT[0]]
        for j in range(1, self.nbytes): s += T[j][CT[j]]
        if c0: s += F32(c0)
        if self.mult is not None: s *= (self.mult if cols is None else self.mult[cols])
        if base: s += F32(base)
        if extra is not None: s += extra
        return s


def pack_check(C, arm, rows, P, nq=4):
    """Known-answer check: packed byte-LUT scores vs the float evaluation, max |diff| / std(score)."""
    err = 0.0
    for q in C.Qt[:nq]:
        ref = arm.Y[rows] @ arm.qmap(q[None])[0] + (0.0 if arm.off is None else float(arm.off(q[None])[0]))
        err = max(err, float(np.abs(P.scores(q) - ref).max() / max(ref.std(), 1e-30)))
    return err


def time_scan(C, P, nq=7):
    """Single-query wall time (s, min over nq queries) of the packed scan over P.n items + the top-100 selection."""
    qs = C.Qt[:nq]; ts = []
    P.scores(qs[0])
    for q in qs:
        t = time.perf_counter(); s = P.scores(q); np.argpartition(-s, min(99, len(s) - 1))[:100]; ts.append(time.perf_counter() - t)
    return float(np.min(ts))


def time_rerank(C, L, nq=7):
    """Wall time (s, min over nq queries) of the exact float rerank of L random candidates (gather L rows + dot + sort)."""
    rng = np.random.default_rng(0); ts = []
    for q in C.Qt[:nq]:
        ids = rng.choice(C.n, min(L, C.n), replace=False)
        t = time.perf_counter(); s = C.X[ids] @ q; ids[np.argsort(-s)[:10]]; ts.append(time.perf_counter() - t)
    return float(np.min(ts))


# ----------------------------------------------------------------------------------------------------- IVF evaluation rows
def ivf_rows(C, ivf, arm, qc, rank, cum, Ps, L=100, **kw):
    """Rows per nprobe: recall (val + test), candidates and bytes per query, memory. Returns {P: metrics}."""
    t = time.time(); out = ivf_topk(arm.qmap(C.Qall), arm.Y, qc, rank, ivf.a, Ps, L); t_eval = time.time() - t
    res = {}; lb = lg2(ivf.nlist); fb = C.n * C.d * 4.0
    for P in Ps:
        m, _, _ = metrics(C, out[P]); cand = float(cum[C.nv:, P - 1].mean()); bc = cand * arm.bytes_scan
        bq = bc + ivf.nlist * C.d * 4.0 + L * C.d * 4.0; mm = arm.mem(lb); mm["const_bytes"] += ivf.nlist * C.d * 4
        put(C, method=arm.name, B=arm.B, nlist=ivf.nlist, nprobe=P, cand_q=cand, bytes_codes_q=bc, bytes_q=bq, bytes_frac_float=bq / fb,
            t_eval_batch_s=t_eval, **mm, **kw, **m)
        res[P] = m
    return res


def pick_P(res, key="r10_rerank100_val", frac=0.95):
    """Smallest nprobe whose val metric reaches frac x the best over the grid (chosen on Q_val)."""
    top = max(v[key] for v in res.values())
    return min(P for P, v in res.items() if v[key] >= frac * top)


def ivf_setup(C, nlist, X=None, train=None):
    X = C.X if X is None else X; ivf = IVFx(X, nlist, C.seed, train)
    R = ivf.residual(X); rows = np.arange(len(X)) if train is None else train
    Sr = second_moment(R[rows], np.zeros(C.d))
    return ivf, R, Sr


# ======================================================================================================= directions
def ivf_family(C, nlist, methods=("joint", "joint+", "rand", "iso", "pq", "avq"), Bs=(1, 2)):
    ivf, R, Sr = ivf_setup(C, nlist); qc, rank, cum = ivf.probe(C.Qall); Ps = ps_for(ivf.nlist)
    put(C, kind="ivf_build", nlist=ivf.nlist, nlist_req=nlist, t_build_s=ivf.t_build, list_max=int(ivf.sizes.max()),
        list_min=int(ivf.sizes.min()), list_cv=float(ivf.sizes.std() / ivf.sizes.mean()), **thr())
    for B in Bs:
        for meth in methods:
            try:
                arm = res_arm(C, meth, B, R, Sr, C.X)
            except ValueError as ex:            # PQ layout impossible for this d: say so in a row
                put(C, method=meth, B=B, nlist=ivf.nlist, skipped=str(ex)); continue
            ivf_rows(C, ivf, arm, qc, rank, cum, Ps, coding="residual"); del arm
        a = full_sq(C, "joint", B); m, _, _ = metrics(C, a.top(C.Qall, 100))
        put(C, method="joint", B=B, nlist=0, nprobe=0, coding="direct_fullscan", bytes_q=C.n * a.bytes_scan + 100 * C.d * 4.0, **a.mem(), **m)


@D("Z01", "IVF(1024) + residual joint/joint+ codes + float rerank: recall vs nprobe vs bytes scanned; vs IVF-PQ, IVF-AVQ, IVF-rand, IVF-iso")
def z01(C):
    ivf_family(C, 1024)


@D("Z02", "IVF(4096) as Z01 (list-count effect)")
def z02(C):
    ivf_family(C, 4096)


@D("Z03", "scan throughput on CPU (numpy proxy, byte-LUT over packed layouts): SQ 1/2/4/8-bit, joint 1/2-bit, PQ 8-bit LUT, PQ 4-bit fast-scan layout, float")
def z03(C):
    nt = min(C.n, 200_000); rows = np.arange(nt); T0 = dict(n_timed=nt, **thr())
    Xs = np.ascontiguousarray(C.X[:nt]); qs = C.Qt[:7]
    # review fix: every Z03 kernel now includes the top-100 selection, as time_scan does for the byte-LUT arms (before, the
    # float / u8 / unpack kernels were timed without it, a bias against the code arms)
    t = np.min([tmed(lambda q=q: top100(Xs @ q), 3) for q in qs[:3]]); put(C, kernel="f32_gemv", method="float", B=32, bytes_item=4 * C.d, ns_item=1e9 * t / nt, items_per_s=nt / t, GBps=4 * C.d * nt / t / 1e9, with_top100=1, **T0)
    Qb = np.ascontiguousarray(C.Qt[:64]); t = tmed(lambda: top100(Qb @ Xs.T), 3)
    put(C, kernel="f32_gemm_batch64", method="float", B=32, bytes_item=4 * C.d, ns_item=1e9 * t / nt / 64, items_per_s=64 * nt / t, **T0)
    Sxs = C.Sx
    for name, B in (("rand", 1), ("rand", 2), ("rand", 4), ("rand", 8), ("joint", 1), ("joint", 2), ("joint+", 2), ("iso", 2)):
        a = sq_arm(C, name, B, Xs, Sxs, C.mu, keep_codes=True); P = Packed(a); err = pack_check(C, a, rows, P); t = time_scan(C, P)
        put(C, kernel="bytelut_bitplane", method=name, B=B, bytes_item=P.nbytes + a.bits_side / 8, ns_item=1e9 * t / nt, items_per_s=nt / t,
            GBps=P.nbytes * nt / t / 1e9, max_rel_err=err, **T0)
        if name == "rand" and B == 8:          # byte-aligned 8-bit codes: uint8 -> float32 cast + BLAS gemv
            step, Lh = sq_steps(a.e); A8 = a.codes
            def u8(q, a=a, step=step, Lh=Lh, A8=A8):
                w = (a.e.qmap(q[None])[0] * step).astype(F32); return A8 @ w + F32(-(w * Lh).sum() + q @ a.e.muf)
            ref = a.Y @ a.e.qmap(qs[0][None])[0] + qs[0] @ a.e.muf; err = float(np.abs(u8(qs[0]) - ref).max() / ref.std())
            t = np.min([tmed(lambda q=q: top100(u8(q)), 3) for q in qs[:3]])
            put(C, kernel="u8_cast_gemv", method=name, B=B, bytes_item=C.d, ns_item=1e9 * t / nt, items_per_s=nt / t, max_rel_err=err, **T0)
        if name == "joint" and B == 1:         # bit-plane unpack + gemv (alternative numpy kernel)
            CTr = np.ascontiguousarray(P.CT.T)
            def unp(q, P=P, CTr=CTr):
                T, base, c0 = P.lut(q); return (np.unpackbits(CTr, axis=1, bitorder="little").astype(F32) @ T[:, [1, 2, 4, 8, 16, 32, 64, 128]].reshape(-1)) + F32(base + c0)
            ref = P.scores(qs[0]); err = float(np.abs(unp(qs[0]) - ref).max() / ref.std())
            t = np.min([tmed(lambda q=q: top100(unp(q)), 3) for q in qs[:3]])
            put(C, kernel="unpack_gemv", method=name, B=B, bytes_item=P.nbytes, ns_item=1e9 * t / nt, items_per_s=nt / t, max_rel_err=err, **T0)
        del a, P
    Xc = (Xs - C.mu.astype(F32)).astype(F32)
    for kind, B in (("pq", 1), ("pq", 2), ("pq4", 1), ("pq4", 2)):
        try:
            a = pq_arm(C, kind, B, Xc, C.mu, ntr=20000, keep_codes=True)
        except ValueError as ex:
            put(C, kernel="bytelut_pq", method=kind, B=B, skipped=str(ex)); continue
        P = Packed(a); err = pack_check(C, a, rows, P); t = time_scan(C, P)
        put(C, kernel="bytelut_pq" if kind == "pq" else "bytelut_pq4_pairs", method=kind, B=B, bytes_item=P.nbytes, ns_item=1e9 * t / nt,
            items_per_s=nt / t, GBps=P.nbytes * nt / t / 1e9, max_rel_err=err, pq_quick_fit=1, **T0)


@D("Z04", "encoding cost (items/s) and training time of every method (moments + basis, or codebook fit)")
def z04(C):
    t = time.time(); second_moment(C.X, C.mu); t_mom = time.time() - t
    ne = min(C.n, 50_000); Z = np.ascontiguousarray(C.X[:ne]); T0 = dict(n_encoded=ne, t_moments_full_s=t_mom, **thr())
    for B in (1, 2):
        for name in ("rand", "iso", "pca", "joint", "joint+"):
            a = sq_arm(C, name, B, Z, C.Sx, C.mu)
            put(C, method=name, B=B, t_train_s=a.info["t_build_s"], t_encode_s=a.info["t_encode_s"], items_per_s=ne / a.info["t_encode_s"],
                est_full_encode_s=C.n * a.info["t_encode_s"] / ne, **T0); del a
        Zc = (Z - C.mu.astype(F32)).astype(F32)
        for kind in ("pq", "pq4", "opq", "avq"):
            try:
                a = pq_arm(C, kind, B, Z if kind == "avq" else Zc, None if kind == "avq" else C.mu, ntr=Z04_NTR)
            except ValueError as ex:
                put(C, method=kind, B=B, skipped=str(ex)); continue
            put(C, method=kind, B=B, t_train_s=a.info["t_fit_s"], train_n=a.info["train_n"], t_encode_s=a.info["t_encode_s"],
                items_per_s=ne / a.info["t_encode_s"], est_full_encode_s=C.n * a.info["t_encode_s"] / ne, **T0); del a


@D("Z05", "full memory table on the IVF(1024) pipeline (code + side + list id + ids + constants) at the val-chosen nprobe")
def z05(C):
    ivf, R, Sr = ivf_setup(C, 1024); qc, rank, cum = ivf.probe(C.Qall); Ps = ps_for(ivf.nlist); lb = lg2(ivf.nlist)
    put(C, method="float_fullscan", B=32, bits_code=32 * C.d, bits_side=0, bits_list=0, bits_total=32 * C.d, const_bytes=0, r10=1.0, r10_rerank100=1.0)
    for B in (1, 2):
        for meth in ("joint", "joint+", "rand", "iso", "pq", "opq", "avq"):
            if meth == "opq" and B > 1 and C.d > 1000:
                put(C, method=meth, B=B, skipped="grid reduced: OPQ B=2 at d > 1000 exceeds the 4 h budget (V04 covers OPQ)"); continue
            try:
                arm = res_arm(C, meth, B, R, Sr, C.X)
            except ValueError as ex:
                put(C, method=meth, B=B, skipped=str(ex)); continue
            out = ivf_topk(arm.qmap(C.Qall), arm.Y, qc, rank, ivf.a, Ps, 100)
            res = {P: metrics(C, out[P])[0] for P in Ps}; P = pick_P(res)
            cand = float(cum[C.nv:, P - 1].mean()); mm = arm.mem(lb); const = mm["const_bytes"] + ivf.nlist * C.d * 4
            put(C, method=meth, B=B, nlist=ivf.nlist, nprobe_val=P, cand_q=cand, bytes_q=cand * arm.bytes_scan + ivf.nlist * C.d * 4.0 + 400.0 * C.d,
                **{**mm, "const_bytes": const}, bytes_item_amort=mm["bits_total_ids"] / 8 + const / C.n, **res[P]); del arm, out


@D("Z06", "Pareto: recall@10 after rerank vs QPS (numpy proxy, full scan) and vs bytes scanned; joint/joint+ vs rand/iso/PQ/PQ4/float")
def z06(C):
    nt = min(C.n, 100_000); rows = np.arange(nt); Ls = (10, 20, 50, 100, 200, 500); Lmax = min(C.n, 500); pts = []
    trr = {L: time_rerank(C, L) for L in Ls}
    Xs = np.ascontiguousarray(C.X[:nt]); tf = np.min([tmed(lambda q=q: np.argpartition(-(Xs @ q), 9)[:10], 3) for q in C.Qt[:3]]) * C.n / nt
    put(C, method="float", B=32, L=0, r10=1.0, r10_val=1.0, qps_proxy=1 / tf, ms_q=1e3 * tf, bytes_q=4.0 * C.n * C.d, **thr())
    pts.append(("float", 32, 0, 1.0, 1 / tf, 4.0 * C.n * C.d))
    for name, B in (("joint", 1), ("joint", 2), ("joint", 4), ("joint+", 1), ("joint+", 2), ("rand", 1), ("rand", 2), ("rand", 4),
                    ("iso", 1), ("iso", 2), ("pq", 1), ("pq", 2), ("pq4", 1), ("pq4", 2)):
        try:
            a = full_arm(C, name, B, keep_codes=True)
        except ValueError as ex:
            put(C, method=name, B=B, skipped=str(ex)); continue
        pv, pt = pos_of(C, a.top(C.Qall, Lmax)); P = Packed(a, rows); err = pack_check(C, a, rows, P)
        ts = time_scan(C, P) * C.n / nt
        for L in Ls:
            if L > Lmax: continue
            tq = ts + (trr[L] if L > 10 else 0.0); bq = C.n * a.bytes_scan + (L * C.d * 4.0 if L > 10 else 0.0)
            put(C, method=name, B=B, L=L, r10_val=rec(pv, L), r10=rec(pt, L), qps_proxy=1 / tq, ms_q=1e3 * tq, bytes_q=bq,
                scan_extrapolated_from=nt, max_rel_err=err, **a.mem(), **thr())
            pts.append((name, B, L, rec(pv, L), 1 / tq, bq))
        del a, P
    for cost, ci, better in (("qps", 4, lambda x, y: x >= y), ("bytes", 5, lambda x, y: x <= y)):
        for p in pts:      # non-dominated on (val recall, cost): chosen on Q_val
            dom = any(o[3] >= p[3] and better(o[ci], p[ci]) and (o[3] > p[3] or o[ci] != p[ci]) for o in pts)
            if not dom: put(C, kind=f"pareto_val_{cost}", method=p[0], B=p[1], L=p[2], r10_val=p[3], qps_proxy=p[4], bytes_q=p[5])


@D("Z07", "cascade: joint 1-bit filter -> joint 4-bit refine -> float rerank vs one stage (1- or 2-bit scan + float rerank) at equal bytes/query")
def z07(C):
    nd = C.n * C.d
    for meth in ("joint", "rand"):
        a1 = full_sq(C, meth, 1); a4 = full_sq(C, meth, 4); a2 = full_sq(C, meth, 2); Lmax = min(C.n, 5000)
        I1 = a1.top(C.Qall, Lmax); Qm4 = a4.qmap(C.Qall); off4 = a4.offv(C.Qall)
        Ls1 = min(C.n, 2000); pos_s = {1: pos_of(C, I1[:, :Ls1]), 2: pos_of(C, a2.top(C.Qall, Ls1))}
        for L1 in (200, 1000, 5000):
            if L1 > Lmax: continue
            for L2 in (20, 50, 100):
                if L2 >= L1: continue
                I2 = refine(Qm4, a4.Y, off4, I1[:, :L1], L2); pv, pt = pos_of(C, I2)
                bq = nd / 8 + L1 * a4.bits_code / 8 + L2 * C.d * 4.0
                put(C, method=meth, kind="cascade_1b_4b_float", L1=L1, L2=L2, bytes_q=bq, bits_mem=a1.bits_code + a4.bits_code,
                    unequal_memory=1, r10_val=rec(pv, L2), r10=rec(pt, L2))      # review: equal bytes/query, NOT equal memory (A1)
                for Bs in (1, 2):
                    Ls = int(round((bq - nd * Bs / 8) / (4.0 * C.d)))
                    if Ls < 10 or Ls > Ls1:
                        put(C, method=meth, kind=f"single_{Bs}b_float", L1=L1, L2=L2, bytes_q=bq, skipped=f"matched L={Ls} outside [10, {Ls1}]"); continue
                    pv, pt = pos_s[Bs]
                    put(C, method=meth, kind=f"single_{Bs}b_float", L1=L1, L2=L2, L=Ls, bytes_q=nd * Bs / 8 + Ls * C.d * 4.0,
                        bits_mem=Bs * C.d, r10_val=rec(pv, Ls), r10=rec(pt, Ls))
        del a1, a4, a2, I1


@D("Z08", "query LUT quantisation for scalar codes (4-bit sub-codes = 4 code bits, faiss fast-scan style 8/6/4-bit LUT entries): recall loss")
def z08(C):
    for meth, B in (("joint", 1), ("joint", 2), ("rand", 1), ("rand", 2)):
        a = full_sq(C, meth, B, keep_codes=True); e = a.e; step, Lh = sq_steps(e); bits = np.asarray(e.bits)
        order = [(p, np.nonzero(bits > p)[0]) for p in range(int(bits.max()))]       # plane-major bit order
        Bt = sum(len(dm) for _, dm in order); G = -(-Bt // 4)
        Qm = e.qmap(C.Qall).astype(np.float64); W = Qm * step[None]; base = C.Qall.astype(np.float64) @ e.muf.astype(np.float64)
        c0 = -(W * Lh[None]).sum(1)
        V = np.zeros((len(Qm), 4 * G)); j = 0
        for p, dm in order: V[:, j:j + len(dm)] = W[:, dm] * (1 << p); j += len(dm)
        LUT = np.einsum("mgb,bc->mgc", V.reshape(len(Qm), G, 4), NIB)                   # (m, G, 16) exact partial scores

        NB = np.zeros((C.n, G), np.uint8); nw = np.array([1, 2, 4, 8], np.uint8)
        for s in range(0, C.n, 1 << 16):                                                # 4-bit sub-codes of every item
            t = min(C.n, s + (1 << 16)); bb = np.zeros((t - s, 4 * G), np.uint8); j = 0
            for p, dm in order: bb[:, j:j + len(dm)] = (a.codes[s:t][:, dm] >> p) & 1; j += len(dm)
            NB[s:t] = bb.reshape(t - s, G, 4) @ nw
        lo = LUT.min(2, keepdims=True); add = (base + c0 + lo[:, :, 0].sum(1)).astype(F32); go = 16 * np.arange(G)[None]
        xch = max(256, (1 << 25) // (16 * G))

        def onehot(s, t):
            O = np.zeros((t - s, 16 * G), F32); np.put_along_axis(O, NB[s:t].astype(np.int64) + go, 1.0, 1); return O
        t = min(C.n, xch); ref = (a.Y[:t] @ e.qmap(C.Qall[:8]).T).T + (C.Qall[:8] @ e.muf)[:, None]     # known answer
        Sf = (LUT[:8] - lo[:8]).reshape(8, 16 * G).astype(F32) @ onehot(0, t).T + add[:8, None]
        chk = float(np.abs(Sf - ref).max() / ref.std())
        m0 = metrics(C, a.top(C.Qall, 100))[0]
        put(C, method=meth, B=B, lut_bits=0, scan="decoded_float (== float LUT)", groups=G, float_lut_check=chk, **m0)
        for qb in (8, 6, 4):
            dl = np.maximum((LUT.max(2, keepdims=True) - lo).max(1, keepdims=True) / ((1 << qb) - 1), 1e-30)
            TqF = np.round((LUT - lo) / dl).reshape(len(Qm), 16 * G).astype(F32); sc = dl[:, 0, 0].astype(F32); Ib = Vb = None
            for s in range(0, C.n, xch):
                t = min(C.n, s + xch); S = (TqF @ onehot(s, t).T) * sc[:, None] + add[:, None]; kk = min(100, t - s)
                p = np.argpartition(-S, kk - 1, 1)[:, :kk]; v = np.take_along_axis(S, p, 1); p = p + s
                if Ib is None: Ib, Vb = p, v
                else:
                    Vb = np.concatenate([Vb, v], 1); Ib = np.concatenate([Ib, p], 1); L = min(100, Vb.shape[1])
                    p2 = np.argpartition(-Vb, L - 1, 1)[:, :L]; Vb = np.take_along_axis(Vb, p2, 1); Ib = np.take_along_axis(Ib, p2, 1)
            o = np.argsort(-Vb, 1, kind="stable"); I = np.take_along_axis(Ib, o, 1)
            put(C, method=meth, B=B, lut_bits=qb, scan="nibble_lut", groups=G, **metrics(C, I)[0])
        del a


ARMS2 = (("joint", 1), ("joint", 2), ("joint+", 1), ("joint+", 2), ("rand", 1), ("rand", 2), ("iso", 1), ("iso", 2), ("pq", 1), ("pq", 2))
DEPTHS = (10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000)


@D("Z09", "float vector reads at rerank (disk cost model): smallest depth L reaching r10 >= 0.90/0.95/0.99 on Q_val, per method")
def z09(C):
    pg = -(-4 * C.d // 4096)
    for name, B in ARMS2:
        try:
            a = full_arm(C, name, B)
        except ValueError as ex:
            put(C, method=name, B=B, skipped=str(ex)); continue
        Lmax = min(C.n, DEPTHS[-1]); pv, pt = pos_of(C, a.top(C.Qall, Lmax)); grid = [L for L in DEPTHS if L <= Lmax]
        put(C, method=name, B=B, kind="curve", **{f"rr_L{L}": rec(pt, L) for L in grid}, **{f"rrv_L{L}": rec(pv, L) for L in grid}, **a.mem())
        for tgt in (0.90, 0.95, 0.99):
            ok = [L for L in grid if rec(pv, L) >= tgt]; L = ok[0] if ok else grid[-1]
            put(C, method=name, B=B, target=tgt, reached_val=bool(ok), L_star=L, float_reads_q=L, float_bytes_q=4.0 * C.d * L, pages_4k_q=L * pg,
                r10_val=rec(pv, L), r10=rec(pt, L), **a.mem())
        del a


@D("Z10", "optimal (B, L) under a per-query budget (bytes scanned; numpy-proxy latency model), chosen on Q_val, per dataset")
def z10(C):
    nt = min(C.n, 100_000); rows = np.arange(nt); grid = [L for L in DEPTHS if L <= min(C.n, 1000)]
    a = full_sq(C, "joint", 2, keep_codes=True); P = Packed(a, rows); ns_byte = time_scan(C, P) / (nt * P.nbytes); del a, P
    ns_rr = time_rerank(C, 200) / 200; t_float = np.min([tmed(lambda q=q: C.X[:nt] @ q, 3) for q in C.Qt[:3]]) * C.n / nt
    put(C, kind="cost_model", ns_per_scan_byte=1e9 * ns_byte, ns_per_rerank_item=1e9 * ns_rr, ms_float_fullscan=1e3 * t_float, **thr())
    cand = []
    for meth in ("joint", "rand"):
        for B in (1, 2, 3, 4):
            a = full_sq(C, meth, B); pv, pt = pos_of(C, a.top(C.Qall, grid[-1]))
            for L in grid:
                by = C.n * a.bits_code / 8 + 4.0 * C.d * L; tm = C.n * a.bits_code / 8 * ns_byte + L * ns_rr
                cand.append((meth, B, L, by, tm, rec(pv, L), rec(pt, L)))
            del a
    fb = 4.0 * C.n * C.d; tmin = min(c[4] for c in cand)     # time budgets relative to the cheapest code config (the numpy
    # byte-LUT scan is slower than BLAS float GEMV, so fractions of the float scan time would admit nothing; see Z03)
    for kind, ci, budgets in (("bytes", 3, [fb * f for f in (1 / 24, 1 / 12, 1 / 6, 1 / 4)]), ("time_proxy", 4, [tmin * f for f in (1.25, 1.5, 2.0, 4.0)])):
        for bud in budgets:
            for meth in ("joint", "rand", "any"):
                ok = [c for c in cand if c[ci] <= bud and (meth == "any" or c[0] == meth)]
                if not ok:
                    put(C, kind=f"budget_{kind}", budget=bud, family=meth, skipped="nothing fits"); continue
                b = max(ok, key=lambda c: (c[5], -c[ci]))
                put(C, kind=f"budget_{kind}", budget=bud if ci == 3 else 1e3 * bud, budget_unit="bytes" if ci == 3 else "ms",
                    budget_frac_float=bud / (fb if ci == 3 else t_float), budget_x_tmin=None if ci == 3 else bud / tmin, family=meth,
                    method=b[0], B=b[1], L=b[2], bytes_q=b[3], t_proxy_ms=1e3 * b[4], r10_val=b[5], r10=b[6])


@D("Z11", "batched vs single-query throughput (numpy proxy): float GEMM, decode-once-per-batch scalar code + GEMM, byte-LUT single")
def z11(C):
    nt = min(C.n, 200_000); rows = np.arange(nt); a = full_sq(C, "joint", 2, keep_codes=True); step, Lh = sq_steps(a.e)
    P = Packed(a, rows); t1 = time_scan(C, P); T0 = dict(n_timed=nt, **thr())
    put(C, mode="bytelut_single", batch=1, qps_proxy=1 / (t1 * C.n / nt), ms_q=1e3 * t1 * C.n / nt, **T0)
    Xs = np.ascontiguousarray(C.X[:nt]); A = a.codes[:nt]; stepf, Lhf = step.astype(F32), Lh.astype(F32); xch = 1 << 15
    for b in (1, 4, 16, 64, 256):
        Qb = np.ascontiguousarray(C.Qt[np.arange(b) % len(C.Qt)])

        def fl(Qb=Qb):
            S = Qb @ Xs.T; return np.argpartition(-S, 99, 1)[:, :100]

        def dec(Qb=Qb):
            Qm = a.e.qmap(Qb); out = []
            for s in range(0, nt, xch):
                Yc = (A[s:s + xch].astype(F32) - Lhf) * stepf; out.append(Qm @ Yc.T)
            S = np.concatenate(out, 1); return np.argpartition(-S, 99, 1)[:, :100]
        for mode, f in (("float_gemm", fl), ("sq_decode_gemm", dec)):
            t = tmed(f, 3); tq = t / b * C.n / nt
            put(C, mode=mode, batch=b, qps_proxy=1 / tq, ms_q=1e3 * tq, bytes_item=(4 * C.d if mode == "float_gemm" else a.bits_code / 8), **T0)


@D("Z12", "index build: time to learn the joint basis (moments + eigh + bits) vs d, and on this dataset")
def z12(C):
    t = time.time(); Sx = second_moment(C.X, C.mu); t_mx = time.time() - t; t = time.time(); second_moment(C.Qc[:90000]); t_mq = time.time() - t
    for meth in ("rand", "pca_qaware", "joint_qaware"):
        for B in (1, 2):
            tb = tmed(lambda: build_any(meth, Sx, C.Sq, C.mu, B, C.alphas, C.deltas, np.random.default_rng(0)), 3, 0)
            put(C, kind="dataset", method=meth, B=B, dim=C.d, t_basis_s=tb, t_moments_items_s=t_mx, t_moments_queries_s=t_mq, **thr())
    rng = np.random.default_rng(C.seed)
    for dd in (64, 128, 256, 512, 1024, 1536, 2048):
        U1 = np.linalg.qr(rng.standard_normal((dd, dd)))[0]; U2 = np.linalg.qr(rng.standard_normal((dd, dd)))[0]
        lam = np.arange(1, dd + 1.0) ** -1.0; Sxs = (U1 * lam) @ U1.T; Sqs = (U2 * lam ** 1.5) @ U2.T + 1e-6 * np.eye(dd)
        for meth in ("rand", "pca_qaware", "joint_qaware"):
            tb = tmed(lambda: build_any(meth, Sxs, Sqs, np.zeros(dd), 2, C.alphas, C.deltas, np.random.default_rng(0)), 3 if dd <= 1024 else 1, 0)
            put(C, kind="synthetic_moments", method=meth, B=2, dim=dd, t_basis_s=tb, **thr())


def split_new(C, mode, frac=0.1):
    if mode == "random": return sidx(C.n, int(frac * C.n), C.seed + 7)
    w, U = np.linalg.eigh(C.Sx); v = U[:, -1]; pr = (C.X - C.mu.astype(F32)) @ v.astype(F32)
    return np.sort(np.argsort(-pr)[:int(frac * C.n)])


@D("Z13", "index update: add 10% new items (random / shifted along the top PC) coded with the old basis, centroids, clip ranges")
def z13(C):
    for mode in ("random", "shift_pc1"):
        new = split_new(C, mode); isnew = np.zeros(C.n, bool); isnew[new] = True; old = np.nonzero(~isnew)[0]
        Xo = C.X[old]; mu_o = Xo.mean(0).astype(np.float64); Sx_o = second_moment(Xo, mu_o); del Xo
        nm_t = isnew[C.gt[:, :10]]; T0 = dict(split=mode, new_frac_in_gt10=float(nm_t.mean()))
        for meth in ("joint", "rand"):
            for B in (1, 2):
                for basis, (Sx, mu) in (("old", (Sx_o, mu_o)), ("rebuilt", (C.Sx, C.mu))):
                    a = sq_arm(C, meth, B, C.X, Sx, mu); m, pv, pt = metrics(C, a.top(C.Qall, 100))
                    hit_new = float(((pt < 100) & nm_t).sum() / max(1, nm_t.sum()))
                    put(C, method=meth, B=B, index="fullscan", basis=basis, rr100_new_items=hit_new, **T0, **m); del a
        for basis, train in (("old", old), ("rebuilt", None)):
            ivf, R, Sr = ivf_setup(C, 1024, train=train); qc, rank, cum = ivf.probe(C.Qall)
            a = res_arm(C, "joint", 2, R, Sr); out = ivf_topk(a.qmap(C.Qall), a.Y, qc, rank, ivf.a, (16, 64), 100)
            for P in (16, 64):
                m, pv, pt = metrics(C, out[P]); hit_new = float(((pt < 100) & nm_t).sum() / max(1, nm_t.sum()))
                put(C, method="joint", B=2, index="ivf", nlist=ivf.nlist, nprobe=P, basis=basis, rr100_new_items=hit_new, **T0, **m)
            del a, R, out


@D("Z14", "delete 10% / 30% of the items (random / one side of PC1): stale Sx, mu (no rebuild) vs rebuilt basis")
def z14(C):
    for mode in ("random", "shift_pc1"):
        for frac in (0.1, 0.3):
            gone = split_new(C, mode, frac); keep = np.setdiff1d(np.arange(C.n), gone)
            S = subctx(C, C.X[keep], C.Qc[:90000], C.Qv, C.Qt)
            dS = float(np.linalg.norm(S.Sx - C.Sx) / np.linalg.norm(S.Sx)); dmu = float(np.linalg.norm(S.mu - C.mu) / np.sqrt(np.trace(S.Sx)))
            for meth in ("joint", "rand"):
                for B in (1, 2):
                    for basis, (Sx, mu) in (("stale", (C.Sx, C.mu)), ("rebuilt", (S.Sx, S.mu))):
                        a = sq_arm(S, meth, B, S.X, Sx, mu); m = metrics(S, a.top(S.Qall, 100))[0]
                        put(C, method=meth, B=B, delete_mode=mode, delete_frac=frac, nitems_left=len(keep), basis=basis, rel_dSx=dS, rel_dmu=dmu, **m); del a
            del S


BENCH_SRC = r'''
import sys, json, time, numpy as np
sp = json.loads(sys.argv[1]); n, d, nb, b = sp["n"], sp["d"], sp["nbytes"], sp["batch"]
rng = np.random.default_rng(0); F = np.float32
Y = rng.standard_normal((n, d)).astype(F); A = rng.integers(0, 256, (n, d), dtype=np.uint8)
CT = rng.integers(0, 256, (nb, n), dtype=np.uint8); T = rng.standard_normal((nb, 256)).astype(F); Q = rng.standard_normal((b, d)).astype(F)
def tm(f, r=5):
    f(); ts = []
    for _ in range(r):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.min(ts))
def lut():
    s = T[0][CT[0]]
    for j in range(1, nb): s += T[j][CT[j]]
    return s
w = Q[0]
r = dict(f32_gemv_single=tm(lambda: Y @ w) / n, f32_gemm_batch=tm(lambda: Q @ Y.T) / (n * b),
         u8_decode_gemm_batch=tm(lambda: Q @ A.astype(F).T) / (n * b), bytelut_single=tm(lut) / n,
         argpartition_single=tm(lambda: np.argpartition(Y[:, 0], 99)) / n)
print("BENCH" + json.dumps(r))
'''


@D("Z15", "CPU thread sensitivity (1/2/4 BLAS threads, subprocesses): float GEMV/GEMM, uint8 decode + GEMM, byte-LUT scan")
def z15(C):
    nt = int(min(C.n, 100_000, (1 << 27) // (4 * C.d))); a = full_sq(C, "joint", 2); nbytes = int(np.ceil(a.bits_code / 8)) + 8; del a
    spec = json.dumps(dict(n=nt, d=C.d, nbytes=nbytes, batch=64))
    for t in (1, 2, 4):
        env = dict(os.environ, OMP_NUM_THREADS=str(t), OPENBLAS_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t))
        p = subprocess.run([sys.executable, "-c", BENCH_SRC, spec], env=env, capture_output=True, text=True, timeout=3600)
        if p.returncode != 0: raise RuntimeError(f"bench rc={p.returncode}: {p.stderr[-500:]}")
        r = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith("BENCH")][-1][5:])
        for k, v in r.items():
            put(C, kernel=k, threads=t, ns_item=1e9 * v, items_per_s=1 / v, n_timed=nt, dim=C.d, nbytes_item=nbytes, cpus=os.cpu_count(),
                numpy_proxy=1, random_content=1)


@D("Z16", "IVF residual + per-vector coefficient (H08 + E03): none / 4-bit / float32 coefficient on residual joint and rand codes")
def z16(C):
    ivf, R, Sr = ivf_setup(C, 1024); qc, rank, cum = ivf.probe(C.Qall); Ps = sorted({16, 64, ivf.nlist} & set(range(1, ivf.nlist + 1)))
    for B in (1, 2):
        for meth, cb in (("joint", 0), ("joint+", 4), ("joint+", 32), ("rand", 0)):
            a = res_arm(C, meth, B, R, Sr, coef_bits=cb)
            ivf_rows(C, ivf, a, qc, rank, cum, Ps, coef_bits=cb, coding="residual"); del a


@D("Z17", "rerank with an 8-bit (or 4-bit) code instead of float32: memory-light pipeline, recall vs depth")
def z17(C):
    for meth in ("joint", "rand"):
        a8 = full_sq(C, meth, 8); a4 = full_sq(C, meth, 4); Q8, o8, Q4, o4 = a8.qmap(C.Qall), a8.offv(C.Qall), a4.qmap(C.Qall), a4.offv(C.Qall)
        put(C, method=meth, B=8, stage="single_8bit_fullscan", **metrics(C, a8.top(C.Qall, 100))[0], bits_mem=a8.bits_code)
        if meth == "joint":       # reranker without a clip floor: isotropic 8-bit code + 32-bit norm (iso_identity)
            ai = full_sq(C, "iso", 8); Qi, oi = ai.qmap(C.Qall), ai.offv(C.Qall)
            put(C, method="iso", B=8, stage="single_8bit_fullscan", **metrics(C, ai.top(C.Qall, 100))[0], bits_mem=ai.bits_code + 32)
        for B in (1, 2):
            a = full_sq(C, meth, B); Lm = min(C.n, 400); I = a.top(C.Qall, Lm); pv, pt = pos_of(C, I)
            for L in (20, 50, 100, 200, 400):
                if L > Lm: continue
                put(C, method=meth, B=B, L=L, rerank="float32", r10_val=rec(pv, L), r10=rec(pt, L), bits_mem=a.bits_code + 32 * C.d,
                    bytes_q=C.n * a.bits_code / 8 + L * 4.0 * C.d)
                for nm, Qm, Y, off, bb in (("8bit", Q8, a8.Y, o8, a8.bits_code), ("4bit", Q4, a4.Y, o4, a4.bits_code),
                                           ("iso8bit", Qi, ai.Y, oi, ai.bits_code + 32)):
                    I2 = refine(Qm, Y, off, I[:, :L], 10); qv, qt = pos_of(C, I2)
                    put(C, method=meth, B=B, L=L, rerank=nm, r10_val=rec(qv, 10), r10=rec(qt, 10), bits_mem=a.bits_code + bb,
                        bytes_q=C.n * a.bits_code / 8 + L * bb / 8)
            del a
        del a8, a4


@D("Z18", "two codes: 1-bit scan + 4-bit kept for rerank (L chosen on Q_val) vs one 2-bit code; with and without float rerank")
def z18(C):
    nd = C.n * C.d
    for meth in ("joint", "rand"):
        a1 = full_sq(C, meth, 1); a2 = full_sq(C, meth, 2); a4 = full_sq(C, meth, 4)
        Q4, o4 = a4.qmap(C.Qall), a4.offv(C.Qall); Lm = min(C.n, 1000); I1 = a1.top(C.Qall, Lm); I2 = a2.top(C.Qall, 100)
        m2 = metrics(C, I2)[0]
        put(C, method=meth, kind="one_2bit", bits_mem=a2.bits_code, bytes_q=nd * 2 / 8, bytes_q_float100=nd * 2 / 8 + 400.0 * C.d, **m2)
        res = {}
        for L in (20, 50, 100, 200, 500, 1000):
            if L > Lm: continue
            Lo = min(100, L); I = refine(Q4, a4.Y, o4, I1[:, :L], Lo); m = metrics(C, I)[0]; res[L] = m
            put(C, method=meth, kind="1bit_scan_4bit_refine", L=L, bits_mem=a1.bits_code + a4.bits_code, bits_ram_scan=a1.bits_code, unequal_memory=1,
                bytes_q=nd / 8 + L * a4.bits_code / 8, bytes_q_float100=nd / 8 + L * a4.bits_code / 8 + 400.0 * C.d, **m)
        for key in ("r10_val", "r10_rerank100_val"):
            L = max(res, key=lambda L: (res[L][key], -L))
            put(C, method=meth, kind="1bit_scan_4bit_refine_valchosen", chosen_by=key, L=L, bytes_q=nd / 8 + L * a4.bits_code / 8, unequal_memory=1,
                bits_mem=a1.bits_code + a4.bits_code, bits_mem_2bit=a2.bits_code,
                d_r10_vs_2bit=res[L]["r10"] - m2["r10"], d_rr100_vs_2bit=res[L]["r10_rerank100"] - m2["r10_rerank100"], **res[L])
        del a1, a2, a4, I1


@D("Z19", "latency p50/p95/p99 per query (numpy proxy, real per-query pipelines): float, joint 1/2-bit full scan + rerank, IVF joint 2-bit + rerank")
def z19(C):
    nq = min(200, len(C.Qt)); Qt = C.Qt[:nq]; gt10 = C.gt[:nq, :10]; T0 = dict(n_timed_q=nq, **thr())

    def report(name, f, **kw):
        for q in Qt[:5]: f(q)
        ts, found = [], []
        for q in Qt:
            t = time.perf_counter(); found.append(f(q)); ts.append(time.perf_counter() - t)
        ts = 1e3 * np.array(ts); r = float(np.mean([np.intersect1d(fd, g).size for fd, g in zip(found, gt10)]) / 10)
        put(C, config=name, p50_ms=np.percentile(ts, 50), p95_ms=np.percentile(ts, 95), p99_ms=np.percentile(ts, 99), mean_ms=ts.mean(),
            r10_timed_queries=r, **kw, **T0)
        return found

    def rerank(q, ids):
        s = C.X[ids] @ q; return ids[np.argsort(-s)[:10]]
    report("float_exact", lambda q: (lambda s: np.argpartition(-s, 9)[:10])(C.X @ q), bits_item=32 * C.d)
    for B in (1, 2):
        a = full_sq(C, "joint", B, keep_codes=True); P = Packed(a)
        report(f"joint{B}_fullscan_rr100", lambda q, P=P: rerank(q, np.argpartition(-P.scores(q), 99)[:100]), bits_item=a.bits_code); del a, P
    ivf, R, Sr = ivf_setup(C, 1024); qc, rank, cum = ivf.probe(C.Qall); Ps = ps_for(ivf.nlist)
    a = res_arm(C, "joint", 2, R, Sr, keep_codes=True); del R
    out = ivf_topk(a.qmap(C.Qall), a.Y, qc, rank, ivf.a, Ps, 100); res = {p: metrics(C, out[p])[0] for p in Ps}; Pv = pick_P(res)
    order = np.argsort(ivf.a, kind="stable"); offs = np.concatenate([[0], np.cumsum(ivf.sizes)]); a_s = ivf.a[order]
    a.codes = a.codes[order]; Pk = Packed(a); Cn = ivf.Cn

    def ivfq(q, P=Pv):
        cs = Cn @ q; lists = np.argpartition(-cs, P - 1)[:P] if P < len(cs) else np.arange(len(cs))
        rows = np.concatenate([np.arange(offs[j], offs[j + 1]) for j in lists])
        s = Pk.scores(q, rows, cs[a_s[rows]]); k = min(100, len(s))
        return rerank(q, order[rows[np.argpartition(-s, k - 1)[:k]]])
    found = report(f"ivf{ivf.nlist}_joint2_P{Pv}_rr100", ivfq, nprobe_val=Pv, bits_item=a.bits_code + lg2(ivf.nlist))
    # known answer: the per-query pipeline returns the same top-10 as the batch masked scan + exact rerank
    Ib = out[Pv][C.nv:C.nv + nq]; agree = []
    for i, q in enumerate(Qt):
        ids = Ib[i][Ib[i] >= 0]; agree.append(np.intersect1d(rerank(q, ids), found[i]).size / 10)
    put(C, config="ivf_check", agree_top10_with_batch=float(np.mean(agree)), nprobe_val=Pv, **res[Pv])


@D("Z20", "system summary: recommended configuration per memory budget (chosen on Q_val), paired bootstrap CI vs best baseline")
def z20(C):
    cfg = []
    for name in ("joint", "joint+", "rand", "iso", "pq"):
        for B in (1, 2, 4):
            try:
                a = full_arm(C, name, B)
            except ValueError as ex:
                put(C, method=name, B=B, skipped=str(ex)); continue
            I = a.top(C.Qall, 100); m, pv, pt = metrics(C, I); bits = a.bits_code + a.bits_side
            put(C, kind="config", method=name, B=B, bits_item=bits, const_bytes=a.const_bits // 8, **m)
            cfg.append(dict(method=name, B=B, bits=bits, fam="joint" if name.startswith("joint") else name, m=m,
                            q10=(pt < 10).sum(1), qrr=(pt < 100).sum(1)))
            del a
    for meth in ("joint", "rand"):                            # two codes: 1-bit scan + 4-bit refine, L chosen on Q_val
        a1 = full_sq(C, meth, 1); a4 = full_sq(C, meth, 4); Lm = min(C.n, 1000); I1 = a1.top(C.Qall, Lm); best = None
        for L in (100, 200, 500, 1000):
            if L > Lm: continue
            I = refine(a4.qmap(C.Qall), a4.Y, a4.offv(C.Qall), I1[:, :L], 100); m, pv, pt = metrics(C, I)
            if best is None or m["r10_val"] > best[1]["r10_val"]: best = (L, m, pt)
        L, m, pt = best; bits = a1.bits_code + a4.bits_code
        put(C, kind="config", method=f"{meth}_1b+4b", B=5, L=L, bits_item=bits, **m)
        cfg.append(dict(method=f"{meth}_1b+4b", B=5, bits=bits, fam="joint" if meth == "joint" else "rand", m=m, q10=(pt < 10).sum(1), qrr=(pt < 100).sum(1)))
        del a1, a4, I1
    for bud in (1, 2, 4, 5):
        cap = bud * C.d + 32
        for key, arr in (("r10_val", "q10"), ("r10_rerank100_val", "qrr")):
            ok = [c for c in cfg if c["bits"] <= cap]
            if not ok: continue
            rec_ = max(ok, key=lambda c: c["m"][key]); base = [c for c in ok if c["fam"] != "joint"]
            bb = max(base, key=lambda c: c["m"][key]) if base else None; tk = key.replace("_val", "")
            # review fix: the CI is always best joint-family config vs best baseline (both chosen on Q_val under the same cap).
            # Before, it compared the overall winner with the best baseline and was dropped whenever a baseline won, so a
            # joint loss never got a CI. Both bit counts are recorded: <= cap, not necessarily equal (A1).
            jl = [c for c in ok if c["fam"] == "joint"]; jb = max(jl, key=lambda c: c["m"][key]) if jl else None
            kw = {}
            if bb is not None and jb is not None:
                dm, lo, hi = boot_ci(jb[arr] / 10, bb[arr] / 10, 2000, C.seed)
                kw = dict(joint_best=jb["method"], joint_best_B=jb["B"], joint_bits=jb["bits"], joint_test=jb["m"][tk],
                          baseline=bb["method"], baseline_B=bb["B"], baseline_bits=bb["bits"], baseline_test=bb["m"][tk],
                          diff_joint_minus_base_test=dm, ci95_lo=lo, ci95_hi=hi, equal_bits=int(bb["bits"] == jb["bits"]))
            put(C, kind="recommend", budget_bits=cap, budget_B=bud, metric=tk, method=rec_["method"], B=rec_["B"], bits_item=rec_["bits"],
                val=rec_["m"][key], test=rec_["m"][tk], **kw)
