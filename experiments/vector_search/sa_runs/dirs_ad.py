"""Family AD (round 4): systems. Real scan kernels and recall-QPS with IVF for joint+ against PQ / PQ fast-scan / AVQ.

Round 3 (dirs_z.py) only had numpy PROXY kernels. AD runs real kernels: numba (@njit(nogil=True)) when it can be imported,
otherwise numpy; the engine is chosen once per job (env AD_ENGINE=numpy forces numpy) and EVERY method uses the same
kernel functions on the same packed layout, so the comparison is fair. Each kernel exists as a plain loop (numba source)
and as a numpy version with the same float32 summation order; AD19 checks both against numpy float scores.

Kernels (all on codes packed as uint8, one row of `nbytes` bytes per item):
* byte-LUT: s_i = sum_j LUT[j, byte_ij] (LUT (nbytes, 256) float32 built per query). Scalar codes are a little-endian
  bitstream of the per-dimension codes (the score is linear in the code bits, so any byte holds a 256-entry table);
  PQ 8-bit: one sub-code per byte; PQ 4-bit: two sub-codes per byte.
* nibble-LUT (fast-scan style): 16-entry LUT per nibble, float32 or 8-bit quantised entries with integer accumulation.
* field (decode-and-dot, scalar codes only): v = (window >> shift) & mask per dimension, s = c0 + sum_i w_i v_i;
  int8 variant: query weights quantised to int8, integer accumulation.
* list scan (IVF): the same byte-LUT loop over the probed inverted lists (items stored list-contiguously), plus the
  per-list term <q, c_l>; row scan: the byte-LUT loop over a candidate index array (cascades, bit-planes).
joint+ per-vector coefficient: its 4-bit index sits in the high nibble of the last byte; the kernel multiplies the code
sum by a 16-entry table (mcol >= 0). Score = base(q) [+ <q, c_l>] + mult_i * (code sum incl. c0).

joint+ = dirs_w.joint_plus (one definition: clip kappa / quantile clip, per-dimension gain, 4-bit per-vector factor at
equal memory, all chosen on Q_val), rebuilt into codes by jplus_fit / jp_arm (gain folded into the query weights, factor
index stored in the code). IVF residual codes run the same joint_plus on a Ctx view (jp_shim) whose items are the
residuals and whose evaluation is the exhaustive score <q, c_a> + <qmap(q), yhat> against the exact ground truth.
Baselines: PQ 8-bit (k-means per sub-space), PQ 4-bit (fast-scan layout, twice the sub-spaces), AVQ-PQ (ScaNN loss,
baselines.AVQPQ / dirs_z.AVQU; T chosen on Q_val when n * nsub <= 25M, else 0.2). PQ / AVQ train on NTR = 25k items.

Protocol: every knob (kappa, coefficient, AVQ T, nprobe, rerank depth L, schedules) is chosen on Q_val (Ctx.gv); Q_test
only reports. Recall columns: r10 / r10_val = recall@10 of the code's own top-10; rr / rr_val = recall@10 after an exact
float rerank of the top-L (L = 10 means no rerank). Full-scan recall is computed with BLAS on the decoded vectors (same
scores as the kernels up to float rounding, AD19); IVF recall is computed with the kernels themselves.
Timing: time.perf_counter, NWARM warm-up queries, median over REPS (>= 3) passes over nq Q_test queries (nq in
[NQ_MIN, NQ_MAX], chosen so one point takes ~T_POINT s). Rows carry engine, numba / numpy versions, kernel threads,
BLAS thread env and cpu count. Full-scan kernel time may be measured on the first n_timed items and scaled to n
(rows say scan_extrapolated_from); IVF pipelines are always timed on the full index.
Memory: bits_total = bits per item incl. side info = 8 * floor(B d / 8) for every arm of a B (equal memory, asserted in
contrasts; byte / nibble packing and PQ dimension padding add no bits, bit-plane byte padding IS counted in AD18), + ceil(log2 nlist) centroid id bits in IVF (bits_total_ids adds a 32-bit item id). Constants (basis,
centroids, codebooks, tables) are reported separately as const_bytes."""
import os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .directions import D
from .data import log
from qvs.core import quantize_codes, second_moment
from qvs.sa import topk, recall_rows, build_any
from .baselines import eta_of, _kmeans, _nearest
from .dirs_z import IVFx, AVQU, gpos, rec, lg2, sidx, put, boot_ci, split_new
from .dirs_w import padc, calib_top, gain_fit, paired_ci, contrast_rows, joint_plus, clip_sc, item_stats, factor_q

try:
    import numba as _numba
    NUMBA_VER = _numba.__version__
except Exception:                                    # numba missing: numpy engine
    _numba, NUMBA_VER = None, None
ENGINE = "numba" if (_numba is not None and os.environ.get("AD_ENGINE", "") != "numpy") else "numpy"

F32 = np.float32
NTR = 25_000                     # PQ / AVQ training sample (AA protocol)
KAPS = (1.0, 1.5, 2.0, 2.5, 3.0)  # joint+ / rand clip grid (Q_val)
LS = (10, 20, 50, 100, 200)      # rerank depths (10 = no rerank)
LT = (10, 50, 100, 200)          # depths timed in IVF curves
NQ_MIN, NQ_MAX, REPS, NWARM, T_POINT = 200, 1000, 3, 20, 6.0
FS_MAX_Q = 0.1                   # full-scan timing: shrink the timed item range so one query takes <= this (s)
AVQ_S = 1.8e-5                   # measured AVQ encode cost (s per item per sub-space, dirs_w)
AVQ_MAX_S, AVQ_TUNE_MAX = 3000.0, 25_000_000
TARGETS = (0.9, 0.95)
BITS8 = ((np.arange(256)[None, :] >> np.arange(8)[:, None]) & 1).astype(np.float64)    # (8, 256)
NIB = ((np.arange(16)[None, :] >> np.arange(4)[:, None]) & 1).astype(np.float64)       # (4, 16)


def chunks(n, c=1 << 17):
    for s in range(0, n, c): yield s, min(n, s + c)


def nbytes_of(C, B):
    return max(1, int(np.floor(B * C.d / 8 + 1e-9)))


def tinfo(ke, kthreads=1):
    g = os.environ.get
    return dict(engine=ke.engine, numba_version=NUMBA_VER or "none", numpy_version=np.__version__, kernel_threads=kthreads,
                threads_omp=g("OMP_NUM_THREADS", "unset"), threads_blas=g("OPENBLAS_NUM_THREADS", g("MKL_NUM_THREADS", "unset")),
                cpus=os.cpu_count(), t_stat=f"median_of_{REPS}")


def fin(**kw):
    """Assert every float metric is finite (no silent NaN)."""
    for k, v in kw.items():
        if isinstance(v, (float, np.floating)): assert np.isfinite(v), (k, v)
    return kw


# ======================================================================================================= kernels
# Plain loops: compiled by numba when available; the numpy versions below use the same float32 summation order.
def lp_byte(A, LUT, mtab, mcol, out):
    n, nb = A.shape
    for i in range(n):
        s = LUT[0, A[i, 0]]
        for j in range(1, nb): s += LUT[j, A[i, j]]
        if mcol >= 0: s *= mtab[A[i, mcol] >> 4]
        out[i] = s


def lp_rows(A, LUT, mtab, mcol, rows, out):
    nb = A.shape[1]
    for t in range(rows.shape[0]):
        i = rows[t]; s = LUT[0, A[i, 0]]
        for j in range(1, nb): s += LUT[j, A[i, j]]
        if mcol >= 0: s *= mtab[A[i, mcol] >> 4]
        out[t] = s


def lp_lists(A, LUT, mtab, mcol, starts, sizes, lists, addl, out, orow):
    nb = A.shape[1]; p = 0
    for t in range(lists.shape[0]):
        l = lists[t]; a = addl[t]; s0 = starts[l]
        for i in range(s0, s0 + sizes[l]):
            s = LUT[0, A[i, 0]]
            for j in range(1, nb): s += LUT[j, A[i, j]]
            if mcol >= 0: s *= mtab[A[i, mcol] >> 4]
            out[p] = s + a; orow[p] = i; p += 1
    return p


def lp_nib(A, L16, mtab, mcol, out):
    n, nb = A.shape
    for i in range(n):
        s = L16[0, A[i, 0] & 15]; s += L16[1, A[i, 0] >> 4]
        for j in range(1, nb):
            s += L16[2 * j, A[i, j] & 15]; s += L16[2 * j + 1, A[i, j] >> 4]
        if mcol >= 0: s *= mtab[A[i, mcol] >> 4]
        out[i] = s


def lp_nibq(A, Tq, dl, bias, mtab, mcol, out):
    n, nb = A.shape
    for i in range(n):
        si = 0
        for j in range(nb):
            si += Tq[2 * j, A[i, j] & 15]; si += Tq[2 * j + 1, A[i, j] >> 4]
        s = dl * np.float32(si) + bias
        if mcol >= 0: s *= mtab[A[i, mcol] >> 4]
        out[i] = s


def lp_field(A, fj, fsh, fmk, fx, fw, c0, mtab, mcol, out):
    n = A.shape[0]; nf = fj.shape[0]
    for i in range(n):
        s = c0
        for f in range(nf):
            j = fj[f]
            if fx[f]: v = ((int(A[i, j]) | (int(A[i, j + 1]) << 8)) >> fsh[f]) & fmk[f]
            else: v = (int(A[i, j]) >> fsh[f]) & fmk[f]
            s += fw[f] * np.float32(v)
        if mcol >= 0: s *= mtab[A[i, mcol] >> 4]
        out[i] = s


def lp_int8(A, fj, fsh, fmk, fx, wq, dl, c0, mtab, mcol, out):
    n = A.shape[0]; nf = fj.shape[0]
    for i in range(n):
        si = 0
        for f in range(nf):
            j = fj[f]
            if fx[f]: v = ((int(A[i, j]) | (int(A[i, j + 1]) << 8)) >> fsh[f]) & fmk[f]
            else: v = (int(A[i, j]) >> fsh[f]) & fmk[f]
            si += wq[f] * v
        s = dl * np.float32(si) + c0
        if mcol >= 0: s *= mtab[A[i, mcol] >> 4]
        out[i] = s


def lp_batch(A, LUTs, mtab, mcol, out, blk):
    n, nb = A.shape; b = LUTs.shape[0]
    for i0 in range(0, n, blk):
        i1 = min(n, i0 + blk)
        for q in range(b):
            for i in range(i0, i1):
                s = LUTs[q, 0, A[i, 0]]
                for j in range(1, nb): s += LUTs[q, j, A[i, j]]
                if mcol >= 0: s *= mtab[A[i, mcol] >> 4]
                out[q, i] = s


LOOPS = dict(byte=lp_byte, rows=lp_rows, lists=lp_lists, nib=lp_nib, nibq=lp_nibq, field=lp_field, int8=lp_int8, batch=lp_batch)
_JIT = {}


def jit(name):
    if name not in _JIT: _JIT[name] = _numba.njit(nogil=True, cache=False)(LOOPS[name])
    return _JIT[name]


def np_byte(CT, LUT, mtab, mcol):
    s = LUT[0][CT[0]]
    for j in range(1, CT.shape[0]): s += LUT[j][CT[j]]
    if mcol >= 0: s *= mtab[CT[mcol] >> 4]
    return s


def np_nib(CT, L16, mtab, mcol):
    s = L16[0][CT[0] & 15]; s += L16[1][CT[0] >> 4]
    for j in range(1, CT.shape[0]):
        s += L16[2 * j][CT[j] & 15]; s += L16[2 * j + 1][CT[j] >> 4]
    if mcol >= 0: s *= mtab[CT[mcol] >> 4]
    return s


def np_fieldv(CT, fj, fsh, fmk, fx, f):
    j = fj[f]
    if fx[f]: return ((CT[j].astype(np.uint16) | (CT[j + 1].astype(np.uint16) << 8)) >> fsh[f]) & fmk[f]
    return (CT[j] >> fsh[f]) & fmk[f]


class PK:
    """Packed codes (n items x nb bytes) in the engine's layout: row-major (n, nb) for numba, column-major (nb, n) for
    numpy (contiguous per-byte gathers)."""
    def __init__(self, rm, engine):
        self.engine = engine; self.n, self.nb = rm.shape
        self.A = np.ascontiguousarray(rm) if engine == "numba" else np.ascontiguousarray(np.asarray(rm).T)

    def rm(self):
        return self.A if self.engine == "numba" else self.A.T

    def take(self, rows):
        return PK(self.rm()[rows], self.engine)

    def head(self, m):
        return PK(self.rm()[:m], self.engine)


def ivf_rows_of(starts, sizes, lists):
    sz = sizes[lists]; tot = int(sz.sum())
    if tot == 0: return np.zeros(0, np.int64)
    return np.arange(tot) + np.repeat(starts[lists] - np.r_[0, np.cumsum(sz)[:-1]], sz)


class KE:
    """Kernel engine: the same calls for every method; engine = numba (njit, nogil) or numpy."""
    def __init__(self, engine=None):
        self.engine = engine or ENGINE
        assert self.engine in ("numba", "numpy", "loops"), self.engine
        self.lay = "numba" if self.engine in ("numba", "loops") else "numpy"

    def f(self, name):
        return jit(name) if self.engine == "numba" else LOOPS[name]

    def pk(self, rm):
        return PK(rm, self.lay)

    def byte(self, pk, LUT, mtab, mcol):
        if self.lay == "numpy": return np_byte(pk.A, LUT, mtab, mcol)
        out = np.empty(pk.n, F32); self.f("byte")(pk.A, LUT, mtab, mcol, out); return out

    def rows(self, pk, LUT, mtab, mcol, rows):
        rows = np.asarray(rows, np.int64)
        if self.lay == "numpy": return np_byte(pk.A[:, rows], LUT, mtab, mcol)
        out = np.empty(len(rows), F32); self.f("rows")(pk.A, LUT, mtab, mcol, rows, out); return out

    def lists(self, pk, LUT, mtab, mcol, starts, sizes, lists, addl):
        """Scores of every item in the given lists (in list order) + their storage rows."""
        lists = np.asarray(lists, np.int64); addl = np.asarray(addl, F32)
        if self.lay == "numpy":
            rows = ivf_rows_of(starts, sizes, lists)
            s = np_byte(pk.A[:, rows], LUT, mtab, mcol); s += np.repeat(addl, sizes[lists]); return s, rows
        tot = int(sizes[lists].sum()); out = np.empty(tot, F32); orow = np.empty(tot, np.int64)
        self.f("lists")(pk.A, LUT, mtab, mcol, starts, sizes, lists, addl, out, orow); return out, orow

    def nib(self, pk, L16, mtab, mcol):
        if self.lay == "numpy": return np_nib(pk.A, L16, mtab, mcol)
        out = np.empty(pk.n, F32); self.f("nib")(pk.A, L16, mtab, mcol, out); return out

    def nibq(self, pk, Tq, dl, bias, mtab, mcol):
        if self.lay == "numpy":
            CT = pk.A; Ti = Tq.astype(np.int64); si = Ti[0][CT[0] & 15] + Ti[1][CT[0] >> 4]
            for j in range(1, CT.shape[0]): si += Ti[2 * j][CT[j] & 15]; si += Ti[2 * j + 1][CT[j] >> 4]
            s = F32(dl) * si.astype(F32) + F32(bias)
            if mcol >= 0: s *= mtab[CT[mcol] >> 4]
            return s
        out = np.empty(pk.n, F32); self.f("nibq")(pk.A, Tq.astype(np.int64), F32(dl), F32(bias), mtab, mcol, out); return out

    def field(self, pk, Fs, fw, c0, mtab, mcol):
        fj, fsh, fmk, fx = Fs
        if self.lay == "numpy":
            s = np.full(pk.n, F32(c0), F32)
            for f in range(len(fj)): s += fw[f] * np_fieldv(pk.A, fj, fsh, fmk, fx, f).astype(F32)
            if mcol >= 0: s *= mtab[pk.A[mcol] >> 4]
            return s
        out = np.empty(pk.n, F32); self.f("field")(pk.A, fj, fsh, fmk, fx, fw, F32(c0), mtab, mcol, out); return out

    def int8(self, pk, Fs, wq, dl, c0, mtab, mcol):
        fj, fsh, fmk, fx = Fs; wq = np.asarray(wq, np.int64)
        if self.lay == "numpy":
            si = np.zeros(pk.n, np.int64)
            for f in range(len(fj)): si += wq[f] * np_fieldv(pk.A, fj, fsh, fmk, fx, f).astype(np.int64)
            s = F32(dl) * si.astype(F32) + F32(c0)
            if mcol >= 0: s *= mtab[pk.A[mcol] >> 4]
            return s
        out = np.empty(pk.n, F32); self.f("int8")(pk.A, fj, fsh, fmk, fx, wq, F32(dl), F32(c0), mtab, mcol, out); return out

    def batch(self, pk, LUTs, mtab, mcol, blk=2048):
        if self.lay == "numpy": return np.stack([np_byte(pk.A, L, mtab, mcol) for L in LUTs])
        out = np.empty((len(LUTs), pk.n), F32); self.f("batch")(pk.A, np.ascontiguousarray(LUTs), mtab, mcol, out, blk); return out

    def par_byte(self, pool, nt, pk, LUT, mtab, mcol):
        """Byte-LUT full scan split into nt item ranges run by a thread pool (kernels release the GIL under numba)."""
        if nt <= 1: return self.byte(pk, LUT, mtab, mcol)
        out = np.empty(pk.n, F32); bounds = np.linspace(0, pk.n, nt + 1).astype(int)

        def run(k):
            a, b = bounds[k], bounds[k + 1]
            if self.lay == "numpy": out[a:b] = np_byte(pk.A[:, a:b], LUT, mtab, mcol)
            else: self.f("byte")(pk.A[a:b], LUT, mtab, mcol, out[a:b])
        list(pool.map(run, range(nt))); return out


# ======================================================================================================= arms
def coef4(f, fit_rows=None):
    """dirs_z.qcoef as (4-bit index, 16-entry table): log-uniform grid over the [0.5, 99.5] percentile range of the
    fit rows."""
    lf = np.log(np.maximum(f, 1e-3)); ref = lf if fit_rows is None else lf[fit_rows]
    lo, hi = np.percentile(ref, [0.5, 99.5]); hi = max(hi, lo + 1e-6); K = 15
    k = np.clip(np.round((lf - lo) / (hi - lo) * K), 0, K).astype(np.uint8)
    return k, np.exp(lo + np.arange(16) / K * (hi - lo)).astype(F32)


class SQArm:
    """Scalar code (encoder e: basis, bits, clip scale) packed as a bitstream; optional 4-bit coefficient (joint+)."""
    kind = "sq"

    def __init__(self, name, B, T, e, codes, cidx, mtab, resid, keep_Y, keep_codes, engine, Y=None, gain=None):
        self.name, self.B, self.T, self.e, self.resid = name, B, int(T), e, resid
        self.g = np.ones(len(e.bits)) if gain is None else np.asarray(gain, np.float64)
        b = np.asarray(e.bits).astype(np.int64); self.bits = b; d = len(b)
        L = (1 << b).astype(np.float64)
        self.step = np.where(b > 0, 2.0 * np.asarray(e.scale, np.float64) / L, 0.0); self.Lh = np.where(b > 0, L / 2 - 0.5, 0.0)
        self.code_bits = int(b.sum()); self.coef = cidx is not None; self.side_bits = 4 if self.coef else 0
        self.nb = -(-(self.code_bits + self.side_bits) // 8)
        assert 8 * self.nb == self.T == self.code_bits + self.side_bits, (self.nb, self.T, self.code_bits, self.side_bits)
        offs = np.cumsum(np.r_[0, b[:-1]]); self.dims = np.nonzero(b > 0)[0]; self.offs = offs
        bd = np.repeat(self.dims, b[self.dims]); bt = np.concatenate([np.arange(k) for k in b[self.dims]]) if len(self.dims) else np.zeros(0, int)
        self.bpos = offs[bd] + bt; self.bdim = bd; self.bpow = (2.0 ** bt)
        fo = offs[self.dims]; self.F = (fo // 8, (fo % 8).astype(np.int64), ((1 << b[self.dims]) - 1).astype(np.int64),
                                        ((fo % 8) + b[self.dims] > 8))
        self.mcol = self.nb - 1 if self.coef else -1
        if self.coef: assert self.code_bits % 8 == 4, self.code_bits
        self.mtab = mtab if mtab is not None else np.ones(16, F32)
        self.cidx = cidx; self.engine = engine
        self.rm = pack_sq(codes, b, offs, self.nb, cidx, self.code_bits)
        self.pk = PK(self.rm, engine); self.codes = codes if keep_codes else None
        self.Y = Y if keep_Y else None
        self.const_bytes = 4 * (d * d + 4 * d) + (64 if self.coef else 0)

    @property
    def mult(self):
        return self.mtab[self.cidx] if self.coef else None

    def w(self, q):
        qm = self.e.qmap(np.asarray(q)[None])[0].astype(np.float64); w = qm * self.g * self.step
        base = 0.0 if self.resid else float(np.asarray(q, np.float64) @ self.e.muf.astype(np.float64))
        return w, float(-(w * self.Lh).sum()), base

    def wbit(self, w):
        wb = np.zeros(8 * self.nb); wb[self.bpos] = w[self.bdim] * self.bpow; return wb

    def lut256(self, q):
        w, c0, base = self.w(q); L = (self.wbit(w).reshape(self.nb, 8) @ BITS8).astype(F32); L[0] += F32(c0); return L, base

    def lut16(self, q):
        w, c0, base = self.w(q); L = (self.wbit(w).reshape(2 * self.nb, 4) @ NIB).astype(F32); L[0] += F32(c0); return L, base

    def fw(self, q):
        w, c0, base = self.w(q); return w[self.dims].astype(F32), c0, base

    def qY(self, Q):
        return self.e.qmap(Q)

    def off(self, Q):
        return None if self.resid else np.asarray(Q, F32) @ self.e.muf


def pack_sq(codes, bits, offs, nb, cidx, code_bits):
    n = len(codes); out = np.empty((n, nb), np.uint8); ub = [int(x) for x in np.unique(bits) if x > 0]
    for s, t in chunks(n, 1 << 16):
        M = np.zeros((t - s, 8 * nb), np.uint8)
        for bb in ub:
            dm = np.nonzero(bits == bb)[0]
            for k in range(bb): M[:, offs[dm] + k] = (codes[s:t][:, dm] >> k) & 1
        if cidx is not None:
            for k in range(4): M[:, code_bits + k] = (cidx[s:t] >> k) & 1
        out[s:t] = np.packbits(M, axis=1, bitorder="little")
    return out


def unpack_sq(rm, bits, offs):
    """Inverse of pack_sq for the per-dimension codes (known-answer check)."""
    M = np.unpackbits(rm, axis=1, bitorder="little"); out = np.zeros((len(rm), len(bits)), np.int64)
    for i in np.nonzero(bits > 0)[0]:
        for k in range(int(bits[i])): out[:, i] |= M[:, offs[i] + k].astype(np.int64) << k
    return out


class PQArm:
    """PQ code: kind pq (8-bit, nsub = nbytes), pq4 (4-bit, nsub = 2 nbytes, two sub-codes per byte), avq (8-bit, ScaNN
    loss). Dimensions zero-padded to a multiple of nsub. Score = base(q) + sum_m <cb_m[code_m], q_m>."""
    kind = "pq"
    mcol = -1

    def __init__(self, name, B, nb, cb, A, mu, resid, keep_Y, engine, info):
        self.name, self.B, self.nb, self.resid, self.info = name, B, nb, resid, info
        self.cb = np.ascontiguousarray(np.stack(cb), F32); self.nsub, self.K, self.ds = self.cb.shape; self.dp = self.nsub * self.ds
        self.T = 8 * nb; self.code_bits, self.side_bits, self.coef = self.T, 0, False
        self.mu = None if mu is None else np.asarray(mu, F32); self.mtab = np.ones(16, F32); self.engine = engine
        if self.K == 256: rm = A.astype(np.uint8)
        else: rm = (A[:, 0::2] | (A[:, 1::2] << 4)).astype(np.uint8)
        assert rm.shape[1] == nb, (rm.shape, nb)
        self.rm = rm; self.pk = PK(rm, engine); self.A = A
        self.Y = self.decode(A) if keep_Y else None
        self.const_bytes = 4 * self.K * self.dp

    def decode(self, A):
        Y = np.empty((len(A), self.dp), F32)
        for m in range(self.nsub): Y[:, m * self.ds:(m + 1) * self.ds] = self.cb[m][A[:, m]]
        return Y

    def tsub(self, q):
        qm = padc(np.asarray(q, F32)[None], self.dp)[0].reshape(self.nsub, self.ds)
        return np.einsum("mkd,md->mk", self.cb, qm).astype(F32)

    def base(self, q):
        return 0.0 if self.mu is None else float(np.asarray(q, np.float64) @ self.mu.astype(np.float64))

    def lut256(self, q):
        Ts = self.tsub(q)
        if self.K == 256: return Ts, self.base(q)
        c = np.arange(256); return np.ascontiguousarray(Ts[0::2][:, c & 15] + Ts[1::2][:, c >> 4]), self.base(q)

    def lut16(self, q):
        if self.K != 16: raise ValueError("nibble LUT needs 4-bit sub-codes")
        return self.tsub(q), self.base(q)

    def qY(self, Q):
        return padc(Q, self.dp)

    def off(self, Q):
        return None if self.mu is None else np.asarray(Q, F32) @ self.mu


class Skip(Exception):
    pass


# ------------------------------------------------------------------------------------------------------- builders
def transform(e, Z):
    Y = np.empty((len(Z), len(e.bits)), F32)
    for s, t in chunks(len(Z)): Y[s:t] = e.transform(Z[s:t])
    return Y


def make_sq(C, name, B, T, e, Yf, coef, resid, keep_Y, keep_codes, engine, fit_rows):
    n, d = Yf.shape; codes = np.empty((n, d), np.uint8); Y = np.empty((n, d), F32) if (keep_Y or coef) else None; f = np.empty(n) if coef else None
    sc = np.asarray(e.scale, np.float64)
    for s, t in chunks(n):
        c, yh = quantize_codes(Yf[s:t], e.bits, sc); codes[s:t] = c
        if Y is not None: Y[s:t] = yh
        if coef: f[s:t] = (Yf[s:t] * yh).sum(1) / np.maximum((yh * yh).sum(1), 1e-30)
    cidx = mtab = None
    if coef:
        cidx, mtab = coef4(f, fit_rows)
        if keep_Y: Y *= mtab[cidx][:, None]
    return SQArm(name, B, T, e, codes, cidx, mtab, resid, keep_Y, keep_codes, engine, Y)


def sq_build(C, name, B, Z, Sx, mu, sel, ke, resid=False, keep_Y=True, keep_codes=False, fit_rows=None, T=None, log_sel=True):
    """Reference scalar codes: joint (joint basis, kappa = 1, no coefficient) or rand (random rotation, kappa chosen on
    Q_val over KAPS). T = 8 floor(B d / 8) bits per item. sel(arm) -> r10_val. joint+ is built by jplus_fit/jp_arm."""
    assert name in ("joint", "rand"), name
    T = 8 * nbytes_of(C, B) if T is None else int(T); d = Z.shape[1]
    meth = "rand" if name == "rand" else "joint_qaware"
    cands = [(T, False)] + ([(T - 4, True)] if name == "joint+" else [])
    kg = (1.0,) if name == "joint" else KAPS; best, br = None, -1.0
    for cb, coef in cands:
        e = build_any(meth, Sx, C.Sq, mu, cb / d, C.alphas, C.deltas, np.random.default_rng(C.seed))
        assert int(np.sum(e.bits)) == cb, (int(np.sum(e.bits)), cb)
        Yf = transform(e, Z); sc0 = np.asarray(e.scale, np.float64).copy()
        for kap in kg:
            e2 = _copy_enc(e, sc0 * kap)
            arm = make_sq(C, name, B, T, e2, Yf, coef, resid, keep_Y or sel is not None, keep_codes, ke.lay, fit_rows)
            r = sel(arm) if (sel is not None and len(kg) * len(cands) > 1) else 0.0
            arm.kappa = kap
            if log_sel and len(kg) * len(cands) > 1:
                put(C, stage="select", method=name, B=B, kappa=kap, coef=int(coef), code_bits=cb, bits_total=T, r10_val=r)
            if best is None or r > br + 1e-12: best, br = arm, r
            else: del arm
        del Yf
    if not keep_Y: best.Y = None
    return best


def _copy_enc(e, scale):
    import copy
    e2 = copy.copy(e); e2.scale = np.asarray(scale, np.float64); return e2


def pq_build(C, kind, B, Z, mu, ke, V=None, sel=None, resid=False, keep_Y=True, fit_rows=None, ntr=NTR):
    """PQ-family arm at nbytes(B) bytes per item; Z: coordinates to code (centred items + mu, residuals, or uncentred
    items for full-scan AVQ); V: datapoints defining AVQ's parallel direction (default Z)."""
    nb = nbytes_of(C, B); n, d = Z.shape; nsub = 2 * nb if kind == "pq4" else nb; K = 16 if kind == "pq4" else 256
    dp = -(-d // nsub) * nsub; ds = dp // nsub
    rows = np.arange(n) if fit_rows is None else np.asarray(fit_rows)
    tr = rows[np.random.default_rng(C.seed).permutation(len(rows))[:min(ntr, len(rows))]]; tr.sort()
    info = dict(train_n=len(tr), nsub=nsub, dim_padded=dp); t0 = time.time()
    if kind in ("pq", "pq4"):
        rng = np.random.default_rng(C.seed); Zt = padc(Z[tr], dp)
        cb = [_kmeans(np.ascontiguousarray(Zt[:, m * ds:(m + 1) * ds]), K, 16, rng) for m in range(nsub)]
        info["t_fit_s"] = time.time() - t0; t0 = time.time()
        A = np.empty((n, nsub), np.uint8)
        for s, t in chunks(n):
            z = padc(Z[s:t], dp)
            for m in range(nsub): A[s:t, m] = _nearest(np.ascontiguousarray(z[:, m * ds:(m + 1) * ds]), cb[m])
        info["t_encode_s"] = time.time() - t0
        return PQArm(kind, B, nb, cb, A, mu, resid, keep_Y, ke.lay, info)
    assert kind == "avq", kind
    est = n * nsub * AVQ_S
    if est > AVQ_MAX_S: raise Skip(f"cost: AVQ encode ~{est:.0f}s ({n} items x {nsub} sub-spaces) > {AVQ_MAX_S:.0f}s")
    Vv = Z if V is None else V; Ts = (0.1, 0.2, 0.3) if (n * nsub <= AVQ_TUNE_MAX and sel is not None) else (0.2,)
    if sel is not None and len(Ts) == 1:
        put(C, summary="budget", method="avq", B=B, reduced=f"AVQ threshold fixed at T=0.2 (n*nsub={n * nsub} > {AVQ_TUNE_MAX}): not tuned on Q_val")
    info["avq_T_tuned"] = int(len(Ts) > 1); best, br = None, -1.0
    for T_ in Ts:
        m_ = AVQU(nsub, 8, eta_of(T_, d), seed=C.seed); t0 = time.time()
        m_.fit_u(padc(Z[tr], dp), padc(Vv[tr], dp)); tf = time.time() - t0; t0 = time.time()
        A = np.empty((n, nsub), np.uint8)
        for s, t in chunks(n, 1 << 16): A[s:t] = m_.encode_u(padc(Z[s:t], dp), padc(Vv[s:t], dp))
        arm = PQArm("avq", B, nb, m_.cb, A, mu, resid, True, ke.lay, dict(info, t_fit_s=tf, t_encode_s=time.time() - t0, avq_T=T_))
        r = sel(arm) if len(Ts) > 1 else 0.0
        if len(Ts) > 1: put(C, stage="select", method="avq", B=B, avq_T=T_, bits_total=arm.T, r10_val=r)
        if best is None or r > br + 1e-12: best, br = arm, r
    if not keep_Y: best.Y = None
    return best


# ------------------------------------------------------------------------------------------------------- joint+ (dirs_w)
def fac_lf(ip, n2, y2, kind):
    f = ip / np.maximum(n2, 1e-30) if kind == "ls" else y2 / np.maximum(ip, 1e-3 * y2 + 1e-30)
    return np.log(np.maximum(f, 1e-6))


def fac_idx(lf, lo, hi):
    """dirs_w.factor_q as (4-bit index, 16-entry table) on a fixed grid (lo, hi)."""
    k = np.clip(np.round((lf - lo) / max(hi - lo, 1e-12) * 15), 0, 15).astype(np.uint8)
    return k, np.exp(lo + np.arange(16) / 15 * (hi - lo)).astype(F32)


def jp_shim(C, ix, R, Sr, rows=None):
    """A Ctx view on which dirs_w.joint_plus codes IVF residuals: X = residuals (of `rows`), Sx = residual moments, mu = 0;
    evaluation = exhaustive score <q, c_a(i)> + <qmap(q), yhat_i> (all lists probed) against the exact top-k of the real
    items; calibration targets = exact score minus the centroid term."""
    import copy
    S = copy.copy(C); rows = np.arange(C.n) if rows is None else np.asarray(rows)
    S.X = R if len(rows) == C.n else np.ascontiguousarray(R[rows]); S.n = len(rows); S.Sx = Sr; S.mu = np.zeros(C.d); S._ex = None
    Ca = ix.Cn[ix.f.a[rows]]
    if len(rows) != C.n:
        Xr = C.X[rows]; S.gt = topk(C.Qt, Xr, 100)[0]; S.gv = topk(C.Qv, Xr, 100)[0]
    else:
        Xr = C.X

    def sf(e, Yh, Ca=Ca):
        return np.hstack([C.Qall, e.qmap(C.Qall)]).astype(F32), np.hstack([Ca, Yh]).astype(F32), None
    S.scores_fn = sf
    Q = np.ascontiguousarray(C.Qc[:2000]); I, V = topk(Q, Xr, 100); V = V.copy()
    for s in range(0, len(Q), 100):
        V[s:s + 100] -= np.einsum("qd,qkd->qk", Q[s:s + 100], Ca[I[s:s + 100]])
    return S, (Q, I, V), Ca


def jplus_fit(C, B, ix=None, R=None, Sr=None, rows=None, T=None):
    """joint+ exactly as dirs_w.joint_plus (clip kappa / quantile clip, per-dimension gain, 4-bit factor at equal memory,
    all chosen on Q_val) at T = 8 floor(B d / 8) bits; for IVF on residuals through jp_shim. Returns a model that codes
    any rows (jp_arm)."""
    T = 8 * nbytes_of(C, B) if T is None else int(T)
    if ix is None: S, cal = C, calib_top(C)
    else: S, cal, _ = jp_shim(C, ix, R, Sr, rows)
    J = joint_plus(S, T, cal, log=False); e = J["e"]; sc = clip_sc(e, J["Ys"], J["clip"], C.alphas); e2 = _copy_enc(e, sc)
    Yh = np.empty(J["Yf"].shape, F32)
    for s, t in chunks(len(Yh)): Yh[s:t] = quantize_codes(J["Yf"][s:t], e2.bits, sc)[1]
    g = gain_fit(S, e2, Yh, (J["lam"],), cal)[J["lam"]].astype(np.float64) if J["lam"] is not None else None
    M = dict(T=T, B=B, e=e2, g=g, fk=J["fk"], clip=f"{J['clip'][0]}={J['clip'][1]}", lam=J["lam"], resid=ix is not None,
             J_r10_val=J["final"][0]["r10_val"], code_bits=int(np.sum(e2.bits)))
    if J["fk"] is not None:
        if g is not None: Yh *= g.astype(F32)
        ip, n2, y2 = item_stats(e2, S.X, Yh); lf = fac_lf(ip, n2, y2, J["fk"]); lo, hi = np.quantile(lf, [0.001, 0.999])
        k, tab = fac_idx(lf, lo, hi)
        assert np.allclose(tab[k], factor_q(ip, n2, y2, J["fk"]), rtol=1e-5), "factor index reconstruction"
        M.update(lo=float(lo), hi=float(hi))
    del J, Yh
    return M


def jp_arm(M, Z, ke, resid=None, keep_Y=True, keep_codes=False):
    """Code the rows Z with a fitted joint+ model (basis, clip, gain folded into the query weights, factor grid)."""
    e = M["e"]; n, d = len(Z), len(e.bits); codes = np.empty((n, d), np.uint8); Y = np.empty((n, d), F32)
    for s, t in chunks(n): codes[s:t], Y[s:t] = quantize_codes(e.transform(Z[s:t]), e.bits, np.asarray(e.scale, np.float64))
    if M["g"] is not None: Y *= M["g"].astype(F32)
    cidx = mtab = None
    if M["fk"] is not None:
        ip, n2, y2 = item_stats(e, Z, Y); cidx, mtab = fac_idx(fac_lf(ip, n2, y2, M["fk"]), M["lo"], M["hi"]); Y *= mtab[cidx][:, None]
    a = SQArm("joint+", M["B"], M["T"], e, codes, cidx, mtab, M["resid"] if resid is None else resid, keep_Y, keep_codes, ke.lay,
              Y if keep_Y else None, M["g"])
    a.kappa = M["clip"]; a.jp = dict(clip=M["clip"], ridge=str(M["lam"]), factor=str(M["fk"]), code_bits=M["code_bits"])
    return a


def fs_sel(C):
    """Selection on Q_val, full scan: recall@10 of the code's top-10 (BLAS on the decoded vectors)."""
    def f(arm):
        I = topk(arm.qY(C.Qv), arm.Y, 10, arm.off(C.Qv))[0]; return float(recall_rows(I, C.gv, 10).mean() / 10)
    return f


def fs_arm(C, name, B, ke, **kw):
    """Full-scan arm (items coded directly): SQ centred at mu; PQ / PQ4 on centred items (+ <q, mu>); AVQ uncentred."""
    if name == "joint+": return jp_arm(jplus_fit(C, B), C.X, ke, keep_Y=kw.get("keep_Y", True), keep_codes=kw.get("keep_codes", False))
    if name in ("joint", "rand"): return sq_build(C, name, B, C.X, C.Sx, C.mu, fs_sel(C), ke, **kw)
    if name == "avq": return pq_build(C, "avq", B, C.X, None, ke, sel=fs_sel(C))
    Xc = np.empty_like(C.X); mu = C.mu.astype(F32)
    for s, t in chunks(C.n): Xc[s:t] = C.X[s:t] - mu
    a = pq_build(C, name, B, Xc, mu, ke); del Xc; return a


def pos_ids(C, I):
    return gpos(I[:C.nv], C.gv[:, :10]), gpos(I[C.nv:], C.gt[:, :10])


def fs_pos(C, arm, Lmax=200):
    I = topk(arm.qY(C.Qall), arm.Y, min(Lmax, C.n), arm.off(C.Qall))[0]; return pos_ids(C, I)


def mets(pv, pt, L=100):
    return fin(r10_val=rec(pv, 10), r10=rec(pt, 10), rr_val=rec(pv, L), rr=rec(pt, L), rerank_L=L)


def armmem(arm, nlist=0):
    lb = lg2(nlist) if nlist else 0; bt = arm.T + lb
    return dict(bits_code=arm.code_bits, bits_side=arm.side_bits, bits_list=lb, bits_total=bt, bits_total_ids=bt + (32 if nlist else 0),
                nbytes=arm.nb, const_bytes=arm.const_bytes)


def arminfo(arm):
    r = dict(method=arm.name, B=arm.B)
    if arm.kind == "sq": r.update(kappa=str(getattr(arm, "kappa", 1.0)), coef=int(arm.coef), **getattr(arm, "jp", {}))
    else: r.update(nsub=arm.nsub, avq_T=arm.info.get("avq_T"), train_n=arm.info.get("train_n"))
    return r


# ======================================================================================================= timing
def tpass(f, Q, reps=REPS, warm=NWARM, per_query=False):
    """Seconds per query: warm-up, then the median over reps passes (per_query: median per query over the passes)."""
    for q in Q[:warm]: f(q)
    tot, pq = [], np.zeros((reps, len(Q)))
    for r in range(reps):
        t0 = time.perf_counter()
        if per_query:
            for i, q in enumerate(Q):
                t = time.perf_counter(); f(q); pq[r, i] = time.perf_counter() - t
        else:
            for q in Q: f(q)
        tot.append(time.perf_counter() - t0)
    out = float(np.median(tot)) / len(Q)
    return (out, np.median(pq, 0)) if per_query else out


def nq_for(f, Q, tpoint=T_POINT):
    """Number of timed queries: ~tpoint s per timing point, clipped to [NQ_MIN, NQ_MAX] and len(Q)."""
    f(Q[0]); t = time.perf_counter()
    for q in Q[1:4]: f(q)
    tq = max((time.perf_counter() - t) / 3, 1e-6)
    return int(min(len(Q), NQ_MAX, max(NQ_MIN, tpoint / (REPS * tq)))), tq


def scan_fn(ke, arm, kern, pk, qb=8):
    """Single-query full-scan scan function (LUT/weights built inside: part of the query cost) + top-200 selection."""
    k = min(200, pk.n) - 1
    if kern == "byte":
        def f(q):
            L, _ = arm.lut256(q); s = ke.byte(pk, L, arm.mtab, arm.mcol); return np.argpartition(-s, k)[:k + 1]
    elif kern == "nib":
        def f(q):
            L, _ = arm.lut16(q); s = ke.nib(pk, L, arm.mtab, arm.mcol); return np.argpartition(-s, k)[:k + 1]
    elif kern == "field":
        def f(q):
            w, c0, _ = arm.fw(q); s = ke.field(pk, arm.F, w, c0, arm.mtab, arm.mcol); return np.argpartition(-s, k)[:k + 1]
    elif kern == "nibq":
        def f(q):
            Tq, dl, bias = lutq(arm, q, qb); s = ke.nibq(pk, Tq, dl, bias, arm.mtab, arm.mcol); return np.argpartition(-s, k)[:k + 1]
    elif kern == "int8":
        def f(q):
            wq, dl, c0 = wint8(arm, q); s = ke.int8(pk, arm.F, wq, dl, c0, arm.mtab, arm.mcol); return np.argpartition(-s, k)[:k + 1]
    else:
        raise ValueError(kern)
    return f


def t_rerank(C, L, Q):
    """Seconds per query of the exact float rerank of L random candidates (gather L rows of X + dot + top-10)."""
    if L <= 10: return 0.0
    rng = np.random.default_rng(C.seed); ids = [rng.choice(C.n, min(L, C.n), replace=False) for _ in range(len(Q))]; it = iter(range(10 ** 9))

    def f(q):
        i = next(it) % len(ids); s = C.X[ids[i]] @ q; return ids[i][np.argpartition(-s, 9)[:10]]
    return tpass(f, Q)


def fs_bench(C, ke, arm, kern, nmax=None, qb=8):
    """Full-scan time per query: LUT + kernel + top-200 selection over n_timed items (scaled to n if n_timed < n), and
    the float rerank of L for every L in LS. Returns a dict of timing columns."""
    nt = C.n if nmax is None else min(C.n, nmax); pk = arm.pk if nt == arm.pk.n else arm.pk.head(nt)
    f = scan_fn(ke, arm, kern, pk, qb); nq, tq = nq_for(f, C.Qt)
    if nmax is None and tq > FS_MAX_Q:                    # shrink the timed range, never below 20k items
        nt = int(max(min(C.n, 20_000), C.n * FS_MAX_Q / tq)); pk = arm.pk.head(nt); f = scan_fn(ke, arm, kern, pk, qb); nq, tq = nq_for(f, C.Qt)
    ts = tpass(f, C.Qt[:nq]) * C.n / nt
    out = dict(kernel=kern, n_timed=nt, nq_timed=nq, scan_extrapolated_from=nt if nt < C.n else 0, ms_scan=1e3 * ts,
               ns_item=1e9 * ts / C.n, GBps_codes=arm.nb * C.n / ts / 1e9)
    for L in LS:
        tl = ts + t_rerank(C, L, C.Qt[:min(nq, 500)]); out[f"qps_L{L}"] = 1.0 / tl
    return out


# ------------------------------------------------------------------------------------------------------- quantised queries
def lutq(arm, q, qb=8):
    """qb-bit nibble LUT (faiss fast-scan style): per group offset lo_g, one step per query; integer sums."""
    L16, _ = arm.lut16(q); L = L16.astype(np.float64); lo = L.min(1, keepdims=True)
    dl = max(float((L - lo).max()) / ((1 << qb) - 1), 1e-30); Tq = np.round((L - lo) / dl).astype(np.int64)
    return Tq, dl, float(lo.sum())


def wint8(arm, q):
    """int8 query weights for the field kernel: wq = round(w / dl), dl = max|w| / 127; c0 from the quantised weights."""
    w, c0, _ = arm.w(q); wd = w[arm.dims]; dl = max(float(np.abs(wd).max()) / 127.0, 1e-30); wq = np.round(wd / dl).astype(np.int64)
    return wq, dl, float(-(dl * wq * arm.Lh[arm.dims]).sum())


# ======================================================================================================= IVF
class IX:
    """IVF index: dirs_z.IVFx (k-means on 64 x nlist training rows, every item assigned to its nearest centroid), items
    of `members` stored list-contiguously (order = storage row -> item id)."""
    def __init__(self, C, nlist, train=None, f=None, members=None):
        self.f = IVFx(C.X, nlist, C.seed, train) if f is None else f
        self.nlist, self.Cn = self.f.nlist, self.f.Cn; a = self.f.a
        mem = np.arange(C.n) if members is None else np.asarray(members)
        self.order = mem[np.argsort(a[mem], kind="stable")]
        self.sizes = np.bincount(a[mem], minlength=self.nlist).astype(np.int64)
        self.starts = np.r_[0, np.cumsum(self.sizes)[:-1]].astype(np.int64)

    def sub(self, C, members):
        return IX(C, self.nlist, f=self.f, members=members)


def ivf_prep(C, nlist, train=None):
    ix = IX(C, nlist, train); R = ix.f.residual(C.X); rows = np.arange(C.n) if train is None else train
    return ix, R, second_moment(R[rows], np.zeros(C.d))


def ps_grid(nlist):
    return [p for p in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if p <= max(1, nlist // 4)]


def on_ix(arm, ix):
    """Shallow copy of arm with its packed codes in the storage order of ix."""
    import copy
    a = copy.copy(arm); a.pk = arm.pk.take(ix.order); return a


def ivf_rank(ke, ix, arm, Q, Ps, Lmax=200):
    """Kernel IVF search for every query and nprobe in Ps at once (lists scanned in probe order, prefix per P).
    Returns {P: (m, Lmax) item ids ranked by code score (-1 pad)}. arm.pk must be in ix storage order."""
    Pm = max(Ps); out = {P: np.full((len(Q), Lmax), -1, np.int64) for P in Ps}
    for i, q in enumerate(Q):
        qc = ix.Cn @ q; lists = np.argsort(-qc)[:Pm]; L, base = arm.lut256(q)
        s, rows = ke.lists(arm.pk, L, arm.mtab, arm.mcol, ix.starts, ix.sizes, lists, qc[lists] + base)
        cum = np.cumsum(ix.sizes[lists])
        for P in Ps:
            k = int(cum[min(P, len(cum)) - 1]); kk = min(Lmax, k)
            if kk == 0: continue
            ss = s[:k]; p = np.argpartition(-ss, kk - 1)[:kk]; p = p[np.argsort(-ss[p], kind="stable")]
            out[P][i, :kk] = ix.order[rows[p]]
    return out


def ivf_sel(C, ke, ix, Psel):
    def f(arm):
        a = on_ix(arm, ix); I = ivf_rank(ke, ix, a, C.Qv, [Psel], 10)[Psel]
        return float(recall_rows(I, C.gv, 10).mean() / 10)
    return f


def psel_of(ix):
    return int(max(1, min(ix.nlist // 4, ix.nlist // 16)))


def ivf_arm(C, name, B, ke, ix, R, Sr, keep_Y=False, **kw):
    """Residual code of an IVF index (SQ: residual moments, zero centre; AVQ: parallel direction from the datapoint);
    choices on Q_val at nprobe = nlist / 16. Returned with packed codes in the storage order of ix."""
    sel = ivf_sel(C, ke, ix, psel_of(ix))
    if name == "joint+":
        a = jp_arm(jplus_fit(C, B, ix=ix, R=R, Sr=Sr), R, ke, resid=True, keep_Y=keep_Y, keep_codes=kw.get("keep_codes", False))
    elif name in ("joint", "rand"):
        a = sq_build(C, name, B, R, Sr, np.zeros(C.d), sel, ke, resid=True, keep_Y=keep_Y, **kw)
    else:
        a = pq_build(C, name, B, R, None, ke, V=C.X if name == "avq" else None, sel=sel, resid=True, keep_Y=keep_Y, **kw)
    return on_ix(a, ix)


def ivf_query_fn(C, ke, ix, arm, P, L):
    """One query through the IVF pipeline: centroid scores, top-P lists, LUT, list scan, top-L, exact float rerank."""
    nl = ix.nlist; P = min(P, nl); Lc = max(L, 10)

    def f(q):
        qc = ix.Cn @ q; lists = np.argpartition(-qc, P - 1)[:P] if P < nl else np.arange(nl)
        Lu, base = arm.lut256(q); s, rows = ke.lists(arm.pk, Lu, arm.mtab, arm.mcol, ix.starts, ix.sizes, lists, qc[lists] + base)
        k = min(Lc, len(s))
        if k == 0: return np.zeros(0, np.int64)
        ids = ix.order[rows[np.argpartition(-s, k - 1)[:k]]]
        if L <= 10: return ids
        ex = C.X[ids] @ q; return ids[np.argpartition(-ex, min(9, k - 1))[:10]]
    return f


def ivf_curve(C, ke, ix, arm, Ps=None, Ls=LS, Lt=LT, timed=True, Lmax=200, **kw):
    """Recall (val / test, kernel scores) for every (nprobe, L) and measured QPS for L in Lt. Writes one row per point;
    returns a list of point dicts (with per-query test hits for CIs)."""
    Ps = ps_grid(ix.nlist) if Ps is None else Ps; Lmax = max(Lmax, max(Ls))
    out = ivf_rank(ke, ix, arm, C.Qall, Ps, Lmax); pts = []; T0 = tinfo(ke); mm = armmem(arm, ix.nlist)
    for P in Ps:
        pv, pt = pos_ids(C, out[P]); cand = float(np.cumsum(np.sort(ix.sizes)[::-1])[min(P, ix.nlist) - 1])
        cand_mean = float(np.mean([ix.sizes[np.argsort(-(ix.Cn @ q))[:P]].sum() for q in C.Qt[:200]]))
        for L in Ls:
            r = dict(nprobe=P, L=L, **mets(pv, pt, L), cand_q=cand_mean, cand_max_q=cand,
                     bytes_q=cand_mean * arm.nb + ix.nlist * C.d * 4.0 + (L * C.d * 4.0 if L > 10 else 0.0))
            if timed and L in Lt:
                f = ivf_query_fn(C, ke, ix, arm, P, L); nq, _ = nq_for(f, C.Qt); tq = tpass(f, C.Qt[:nq])
                r.update(qps=1.0 / tq, ms_q=1e3 * tq, nq_timed=nq)
            put(C, **arminfo(arm), nlist=ix.nlist, **mm, **r, **(T0 if "qps" in r else {}), **kw)
            r["hits_t"] = (pt < L).sum(1) / 10.0; pts.append(r)
    return pts


def op_point(pts, tgt):
    """Fastest timed point whose VAL recall after rerank reaches tgt (chosen on Q_val; QPS is label-free)."""
    ok = [p for p in pts if "qps" in p and p["rr_val"] >= tgt]
    return max(ok, key=lambda p: (p["qps"], p["rr_val"])) if ok else None


# ======================================================================================================= shared direction helpers
def try_fs(C, name, B, ke, **kw):
    try:
        return fs_arm(C, name, B, ke, **kw)
    except Skip as ex:
        put(C, method=name, B=B, skipped=str(ex)); return None


def try_ivf(C, name, B, ke, ix, R, Sr, **kw):
    try:
        return ivf_arm(C, name, B, ke, ix, R, Sr, **kw)
    except Skip as ex:
        put(C, method=name, B=B, nlist=ix.nlist, skipped=str(ex)); return None


def ivf_build_row(C, ix, ke):
    put(C, kind="ivf_build", nlist=ix.nlist, t_build_s=ix.f.t_build, list_max=int(ix.sizes.max()), list_min=int(ix.sizes.min()),
        list_cv=float(ix.sizes.std() / max(ix.sizes.mean(), 1e-12)), **tinfo(ke))


def ivf_family(C, nlist, names, Bs, timed=True, Ls=LS, Lmax=200):
    ke = KE(); ix, R, Sr = ivf_prep(C, nlist); ivf_build_row(C, ix, ke); pts = {}
    for B in Bs:
        for name in names:
            a = try_ivf(C, name, B, ke, ix, R, Sr)
            if a is None: continue
            pts[(name, B)] = (ivf_curve(C, ke, ix, a, timed=timed, Ls=Ls, Lmax=Lmax, coding="residual"), a.T + lg2(ix.nlist)); del a
    return pts, ix, R, Sr, ke


def cheapest(pts, tgt, key="bytes_q"):
    """Label-free cost proxy: the point with the fewest bytes read per query whose VAL recall reaches tgt (else the best)."""
    ok = [p for p in pts if p["rr_val"] >= tgt]
    return (min(ok, key=lambda p: (p[key], -p["rr_val"])), True) if ok else (max(pts, key=lambda p: p["rr_val"]), False)


def fs_points(C, ke, arm, kerns=("byte",), nmax=None):
    """Full-scan operating points (L in LS): val / test recall (BLAS) + measured QPS of the best kernel of kerns."""
    pv, pt = fs_pos(C, arm); best = None
    for k in kerns:
        tb = fs_bench(C, ke, arm, k, nmax)
        if best is None or tb["qps_L100"] > best["qps_L100"]: best = tb
    out = []
    for L in LS:
        out.append(dict(mode="fullscan", nprobe=0, L=L, **mets(pv, pt, L), qps=best[f"qps_L{L}"], ms_q=1e3 / best[f"qps_L{L}"],
                        kernel=best["kernel"], hits_t=(pt < L).sum(1) / 10.0, bytes_q=C.n * arm.nb + (L * C.d * 4.0 if L > 10 else 0.0)))
    return out


# ======================================================================================================= AD01-AD04: scan kernels
@D("AD01", "packed 2/4-bit SQ scan kernel (decode-and-dot with a float query, field kernel) + byte-LUT on the same codes: full-scan QPS, 1 thread")
def ad01(C):
    ke = KE(); T0 = tinfo(ke)
    for name, B in (("joint+", 1), ("joint+", 2), ("joint", 2), ("rand", 2), ("rand", 4), ("joint+", 4)):
        a = try_fs(C, name, B, ke)
        if a is None: continue
        pv, pt = fs_pos(C, a); m = mets(pv, pt, 100)
        for kern in ("field", "byte"):
            put(C, **arminfo(a), **armmem(a), **m, **fs_bench(C, ke, a, kern), **T0)
        del a


@D("AD02", "PQ LUT kernels (8-bit byte-LUT, 4-bit nibble-LUT; same engine as AD01) vs joint+ at equal bytes: full-scan QPS + recall, paired CI")
def ad02(C):
    ke = KE(); T0 = tinfo(ke); rng = np.random.default_rng(C.seed)
    for B in (1, 2):
        res = {}
        for name in ("joint+", "pq", "pq4"):
            a = try_fs(C, name, B, ke)
            if a is None: continue
            pv, pt = fs_pos(C, a); m = mets(pv, pt, 100)
            for kern in ("byte", "nib") if name != "pq" else ("byte",):
                put(C, **arminfo(a), **armmem(a), **m, **fs_bench(C, ke, a, kern), **T0)
            res[name] = (m, (pt < 10).sum(1) / 10.0, (pt < 100).sum(1) / 10.0, float(a.T)); del a
        pairs = []
        for bn in ("pq", "pq4"):
            if "joint+" in res and bn in res:
                ja, ba = res["joint+"], res[bn]
                pairs += [(f"joint+ - {bn} [r10]", (ja[0], ja[1], ja[3]), (ba[0], ba[1], ba[3])),
                          (f"joint+ - {bn} [rr100]", ({"r10": ja[0]["rr"]}, ja[2], ja[3]), ({"r10": ba[0]["rr"]}, ba[2], ba[3]))]
        contrast_rows(C, B, pairs, rng)


def emul_int8(C, a, Q, L=200):
    """Exact-arithmetic emulation (BLAS) of the int8 x code kernel for recall: [dl wq, c0] . [v m, m]."""
    mult = a.mult if a.coef else np.ones(C.n, F32); V = a.codes[:, a.dims].astype(F32)
    Ya = np.hstack([V * mult[:, None], mult[:, None]]).astype(F32); del V
    Qa = np.empty((len(Q), len(a.dims) + 1), F32)
    for i, q in enumerate(Q):
        wq, dl, c0 = wint8(a, q); Qa[i, :-1] = dl * wq; Qa[i, -1] = c0
    return topk(Qa, Ya, min(L, C.n))[0], Qa, Ya


@D("AD03", "int8-quantised query x integer codes (field kernel, integer accumulation): QPS and recall loss vs the float-query kernel")
def ad03(C):
    ke = KE(); T0 = tinfo(ke)
    for name, B in (("joint+", 2), ("joint+", 4), ("rand", 4)):
        a = try_fs(C, name, B, ke, keep_codes=True)
        if a is None: continue
        pv, pt = fs_pos(C, a); mf = mets(pv, pt, 100)
        put(C, **arminfo(a), **armmem(a), query="float32", **mf, **fs_bench(C, ke, a, "field"), **T0)
        I, Qa, Ya = emul_int8(C, a, C.Qall); qv, qt = pos_ids(C, I); mq = mets(qv, qt, 100)
        nt = min(C.n, 50_000); pk = a.pk.head(nt); err = 0.0
        for i in range(C.nv, C.nv + 4):                     # known answer: kernel == emulation
            wq, dl, c0 = wint8(a, C.Qall[i]); s = ke.int8(pk, a.F, wq, dl, c0, a.mtab, a.mcol); ref = Ya[:nt] @ Qa[i]
            err = max(err, float(np.abs(s - ref).max() / max(ref.std(), 1e-30)))
        put(C, **arminfo(a), **armmem(a), query="int8", **mq, loss_r10=mf["r10"] - mq["r10"], loss_rr=mf["rr"] - mq["rr"],
            kernel_vs_emulation_max_rel_err=err, **fs_bench(C, ke, a, "int8"), **T0)
        del a, Ya


def emul_nibq(C, a, qb, L=200):
    """Exact emulation (one-hot GEMM, integer sums exact in float32) of the qb-bit nibble-LUT kernel for all of Q_all."""
    rm = a.rm; G = 2 * a.nb; NB = np.empty((C.n, G), np.uint8); NB[:, 0::2] = rm & 15; NB[:, 1::2] = rm >> 4
    m = len(C.Qall); Tq = np.empty((m, 16 * G), F32); dl = np.empty(m, F32); bias = np.empty(m, F32)
    for i, q in enumerate(C.Qall):
        t, d_, b_ = lutq(a, q, qb); Tq[i] = t.reshape(-1); dl[i] = d_; bias[i] = b_
    mult = a.mult if getattr(a, "coef", False) else np.ones(C.n, F32); go = (16 * np.arange(G))[None]

    def blk(qi, s, e):
        idx = qi[:, 0].astype(np.int64); O = np.zeros((e - s, 16 * G), F32); np.put_along_axis(O, NB[s:e].astype(np.int64) + go, 1.0, 1)
        S = Tq[idx] @ O.T; return (dl[idx, None] * S + bias[idx, None]) * mult[None, s:e]
    return C.topk_generic(blk, np.arange(m, dtype=F32)[:, None], min(L, C.n), xchunk=max(1024, (1 << 26) // (16 * G)), qchunk=1024)


@D("AD04", "nibble-LUT (fast-scan for scalar codes, Z08 with a real kernel): float LUT reference vs 8-bit and 4-bit quantised LUT entries; recall loss per method, QPS")
def ad04(C):
    ke = KE(); T0 = tinfo(ke)
    for B in (1, 2):
        for name in ("joint+", "rand", "pq4"):
            a = try_fs(C, name, B, ke)
            if a is None: continue
            pv, pt = fs_pos(C, a); mf = mets(pv, pt, 100)
            put(C, **arminfo(a), **armmem(a), lut_bits=32, lut="float32 (reference)", **mf, **fs_bench(C, ke, a, "nib"), **T0)
            for qb in (8, 4):
                qv, qt = pos_ids(C, emul_nibq(C, a, qb)); mq = mets(qv, qt, 100)
                put(C, **arminfo(a), **armmem(a), lut_bits=qb, lut=f"uint{qb} entries, integer sums", **mq, loss_r10_vs_float=mf["r10"] - mq["r10"],
                    loss_rr_vs_float=mf["rr"] - mq["rr"], **fs_bench(C, ke, a, "nibq", qb=qb), **T0)
            del a


# ======================================================================================================= AD05-AD08: IVF recall-QPS
@D("AD05", "IVF(1024) + residual joint+ + exact rerank: recall@10 (kernel scores) vs measured QPS per (nprobe, L)")
def ad05(C):
    ivf_family(C, 1024, ("joint+",), (1, 2))


@D("AD06", "IVF(1024) + residual PQ / PQ4 (fast-scan layout) / AVQ + rerank, same kernels: recall-QPS per (nprobe, L)")
def ad06(C):
    ivf_family(C, 1024, ("pq", "pq4", "avq"), (1, 2))


@D("AD07", "IVF(4096): joint+ vs PQ / PQ4 / AVQ residual codes, recall-QPS per (nprobe, L)")
def ad07(C):
    ivf_family(C, 4096, ("joint+", "pq", "pq4", "avq"), (1, 2))


def pareto_rows(C, allpts, **kw):
    flat = [(nm, p) for nm, ps in allpts.items() for p in ps if "qps" in p]
    for nm, p in flat:
        dom = any(o["rr_val"] >= p["rr_val"] and o["qps"] >= p["qps"] and (o["rr_val"] > p["rr_val"] or o["qps"] > p["qps"]) for _, o in flat)
        if not dom:
            put(C, kind="pareto_val", method=nm, nprobe=p["nprobe"], L=p["L"], rr_val=p["rr_val"], rr=p["rr"], qps=p["qps"], **kw)


def target_rows(C, allpts, bits, B, mode, **kw):
    """Per recall target: each method's fastest point reaching it on Q_val; joint+ vs the fastest baseline (QPS ratio,
    keep >= 0.9) with a paired bootstrap CI of the test recall difference at the chosen points."""
    for tgt in TARGETS:
        ch = {nm: op_point(ps, tgt) for nm, ps in allpts.items()}
        for nm, p in ch.items():
            if p is None: put(C, kind="target", target=tgt, method=nm, B=B, mode=mode, reached_val=0, bits_total=bits[nm], **kw); continue
            put(C, kind="target", target=tgt, method=nm, B=B, mode=mode, reached_val=1, nprobe=p["nprobe"], L=p["L"], r10_val=p["r10_val"],
                r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"], qps=p["qps"], ms_q=p["ms_q"], bits_total=bits[nm], **kw)
        base = [nm for nm in ch if nm != "joint+" and ch[nm] is not None]
        jp = ch.get("joint+"); bb = max(base, key=lambda nm: ch[nm]["qps"]) if base else None
        if jp is None or bb is None:
            put(C, kind="keep_qps", target=tgt, B=B, mode=mode, evaluable=0, keep_pass=0, note="joint+ or every baseline misses the target on Q_val", **kw)
            continue
        assert bits["joint+"] == bits[bb], (bits["joint+"], bits[bb])
        md, lo, hi = boot_ci(jp["hits_t"], ch[bb]["hits_t"], 2000, C.seed); ratio = jp["qps"] / ch[bb]["qps"]
        put(C, kind="keep_qps", target=tgt, B=B, mode=mode, evaluable=1, baseline=bb, bits_total=bits[bb], qps_joint=jp["qps"], qps_base=ch[bb]["qps"],
            qps_ratio=ratio, keep_pass=int(ratio >= 0.9), rr_joint=jp["rr"], rr_base=ch[bb]["rr"], d_rr_test=md, ci_lo=lo, ci_hi=hi, **kw)


@D("AD08", "Pareto recall-QPS at equal bytes (IVF(1024), B = 2): joint+ vs PQ / PQ4 / AVQ at recall 0.9 / 0.95 chosen on Q_val; keep criterion QPS ratio >= 0.9")
def ad08(C):
    pts, ix, R, Sr, ke = ivf_family(C, 1024, ("joint+", "pq", "pq4", "avq"), (2,))
    allpts = {nm: v[0] for (nm, B), v in pts.items()}; bits = {nm: v[1] for (nm, B), v in pts.items()}
    pareto_rows(C, allpts, nlist=ix.nlist, B=2)
    target_rows(C, allpts, bits, 2, "ivf", nlist=ix.nlist)


# ======================================================================================================= AD09-AD12
def ivf_arms_curves(C, ke, ix, R, Sr, names, B, Ls=LS, Lmax=200):
    out = {}
    for nm in names:
        a = try_ivf(C, nm, B, ke, ix, R, Sr)
        if a is None: continue
        out[nm] = (a, ivf_curve(C, ke, ix, a, timed=False, Ls=Ls, Lmax=Lmax, coding="residual"))
    return out


@D("AD09", "thread scaling 1 / 2 / 4: full-scan byte-LUT (items split over threads) and IVF(1024) query-parallel QPS at the cheapest val point reaching 0.9")
def ad09(C):
    ke = KE()
    for nm in ("joint+", "pq4", "pq"):
        a = try_fs(C, nm, 2, ke)
        if a is None: continue
        pv, pt = fs_pos(C, a); m = mets(pv, pt, 100)
        for nt in (1, 2, 4):
            with ThreadPoolExecutor(nt) as pool:
                def f(q, pool=pool, nt=nt, a=a):
                    L, _ = a.lut256(q); s = ke.par_byte(pool, nt, a.pk, L, a.mtab, a.mcol); return np.argpartition(-s, 99)[:100]
                nq, _ = nq_for(f, C.Qt); tq = tpass(f, C.Qt[:nq])
            put(C, mode="fullscan_items_parallel", **arminfo(a), **armmem(a), **m, threads=nt, qps_scan=1 / tq, ms_scan=1e3 * tq, nq_timed=nq, **tinfo(ke, nt))
        del a
    ix, R, Sr = ivf_prep(C, 1024); ivf_build_row(C, ix, ke)
    for nm, (a, pts) in ivf_arms_curves(C, ke, ix, R, Sr, ("joint+", "pq4", "pq"), 2).items():
        p, ok = cheapest(pts, 0.9); f = ivf_query_fn(C, ke, ix, a, p["nprobe"], p["L"])
        for nt in (1, 2, 4):
            nq = min(len(C.Qt), NQ_MAX); Qs = C.Qt[:nq]
            with ThreadPoolExecutor(nt) as pool:
                list(pool.map(f, Qs[:NWARM])); ts = []
                for _ in range(REPS):
                    t = time.perf_counter(); list(pool.map(f, Qs)); ts.append(time.perf_counter() - t)
            put(C, mode="ivf_query_parallel", **arminfo(a), **armmem(a, ix.nlist), nlist=ix.nlist, nprobe=p["nprobe"], L=p["L"], reached_val=int(ok),
                r10_val=p["r10_val"], r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"], threads=nt, qps=nq / float(np.median(ts)), nq_timed=nq, **tinfo(ke, nt))


@D("AD10", "batched queries (1 / 32 / 256): full-scan batch byte-LUT kernel (item blocks x queries) and IVF(1024) with batched centroid GEMM")
def ad10(C):
    ke = KE(); T0 = tinfo(ke)
    for nm in ("joint+", "pq4", "pq"):
        a = try_fs(C, nm, 2, ke)
        if a is None: continue
        pv, pt = fs_pos(C, a); m = mets(pv, pt, 100)
        for b in (1, 32, 256):
            nb_ = max(1, min(NQ_MAX, len(C.Qt)) // b); Qb = [C.Qt[i * b:(i + 1) * b] for i in range(nb_)]

            def fb(Q, a=a):
                LUTs = np.stack([a.lut256(q)[0] for q in Q]); S = ke.batch(a.pk, LUTs, a.mtab, a.mcol)
                return np.argpartition(-S, 99, 1)[:, :100]
            fb(Qb[0]); nbt = max(1, min(nb_, int(np.ceil(NQ_MIN / b)))); tq = tpass(fb, Qb[:max(nbt, 1)], warm=1) / b
            put(C, mode="fullscan_batch", **arminfo(a), **armmem(a), **m, batch=b, qps_scan=1 / tq, ms_q=1e3 * tq, nq_timed=nbt * b, **T0)
        del a
    ix, R, Sr = ivf_prep(C, 1024); ivf_build_row(C, ix, ke)
    for nm, (a, pts) in ivf_arms_curves(C, ke, ix, R, Sr, ("joint+", "pq4", "pq"), 2).items():
        p, ok = cheapest(pts, 0.9); P, L = p["nprobe"], p["L"]; f1 = ivf_query_fn(C, ke, ix, a, P, L)
        for b in (1, 32, 256):
            nb_ = max(1, min(NQ_MAX, len(C.Qt)) // b); Qb = [C.Qt[i * b:(i + 1) * b] for i in range(nb_)]

            def fb(Q, a=a, P=P, L=L):
                QC = Q @ ix.Cn.T; res = []
                for q, qc in zip(Q, QC):
                    lists = np.argpartition(-qc, P - 1)[:P] if P < ix.nlist else np.arange(ix.nlist)
                    Lu, base = a.lut256(q); s, rows = ke.lists(a.pk, Lu, a.mtab, a.mcol, ix.starts, ix.sizes, lists, qc[lists] + base)
                    k = min(max(L, 10), len(s))
                    if k == 0: res.append(None); continue
                    ids = ix.order[rows[np.argpartition(-s, k - 1)[:k]]]
                    if L > 10: ids = ids[np.argpartition(-(C.X[ids] @ q), min(9, k - 1))[:10]]
                    res.append(ids)
                return res
            nbt = max(1, min(nb_, int(np.ceil(NQ_MIN / b)))); tq = tpass(fb, Qb[:nbt], warm=1) / b
            put(C, mode="ivf_batch", **arminfo(a), **armmem(a, ix.nlist), nlist=ix.nlist, nprobe=P, L=L, reached_val=int(ok), r10_val=p["r10_val"],
                r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"], batch=b, qps=1 / tq, ms_q=1e3 * tq, nq_timed=nbt * b, **T0)


@D("AD11", "latency p50 / p95 / p99 per query at recall 0.9 / 0.95 (val-chosen cheapest IVF(1024) point; full scan + rerank 100)")
def ad11(C):
    ke = KE(); T0 = tinfo(ke); nq = min(NQ_MAX, len(C.Qt)); Qs = C.Qt[:nq]

    def lat(f):
        _, pq = tpass(f, Qs, per_query=True); ms = 1e3 * pq
        return dict(p50_ms=float(np.percentile(ms, 50)), p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)),
                    mean_ms=float(ms.mean()), nq_timed=nq)
    ix, R, Sr = ivf_prep(C, 1024); ivf_build_row(C, ix, ke)
    for nm, (a, pts) in ivf_arms_curves(C, ke, ix, R, Sr, ("joint+", "pq4", "pq"), 2).items():
        for tgt in TARGETS:
            p, ok = cheapest(pts, tgt)
            put(C, mode="ivf", target=tgt, reached_val=int(ok), **arminfo(a), **armmem(a, ix.nlist), nlist=ix.nlist, nprobe=p["nprobe"], L=p["L"],
                r10_val=p["r10_val"], r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"], **lat(ivf_query_fn(C, ke, ix, a, p["nprobe"], p["L"])), **T0)
        del a
    del R
    for nm in ("joint+", "pq4", "pq"):
        a = try_fs(C, nm, 2, ke)
        if a is None: continue
        pv, pt = fs_pos(C, a)

        def f(q, a=a):
            L, _ = a.lut256(q); s = ke.byte(a.pk, L, a.mtab, a.mcol); ids = np.argpartition(-s, 99)[:100]
            return ids[np.argpartition(-(C.X[ids] @ q), 9)[:10]]
        put(C, mode="fullscan_rr100", **arminfo(a), **armmem(a), **mets(pv, pt, 100), **lat(f), **T0); del a


DEPTHS = (10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000)


@D("AD12", "rerank cost: float vectors read per query (smallest depth L reaching recall 0.9 / 0.95 / 0.99 on Q_val), full scan and IVF(1024)")
def ad12(C):
    ke = KE(); pg = -(-4 * C.d // 4096)
    for B in (1, 2):
        for nm in ("joint+", "joint", "rand", "pq", "pq4"):
            a = try_fs(C, nm, B, ke)
            if a is None: continue
            Lm = min(C.n, DEPTHS[-1]); pv, pt = fs_pos(C, a, Lm); grid = [L for L in DEPTHS if L <= Lm]
            for tgt in (0.90, 0.95, 0.99):
                ok = [L for L in grid if rec(pv, L) >= tgt]; L = ok[0] if ok else grid[-1]
                put(C, mode="fullscan", **arminfo(a), **armmem(a), target=tgt, reached_val=int(bool(ok)), L_star=L, float_reads_q=L,
                    float_bytes_q=4.0 * C.d * L, pages_4k_q=L * pg, **mets(pv, pt, L))
            del a
    ix, R, Sr = ivf_prep(C, 1024); ivf_build_row(C, ix, ke); grid = [L for L in DEPTHS if L <= min(C.n, 1000)]
    for nm, (a, pts) in ivf_arms_curves(C, ke, ix, R, Sr, ("joint+", "pq4", "pq"), 2, Ls=grid, Lmax=grid[-1]).items():
        for tgt in (0.90, 0.95, 0.99):
            ok = [p for p in pts if p["rr_val"] >= tgt]
            p = min(ok, key=lambda p: (p["L"], p["nprobe"])) if ok else max(pts, key=lambda p: p["rr_val"])
            put(C, mode="ivf", **arminfo(a), **armmem(a, ix.nlist), nlist=ix.nlist, target=tgt, reached_val=int(bool(ok)), nprobe=p["nprobe"],
                L_star=p["L"], float_reads_q=p["L"], float_bytes_q=4.0 * C.d * p["L"], pages_4k_q=p["L"] * pg,
                r10_val=p["r10_val"], r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"])
        del a


# ======================================================================================================= AD13-AD18
@D("AD13", "two stages: joint+ 1-bit scan -> joint+ 4-bit refine of L1 -> float rerank of L2, vs one stage (joint+ 2-bit, and joint+ at the same total bits) at equal measured time")
def ad13(C):
    from .dirs_z import refine
    ke = KE(); T0 = tinfo(ke)
    a1 = fs_arm(C, "joint+", 1, ke); a4 = fs_arm(C, "joint+", 4, ke); Tc = a1.T + a4.T
    a5 = jp_arm(jplus_fit(C, Tc / C.d, T=Tc), C.X, ke); a2 = fs_arm(C, "joint+", 2, ke)
    assert a5.T == Tc, (a5.T, Tc)
    single = {}
    for nm, a in (("joint+ 2-bit", a2), ("joint+ equal-bits", a5)):
        pts = fs_points(C, ke, a, nmax=C.n); single[nm] = (a, pts)
        for p in pts: put(C, kind="single_stage", arm=nm, **{k: v for k, v in p.items() if k != "hits_t"}, **arminfo(a), **armmem(a), **T0)
    Lm = min(C.n, 5000); I1 = topk(a1.qY(C.Qall), a1.Y, Lm, a1.off(C.Qall))[0]; Q4 = a4.qY(C.Qall); o4 = a4.off(C.Qall)
    for L1 in (200, 1000, 5000):
        if L1 > Lm: continue
        for L2 in (20, 50, 100):
            if L2 >= L1: continue
            I2 = refine(Q4, a4.Y, o4, I1[:, :L1], L2); pv, pt = pos_ids(C, I2)

            def f(q, L1=L1, L2=L2):
                L, _ = a1.lut256(q); s = ke.byte(a1.pk, L, a1.mtab, a1.mcol); c = np.argpartition(-s, L1 - 1)[:L1]
                L4, _ = a4.lut256(q); s2 = ke.rows(a4.pk, L4, a4.mtab, a4.mcol, c); c2 = c[np.argpartition(-s2, L2 - 1)[:L2]]
                return c2[np.argpartition(-(C.X[c2] @ q), 9)[:10]]
            nq, _ = nq_for(f, C.Qt); tq = tpass(f, C.Qt[:nq]); m = mets(pv, pt, L2); hits = (pt < L2).sum(1) / 10.0
            put(C, kind="cascade", arm="joint+ 1b -> 4b -> float", L1=L1, L2=L2, B=5, bits_total=Tc, unequal_memory_vs_2bit=1, qps=1 / tq, ms_q=1e3 * tq,
                nq_timed=nq, **m, **T0)
            for nm, (a, pts) in single.items():          # one stage within the cascade's time: best val recall (L chosen on Q_val)
                ok = [p for p in pts if p["qps"] >= 1 / tq]
                # no single-stage depth is as fast as the cascade: compare with the single stage's best val point anyway
                # (cascade faster AND d > 0 = cascade dominates); never a silent skip (R3 S14)
                single_slower = int(not ok); ok = ok or pts
                p = max(ok, key=lambda p: (p["rr_val"], p["qps"])); md, lo, hi = boot_ci(hits, p["hits_t"], 2000, C.seed)
                put(C, kind="equal_time", arm=nm, L1=L1, L2=L2, L=p["L"], method=a.name, B=a.B, bits_total=a.T, bits_total_cascade=Tc,
                    single_slower_at_every_L=single_slower, cascade_dominates=int(single_slower and lo > 0),
                    equal_memory=int(a.T == Tc), qps_single=p["qps"], qps_cascade=1 / tq, r10_val=p["r10_val"], r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"],
                    rr_cascade=m["rr"], d_cascade_minus_single=md, ci_lo=lo, ci_hi=hi)


@D("AD14", "index build time vs n and d: moments + joint basis, encode + pack, joint+ selection (full), PQ / PQ4 fit + encode, IVF k-means")
def ad14(C):
    ke = KE(); T0 = tinfo(ke); rng = np.random.default_rng(C.seed)
    t = time.time(); a = fs_arm(C, "joint+", 2, ke); t_jp = time.time() - t; pv, pt = fs_pos(C, a)
    put(C, kind="jplus_full_build", **arminfo(a), **armmem(a), n_items=C.n, dim=C.d, t_total_s=t_jp, **mets(pv, pt, 100), **T0); del a
    ns = sorted({min(C.n, m) for m in (100_000, 300_000, 1_000_000)}); dims = sorted({C.d} | {x for x in (64, 128) if x < C.d})
    for dd in dims:
        for m in ns:
            if dd != C.d and m != ns[-1]: continue
            rows = np.sort(rng.permutation(C.n)[:m]); Xs = np.ascontiguousarray(C.X[rows][:, :dd]); Qs = np.ascontiguousarray(C.Qc[:, :dd])
            t = time.time(); mu = Xs.mean(0).astype(np.float64); Sx = second_moment(Xs, mu); Sq = second_moment(Qs); t_mom = time.time() - t
            T = 8 * max(1, (2 * dd) // 8); t = time.time()
            e = build_any("joint_qaware", Sx, Sq, mu, T / dd, C.alphas, C.deltas, np.random.default_rng(C.seed)); t_basis = time.time() - t
            t = time.time(); codes = np.empty((m, dd), np.uint8)
            for s, u in chunks(m): codes[s:u] = quantize_codes(e.transform(Xs[s:u]), e.bits, np.asarray(e.scale))[0]
            t_q = time.time() - t; b = np.asarray(e.bits); offs = np.cumsum(np.r_[0, b[:-1]]); t = time.time()
            pack_sq(codes, b, offs, T // 8, None, int(b.sum())); t_pack = time.time() - t; del codes
            put(C, kind="sq_build", method="joint (kappa=1)", B=2, bits_total=T, n_items=m, dim=dd, t_moments_s=t_mom, t_basis_s=t_basis,
                t_encode_s=t_q, t_pack_s=t_pack, s_per_M_items=1e6 * (t_q + t_pack) / m, recall_na="build-time row", **T0)
            Xc = (Xs - mu.astype(F32)).astype(F32); me = min(m, 100_000)
            for kind in ("pq", "pq4"):
                class _C: pass
                c_ = _C(); c_.d, c_.seed = dd, C.seed
                t = time.time(); a = pq_build(c_, kind, 2, Xc[:me], mu, ke, keep_Y=False, fit_rows=None)
                t_tot = time.time() - t
                put(C, kind="pq_build", method=kind, B=2, bits_total=a.T, n_items=m, dim=dd, train_n=a.info["train_n"], t_fit_s=a.info["t_fit_s"],
                    t_encode_s_extrapolated=a.info["t_encode_s"] * m / me, encode_measured_on=me, t_wall_s=t_tot, recall_na="build-time row", **T0)
                del a
            t = time.time(); f = IVFx(Xs, 1024, C.seed); put(C, kind="ivf_build", nlist=f.nlist, n_items=m, dim=dd, t_kmeans_assign_s=time.time() - t, **T0)
            del Xs, Xc, f


def mem_row(C, name, B, nlist, d, extra=None):
    nb = nbytes_of(C, B); lb = lg2(nlist); dp_pq = -(-d // nb) * nb; dp_pq4 = -(-d // (2 * nb)) * (2 * nb)
    const = {"joint+": 4 * (d * d + 4 * d) + 64, "joint": 4 * (d * d + 2 * d), "pq": 4 * 256 * dp_pq, "pq4": 4 * 16 * dp_pq4,
             "avq": 4 * 256 * dp_pq, "opq": 4 * 256 * dp_pq + 4 * d * d}[name]
    lut = {"joint+": 4 * nb * 256, "joint": 4 * nb * 256, "pq": 4 * nb * 256, "pq4": 4 * 2 * nb * 16, "avq": 4 * nb * 256, "opq": 4 * nb * 256}[name]
    bt = 8 * nb + lb; cen = 4 * nlist * d
    return dict(method=name, B=B, nlist=nlist, bits_code=8 * nb - (4 if name == "joint+" else 0), bits_side_max=4 if name == "joint+" else 0,
                bits_list=lb, bits_total=bt, bits_total_ids=bt + 32, pq_dim_padded=dp_pq if name in ("pq", "avq", "opq") else (dp_pq4 if name == "pq4" else d),
                const_bytes=const + cen, const_centroids_bytes=cen, lut_bytes_q=lut,
                bytes_item_amortised=(bt + 32) / 8 + (const + cen) / C.n, **(extra or {}))


@D("AD15", "full memory of the IVF pipeline (code, coefficient, list id, item id, centroids, basis / codebooks, per-query LUT) + recall at the val-chosen nprobe")
def ad15(C):
    ke = KE()
    for nlist in (1024, 4096):
        for B in (1, 2):
            for nm in ("joint+", "joint", "pq", "pq4", "avq", "opq"):
                put(C, kind="accounting", **mem_row(C, nm, B, min(nlist, max(16, C.n // 8)), C.d), recall_ref="AD05-AD07 / below")
    ix, R, Sr = ivf_prep(C, 1024); ivf_build_row(C, ix, ke)
    for B in (1, 2):
        for nm, (a, pts) in ivf_arms_curves(C, ke, ix, R, Sr, ("joint+", "pq", "pq4"), B).items():
            p, ok = cheapest(pts, 0.9)
            put(C, kind="measured", **mem_row(C, nm, B, ix.nlist, C.d, dict(bits_total_arm=a.T + lg2(ix.nlist), coef=int(getattr(a, "coef", False)))),
                nprobe=p["nprobe"], L=p["L"], reached_val=int(ok), r10_val=p["r10_val"], r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"], bytes_q=p["bytes_q"])
            assert a.T + lg2(ix.nlist) == mem_row(C, nm, B, ix.nlist, C.d)["bits_total"]
            del a


def gt_sets(C, members):
    Xm = C.X[members]; return members[topk(C.Qv, Xm, 100)[0]], members[topk(C.Qt, Xm, 100)[0]]


@D("AD16", "update: add 10% new items (random / shifted along PC1) coded with the old IVF centroids, joint+ model and PQ4 codebooks; recall as items arrive vs rebuilt")
def ad16(C):
    ke = KE(); Ps = ps_grid(1024)
    rb = None
    for mode in ("random", "shift_pc1"):
        new = split_new(C, mode); isn = np.zeros(C.n, bool); isn[new] = True; old = np.nonzero(~isn)[0]
        newp = new[np.random.default_rng(C.seed).permutation(len(new))]
        ix0 = IX(C, 1024, train=old); R = ix0.f.residual(C.X); Sr = second_moment(R[old], np.zeros(C.d))
        arms = {"joint+": jp_arm(jplus_fit(C, 2, ix=ix0, R=R, Sr=Sr, rows=old), R, ke, resid=True, keep_Y=False),
                "pq4": pq_build(C, "pq4", 2, R, None, ke, resid=True, keep_Y=False, fit_rows=old)}
        Psel = {}
        for frac in (0.0, 0.05, 0.10):
            members = np.sort(np.concatenate([old, newp[:int(frac * C.n)]])); gv, gt = gt_sets(C, members); ixs = ix0.sub(C, members)
            for nm, a0 in arms.items():
                out = ivf_rank(ke, ixs, on_ix(a0, ixs), C.Qall, Ps, 100)
                res = {}
                for P in Ps:
                    pv, pt = gpos(out[P][:C.nv], gv[:, :10]), gpos(out[P][C.nv:], gt[:, :10]); res[P] = (pv, pt)
                if nm not in Psel:
                    ok = [P for P in Ps if rec(res[P][0], 100) >= 0.9]; Psel[nm] = ok[0] if ok else Ps[-1]
                pv, pt = res[Psel[nm]]; nm_t = isn[gt[:, :10]]
                put(C, split=mode, step_frac=frac, model="old", method=nm, B=2, nlist=ixs.nlist, nprobe=Psel[nm], bits_total=a0.T + lg2(ixs.nlist),
                    n_members=len(members), new_in_gt10=float(nm_t.mean()), rr100_new_items=float(((pt < 100) & nm_t).sum() / max(1, nm_t.sum())),
                    **mets(pv, pt, 100))
        del arms, R
        if rb is None:                                     # rebuilt on all items (old + 10% new = every item)
            ix1, R1, Sr1 = ivf_prep(C, 1024); rb = {}
            for nm in ("joint+", "pq4"):
                a = ivf_arm(C, nm, 2, ke, ix1, R1, Sr1); out = ivf_rank(ke, ix1, a, C.Qall, [Psel[nm]], 100)[Psel[nm]]; rb[nm] = (pos_ids(C, out), a.T + lg2(ix1.nlist))
            del R1
        for nm, ((pv, pt), bt) in rb.items():
            nm_t = isn[C.gt[:, :10]]
            put(C, split=mode, step_frac=0.10, model="rebuilt", method=nm, B=2, nlist=1024, nprobe=Psel[nm], bits_total=bt, n_members=C.n,
                rr100_new_items=float(((pt < 100) & nm_t).sum() / max(1, nm_t.sum())), **mets(pv, pt, 100))


@D("AD17", "query-map change when a new query log arrives, items NOT re-encoded (diagonal gain on the old code, fit on the new log) vs old map vs re-encoded joint+")
def ad17(C):
    import copy
    ke = KE(); mq = C.Qc.mean(0); w, U = np.linalg.eigh(second_moment(C.Qc, mq.astype(np.float64))); pr = (C.Qc - mq) @ U[:, -1].astype(F32)
    oldlog = np.ascontiguousarray(C.Qc[pr > np.median(pr)]); C_old = copy.copy(C); C_old.Qc = oldlog; C_old.Sq = second_moment(oldlog)
    cal_new = calib_top(C)
    for B in (1, 2):
        old = jp_arm(jplus_fit(C_old, B), C.X, ke); po = mets(*fs_pos(C, old), 100)
        new = fs_arm(C, "joint+", B, ke); pn = mets(*fs_pos(C, new), 100)
        rnd = fs_arm(C, "rand", B, ke); prd = mets(*fs_pos(C, rnd), 100); del rnd
        gs = gain_fit(C, old.e, old.Y, LAMS_AD, cal_new); best = (None, po)
        for lam, g in gs.items():
            I = topk(old.qY(C.Qall) * g[None], old.Y, 200, old.off(C.Qall))[0]; m = mets(*pos_ids(C, I), 100)
            put(C, B=B, arm="old code + new diagonal map", ridge=lam, bits_total=old.T, method="joint+", **m)
            if m["r10_val"] > best[1]["r10_val"] + 1e-12: best = (lam, m)
        for nm, m, bt in (("old code, old map", po, old.T), ("re-encoded with new log", pn, new.T), ("rand (query-agnostic)", prd, new.T),
                          ("old code + new map (val-chosen)", best[1], old.T)):
            put(C, B=B, arm=nm, method="joint+" if "rand" not in nm else "rand", summary=1, bits_total=bt, **m)
        gain = pn["rr"] - po["rr"]; ev_ = gain > 0.005
        put(C, B=B, kind="recovered_share", evaluable=int(ev_), reencode_gain_rr=gain, map_gain_rr=best[1]["rr"] - po["rr"],
            share=(best[1]["rr"] - po["rr"]) / gain if ev_ else None, ridge=str(best[0]))
        del old, new


LAMS_AD = (1e-4, 1e-3, 1e-2, 1e-1)


def bitplanes(C, a, ke):
    """Bit-plane re-layout of a scalar code (plane k = bit b_i - 1 - k of every dimension with b_i > k), byte-padded per
    plane: returns [(PK, dims, bit index, nbytes)]."""
    b = a.bits; codes = a.codes; out = []
    for k in range(int(b.max())):
        dm = np.nonzero(b > k)[0]; t = b[dm] - 1 - k
        rm = np.packbits(((codes[:, dm] >> t[None]) & 1).astype(np.uint8), axis=1, bitorder="little"); out.append((ke.pk(rm), dm, t, rm.shape[1]))
    return out


@D("AD18", "bit-plane scan with early stop (MSB plane over all items, lower planes on shrinking candidate sets, then float rerank 100) vs single-pass scan: QPS at fixed recall")
def ad18(C):
    ke = KE(); T0 = tinfo(ke); Lf = 100
    for nm, B in (("joint+", 2), ("joint+", 4), ("rand", 4)):
        a = try_fs(C, nm, B, ke, keep_codes=True)
        if a is None: continue
        pl = bitplanes(C, a, ke); K = len(pl)
        if K < 2:
            put(C, **arminfo(a), skipped="single bit-plane"); continue
        bits_layout = 8 * sum(p[3] for p in pl) + a.side_bits
        mult = a.mult if a.coef else np.ones(C.n, F32); ones = np.ones(16, F32)
        pv, pt = fs_pos(C, a); m1 = mets(pv, pt, Lf); tb = fs_bench(C, ke, a, "byte", nmax=C.n)
        put(C, kind="single_pass", **arminfo(a), **armmem(a), **m1, qps=tb[f"qps_L{Lf}"], **{k: v for k, v in tb.items() if not k.startswith("qps")}, **T0)

        def luts(q):
            w, c0, _ = a.w(q); Ls_, cst = [], []
            for k, (pk, dm, t, nbk) in enumerate(pl):
                wb = np.zeros(8 * nbk); wb[:len(dm)] = w[dm] * 2.0 ** t; Ls_.append((wb.reshape(nbk, 8) @ BITS8).astype(F32))
                r = np.maximum(0, a.bits - 1 - k); cst.append(F32(c0 + 0.5 * (w * (2.0 ** r - 1)).sum()))
            return Ls_, cst

        def prog(q, sc, plane0=None):
            K0, sh = sc
            Ls_, cst = luts(q); S = ke.byte(pl[0][0], Ls_[0], ones, -1) if plane0 is None else plane0
            est = mult * (S + cst[0]); c = np.argpartition(-est, K0 - 1)[:K0]; Sc = S[c]
            for k in range(1, K):
                Sc = Sc + ke.rows(pl[k][0], Ls_[k], ones, -1, c); est = mult[c] * (Sc + cst[k])
                keep = Lf if k == K - 1 else max(Lf, len(c) // sh); keep = min(keep, len(c))
                o = np.argpartition(-est, keep - 1)[:keep]; c, Sc = c[o], Sc[o]
            return c[np.argsort(-(mult[c] * (Sc + cst[-1])), kind="stable")]
        scheds = sorted({(max(Lf, int(f * C.n)), sh) for f in (1 / 2, 1 / 4, 1 / 8, 1 / 16) for sh in (2, 4)})
        ids = {K0: np.full((len(C.Qall), Lf), -1, np.int64) for K0 in scheds}
        for i, q in enumerate(C.Qall):
            Ls_, _ = luts(q); S0 = ke.byte(pl[0][0], Ls_[0], ones, -1)
            for K0 in scheds:
                r = prog(q, K0, S0); ids[K0][i, :len(r)] = r
        res = []
        for K0 in scheds:
            qv, qt = pos_ids(C, ids[K0]); m = mets(qv, qt, Lf)

            def f(q, K0=K0):
                c = prog(q, K0)[:Lf]; return c[np.argpartition(-(C.X[c] @ q), 9)[:10]]
            nq, _ = nq_for(f, C.Qt); tq = tpass(f, C.Qt[:nq])
            put(C, kind="bitplane", **arminfo(a), K0=K0[0], shrink=K0[1], planes=K, bits_total=bits_layout, bits_total_unpadded=a.T, padding_bits=bits_layout - a.T,
                **m, qps=1 / tq, ms_q=1e3 * tq, nq_timed=nq, **T0)
            res.append((K0, m, 1 / tq))
        ok = [r for r in res if r[1]["rr_val"] >= m1["rr_val"] - 0.005]
        if ok:
            K0, m, qps = max(ok, key=lambda r: r[2])
            put(C, kind="fixed_recall_choice", **arminfo(a), K0=K0[0], shrink=K0[1], bits_total=bits_layout, r10_val=m["r10_val"], r10=m["r10"], rr_val=m["rr_val"], rr=m["rr"],
                rr_single=m1["rr"], qps=qps, qps_single=tb[f"qps_L{Lf}"], speedup=qps / tb[f"qps_L{Lf}"])
        else:
            put(C, kind="fixed_recall_choice", **arminfo(a), bits_total=bits_layout, skipped="no schedule keeps val recall within 0.005 of single pass")
        del a, pl


# ======================================================================================================= AD19, AD20
def _relerr(s, ref):
    return float(np.abs(np.asarray(s, np.float64) - ref).max() / max(float(np.std(ref)), 1e-30))


@D("AD19", "kernel correctness: every kernel (byte, nibble, field, rows, lists, batch, threads, int8, u8 LUT, bit-planes) vs numpy float scores (max rel err <= 1e-5), packing round trip, numba vs numpy")
def ad19(C):
    ke0 = KE(); tol = 1e-5; nt = min(C.n, 200_000); nq = 8
    engines = ["numpy"] + (["numba"] if _numba is not None else [])

    def chk(arm, kern, err, eng, tol=tol, **kw):
        put(C, check=kern, **arminfo(arm), engine_checked=eng, max_rel_err=err, tol=tol, ok=int(err <= tol), bits_total=arm.T, **kw)
    sq_forced = None
    e = build_any("joint_qaware", C.Sx, C.Sq, C.mu, (8 * nbytes_of(C, 2) - 4) / C.d, C.alphas, C.deltas, np.random.default_rng(C.seed))
    sq_forced = make_sq(C, "joint+coef(forced)", 2, 8 * nbytes_of(C, 2), e, transform(e, C.X), True, False, True, True, ke0.lay, None)
    arms = [fs_arm(C, "joint+", 2, ke0, keep_codes=True), sq_forced, fs_arm(C, "rand", 4, ke0, keep_codes=True), fs_arm(C, "pq", 2, ke0), fs_arm(C, "pq4", 2, ke0)]
    Qs = C.Qt[:nq]
    for a in arms:
        Yh = a.Y[:nt].astype(np.float64); refs = [Yh @ a.qY(q[None])[0].astype(np.float64) for q in Qs]
        if a.kind == "sq":
            ok = int(np.array_equal(unpack_sq(a.rm[:nt], a.bits, a.offs), a.codes[:nt]))
            put(C, check="pack_roundtrip", **arminfo(a), ok=ok, bits_total=a.T)
        else:
            A = a.A[:nt]; back = a.rm[:nt] if a.K == 256 else np.stack([a.rm[:nt] & 15, a.rm[:nt] >> 4], 2).reshape(nt, -1)[:, :a.nsub]
            put(C, check="pack_roundtrip", **arminfo(a), ok=int(np.array_equal(back, A)), bits_total=a.T)
        for eng in engines:
            ke = KE(eng); pk = ke.pk(a.rm[:nt]); e1 = e2 = e3 = e4 = e5 = e6 = 0.0
            rows = np.random.default_rng(C.seed).choice(nt, min(nt, 5000), replace=False)
            for q, ref in zip(Qs, refs):
                L, _ = a.lut256(q); e1 = max(e1, _relerr(ke.byte(pk, L, a.mtab, a.mcol), ref)); e2 = max(e2, _relerr(ke.rows(pk, L, a.mtab, a.mcol, rows), ref[rows]))
                if a.kind == "sq" or a.K == 16:
                    L16, _ = a.lut16(q); e3 = max(e3, _relerr(ke.nib(pk, L16, a.mtab, a.mcol), ref))
                if a.kind == "sq":
                    w, c0, _ = a.fw(q); e4 = max(e4, _relerr(ke.field(pk, a.F, w, c0, a.mtab, a.mcol), ref))
                with ThreadPoolExecutor(2) as pool: e5 = max(e5, _relerr(ke.par_byte(pool, 2, pk, L, a.mtab, a.mcol), ref))
            LUTs = np.stack([a.lut256(q)[0] for q in Qs]); S = ke.batch(pk, LUTs, a.mtab, a.mcol)
            e6 = max(_relerr(S[i], refs[i]) for i in range(nq))
            for kern, err in (("byte", e1), ("rows", e2), ("nib", e3), ("field", e4), ("byte_2threads", e5), ("batch", e6)):
                if kern == "nib" and not (a.kind == "sq" or a.K == 16): continue
                if kern == "field" and a.kind != "sq": continue
                chk(a, kern, err, eng)
            if a.kind == "sq":                               # quantised variants vs their exact emulation
                mult = a.mult if a.coef else np.ones(C.n, F32); V = a.codes[:nt][:, a.dims].astype(np.float64); ei = eq = 0.0
                rmn = a.rm[:nt]; NB = np.empty((nt, 2 * a.nb), np.int64); NB[:, 0::2] = rmn & 15; NB[:, 1::2] = rmn >> 4
                for q in Qs:
                    wq, dl, c0 = wint8(a, q); ref = (dl * (V @ wq) + c0) * mult[:nt]
                    ei = max(ei, _relerr(ke.int8(pk, a.F, wq, dl, c0, a.mtab, a.mcol), ref))
                    Tq, dl, bias = lutq(a, q, 8); ref = (dl * Tq[np.arange(2 * a.nb)[None], NB].sum(1) + bias) * mult[:nt]
                    eq = max(eq, _relerr(ke.nibq(pk, Tq, dl, bias, a.mtab, a.mcol), ref))
                chk(a, "int8_vs_emulation", ei, eng); chk(a, "nibq8_vs_emulation", eq, eng)
                pl = bitplanes(C, a, ke); eb = 0.0
                for q, ref in zip(Qs, refs):
                    w, c0, _ = a.w(q); s = np.zeros(C.n)
                    for pk_, dm, t, nbk in pl:
                        wb = np.zeros(8 * nbk); wb[:len(dm)] = w[dm] * 2.0 ** t
                        s += ke.byte(pk_, (wb.reshape(nbk, 8) @ BITS8).astype(F32), np.ones(16, F32), -1)
                    eb = max(eb, _relerr(((s + c0) * (a.mult if a.coef else 1.0))[:nt], ref))
                chk(a, "bitplanes_sum", eb, eng, tol=1e-4)
        if _numba is None:                                   # numba source loops (plain Python) on a tiny slice vs numpy
            m = min(300, nt); kl, kn = KE("loops"), KE("numpy"); pl_, pn_ = kl.pk(a.rm[:m]), kn.pk(a.rm[:m]); el = 0.0
            for q in Qs[:2]:
                L, _ = a.lut256(q); el = max(el, _relerr(kl.byte(pl_, L, a.mtab, a.mcol), kn.byte(pn_, L, a.mtab, a.mcol).astype(np.float64)))
                el = max(el, _relerr(kl.batch(pl_, L[None], a.mtab, a.mcol)[0], kn.byte(pn_, L, a.mtab, a.mcol).astype(np.float64)))
                if a.kind == "sq" or a.K == 16:
                    L16, _ = a.lut16(q); el = max(el, _relerr(kl.nib(pl_, L16, a.mtab, a.mcol), kn.nib(pn_, L16, a.mtab, a.mcol).astype(np.float64)))
                if a.kind == "sq":
                    w, c0, _ = a.fw(q); el = max(el, _relerr(kl.field(pl_, a.F, w, c0, a.mtab, a.mcol), kn.field(pn_, a.F, w, c0, a.mtab, a.mcol).astype(np.float64)))
                    wq, dl, c0 = wint8(a, q); el = max(el, _relerr(kl.int8(pl_, a.F, wq, dl, c0, a.mtab, a.mcol), kn.int8(pn_, a.F, wq, dl, c0, a.mtab, a.mcol).astype(np.float64)))
                    Tq, dl, bias = lutq(a, q); el = max(el, _relerr(kl.nibq(pl_, Tq, dl, bias, a.mtab, a.mcol), kn.nibq(pn_, Tq, dl, bias, a.mtab, a.mcol).astype(np.float64)))
            chk(a, "loops_vs_numpy", el, "python_loops(numba source)")
    del arms, sq_forced
    ix, R, Sr = ivf_prep(C, 1024)                            # IVF list kernel vs float reference
    for nm in ("joint", "pq4"):
        a = ivf_arm(C, nm, 1, ke0, ix, R, Sr, keep_Y=True); rm_s = a.rm[ix.order]
        for eng in engines + (["loops"] if _numba is None else []):
            ke = KE(eng); pk = ke.pk(rm_s); err = 0.0
            for q in Qs[:4 if eng != "loops" else 1]:
                qc = ix.Cn @ q; lists = np.argsort(-qc)[:8 if eng != "loops" else 2]; L, base = a.lut256(q)
                s, rows = ke.lists(pk, L, a.mtab, a.mcol, ix.starts, ix.sizes, lists, qc[lists] + base)
                lid = np.repeat(lists, ix.sizes[lists]); ref = a.Y[ix.order[rows]].astype(np.float64) @ a.qY(q[None])[0].astype(np.float64) + qc[lid]
                err = max(err, _relerr(s, ref))
            chk(a, "ivf_lists", err, eng, nlist=ix.nlist)
        del a


@D("AD20", "summary: recommended configuration per byte budget (B = 1, 2) and recall / latency target, full scan and IVF(1024), chosen on Q_val; joint+ vs best baseline")
def ad20(C):
    ke = KE(); ix, R, Sr = ivf_prep(C, 1024); ivf_build_row(C, ix, ke)
    for B in (1, 2):
        allpts, bits = {}, {}
        for nm in ("joint+", "pq", "pq4", "avq"):
            a = try_fs(C, nm, B, ke)
            if a is not None:
                allpts[f"{nm}/fullscan"] = fs_points(C, ke, a, kerns=("byte", "nib") if nm in ("joint+", "pq4") else ("byte",)); bits[f"{nm}/fullscan"] = a.T; del a
            a = try_ivf(C, nm, B, ke, ix, R, Sr)
            if a is not None:
                allpts[f"{nm}/ivf"] = ivf_curve(C, ke, ix, a, coding="residual"); bits[f"{nm}/ivf"] = a.T + lg2(ix.nlist); del a
        for mode in ("fullscan", "ivf"):
            sub = {k.split("/")[0]: v for k, v in allpts.items() if k.endswith(mode)}; sb = {k.split("/")[0]: v for k, v in bits.items() if k.endswith(mode)}
            target_rows(C, sub, sb, B, mode)
        for tgt in TARGETS:                                   # overall recommendation (any method, any mode)
            ch = [(k, op_point(v, tgt)) for k, v in allpts.items()]; ch = [(k, p) for k, p in ch if p is not None]
            if not ch:
                put(C, kind="recommend", B=B, target=tgt, skipped="no configuration reaches the target on Q_val"); continue
            k, p = max(ch, key=lambda kp: kp[1]["qps"])
            put(C, kind="recommend", B=B, target=tgt, config=k, method=k.split("/")[0], mode=k.split("/")[1], nprobe=p["nprobe"], L=p["L"], bits_total=bits[k],
                r10_val=p["r10_val"], r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"], qps=p["qps"], ms_q=p["ms_q"])
        tms = sorted(p["ms_q"] for v in allpts.values() for p in v if "qps" in p)
        for ms in sorted({float(np.quantile(tms, f)) for f in (0.1, 0.25, 0.5)}) if tms else []:
            ok = [(k, p) for k, v in allpts.items() for p in v if "qps" in p and p["ms_q"] <= ms]
            if not ok: continue
            k, p = max(ok, key=lambda kp: (kp[1]["rr_val"], kp[1]["qps"]))
            put(C, kind="recommend_latency", B=B, budget_ms=ms, config=k, method=k.split("/")[0], nprobe=p["nprobe"], L=p["L"], bits_total=bits[k],
                r10_val=p["r10_val"], r10=p["r10"], rr_val=p["rr_val"], rr=p["rr"], ms_q=p["ms_q"])
