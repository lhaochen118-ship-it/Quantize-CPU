"""Runtime build + ctypes wrapper of qdot.cpp (packed-code inner-product scan with top-k), and the numpy reference.

Build: g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 qdot.cpp, cached in $QVS_KERNEL_CACHE (default
/tmp/qvs_kernels) under a key = sha256(source, flags, compiler version, CPU model + ISA flags). The build happens at
first use on the machine that runs the job (Kaggle ships the source). A failed build raises RuntimeError: there is no
fallback, so a result can never be labelled with a kernel that did not run. The scalar path is always compiled; the
AVX2 / AVX-512 paths are compiled when -march=native enables them and are used only if the CPU reports them
(runtime check in C++); asking for an unavailable ISA raises.

Estimator (identical to qvs.core.Encoder decode + dot; see qdot.cpp header):
    score(q, i) = <q, mu> + f_i * sum_{t: b_t > 0} w_t (code_it - h_t),  w_t = (q @ Qf)_t * step_t,
    step_t = float32(2 scale_t / 2^b_t), h_t = 2^(b_t - 1) - 1/2, f_i = ||y_i|| (isotropic encoders) or 1.
Python reference (Encoder): <q, mu> + (q @ Qf) . y_hat_i with y_hat_it = float32((code_it - h_t) * step_t) [* f_i].
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
import time

import numpy as np

from ..quantizers.packing import BLOCK, pack, unpack

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "qdot.cpp")
CXX = os.environ.get("QVS_CXX", "g++")
FLAGS = ("-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++17")
ISAS = {"scalar": 0, "avx2": 1, "avx512": 2}
U24 = 2.0 ** -24                    # unit roundoff of float32
F32 = np.float32


# ----------------------------------------------------------------------------------------------- machine info
def cpu_info():
    """CPU model, logical CPUs and the ISA flags that matter here, read from /proc/cpuinfo (Linux)."""
    model, flags = platform.processor() or "unknown", set()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name") and model in ("unknown", "", "x86_64"):
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("flags") and not flags:
                    flags = set(line.split(":", 1)[1].split())
    except OSError:
        pass
    want = ("avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vnni", "avx_vnni")
    return dict(cpu_model=model, cpu_count=os.cpu_count(), cpu_flags=",".join(f for f in want if f in flags))


def compiler_version():
    try:
        return subprocess.run([CXX, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(f"C++ compiler {CXX!r} not usable: {e}") from e


def cache_dir():
    d = os.environ.get("QVS_KERNEL_CACHE", "/tmp/qvs_kernels")
    os.makedirs(d, exist_ok=True)
    return d


def build(force=False):
    """Compile qdot.cpp (if not cached) and return the path of the shared library. Raises RuntimeError on failure."""
    src = open(SRC, "rb").read()
    ci = cpu_info()
    key = hashlib.sha256(src + " ".join(FLAGS).encode() + compiler_version().encode()
                         + (ci["cpu_model"] + ci["cpu_flags"]).encode()).hexdigest()[:16]
    out = os.path.join(cache_dir(), f"qdot_{key}.so")
    if os.path.exists(out) and not force:
        return out
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache_dir()); os.close(fd)
    cmd = [CXX, *FLAGS, SRC, "-o", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        os.unlink(tmp)
        raise RuntimeError(f"kernel build failed ({' '.join(cmd)}):\n{r.stderr[-4000:]}")
    os.replace(tmp, out)            # atomic: concurrent jobs never load a half-written library
    return out


_LIB = None
_P = ctypes.c_void_p


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(build())
        L.qdot_isa_compiled.restype = ctypes.c_int; L.qdot_isa_compiled.argtypes = []
        L.qdot_isa_runtime.restype = ctypes.c_int; L.qdot_isa_runtime.argtypes = []
        i32, i64 = ctypes.c_int, ctypes.c_int64
        L.qdot_prepare.restype = i32
        L.qdot_prepare.argtypes = [_P, i32, i32, _P, i32, _P, _P, _P, i32, i32, _P, _P]
        L.qdot_scan.restype = i32
        L.qdot_scan.argtypes = [_P, i64, i32, i32, _P, _P, _P, _P, _P, _P, _P, _P, _P, i32, i32, i32, i32, _P, _P, _P]
        _LIB = L
    return _LIB


def isa_compiled():
    m = lib().qdot_isa_compiled(); return [k for k, v in ISAS.items() if m >> v & 1]


def isa_available():
    """ISA paths that are compiled AND supported by this CPU, slowest first."""
    m = lib().qdot_isa_compiled() & lib().qdot_isa_runtime(); return [k for k, v in ISAS.items() if m >> v & 1]


def best_isa():
    return isa_available()[-1]


def build_info():
    """Columns recorded with every timed result."""
    return dict(**cpu_info(), compiler=compiler_version(), cxx_flags=" ".join(FLAGS),
                isa_compiled="+".join(isa_compiled()), isa_available="+".join(isa_available()))


# ----------------------------------------------------------------------------------------------- encoder side
def encoder_step(enc):
    """Per-coordinate quantiser step, float32, exactly as qvs.core.quantize_codes computes it (0 where bits = 0)."""
    bits = np.asarray(enc.bits, np.int64); sc = np.asarray(enc.scale, np.float64); st = np.zeros(len(bits), F32)
    for b in np.unique(bits):
        if b == 0:
            continue
        cols = np.nonzero(bits == b)[0]
        st[cols] = (2.0 * sc[cols] / (1 << int(b))).astype(F32)
    return st


def codes_of(Y, bits, step):
    """uint8 codes of qvs.core.quantize_codes (same float32 expressions, without building y_hat)."""
    n, d = Y.shape; codes = np.zeros((n, d), np.uint8)
    for b in np.unique(bits):
        if b == 0:
            continue
        cols = np.nonzero(bits == b)[0]; L = 1 << int(b)
        k = np.clip(np.floor(Y[:, cols] / step[cols]) + L // 2, 0, L - 1)
        codes[:, cols] = k.astype(np.uint8)
    return codes


def encode_codes(enc, X, chunk=200_000):
    """Codes (n, d) uint8 and per-vector factor (n,) float32 or None of qvs.core.Encoder.encode (same arithmetic:
    decode(codes, vf) equals enc.encode(X) bit for bit; checked by the tests and by CK01)."""
    n, d = X.shape[0], len(enc.bits); bits = np.asarray(enc.bits, np.int64); step = encoder_step(enc)
    codes = np.empty((n, d), np.uint8); vf = np.empty(n, F32) if enc.isotropic else None
    for s in range(0, n, chunk):
        Y = enc.transform(X[s:s + chunk])
        if enc.isotropic:
            nr = np.linalg.norm(Y, axis=1, keepdims=True).astype(F32)
            nr[nr == 0] = 1.0
            codes[s:s + chunk] = codes_of(Y / nr, bits, step); vf[s:s + chunk] = nr[:, 0]
        else:
            codes[s:s + chunk] = codes_of(Y, bits, step)
    return codes, vf


def decode(codes, bits, step, vf=None):
    """y_hat (n, d) float32 exactly as qvs.core.quantize_codes / Encoder.encode build it."""
    bits = np.asarray(bits, np.int64); Yh = np.zeros(codes.shape, F32)
    for b in np.unique(bits):
        if b == 0:
            continue
        cols = np.nonzero(bits == b)[0]; L = 1 << int(b)
        k = codes[:, cols].astype(F32)
        Yh[:, cols] = ((k - L // 2 + 0.5) * step[cols]).astype(F32)
    if vf is not None:
        Yh = Yh * np.asarray(vf, F32)[:, None]
    return Yh


def kernel_tables(bits):
    """Per kernel coordinate (bits > 0, stream order): kidx, lo, hi, sr, sl, mask, h (see qdot.cpp header)."""
    bits = np.asarray(bits, np.int64)
    offs = np.concatenate([[0], np.cumsum(bits)[:-1]]).astype(np.int64) if len(bits) else np.zeros(0, np.int64)
    kidx = np.nonzero(bits > 0)[0]; b = bits[kidx]; o = offs[kidx]
    lo, sr = o // 32, o % 32
    st = (sr + b) > 32
    hi = lo + st.astype(np.int64); sl = np.where(st, 32 - sr, 32)
    mask = (np.int64(1) << b) - 1
    h = (2.0 ** (b - 1) - 0.5).astype(F32)
    i32 = lambda v: np.ascontiguousarray(v, np.int32)
    return dict(kidx=i32(kidx), lo=i32(lo), hi=i32(hi), sr=i32(sr), sl=i32(sl), mask=np.ascontiguousarray(mask, np.uint32), h=h)


# ----------------------------------------------------------------------------------------------- packed index
class PackedIndex:
    """Packed codes (block32 layout) + the query-side map of an Encoder; scans with the C++ kernel.

    codes (n, d) uint8, bits (d,), step (d,) float32 (encoder_step), Qf (D, d) float32 query map (q' = q @ Qf),
    muf (D,) float32 mean (score offset <q, mu>), vf (n,) float32 per-vector factor or None."""

    def __init__(self, codes, bits, step, Qf, muf, vf=None):
        self.bits = np.asarray(bits, np.int64); self.n, self.d = codes.shape
        t = time.perf_counter()
        buf, self.meta = pack(codes, self.bits, "block32")
        self.pack_s = time.perf_counter() - t
        self.buf = buf.view(np.uint32) if buf.size else np.zeros(1, np.uint32)   # non-null pointer when empty
        self.tab = kernel_tables(self.bits); self.dk = len(self.tab["kidx"])
        self.step = np.ascontiguousarray(np.asarray(step, F32)[self.tab["kidx"]])
        self.Qf = np.ascontiguousarray(Qf, F32); self.D = self.Qf.shape[0]
        assert self.Qf.shape[1] == self.d, (self.Qf.shape, self.d)
        self.muf = np.ascontiguousarray(muf, F32)
        self.vf = None if vf is None else np.ascontiguousarray(vf, F32)
        if self.vf is not None:
            assert self.vf.shape == (self.n,) and np.isfinite(self.vf).all()
        self.maxabs = (self.tab["h"].astype(np.float64) * self.step)          # max |y_hat_t| before f_i
        self.fmax = 1.0 if self.vf is None or self.n == 0 else float(np.abs(self.vf).max())

    @classmethod
    def from_encoder(cls, enc, X, chunk=200_000):
        """Encode X with enc (codes as Encoder.encode) and pack. Returns (index, codes, info) with encode_s / pack_s."""
        t = time.perf_counter(); codes, vf = encode_codes(enc, X, chunk); te = time.perf_counter() - t
        idx = cls(codes, enc.bits, encoder_step(enc), enc.Qf, enc.muf, vf)
        return idx, codes, dict(encode_s=te, pack_s=idx.pack_s)

    def unpacked(self):
        """Codes read back from the packed buffer (exact inverse of pack)."""
        return unpack(self.buf.view(np.uint8)[:self.meta.nbytes], self.meta)

    # -------------------------------------------------------------- query side
    def prepare(self, Q, threads=1):
        """C++ query transform: W (nq, dk) and a (nq,) (part of every timed search)."""
        Q = np.ascontiguousarray(Q, F32); nq = Q.shape[0]
        W = np.empty((nq, self.dk), F32); a = np.empty(nq, F32)
        if nq == 0:
            return W, a
        if self.dk == 0:
            return W, (Q @ self.muf).astype(F32)
        r = lib().qdot_prepare(Q.ctypes.data, nq, self.D, self.Qf.ctypes.data, self.d, self.muf.ctypes.data,
                               self.tab["kidx"].ctypes.data, self.step.ctypes.data, self.dk, int(threads),
                               W.ctypes.data, a.ctypes.data)
        if r != 0:
            raise RuntimeError(f"qdot_prepare returned {r}")
        return W, a

    def prepare_numpy(self, Q):
        """Same quantities with numpy (q' = Q @ Qf as Encoder.qmap; a = Q @ muf as Encoder.scores)."""
        Q = np.asarray(Q, F32); qp = Q @ self.Qf
        return np.ascontiguousarray(qp[:, self.tab["kidx"]] * self.step, F32), np.ascontiguousarray(Q @ self.muf, F32)

    # -------------------------------------------------------------- scans
    def _scan(self, W, a, k, isa, threads, all_scores):
        W = np.ascontiguousarray(W, F32); a = np.ascontiguousarray(a, F32); nq = W.shape[0]
        if not (np.isfinite(W).all() and np.isfinite(a).all()):
            raise ValueError("non-finite query weights")
        isa = best_isa() if isa == "auto" else isa
        if isa not in ISAS:
            raise ValueError(f"isa must be one of {list(ISAS)} or 'auto'")
        T = self.tab; vf = 0 if self.vf is None else self.vf.ctypes.data
        nw = max(self.meta.nw32, 1)
        if all_scores:
            S = np.empty((nq, self.n), F32); args = (S.ctypes.data, None, None); kk = 0
        else:
            k = int(k)
            if k < 1:
                raise ValueError("k >= 1")
            I = np.empty((nq, k), np.int64); V = np.empty((nq, k), F32); args = (None, I.ctypes.data, V.ctypes.data); kk = k
        if self.dk == 0:            # all widths 0: score = <q, mu> for every vector (no code bits)
            S0 = np.repeat(a[:, None], self.n, 1)
            if all_scores:
                return S0
            I[:] = -1; V[:] = -np.inf; m = min(k, self.n)
            I[:, :m] = np.arange(m); V[:, :m] = S0[:, :m]
            return I, V
        r = lib().qdot_scan(self.buf.ctypes.data, self.n, nw, self.dk, T["lo"].ctypes.data, T["hi"].ctypes.data,
                            T["sr"].ctypes.data, T["sl"].ctypes.data, T["mask"].ctypes.data, T["h"].ctypes.data, vf,
                            W.ctypes.data, a.ctypes.data, nq, kk, ISAS[isa], int(threads), *args)
        if r != 0:
            raise RuntimeError(f"qdot_scan returned {r} (isa={isa}, available={isa_available()})")
        return S if all_scores else (I, V)

    def scan(self, W, a, k, isa="auto", threads=1):
        """Top-k (indices (nq, k) int64, scores (nq, k) float32), best first, ties by smaller index; -1/-inf if n < k."""
        return self._scan(W, a, k, isa, threads, False)

    def scores(self, W, a, isa="auto", threads=1):
        """All kernel scores (nq, n) float32 (parity tests)."""
        return self._scan(W, a, 0, isa, threads, True)

    def search(self, Q, k, isa="auto", threads=1):
        """End to end: C++ query transform + scan + top-k (what is timed)."""
        W, a = self.prepare(Q, threads)
        return self.scan(W, a, k, isa, threads)

    # -------------------------------------------------------------- reference and tolerance
    def score_tol(self, Q):
        """Per-query bound on |kernel score - reference score| (float32 rounding of both computations):
        tol_q = 2 (D + dk + 8) u M_q, u = 2^-24, M_q = |q|.|mu| + f_max sum_t (|q| @ |Qf|)_t max|y_hat_t|.
        M_q bounds the sum of absolute values of every product in both the transform and the dot product, and
        recursive float32 summation of m terms errs by <= m u sum|terms| (first order), once per side."""
        Q = np.abs(np.asarray(Q, np.float64))
        M = Q @ np.abs(self.muf.astype(np.float64))
        if self.dk:
            M = M + self.fmax * (Q @ np.abs(self.Qf[:, self.tab["kidx"]].astype(np.float64))) @ self.maxabs
        return 2.0 * (self.D + self.dk + 8) * U24 * M


def reference_scores(codes, bits, step, Qf, muf, Q, vf=None, rows=None):
    """Python reference scores (Encoder decode + dot): (Q @ Qf) @ y_hat.T + Q @ muf, float32; rows: item subset."""
    C = codes if rows is None else codes[rows]
    Yh = decode(C, bits, step, None if vf is None else (vf if rows is None else vf[rows]))
    Q = np.asarray(Q, F32)
    return (Q @ np.asarray(Qf, F32)) @ Yh.T + (Q @ np.asarray(muf, F32))[:, None]


def reference_topk(codes, bits, step, Qf, muf, Q, k, vf=None, chunk=1 << 15, qchunk=1024):
    """Top-k of the reference scores, chunked over items (no float copy of the whole database). Candidates are kept
    with argpartition, so exactly tied scores at the k-th place may be resolved differently from the kernel (compare
    with topk_agree, which accepts ties within the score tolerance); the returned k are ordered (score desc, index
    asc). Returns (I, V); -1 / -inf when n < k."""
    n = codes.shape[0]; m = len(Q); I = np.full((m, k), -1, np.int64); V = np.full((m, k), -np.inf, F32)
    Qm = np.asarray(Q, F32) @ np.asarray(Qf, F32); off = np.asarray(Q, F32) @ np.asarray(muf, F32)
    for a in range(0, m, qchunk):
        e_q = min(m, a + qchunk); bv = np.zeros((e_q - a, 0), F32); bi = np.zeros(bv.shape, np.int64)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            Yh = decode(codes[s:e], bits, step, None if vf is None else vf[s:e])
            S = Qm[a:e_q] @ Yh.T + off[a:e_q, None]
            kk = min(k, S.shape[1]); p = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            bv = np.concatenate([bv, np.take_along_axis(S, p, 1)], 1); bi = np.concatenate([bi, p + s], 1)
            if bv.shape[1] > k:
                p = np.argpartition(-bv, k - 1, axis=1)[:, :k]
                bv = np.take_along_axis(bv, p, 1); bi = np.take_along_axis(bi, p, 1)
        o = _order(bv, bi); kk = bv.shape[1]
        V[a:e_q, :kk] = np.take_along_axis(bv, o, 1); I[a:e_q, :kk] = np.take_along_axis(bi, o, 1)
    return I, V


def reference_scores_all(codes, bits, step, Qf, muf, Q, vf=None, chunk=1 << 15):
    """All reference scores (nq, n) float32, chunked over items (parity of a few queries on the full database)."""
    n = codes.shape[0]; Q = np.asarray(Q, F32); S = np.empty((len(Q), n), F32)
    Qm = Q @ np.asarray(Qf, F32); off = Q @ np.asarray(muf, F32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        S[:, s:e] = Qm @ decode(codes[s:e], bits, step, None if vf is None else vf[s:e]).T + off[:, None]
    return S


def _order(v, i):
    """Row-wise argsort by (score desc, index asc)."""
    o = np.argsort(i, axis=1, kind="stable")
    o2 = np.argsort(-np.take_along_axis(v, o, 1), axis=1, kind="stable")
    return np.take_along_axis(o, o2, 1)


def topk_agree(I_k, I_r, ref_score_of, tol, k):
    """Top-k equality up to ties. For each query the two top-k SETS are compared; a difference is accepted only if
    every item in the symmetric difference has a reference score within tol[q] of the reference k-th score.
    ref_score_of(q, items) -> reference scores. Returns dict(n_diff_queries, n_unexplained, max_rel_gap)."""
    nd, bad, gap = 0, 0, 0.0
    for q in range(len(I_k)):
        a = set(int(x) for x in I_k[q, :k] if x >= 0); b = set(int(x) for x in I_r[q, :k] if x >= 0)
        if a == b:
            continue
        nd += 1
        diff = np.array(sorted(a ^ b), np.int64)
        kth = ref_score_of(q, np.array([I_r[q, min(k, int((I_r[q] >= 0).sum())) - 1]], np.int64))[0]
        g = np.abs(ref_score_of(q, diff) - kth)
        gap = max(gap, float(g.max() / max(tol[q], 1e-30)))
        if (g > tol[q]).any():
            bad += 1
    return dict(n_diff_queries=nd, n_unexplained=bad, max_rel_gap=gap)
