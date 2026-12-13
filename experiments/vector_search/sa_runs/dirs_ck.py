"""Family CK (round 5: W1-04 CPU-KERNEL, CK part of W2-03 CPU-SCALE): C++ scan kernels on PACKED codes.

Codes of qvs.core.Encoder are packed as a bitstream (qvs.quantizers.packing, layout block32, no float copy of the
database) and scanned by qvs/kernels/qdot.cpp (scalar C++ reference, AVX2, AVX-512; runtime build with
g++ -O3 -march=native -fopenmp). Estimator = Encoder decode + dot, exactly (see qvs/kernels/cpu.py).

Directions
* CK01 parity + memory: per arm (joint_qaware B=2,3,4 with mixed bits; rand and iso_geomean with uniform bits),
  (a) packing round trip on the real codes and decode == Encoder.encode bit for bit, (b) all scores of NPAR queries on
  the full database: scalar C++ vs numpy reference within score_tol, every SIMD path vs scalar, (c) recall@10 of the
  kernel top-10 on Q_test equals the Python reference recall (differences only on queries whose top-10 sets differ by
  score ties within tolerance: asserted), (d) effective BPE from the layout == hand count (asserted).
* CK02 throughput: per arm, engines scalar / avx2 / avx512 (kernel) vs numpy float32 GEMM over the float database vs
  the round-4 byte-LUT numba kernel (dirs_ad.lp_byte, only if numba imports); batch 1/16/64, threads 1/2/4.
* CK03 CPU-SCALE: best ISA, n in {n/8, n/4, n/2, n} (head subsets), threads 1/2/4, batch 1/64.

Timing: time.perf_counter around each call (one call = one batch, query transform + scan + top-10 included), WARM
warm-up calls, then calls until T_POINT seconds (>= MIN_CALLS, <= MAX_CALLS); latency p50/p95 per call, QPS = queries
/ summed call time. The scalar reference is timed on a head subset of n_timed items (rows: n_timed, qps_full_est =
qps * n_timed / n); ns_item_q = time per (query, item) is the comparable unit (gate G3).
Every row carries: CPU model, ISA flags, compiler + flags, ISA compiled/available, threads, bits_total per item,
effective BPE with / without the amortised query transform, peak RSS, encode and pack time, kernel and reference
recall@10. Env knobs (smoke only): CK_T_POINT, CK_THREADS (e.g. "1,2"), CK_METHODS, CK_BS.
Memory accounting: global metadata stored for search = query map Qf (D x d floats) + mean (D) + steps (d) + a 4-bit
width per coordinate; the data map Tf is needed only to encode and is not counted. bits_total = code bits per item
(= round(B d), equal for every arm of a B) + 32 per stored per-item float (isotropic norm)."""
import os
import resource
import time

import numpy as np

from .directions import D
from .data import log
from qvs.kernels import cpu as K
from qvs.quantizers import effective_bpe, nbytes_formula
from qvs.sa import recall_rows

F32 = np.float32
K10 = 10
NPAR = 8                        # queries for the all-scores parity check (full database)
WARM, MIN_CALLS, MAX_CALLS = 2, 5, 200
T_POINT = float(os.environ.get("CK_T_POINT", "2.0"))
THREADS = tuple(int(t) for t in os.environ.get("CK_THREADS", "1,2,4").split(","))
BATCHES = (1, 16, 64)
SC_TARGET_S = 0.02              # scalar head subset: about this many seconds per query
ARMS01 = [(m, b) for m in os.environ.get("CK_METHODS", "joint_qaware,rand,iso_geomean").split(",")
          for b in (int(x) for x in os.environ.get("CK_BS", "2,3,4").split(","))]
ARMS01_FULL = [(m, b) for m in ("joint_qaware", "rand", "iso_geomean") for b in (2, 3, 4)]   # gate completeness
ARMS02 = [("joint_qaware", 2), ("joint_qaware", 4), ("iso_geomean", 2)]


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # Linux: KiB -> GB (1e3 KiB ~ 1 MB)


def kthreads():
    """Threads for the non-timed checks (recall over Q_test): the job's OMP_NUM_THREADS, else all CPUs."""
    return max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1)))


def fin(**kw):
    """Assert every float metric is finite (no silent NaN)."""
    for k, v in kw.items():
        if isinstance(v, (float, np.floating)):
            assert np.isfinite(v), (k, v)
    return kw


# ================================================================================================ arms
class Arm:
    """Encoder codes of the database, packed (block32) for the kernel; memory accounting; reference recall."""

    def __init__(self, C, method, B):
        self.method, self.B = method, B
        self.enc = C.enc(method, B)
        self.ix, self.codes, info = K.PackedIndex.from_encoder(self.enc, C.X)
        self.encode_s, self.pack_s = info["encode_s"], info["pack_s"]
        self.bits = np.asarray(self.enc.bits, np.int64); self.step = K.encoder_step(self.enc); self.vf = self.ix.vf
        n, d = C.n, C.d
        # (a) exact packing round trip on the real codes; codes reproduce Encoder.encode bit for bit
        t = time.perf_counter(); assert np.array_equal(self.ix.unpacked(), self.codes), "pack/unpack mismatch"
        self.unpack_s = time.perf_counter() - t
        m = min(n, 20_000)
        assert np.array_equal(K.decode(self.codes[:m], self.bits, self.step, None if self.vf is None else self.vf[:m]),
                              self.enc.encode(C.X[:m])), "decode != Encoder.encode"
        # (d) memory: layout vs hand count
        W = int(self.bits.sum()); iso = self.vf is not None
        assert W == int(round(B * d)), (W, B, d)
        meta = self.ix.meta
        hand_bytes = 128 * (-(-n // 32)) * (-(-W // 32))
        g_floats = self.ix.D * d + self.ix.D + d
        e1 = effective_bpe(meta, n, d, per_vector_floats=int(iso), global_floats=g_floats, codebook_bits=4 * d, amortize=True)
        e0 = effective_bpe(meta, n, d, per_vector_floats=int(iso), global_floats=g_floats, codebook_bits=4 * d, amortize=False)
        hand_bpe0 = (8 * hand_bytes + 32 * int(iso) * n) / n / d
        hand_bpe1 = hand_bpe0 + (32 * g_floats + 4 * d) / n / d
        self.bpe_ok = bool(meta.nbytes == hand_bytes == nbytes_formula("block32", n, W) and e0["code_bits"] == n * W
                           and abs(e0["bpe"] - hand_bpe0) < 1e-9 and abs(e1["bpe"] - hand_bpe1) < 1e-9)
        assert self.bpe_ok, (meta.nbytes, hand_bytes, e0, hand_bpe0)
        self.mem = dict(bits_total=W + 32 * int(iso), code_bits_pv=W, dk=self.ix.dk, n_straddle=int((self.ix.tab["sl"] < 32).sum()),
                        bits_hist="/".join(str(int((self.bits == b).sum())) for b in range(9)),
                        packed_bytes=meta.nbytes, padding_bits_pv=e0["padding_bits"] / n, bpe_code=W / d,
                        bpe_dense=(W + 32 * int(iso)) / d, bpe_eff=e1["bpe"], bpe_eff_noamort=e0["bpe"],
                        global_bits=e1["global_bits"], bpe_ok=self.bpe_ok, encode_s=self.encode_s, pack_s=self.pack_s,
                        unpack_s=self.unpack_s)
        self._rec = None

    def name(self):
        return f"{self.method}_B{self.B}"

    def ref_of(self, Q):
        return lambda q, it: K.reference_scores(self.codes, self.bits, self.step, self.enc.Qf, self.enc.muf, Q[q:q + 1], self.vf, rows=it)[0]

    def recall(self, C):
        """(c) kernel (best ISA, end to end) vs Python reference recall@10 on Q_test; asserted equal up to ties."""
        if self._rec is not None:
            return self._rec
        Qt = C.Qt; isa = K.best_isa(); nt = kthreads()
        t = time.perf_counter()
        Ik = np.concatenate([self.ix.search(Qt[s:s + 64], K10, isa, nt)[0] for s in range(0, len(Qt), 64)])
        tk = time.perf_counter() - t
        t = time.perf_counter()
        Ir, _ = K.reference_topk(self.codes, self.bits, self.step, self.enc.Qf, self.enc.muf, Qt, K10, self.vf)
        tr = time.perf_counter() - t
        tol = self.ix.score_tol(Qt)
        ag = K.topk_agree(Ik, Ir, self.ref_of(Qt), tol, K10)
        assert ag["n_unexplained"] == 0, ("kernel top-10 differs from the reference beyond score ties", ag)
        hk = recall_rows(Ik, C.gt, K10); hr = recall_rows(Ir, C.gt, K10)
        same = np.array([set(a) == set(b) for a, b in zip(Ik[:, :K10].tolist(), Ir[:, :K10].tolist())])
        assert (hk[same] == hr[same]).all()          # equal top-10 sets -> equal recall (all other queries are ties)
        r_k, r_r = float(hk.mean() / K10), float(hr.mean() / K10)
        if r_k != r_r:
            log(f"recall differs only through score ties: kernel {r_k} ref {r_r} ({ag['n_diff_queries']} tie queries)")
        self._rec = dict(r10_kernel=r_k, r10_ref=r_r, recall_equal=bool(r_k == r_r), recall_ok=True,
                         n_tie_queries=ag["n_diff_queries"], tie_max_rel_gap=ag["max_rel_gap"], recall_isa=isa,
                         recall_threads=nt, t_kernel_qt_s=tk, t_ref_qt_s=tr)
        return self._rec

    def sub(self, m):
        """Packed index of the first m items (same codes; timing of the scalar reference and CK03 subsets)."""
        if m >= len(self.codes):
            return self.ix
        return K.PackedIndex(self.codes[:m], self.bits, self.step, self.enc.Qf, self.enc.muf,
                             None if self.vf is None else self.vf[:m])


def base_cols(C, arm):
    return dict(method=arm.method, B=arm.B, **K.build_info(), **arm.mem, **arm.recall(C), peak_rss_gb=peak_rss_gb())


# ================================================================================================ timing
def timed(f, batches, t_point=T_POINT, min_calls=MIN_CALLS, max_calls=MAX_CALLS, warm=WARM):
    for i in range(warm):
        f(batches[i % len(batches)])
    lat, t0 = [], time.perf_counter()
    while len(lat) < max_calls and (len(lat) < min_calls or time.perf_counter() - t0 < t_point):
        Q = batches[len(lat) % len(batches)]
        t = time.perf_counter(); f(Q); lat.append(time.perf_counter() - t)
    lat = np.asarray(lat); b = len(batches[0])
    # 1-min load average after the point (includes this job): > threads + ~0.5 means other work shared the CPUs (A7)
    return dict(load1=float(os.getloadavg()[0]), n_calls=len(lat), p50_ms=1e3 * float(np.median(lat)), p95_ms=1e3 * float(np.percentile(lat, 95)),
                mean_ms=1e3 * float(lat.mean()), qps=b * len(lat) / float(lat.sum()))


def qbatches(C, b):
    nb = max(1, len(C.Qt) // b)
    return [np.ascontiguousarray(C.Qt[i * b:(i + 1) * b]) for i in range(nb)]


def kernel_point(ix, isa, b, th, batches):
    r = timed(lambda Q: ix.search(Q, K10, isa, th), batches)
    return dict(engine=isa, isa=isa, threads=th, batch=b, n_timed=ix.n, **r,
                ns_item_q=1e9 * r["mean_ms"] / 1e3 / (b * ix.n), GBps_codes=ix.meta.nbytes / (r["mean_ms"] / 1e3) / 1e9)


def scalar_subset(arm):
    """Head subset size for the scalar reference: ~SC_TARGET_S s per query (probe on 4096 items), whole blocks."""
    m0 = min(arm.ix.n, 4096); ix0 = arm.sub(m0); W, a = ix0.prepare_numpy(np.zeros((1, ix0.D), F32) + 1)
    t = time.perf_counter(); ix0.scan(W, a, K10, "scalar", 1); tau = (time.perf_counter() - t) / m0
    m = int(min(arm.ix.n, max(4096, SC_TARGET_S / max(tau, 1e-12))))
    return max(32, (m // 32) * 32) if m < arm.ix.n else m


def threadpool_limits():
    """threadpoolctl.threadpool_limits if importable (BLAS threads of the numpy baseline), else None."""
    try:
        from threadpoolctl import threadpool_limits as tl
        return tl
    except Exception:
        return None


def numpy_point(C, b, th, batches):
    """Float32 GEMM over the full float database (32 bits per coordinate: speed reference, unequal memory)."""
    X = C.X; k = K10 - 1

    def f(Q):
        S = Q @ X.T
        p = np.argpartition(-S, k, axis=1)[:, :K10]
        return np.take_along_axis(p, np.argsort(-np.take_along_axis(S, p, 1), 1), 1)
    tl = threadpool_limits()
    if tl is not None:
        with tl(limits=th, user_api="blas"):
            r = timed(f, batches)
        thr = th
    else:
        r = timed(f, batches); thr = f"env:{os.environ.get('OPENBLAS_NUM_THREADS', os.environ.get('OMP_NUM_THREADS', 'unset'))}"
    return dict(engine="numpy_f32_gemm", isa="blas", threads=thr, batch=b, n_timed=C.n, **r,
                ns_item_q=1e9 * r["mean_ms"] / 1e3 / (b * C.n), bpe_engine=32.0)


def r4_lut(arm, Qchk):
    """Round-4 byte-LUT kernel (dirs_ad.lp_byte, numba) on the byte-aligned stream of the same codes, or a reason.
    Its scores are checked once against the C++ kernel (same estimator, within score_tol) before it is timed."""
    try:
        from . import dirs_ad as ad
    except Exception as e:                                   # noqa: BLE001 (reported in the row)
        return None, f"dirs_ad import failed: {type(e).__name__}: {e}", None
    if ad.ENGINE != "numba":
        return None, "numba not importable (dirs_ad.ENGINE=numpy)", None
    from qvs.quantizers import pack
    buf, meta = pack(arm.codes, arm.bits, "byte")
    nb = -(-meta.W // 8); A = buf.reshape(arm.ix.n, nb)
    kidx = arm.ix.tab["kidx"]; offs = meta.offsets[kidx]; bb = arm.bits[kidx]
    pos = np.concatenate([o + np.arange(b) for o, b in zip(offs, bb)])              # stream bit of (coord, power)
    coord = np.repeat(np.arange(len(kidx)), bb); powr = np.concatenate([np.arange(b) for b in bb]).astype(np.float64)
    kern, kbat = ad.jit("byte"), ad.jit("batch"); mtab = np.ones(16, F32); vf = arm.vf; h = arm.ix.tab["h"]

    def lut(w):
        om = np.zeros(8 * nb); om[pos] = w[coord] * 2.0 ** powr                    # weight of every stream bit
        return np.ascontiguousarray((om.reshape(nb, 8) @ ad.BITS8).astype(F32)), -float(w @ h)   # (nb, 256), const

    def fin_(out, a0, c):
        return (a0 + vf * (out + F32(c))) if vf is not None else (out + F32(a0 + c))

    def scores(W, a):
        """(nq, n): lp_byte for one query, round 4's item-blocked lp_batch (blk 2048, as dirs_ad.Kern.batch) for more."""
        L = [lut(w) for w in W]
        if len(W) == 1:
            out = np.empty((1, arm.ix.n), F32); kern(A, L[0][0], mtab, -1, out[0])
        else:
            out = np.empty((len(W), arm.ix.n), F32)
            kbat(A, np.ascontiguousarray(np.stack([x[0] for x in L])), mtab, -1, out, 2048)
        return np.stack([fin_(out[q], a[q], L[q][1]) for q in range(len(W))])

    def f(Q):
        W, a = arm.ix.prepare(Q, 1)
        S = scores(W, a)
        for qi in range(len(Q)):
            np.argpartition(-S[qi], K10 - 1)[:K10]
    W, a = arm.ix.prepare_numpy(Qchk)
    Sk = arm.ix.scores(W, a, "scalar"); tol = arm.ix.score_tol(Qchk)
    S1 = np.concatenate([scores(W[q:q + 1], a[q:q + 1]) for q in range(len(Qchk))])     # lp_byte path
    Sb = scores(W, a)                                                                       # lp_batch path (nq >= 2)
    rel = max(float((np.abs(S - Sk).max(1) / tol).max()) for S in (S1, Sb))
    assert rel <= 1.0, ("round-4 byte-LUT scores differ from the kernel beyond tolerance", rel)
    return f, None, rel


# ================================================================================================ directions
@D("CK01", "packed-code kernel parity (scalar/AVX2/AVX-512 vs numpy Encoder reference), recall equality, effective BPE (joint_qaware mixed bits, rand/iso uniform; B=2,3,4)")
def ck01(C):
    isas = K.isa_available(); log("CK isa", isas, K.build_info())
    rng = np.random.default_rng(C.seed)
    for method, B in ARMS01:
        arm = Arm(C, method, B)
        Qp = np.ascontiguousarray(C.Qt[rng.choice(len(C.Qt), min(NPAR, len(C.Qt)), replace=False)])
        W, a = arm.ix.prepare_numpy(Qp)
        Sr = K.reference_scores_all(arm.codes, arm.bits, arm.step, arm.enc.Qf, arm.enc.muf, Qp, arm.vf)
        tol = arm.ix.score_tol(Qp)[:, None]
        t = time.perf_counter(); S0 = arm.ix.scores(W, a, "scalar", kthreads()); ts = time.perf_counter() - t
        e0 = np.abs(S0 - Sr); sc = max(float(np.abs(Sr).max()), 1e-30); ppm = 1e6 / sc     # errors in ppm of max|score|
        par = dict(max_err_scalar_ref_ppm=float(e0.max()) * ppm, max_err_over_tol=float((e0 / tol).max()),
                   tol_med_ppm=float(np.median(tol)) * ppm, score_scale=sc, t_scalar_parity_s=ts)
        ok = bool((e0 <= tol).all())
        for isa in isas:
            if isa == "scalar":
                continue
            S = arm.ix.scores(W, a, isa, kthreads())
            par[f"max_err_{isa}_scalar_ppm"] = float(np.abs(S - S0).max()) * ppm; par[f"bitequal_{isa}"] = bool(np.array_equal(S, S0))
            ok = ok and bool((np.abs(S - S0) <= tol).all())
        Wc, ac = arm.ix.prepare(Qp, 1)                             # C++ query transform vs numpy
        par["max_err_prepare_ppm"] = 1e6 * float((np.abs(Wc - W).max(1) / np.maximum(np.abs(W).max(1), 1e-30)).max())
        C.row(**fin(kind="parity", parity_ok=ok, npar=len(Qp), **par, **base_cols(C, arm)))   # recorded even if it fails
        assert ok, ("kernel parity failed", arm.name(), par)
        del arm


@D("CK02", "packed-code kernel throughput: QPS, p50/p95 latency, batch 1/16/64, threads 1/2/4; scalar vs AVX2 vs AVX-512 vs numpy float32 GEMM vs round-4 numba byte-LUT")
def ck02(C):
    isas = K.isa_available()
    for b in BATCHES:                                              # float baseline: independent of the arm
        for th in THREADS:
            C.row(**fin(kind="speed", method="float32", B=32, **K.build_info(), peak_rss_gb=peak_rss_gb(),
                        **numpy_point(C, b, th, qbatches(C, b))))
            if threadpool_limits() is None:
                break                                              # BLAS threads cannot be changed: one row
    for method, B in ARMS02:
        arm = Arm(C, method, B); bc = base_cols(C, arm)
        nsc = scalar_subset(arm); ixs = arm.sub(nsc)
        f4, why, r4rel = r4_lut(arm, C.Qt[:2])                    # round-4 path, built and checked once per arm
        for b in BATCHES:
            bt = qbatches(C, b)
            for th in THREADS:
                for isa in isas:
                    ix = ixs if isa == "scalar" else arm.ix
                    p = kernel_point(ix, isa, b, th, bt)
                    if isa == "scalar":
                        p["qps_full_est"] = p["qps"] * nsc / arm.ix.n
                    C.row(**fin(kind="speed", **p, **bc))
            if f4 is None:
                if b == BATCHES[0]:
                    C.row(kind="speed", engine="r4_lut_numba", skipped=why, method=method, B=B)
            else:
                r = timed(f4, bt)
                C.row(**fin(kind="speed", engine="r4_lut_numba", isa="numba", threads=1, batch=b, n_timed=arm.ix.n, **r,
                            r4_kernel="lp_byte" if b == 1 else "lp_batch",
                            r4_err_over_tol=r4rel,
                            ns_item_q=1e9 * r["mean_ms"] / 1e3 / (b * arm.ix.n), **bc))
        del arm, ixs, f4


@D("CK03", "CPU-SCALE: best-ISA packed-code kernel QPS vs threads 1/2/4 and database size n/8..n (batch 1/64), ISA + CPU model recorded")
def ck03(C):
    isa = K.best_isa()
    for method, B in (("joint_qaware", 2), ("joint_qaware", 4)):
        arm = Arm(C, method, B); bc = base_cols(C, arm)
        for frac in (8, 4, 2, 1):
            m = max(32, C.n // frac); ix = arm.sub(m)
            for b in (1, 64):
                bt = qbatches(C, b); q1 = None
                for th in THREADS:
                    p = kernel_point(ix, isa, b, th, bt)
                    q1 = p["qps"] if th == THREADS[0] else q1
                    C.row(**fin(kind="scale", n_frac=1 / frac, speedup_vs_t1=p["qps"] / q1,
                                par_eff=p["qps"] / q1 / (th / THREADS[0]), **p, **bc))
        del arm


# ================================================================================================ gate G3
def gate_ck(rows):
    """Gate G3 (W1-04 -> W2-03): kernel correct (every parity row: scalar vs numpy reference within tolerance and
    every SIMD path vs scalar within tolerance; recall equal to the reference up to ties), BPE equals the layout
    formula, and the best SIMD path is not slower than the scalar reference (ns per (query, item), same arm, batch,
    threads). evaluable needs >= 1 parity row and >= 1 (scalar, SIMD) timing pair; incomplete output (an arm or a
    (batch, threads) point missing because a check raised) is a FAIL."""
    par = [r for r in rows if r.get("kind") == "parity"]
    spd = [r for r in rows if r.get("kind") == "speed" and r.get("engine") in K.ISAS and "ns_item_q" in r]
    allr = [r for r in rows if r.get("kind") in ("parity", "speed", "scale") and "bpe_ok" in r]
    fails = []
    for r in par:
        if not r.get("parity_ok"):
            fails.append(f"parity {r.get('data')} {r.get('method')} B{r.get('B')}")
    for r in allr:
        if not r.get("bpe_ok"):
            fails.append(f"bpe {r.get('data')} {r.get('method')} B{r.get('B')}")
        if not r.get("recall_ok"):
            fails.append(f"recall {r.get('data')} {r.get('method')} B{r.get('B')}")
    groups = {}
    for r in spd:
        groups.setdefault((r.get("data"), r.get("seed"), r.get("method"), r.get("B"), r.get("batch"), r.get("threads")), {})[r["engine"]] = r["ns_item_q"]
    pairs = 0
    for key, g in groups.items():
        simd = [v for e, v in g.items() if e != "scalar"]
        if "scalar" in g and simd:
            pairs += 1
            if min(simd) > g["scalar"]:
                fails.append(f"slower than scalar {key}: {min(simd):.3g} > {g['scalar']:.3g} ns/item/query")
    # completeness (A2): a check that raised (assert in Arm / recall / parity) leaves its rows MISSING, never a False
    # row, so partial output must not pass. Every (data, seed) with parity rows needs every CK01 arm; every (data, seed)
    # with kernel speed rows needs every CK02 arm, and every (arm, batch, threads) group needs scalar AND a SIMD engine.
    for ds in sorted({(r.get("data"), r.get("seed")) for r in par}, key=str):
        have = {(r.get("method"), r.get("B")) for r in par if (r.get("data"), r.get("seed")) == ds}
        miss = [a for a in ARMS01_FULL if a not in have]
        if miss:
            fails.append(f"parity incomplete {ds}: missing {miss}")
    for ds in sorted({k[:2] for k in groups}, key=str):
        grid = {(bt, th) for bt in BATCHES for th in {k[5] for k in groups if k[:2] == ds}}   # batches x threads run
        for arm in ARMS02:
            have = {k[4:6] for k, g in groups.items() if k[:2] == ds and k[2:4] == arm and "scalar" in g and len(g) > 1}
            if have != grid:
                fails.append(f"speed incomplete {ds} {arm}: missing (batch, threads) {sorted(grid - have)}")
    for key, g in groups.items():
        if "scalar" not in g or len(g) < 2:
            fails.append(f"speed group without scalar/SIMD pair {key}: {sorted(g)}")
    evaluable = len(par) > 0 and pairs > 0
    details = f"parity_rows={len(par)} bpe_rows={len(allr)} speed_pairs={pairs} fails={len(fails)}"
    if fails:
        details += ": " + "; ".join(fails[:10])
    return dict(passed=bool(evaluable and not fails), evaluable=evaluable, details=details)
