"""Family BF (round 5): OFFICIAL baseline implementations under the repo protocol (W0-04 BASELINE-FEASIBILITY = BF01,
W1-03 BASELINE-FAIR = BF02, gate G-BF = gate_bf).

Rule: a baseline runs only through its official package (probed and installed at job start by bf_env, version /
commit / build flags recorded in every row). If the official code cannot be installed, imported or driven, the row
says status='unsupported' (or 'failed', with the error) and NOTHING is substituted under the paper's name. The in-repo
re-implementations (dirs_aa / dirs_v / baselines.py) run as impl='proxy' rows on the same split, so that BF01 says how
far each proxy used in rounds 1-4 is from the official code (summary='proxy_check').

Protocol (same as dirs_aa). Split Q_cal / Q_val / Q_test of Ctx; every knob of every baseline is chosen on Q_val
(mean recall@10 over the 1000 val queries, ties -> earlier grid entry); Q_test only reports. Metrics: r10 / r100 / r1 =
COMPRESSED-ONLY ranking (the baseline's own scores); r10_rerank100 = exact rerank of the compressed top-100 with the
ORIGINAL float32 vectors (rerank_uses_original=True: it needs the full-precision vectors in memory, reported apart).
Contrasts (BF02) are paired bootstraps over test queries (dirs_w.contrast_rows, which asserts equal bits_total).

Scoring path. Linear codecs (faiss PQ, OPQ+PQ, SQ): x_hat = index.reconstruct_n(code) and <q, x_hat> is exactly the
ADC score faiss computes, so ranking uses the exact top-k machinery (score_path='decode'); faiss's own search is run on
BF_SEARCH_NQ val queries for timing (query_ms) and its top-10 agreement with the decode path is recorded
(search_agree10, expected ~1). Non-linear estimators / quantised LUTs (faiss IndexRaBitQ, IndexPQFastScan, ScaNN AH)
rank with the library's own search (score_path='search').

Input preparation (outside the library, recorded in cfg): items optionally centred (x - mu; queries are not, which
changes every score of a query by the same constant, so rankings are unchanged), and zero-padded to dp = nsub * ds when
d is not a multiple of the number of sub-spaces, with the real coordinates spread over all sub-spaces
(dirs_aa.spread_pos; zero coordinates cost no code bits).

Memory accounting (per row: bits_code, bits_side_item, bits_total = bits_code + bits_side_item [per item],
global_floats [amortised codebooks / rotations / means, reported separately], bits_total_amortised = bits_total +
32 global_floats / n, target_bits = 8 floor(B d / 8)). nbytes = floor(B d / 8); layout(d, nbytes, nbits) gives nsub =
8 nbytes / nbits sub-spaces of ds dims, dp = nsub ds.
* faiss_pq (IndexPQ, nbits in {8, 4}):   bits_code = nsub nbits = 8 nbytes; side 0; global = 2^nbits dp (+ d if centred).
* faiss_pq_fastscan (4-bit):              bits_code = 4 nsub = 8 nbytes; side 0; global = 16 dp (+ d if centred).
* faiss_opq (OPQMatrix + IndexPQ 8-bit):  bits_code = 8 nsub; side 0; global = 256 dp + dp^2 + d (centred).
* faiss_sq (B in {4, 6, 8} only):         bits_code = B d; side = pad to a byte (8 ceil(B d / 8) - B d);
                                          global = 2 d (per-dim vmin, vdiff) or 2 (uniform qtype).
* faiss_rabitq (IndexRaBitQ, B bits):     bits_total = 8 code_size (faiss bytes per item: codes + per-vector factors);
                                          bits_code = B d; side = 8 code_size - B d; global = d (centroid) + d^2 if rotated.
* faiss_tqmse / faiss_tq / faiss_eden (faiss >= 1.16 ScalarQuantizer qtypes QT_<B>bit_tqmse / _tq / _eden; faiss's
  implementation, not the TurboQuant / EDEN authors' code): bits_total = 8 sa_code_size() (measured, asserted);
  bits_code = B d; side = the rest (QJL bit, factors, padding); global = d^2 if an extra random rotation + d if centred
  (library-internal tables not counted). Ranked by faiss's own search.
* scann_ah (lut16, dims_per_block = 4/B): bits_code = 4 ceil(d / dpb) (counted from the documented code layout, not
                                          measured from process memory); side 0; global = 16 dpb ceil(d / dpb).
* proxies: as in dirs_aa (PQ / OPQ / AVQ-16 as above; RaBitQ proxy: B d + 32 + pad; SQ proxy: B d + pad).
* joint arms (BF02): bits_code = sum of the bit allocation, side = 4 (quantised factor) or 0, global = dirs_aa.gf_joint.
joint arms are rebuilt at EXACTLY the baseline's bits_total (an integer), so every contrast is at equal bits_total.

Directions: BF01 = pilot (data t2i --nitems 100000, dbp --nitems 50000), B in {2, 4}, every supported official
baseline + proxy + proxy_check. BF02 = fair table (t2i 1M, dbp --nitems 300000, msm, hpq, deep), B in {1, 2, 3, 4},
official baselines vs joint_qaware (kappa = 1), joint (kappa on Q_val) and joint+ (dirs_aa.JP) at equal bits_total.

Q_val grids (equal tuning freedom, rule A1/A6; joint+ has ~17 candidates): faiss_pq nbits {8,4} x centred x k-means
niter {25,50} (8); faiss_opq nbits {8,4} x centred x OPQ niter {25,50} (8); fast-scan centred x niter (4); SQ range
statistic (6); RaBitQ rotation x qb {0,4,8} x centered (12, knobs only where exposed); ScaNN t {.1,.2,.3,.4} x
training_iterations {10,20} (8); TurboQuant / EDEN qtypes: extra rotation x centring (4). n_cands is in every final row.

Completeness: every job writes summary='plan' (planned and proxied (B, baseline) pairs) before any arm and
summary='done' at the end; every planned pair gets a final official row (ok / unsupported / failed / skipped). Gates
(gate_bf, gate_complete) are not evaluable on an incomplete row set (crashed sessions leave partial files).

Env knobs: BF_B (comma list of B; BF01 default 2,4; BF02 default 1,2,3,4), BF_BASE (comma list of baselines, default
all with a harness), BF_BUDGET_H (3.5: plan; (B, baseline) pairs are dropped, largest B / lowest priority first, with a
summary='budget' row), BF_HARD_H (3.9: runtime guard per arm), BF_NTRAIN (official training sample, 100000; faiss
sub-samples further by its own defaults), BF_OPQ_NITER (comma list replacing the OPQ niter grid),
BF_SEARCH_NQ (200), BF_PROXY (1; 0 = no proxy arms), BF_PROXY_TOL (0.01: |delta r10| for verdict 'match'),
BF_PROXY_NTRAIN / BF_PROXY_OPQ_OUTER (smoke only; defaults = dirs_aa: 25k / 20k items, 10 OPQ rounds), plus the bf_env
knobs (BF_NO_INSTALL=1 for offline smoke). faiss / scann are imported lazily (this module imports without them)."""
import os, time, traceback
import numpy as np
from .directions import D
from .data import log, out_dir
from . import bf_env
from .dirs_aa import (layout, spread_pos, spad, nbytes_of, full_eval, val_hits, mk_arm, best_of, tri, JP, opq_arm,
                      rabitq_arm, sq_arm, avq_arms, pad8, c_eval, c_jp, c_opq, c_avq, OPQ_NTRAIN, AVQ_NTRAIN, PQ_NTRAIN)
from .dirs_w import calib_top, contrast_rows, paired_ci, LinMap, chunks, rsample
from .dirs_v import PQ
from qvs.sa import recall_rows, topk

F32, F64 = np.float32, np.float64
L_TOP = 100                                   # depth of every official / proxy top list (rerank depth 100)
BF01_B, BF02_B = (2, 4), (1, 2, 3, 4)
PRIORITY = ("faiss_pq", "scann_ah", "faiss_tq", "faiss_opq", "faiss_rabitq", "faiss_tqmse", "faiss_sq", "faiss_eden",
            "faiss_pq_fastscan")
# Q_val grids (rule A1/A6: joint+ chooses among ~17 Q_val candidates, so every baseline gets >= ~8 where the library
# has knobs; n_cands is recorded per arm). k-means niter is faiss ClusteringParameters.niter (default 25).
PQ_GRID = tuple((nb, c, it) for nb in (8, 4) for c in (0, 1) for it in (25, 50))    # IndexPQ: nbits, centred, niter
OPQ_GRID = tuple((nb, c, it) for nb in (8, 4) for c in (0, 1) for it in (25, 50))   # OPQMatrix niter (faiss default 50)
FS_GRID = tuple((c, it) for c in (0, 1) for it in (25, 50))                         # IndexPQFastScan: centred, niter
SCANN_TS = (0.1, 0.2, 0.3, 0.4)               # relative threshold t; ScaNN gets T = t * rms|x| (absolute dot product)
SCANN_IT = (10, 20)                           # ScaNN AH training_iterations (default 10)
RQ_QBS = (0, 4, 8)                            # faiss IndexRaBitQ query bits (0 = float query), when the knob exists
TQ_FAM = {"faiss_tqmse": "tqmse", "faiss_tq": "tq", "faiss_eden": "eden"}  # faiss >= 1.16 QT_<b>bit_<fam> qtypes
TQ_GRID = tuple((r, c) for r in (0, 1) for c in (0, 1))                    # extra random rotation, centring
SCANN_DPB = {1: 4, 2: 2, 4: 1}                # lut16 (4 bits per block): bits per dim = 4 / dims_per_block
SQ_QT = {4: "QT_4bit", 6: "QT_6bit", 8: "QT_8bit"}
SQ_RS = (("RS_minmax", 0.0), ("RS_meanstd", 3.0), ("RS_quantiles", 0.001), ("RS_quantiles", 0.01), ("RS_optim", 0.0))
HARNESS = ("faiss_pq", "faiss_pq_fastscan", "faiss_opq", "faiss_sq", "faiss_rabitq", "scann_ah", "faiss_tqmse", "faiss_tq",
           "faiss_eden")
PROXIED = ("faiss_pq", "faiss_pq_fastscan", "faiss_opq", "faiss_sq", "faiss_rabitq", "scann_ah")   # have an in-repo proxy
TQ_NOTE = ("faiss's implementation of TurboQuant / EDEN (ScalarQuantizer qtype), NOT the paper authors' code; "
           "global_floats counts only the rotation / mean added here (library-internal tables not counted)")
RERANK_NOTE = "exact rerank of the compressed top-100 with the ORIGINAL float32 vectors"
FLOPS = 2e10                                  # unmeasured planning constants (dirs_aa EVAL_C implies ~3e10 BLAS flop/s; calibrate from BF01)
RQ_C, SC_C = 3e-10, 5e-10                     # s per (query x item x dim) RaBitQ flat scan, per (query x item x block) ScaNN


def _env_f(k, dflt):
    return float(os.environ.get(k, dflt))


def ntrain_off():
    return int(_env_f("BF_NTRAIN", 100_000))


class Unsupported(Exception):
    """The official code cannot do what the protocol asks (e.g. no 2-bit qtype): a result, recorded as unsupported."""


class Guard:
    def __init__(self):
        self.t0 = time.time(); self.hard = _env_f("BF_HARD_H", 3.9)

    def el(self):
        return time.time() - self.t0

    def ok(self, est):
        return self.el() + est <= self.hard * 3600.0


def parse_B(dflt):
    s = os.environ.get("BF_B")
    if not s: return tuple(dflt)
    out = []
    for x in s.split(","):
        if x.strip():
            v = float(x); out.append(int(v) if v.is_integer() else v)
    return tuple(out)


def parse_bases():
    s = os.environ.get("BF_BASE")
    if not s: return HARNESS
    out = tuple(x.strip() for x in s.split(",") if x.strip())
    bad = [x for x in out if x not in bf_env.BASELINES]
    assert not bad, f"BF_BASE: unknown baselines {bad} (known: {sorted(bf_env.BASELINES)})"
    return out


# ============================================================== memory accounting (pure functions, tested)
def _acc(code, side, gf):
    return dict(bits_code=float(code), bits_side_item=float(side), bits_total=float(code + side), global_floats=int(gf))


def acct_pq(d, nbytes, nbits, centred):
    nsub, dp, ds = layout(d, nbytes, nbits); return _acc(nsub * nbits, 0, (2 ** nbits) * dp + (d if centred else 0))


def acct_opq(d, nbytes, nbits=8):
    nsub, dp, ds = layout(d, nbytes, nbits); return _acc(nsub * nbits, 0, (2 ** nbits) * dp + dp * dp + d)


def acct_opq_c(d, nbytes, nbits=8, centred=1):
    nsub, dp, ds = layout(d, nbytes, nbits); return _acc(nsub * nbits, 0, (2 ** nbits) * dp + dp * dp + (d if centred else 0))


def acct_sq(d, B, uniform=False):
    B = int(B); return _acc(B * d, pad8(B * d), 2 if uniform else 2 * d)


def acct_rabitq(d, B, code_size_bytes, rot):
    tot = 8 * int(code_size_bytes); code = int(B) * d
    if tot < code: raise Unsupported(f"faiss code_size {code_size_bytes} B < {B} bits x {d} dims: not a {B}-bit RaBitQ code")
    return _acc(code, tot - code, d + (d * d if rot else 0))


def acct_scann(d, B):
    dpb = SCANN_DPB[int(B)]; nblk = -(-d // dpb); return _acc(4 * nblk, 0, 16 * dpb * nblk)


def acct_tq(d, b, code_size_bytes, rot, centred):
    """faiss TurboQuant / EDEN qtypes: bits_total = 8 code_size (measured from the index); nominal b bits per dim are the
    code, the rest (QJL bit, per-vector factors, padding) is per-item side info."""
    tot = 8 * int(code_size_bytes); code = int(b) * d
    if tot < code: raise Unsupported(f"faiss code_size {code_size_bytes} B < {b} bits x {d} dims")
    return _acc(code, tot - code, (d * d if rot else 0) + (d if centred else 0))


def amortised(acc, n):
    return acc["bits_total"] + 32.0 * acc["global_floats"] / max(int(n), 1)


# ============================================================== rows
RESERVED = ("tag", "data", "seed", "n", "d")


def _row(C, **kw):
    bad = [k for k in RESERVED if k in kw]; assert not bad, f"reserved row keys {bad}"
    C.row(**kw)


def put_bf(C, a, **kw):
    """One result row of an arm (dirs_aa arm dict): accounting with the BF key names + metrics + info."""
    r = {k: v for k, v in a["info"].items() if not isinstance(v, (np.ndarray, list, dict))}
    r.update(kw)
    r.update(B=a["B"], arm=a["name"], bits_code=a["code_bits"], bits_side_item=a["side_bits"], bits_total=a["bits"],
             global_floats=a["gfloats"], bits_total_amortised=a["bits"] + 32.0 * a["gfloats"] / C.n,
             target_bits=8 * nbytes_of(C, a["B"]), cfg=a["cfg"], rerank_uses_original=True, rerank_note=RERANK_NOTE)
    r.update(a["m"]); _row(C, **r)


def arm_of(name, B, ev, acc, cfg, **info):
    return mk_arm(name, B, ev, acc["bits_total"], acc["bits_code"], acc["bits_side_item"], acc["global_floats"], cfg=cfg, **info)


def eval_I(C, I):
    """Metrics of a top-L index matrix from a library search on Qall (val rows first); same tuple as dirs_aa.full_eval."""
    I = np.asarray(I, np.int64)
    assert I.shape == (len(C.Qall), L_TOP), (I.shape, len(C.Qall), L_TOP)
    assert I.min() >= 0 and I.max() < C.n, f"library returned invalid ids (min {I.min()}, max {I.max()}, n {C.n})"
    m = C.evaluate(I)
    rv = recall_rows(I[:C.nv], C.gv, 10) / 10.0; rt = recall_rows(I[C.nv:], C.gt, 10) / 10.0
    assert np.isfinite(list(m.values())).all() and 0 <= m["r10"] <= 1, m
    return m, rv, rt, I.astype(np.int32)


class Prep:
    """Library input: z = spad(x - c, pos, dp) (c = mu if centred else 0); queries q -> spad(q, pos, dp).
    lm scores decoded rows y (dp wide) as <q, y> + <q, c>."""
    def __init__(self, C, nsub, dp, centred):
        self.dp, self.centred = dp, int(centred); self.pos = spread_pos(C.d, nsub, dp)
        self.c = C.mu.astype(F32) if centred else np.zeros(C.d, F32)
        P = np.zeros((C.d, dp), F32); P[np.arange(C.d), self.pos] = 1.0; self.lm = LinMap(P, self.c)

    def x(self, X):
        return np.ascontiguousarray(spad(np.asarray(X, F32) - self.c, self.pos, self.dp), F32)

    def q(self, Q):
        return np.ascontiguousarray(spad(np.asarray(Q, F32), self.pos, self.dp), F32)


def _faiss(env):
    return bf_env.import_module(env, "faiss")


# ============================================================== official runners
def _decode_tune(C, cfgs, make):
    """Linear faiss codecs. make(cfg) -> (index, keepalive, Prep, acct). Train on the sample, add all items (encode),
    reconstruct (decode); Q_val choice. Returns (best dict, tune list)."""
    R = rsample(C, ntrain_off(), seed=C.seed + 101); best = None; tune = []
    for cfg in cfgs:
        idx, keep, pr, acc = make(cfg)
        t = time.time(); idx.train(pr.x(C.X[R])); tr = time.time() - t
        t = time.time()
        for s, e in chunks(C.n): idx.add(pr.x(C.X[s:e]))
        te = time.time() - t; Yh = np.empty((C.n, pr.dp), F32); t = time.time()
        for s, e in chunks(C.n): Yh[s:e] = idx.reconstruct_n(s, e - s)
        td = time.time() - t; cs = int(idx.sa_code_size())
        assert 8 * cs == acc["bits_code"] + acc["bits_side_item"], ("accounting != faiss code size", cfg, cs, acc)
        rv = val_hits(C, pr.lm.qmap, pr.lm.muf, Yh)
        info = dict(train_s=round(tr, 2), encode_s=round(te, 2), decode_s=round(td, 2), code_size_bytes=cs, ntrain=int(len(R)))
        tune.append((cfg, float(rv.mean()), info))
        if best is None or rv.mean() > best["rv"].mean() + 1e-12:
            best = dict(cfg=cfg, idx=idx, keep=keep, pr=pr, Yh=Yh, rv=rv, info=info, acc=acc)
        else:
            del idx, keep, Yh
    return best, tune


def _decode_final(C, B, name, best):
    pr, idx = best["pr"], best["idx"]; ev = full_eval(C, pr.lm, best["Yh"], L=L_TOP)
    nq = int(min(_env_f("BF_SEARCH_NQ", 200), C.nv)); Qs = C.Qv[:nq]
    t = time.time(); _, If = idx.search(pr.q(Qs), 10); qs = time.time() - t
    Id, _ = topk(pr.lm.qmap(Qs), best["Yh"], 10, Qs @ pr.lm.muf)
    agree = float(np.mean(recall_rows(np.asarray(If, np.int64), Id, 10)) / 10.0)
    info = dict(best["info"], score_path="decode", search_agree10=agree, query_ms=round(1e3 * qs / max(nq, 1), 4), query_nq=nq)
    if agree < 0.95: log("BF SUSPICIOUS", name, B, "faiss search vs decode top-10 agreement", agree)
    return arm_of(name, B, ev, best["acc"], _cfgs(best["cfg"]), **info)


def _search_tune(C, cfgs, build):
    """build(cfg) -> (search(Q, k) -> ids, keepalive, acct, info). Q_val choice, final top-L on Qall."""
    best = None; tune = []
    for cfg in cfgs:
        srch, keep, acc, info = build(cfg)
        t = time.time(); I = np.asarray(srch(C.Qv, 10), np.int64); tv = time.time() - t
        rv = recall_rows(I, C.gv, 10) / 10.0; info = dict(info, val_query_ms=round(1e3 * tv / len(C.Qv), 4))
        tune.append((cfg, float(rv.mean()), info))
        if best is None or rv.mean() > best["rv"].mean() + 1e-12:
            best = dict(cfg=cfg, srch=srch, keep=keep, rv=rv, info=info, acc=acc)
        else:
            del srch, keep
    return best, tune


def _search_final(C, B, name, best):
    t = time.time(); I = best["srch"](C.Qall, L_TOP); qt = time.time() - t; ev = eval_I(C, I)
    info = dict(best["info"], score_path="search", query_ms=round(1e3 * qt / len(C.Qall), 4), query_nq=len(C.Qall))
    return arm_of(name, B, ev, best["acc"], _cfgs(best["cfg"]), **info)


def _cfgs(cfg):
    return ",".join(f"{k}={v}" for k, v in cfg.items())


def _set_niter(pq, it):
    """faiss ProductQuantizer k-means iterations (ClusteringParameters.niter); False if the knob is not exposed."""
    cp = getattr(pq, "cp", None)
    if cp is None or not hasattr(cp, "niter"): return False
    cp.niter = int(it); return int(cp.niter) == int(it)


def off_faiss_pq(C, B, env):
    faiss = _faiss(env); M = faiss.METRIC_INNER_PRODUCT; nb = nbytes_of(C, B)

    def make(cfg):
        nsub, dp, ds = layout(C.d, nb, cfg["nbits"]); idx = faiss.IndexPQ(dp, nsub, cfg["nbits"], M)
        if not _set_niter(idx.pq, cfg["niter"]): raise Unsupported("IndexPQ.pq.cp.niter not exposed")
        return idx, None, Prep(C, nsub, dp, cfg["centred"]), acct_pq(C.d, nb, cfg["nbits"], cfg["centred"])
    best, tune = _decode_tune(C, [dict(nbits=a, centred=c, niter=it) for a, c, it in PQ_GRID], make)
    return _decode_final(C, B, "faiss_pq", best), tune, dict(best["cfg"])


def off_faiss_opq(C, B, env):
    faiss = _faiss(env); M = faiss.METRIC_INNER_PRODUCT; nb = nbytes_of(C, B); ov = os.environ.get("BF_OPQ_NITER")
    grid = OPQ_GRID if not ov else tuple((a, c, int(x)) for a in (8, 4) for c in (0, 1) for x in ov.split(","))

    def make(cfg):
        nsub, dp, ds = layout(C.d, nb, cfg["nbits"]); opq = faiss.OPQMatrix(dp, nsub); opq.niter = int(cfg["niter"])
        pq = faiss.IndexPQ(dp, nsub, cfg["nbits"], M); idx = faiss.IndexPreTransform(opq, pq)
        return idx, (opq, pq), Prep(C, nsub, dp, cfg["centred"]), acct_opq_c(C.d, nb, cfg["nbits"], cfg["centred"])
    best, tune = _decode_tune(C, [dict(nbits=a, centred=c, niter=it) for a, c, it in grid], make)
    return _decode_final(C, B, "faiss_opq", best), tune, dict(best["cfg"])


def off_faiss_sq(C, B, env):
    faiss = _faiss(env); M = faiss.METRIC_INNER_PRODUCT; qt = SQ_QT[int(B)]
    cfgs = [dict(qtype=qt, rangestat=r, arg=a) for r, a in SQ_RS]
    if hasattr(faiss.ScalarQuantizer, qt + "_uniform"): cfgs.append(dict(qtype=qt + "_uniform", rangestat="RS_minmax", arg=0.0))

    def make(cfg):
        idx = faiss.IndexScalarQuantizer(C.d, getattr(faiss.ScalarQuantizer, cfg["qtype"]), M)
        idx.sq.rangestat = getattr(faiss.ScalarQuantizer, cfg["rangestat"]); idx.sq.rangestat_arg = float(cfg["arg"])
        return idx, None, Prep(C, C.d, C.d, 0), acct_sq(C.d, B, cfg["qtype"].endswith("_uniform"))
    best, tune = _decode_tune(C, cfgs, make)
    c = best["cfg"]; rs = "minmax"                              # proxy (dirs_aa.sq_arm) range closest to the choice
    if c["rangestat"] == "RS_quantiles": rs = f"q{c['arg']}"
    knobs = dict(c, proxy_rs=rs, proxy_note="" if (c["rangestat"] in ("RS_minmax", "RS_quantiles") and not c["qtype"].endswith("_uniform"))
                 else "proxy has no equivalent range statistic: per-dim min/max used")
    return _decode_final(C, B, "faiss_sq", best), tune, knobs


def off_faiss_fastscan(C, B, env):
    faiss = _faiss(env); M = faiss.METRIC_INNER_PRODUCT; nb = nbytes_of(C, B); nsub, dp, ds = layout(C.d, nb, 4)
    R = rsample(C, ntrain_off(), seed=C.seed + 101)

    def build(cfg):
        pr = Prep(C, nsub, dp, cfg["centred"]); idx = faiss.IndexPQFastScan(dp, nsub, 4, M); acc = acct_pq(C.d, nb, 4, cfg["centred"])
        if not _set_niter(idx.pq, cfg["niter"]): raise Unsupported("IndexPQFastScan.pq.cp.niter not exposed")
        if 8 * int(idx.code_size) != acc["bits_code"]: raise RuntimeError(f"fast-scan code size {int(idx.code_size)} != {acc}")
        t = time.time(); idx.train(pr.x(C.X[R])); tr = time.time() - t; t = time.time()
        for s, e in chunks(C.n): idx.add(pr.x(C.X[s:e]))
        te = time.time() - t

        def srch(Q, k):
            return idx.search(pr.q(Q), int(k))[1]
        return srch, (idx, pr), acc, dict(train_s=round(tr, 2), encode_s=round(te, 2), ntrain=int(len(R)), code_size_bytes=int(idx.code_size))
    best, tune = _search_tune(C, [dict(nbits=4, centred=c, niter=it) for c, it in FS_GRID], build)
    return _search_final(C, B, "faiss_pq_fastscan", best), tune, dict(best["cfg"])


def off_faiss_rabitq(C, B, env):
    faiss = _faiss(env); M = faiss.METRIC_INNER_PRODUCT; B = int(B)
    mk = (lambda: faiss.IndexRaBitQ(C.d, M)) if B == 1 else (lambda: faiss.IndexRaBitQ(C.d, M, B))
    probe = mk(); has_qb = hasattr(probe, "qb"); has_cen = hasattr(probe, "centered")
    if B > 1 and hasattr(probe, "nb_bits") and int(probe.nb_bits) != B:
        raise Unsupported(f"IndexRaBitQ(d, metric, {B}) gave nb_bits={int(probe.nb_bits)}")
    acct_rabitq(C.d, B, int(probe.code_size), False)             # raises Unsupported if the code is not B bits per dim
    del probe
    R = rsample(C, ntrain_off(), seed=C.seed + 101)

    def build(cfg):
        inner = mk()
        if cfg["qb"] != "n/a":
            inner.qb = int(cfg["qb"])
            if int(inner.qb) != int(cfg["qb"]): raise RuntimeError(f"qb not set ({int(inner.qb)})")
        if cfg["centered"] != "n/a":
            inner.centered = bool(cfg["centered"])
        if cfg["rot"]:
            rr = faiss.RandomRotationMatrix(C.d, C.d); rr.init(int(C.seed + 31)); idx = faiss.IndexPreTransform(rr, inner); keep = (rr, inner)
        else:
            idx = inner; keep = (inner,)
        acc = acct_rabitq(C.d, B, int(inner.code_size), cfg["rot"])
        t = time.time(); idx.train(np.ascontiguousarray(C.X[R])); tr = time.time() - t; t = time.time()
        for s, e in chunks(C.n): idx.add(np.ascontiguousarray(C.X[s:e]))
        te = time.time() - t

        def srch(Q, k):
            return idx.search(np.ascontiguousarray(Q, F32), int(k))[1]
        return srch, (idx, keep), acc, dict(train_s=round(tr, 2), encode_s=round(te, 2), ntrain=int(len(R)), code_size_bytes=int(inner.code_size))
    cfgs = [dict(rot=r, qb=q, centered=c) for r in (0, 1) for q in (RQ_QBS if has_qb else ("n/a",))
            for c in ((0, 1) if has_cen else ("n/a",))]
    best, tune = _search_tune(C, cfgs, build)
    return _search_final(C, B, "faiss_rabitq", best), tune, dict(best["cfg"])


def off_scann(C, B, env):
    scann = bf_env.import_module(env, "scann"); dpb = SCANN_DPB[int(B)]
    Xs = C.X[rsample(C, 100_000, seed=C.seed + 7)].astype(F64); nrm = np.sqrt((Xs ** 2).sum(1)); rms = float(np.sqrt((nrm ** 2).mean())); del Xs
    assert rms > 0 and np.isfinite(rms), rms
    acc = acct_scann(C.d, B); nt = int(min(C.n, ntrain_off()))

    def build(cfg):                           # frac_norm_le_T: items with |x| <= T, where ScaNN's anisotropic cost ratio
        Tabs = float(cfg["t"] * rms); t = time.time()   # T^2 / (|x|^2 - T^2) is not positive (recorded, review r5)
        sr = scann.scann_ops_pybind.builder(C.X, L_TOP, "dot_product").score_ah(
            dpb, anisotropic_quantization_threshold=Tabs, training_sample_size=nt, training_iterations=int(cfg["iters"])).build()
        tb = time.time() - t

        def srch(Q, k):
            return np.asarray(sr.search_batched(np.ascontiguousarray(Q, F32), final_num_neighbors=int(k))[0], np.int64)
        return srch, sr, acc, dict(train_s=round(tb, 2), encode_s=None, build_s=round(tb, 2), T_abs=round(Tabs, 6),
                                   rms_norm=round(rms, 6), dims_per_block=dpb, ntrain=nt, hash="lut16",
                                   frac_norm_le_T=round(float(np.mean(nrm <= Tabs)), 6))
    best, tune = _search_tune(C, [dict(t=t, iters=it) for t in SCANN_TS for it in SCANN_IT], build)
    return _search_final(C, B, "scann_ah", best), tune, dict(best["cfg"])


def tq_qtype(B, fam):
    return f"QT_{int(B)}bit_{fam}"


def off_faiss_tq(C, B, env, name):
    """faiss >= 1.16 TurboQuant-MSE / full TurboQuant (MSE + 1-bit QJL + factors) / EDEN ScalarQuantizer qtypes at the
    nominal b = B. The library's own search ranks (non-linear estimator for 'tq'); bits from 8 sa_code_size()."""
    faiss = _faiss(env); M = faiss.METRIC_INNER_PRODUCT; qt = tq_qtype(B, TQ_FAM[name])
    if not hasattr(faiss.ScalarQuantizer, qt): raise Unsupported(f"faiss {getattr(faiss, '__version__', '?')} has no {qt}")
    R = rsample(C, ntrain_off(), seed=C.seed + 101)

    def build(cfg):
        pr = Prep(C, C.d, C.d, cfg["centred"]); inner = faiss.IndexScalarQuantizer(C.d, getattr(faiss.ScalarQuantizer, qt), M)
        if cfg["rot"]:
            rr = faiss.RandomRotationMatrix(C.d, C.d); rr.init(int(C.seed + 37)); idx = faiss.IndexPreTransform(rr, inner); keep = (rr, inner)
        else:
            idx = inner; keep = (inner,)
        cs = int(idx.sa_code_size()); acc = acct_tq(C.d, B, cs, cfg["rot"], cfg["centred"])
        if 8 * cs != acc["bits_total"]: raise RuntimeError(f"accounting {acc} != 8 x sa_code_size {cs}")
        t = time.time(); idx.train(pr.x(C.X[R])); tr = time.time() - t; t = time.time()
        for s, e in chunks(C.n): idx.add(pr.x(C.X[s:e]))
        te = time.time() - t

        def srch(Q, k):
            return idx.search(pr.q(Q), int(k))[1]
        return srch, (idx, keep, pr), acc, dict(train_s=round(tr, 2), encode_s=round(te, 2), ntrain=int(len(R)), code_size_bytes=cs,
                                                qtype=qt, impl_note=TQ_NOTE)
    best, tune = _search_tune(C, [dict(qtype=qt, rot=r, centred=c) for r, c in TQ_GRID], build)
    return _search_final(C, B, name, best), tune, dict(best["cfg"])


def sup_any(C, B, env):
    return True, ""


def sup_sq(C, B, env):
    if not float(B).is_integer() or int(B) not in SQ_QT:
        return False, f"faiss ScalarQuantizer has no {B}-bit qtype (only {sorted(SQ_QT)} bits per dim)"
    q = env["candidates"].get("faiss", {}).get("sq_qtypes")
    if q is not None and SQ_QT[int(B)] not in q: return False, f"installed faiss lacks {SQ_QT[int(B)]}"
    return True, ""


def sup_rabitq(C, B, env):
    c = env["candidates"].get("faiss", {})
    if not float(B).is_integer(): return False, "fractional B"
    if int(B) == 1: return (bool(c.get("rabitq_1bit", True)), "IndexRaBitQ(d, metric) failed in the probe")
    if not c.get("rabitq_multibit"):
        return False, f"faiss {c.get('version')}: no multi-bit IndexRaBitQ(d, metric, nb_bits) ({c.get('rabitq_multibit_err', '')[:120]})"
    return True, ""


def sup_scann(C, B, env):
    if not float(B).is_integer() or int(B) not in SCANN_DPB:
        return False, f"ScaNN AH lut16 stores 4 bits per block: {B} bits per dim needs dims_per_block = 4/{B} (not an integer)"
    return True, ""


def sup_tq(name):
    def f(C, B, env):
        if not float(B).is_integer(): return False, "fractional B"
        qt = tq_qtype(B, TQ_FAM[name]); q = env["candidates"].get("faiss", {}).get("sq_qtypes")
        if q is not None and qt not in q:
            return False, f"faiss {env['candidates'].get('faiss', {}).get('version')} has no {qt} (TurboQuant / EDEN qtypes need faiss >= 1.16)"
        return True, ""
    return f


RUNNERS = {"faiss_pq": (off_faiss_pq, sup_any), "faiss_pq_fastscan": (off_faiss_fastscan, sup_any),
           "faiss_opq": (off_faiss_opq, sup_any), "faiss_sq": (off_faiss_sq, sup_sq),
           "faiss_rabitq": (off_faiss_rabitq, sup_rabitq), "scann_ah": (off_scann, sup_scann)}
for _n in TQ_FAM:
    RUNNERS[_n] = ((lambda nm: (lambda C, B, env: off_faiss_tq(C, B, env, nm)))(_n), sup_tq(_n))


# ============================================================== cost model (planning only; constants unmeasured)
def est_official(name, n, d, B):
    """Seconds for one official arm (all Q_val candidates + final evaluation). Unmeasured constants."""
    nb = max(1, int(np.floor(B * d / 8 + 1e-9))); nt = min(n, 100_000); ev = c_eval(n, d)
    if name == "faiss_pq":
        s = 0.0
        for nbits, _, it in PQ_GRID:
            K = 2 ** nbits; nsub, dp, _ = layout(d, nb, nbits)
            s += (it * 2 * K * dp * min(nt, 256 * K) + 2 * K * dp * n) / FLOPS + ev / 3 + 1e-9 * n * dp
        return s + ev + 200 * n * nb * 2e-9
    if name == "faiss_pq_fastscan":
        nsub, dp, _ = layout(d, nb, 4)
        return sum((it * 32 * dp * 4096 + 32 * dp * n) / FLOPS + 1000 * n * nsub * 1e-10 for _, it in FS_GRID) + 3000 * n * nsub * 1e-10
    if name == "faiss_opq":
        s = 0.0; m = min(nt, 65536)
        for nbits, _, it in OPQ_GRID:
            K = 2 ** nbits; nsub, dp, _ = layout(d, nb, nbits)
            s += it * (4 * 2 * K * dp * m + 2 * dp * dp * m) / FLOPS + 2 * K * dp * n / FLOPS + ev / 3
        return s + ev
    if name == "faiss_sq":
        return 6 * (2e-8 * n * d + ev / 3) + ev
    if name == "faiss_rabitq":
        return len(RQ_QBS) * 2 * 2 * (1e-8 * n * d + 1000 * n * d * RQ_C) + 3000 * n * d * RQ_C
    if name in TQ_FAM:
        return len(TQ_GRID) * (2e-8 * n * d + 1000 * n * d * RQ_C) + 3000 * n * d * RQ_C
    if name == "scann_ah":
        dpb = SCANN_DPB.get(int(B), 1); nblk = -(-d // dpb)
        return sum(it * 2 * 16 * nt * d / FLOPS + 1e-8 * n * d + 1000 * n * nblk * SC_C for _ in SCANN_TS for it in SCANN_IT) \
            + 3000 * n * nblk * SC_C
    return 0.0


def est_proxy(name, n, d, B):
    nb = max(1, int(np.floor(B * d / 8 + 1e-9))); pn = int(_env_f("BF_PROXY_NTRAIN", PQ_NTRAIN))
    if name in ("faiss_pq", "faiss_pq_fastscan"):
        nbits = 8 if name == "faiss_pq" else 4; K = 2 ** nbits; nsub, dp, _ = layout(d, nb, nbits)
        return (25 * 2 * K * dp * min(pn, n) + 2 * K * dp * n) / FLOPS + c_eval(n, dp)
    if name == "faiss_opq":
        nsub, dp, ds = layout(d, nb, 8)
        return c_opq(n, nsub, ds, int(_env_f("BF_PROXY_NTRAIN", OPQ_NTRAIN)), int(_env_f("BF_PROXY_OPQ_OUTER", 10)), dp)
    if name == "scann_ah":
        nsub, dp, _ = layout(d, nb, 4); return c_avq(n, nsub, 16, int(_env_f("BF_PROXY_NTRAIN", AVQ_NTRAIN)), dp)
    if name in ("faiss_sq", "faiss_rabitq"): return 2 * c_eval(n, d)
    return 0.0


def est_job(C, label, Bs, bases, proxy, env=None):
    """(total seconds, per-item list) of a BF01 / BF02 job, without dropping. With env, only the official arms that
    will run (supported, B feasible) are counted; proxies (BF01) always."""
    items = []
    for B in Bs:
        for b in bases:
            if b not in RUNNERS: continue
            runs = env is None or (bf_env.status_of(env, b)["status"] == "supported" and RUNNERS[b][1](C, B, env)[0])
            e = (est_official(b, C.n, C.d, B) if runs else 0.0) + (est_proxy(b, C.n, C.d, B) if proxy and b in PROXIED else 0.0)
            if label == "BF02" and runs: e += c_jp(C.n, C.d)
            if e > 0: items.append((B, b, e))
    return sum(e for *_, e in items), items


def plan(C, label, Bs, bases, proxy, env=None):
    budget = _env_f("BF_BUDGET_H", 3.5) * 3600; tot, items = est_job(C, label, Bs, bases, proxy, env); drop = []
    order = sorted(items, key=lambda it: (-it[0], -PRIORITY.index(it[1]) if it[1] in PRIORITY else 0))
    for B, b, e in order:
        if tot <= budget: break
        drop.append((B, b)); tot -= e
    _row(C, summary="budget", direction=label, est_hours=round(tot / 3600, 3), budget_hours=budget / 3600, dropped=str(drop),
         reduced=int(bool(drop)), nitems=int(C.n), dim=int(C.d), est_model="unmeasured constants (FLOPS, RQ_C, SC_C); calibrate from BF01 rows")
    log("BF plan", label, f"est {tot / 3600:.2f} h", "drop", drop)
    # the complete expected row set (read by gate_bf / gate_complete): every (B, baseline) gets a final official row
    _row(C, summary="plan", direction=label, planned=";".join(f"{B}:{b}" for B in Bs for b in bases),
         proxied=";".join(f"{B}:{b}" for B in Bs for b in bases if proxy and b in PROXIED and (B, b) not in drop))
    return set(drop)


# ============================================================== official arm + proxy arm + check
def unsup_row(C, B, name, status, reason, env, impl="official"):
    cand = bf_env.BASELINES.get(name, {}).get("cand")
    _row(C, B=B, arm=name, impl=impl, baseline=name, stage="final", status=status, reason=str(reason)[:600],
         target_bits=8 * nbytes_of(C, B), **(bf_env.pkg_info(env, cand) if cand else {}))


def run_official(C, B, name, env, g):
    """Runs one official baseline at B (Q_val tuning + final Qall evaluation). Returns (arm, knobs) or (None, None)."""
    st = bf_env.status_of(env, name)
    if st["status"] != "supported":
        unsup_row(C, B, name, "unsupported", st["reason"], env); return None, None
    fn, sup = RUNNERS[name]; ok, why = sup(C, B, env)
    if not ok:
        unsup_row(C, B, name, "unsupported", why, env); return None, None
    est = est_official(name, C.n, C.d, B)
    if not g.ok(est):
        unsup_row(C, B, name, "skipped", f"runtime guard: elapsed {g.el() / 3600:.2f} h + est {est / 3600:.2f} h > {g.hard} h", env)
        return None, None
    pk = bf_env.pkg_info(env, bf_env.BASELINES[name]["cand"]); t = time.time()
    try:
        arm, tune, knobs = fn(C, B, env)
    except Unsupported as e:
        unsup_row(C, B, name, "unsupported", str(e), env); return None, None
    except Exception as e:                    # an official library failing is a result: recorded with its traceback
        log("BF official FAILED", name, B, repr(e)); log(traceback.format_exc())
        unsup_row(C, B, name, "failed", f"{type(e).__name__}: {e} | {traceback.format_exc()[-400:]}", env); return None, None
    grid = ";".join(_cfgs(c) for c, *_ in tune)
    for c, v, info in tune:
        _row(C, B=B, arm=name, impl="official", baseline=name, stage="tune", status="ok", cfg=_cfgs(c), r10_val=v,
             **{k: x for k, x in info.items() if not isinstance(x, (list, dict, np.ndarray))})
    put_bf(C, arm, impl="official", baseline=name, stage="final", status="ok", knob_grid=grid, n_cands=len(tune),
           chosen_on="Q_val mean recall@10 (ties -> earlier)", wall_s=round(time.time() - t, 1), **pk)
    return arm, knobs


def proxy_pq(C, B, nbits, centred, ntrain):
    """In-repo PQ (dirs_v.PQ: k-means, 25 iterations) with the faiss layout / preparation."""
    nb = nbytes_of(C, B); nsub, dp, ds = layout(C.d, nb, nbits); pr = Prep(C, nsub, dp, centred)
    R = rsample(C, ntrain, seed=C.seed + 5); t = time.time(); q = PQ(nsub, nbits, seed=C.seed).fit(pr.x(C.X[R])); tf = time.time() - t
    t = time.time(); Yh = np.empty((C.n, dp), F32)
    for s, e in chunks(C.n): Yh[s:e] = q.decode(q.encode(pr.x(C.X[s:e])))
    te = time.time() - t; ev = full_eval(C, pr.lm, Yh, L=L_TOP); del Yh
    return arm_of(f"proxy_pq{2 ** nbits}", B, ev, acct_pq(C.d, nb, nbits, centred), f"nbits={nbits},centred={centred},nsub={nsub},ds={ds}",
                  nsub=nsub, ds=ds, ntrain=int(len(R)), train_s=round(tf, 2), encode_s=round(te, 2))


def _proxy_skip(C, B, name, why):
    _row(C, B=B, arm=f"proxy:{name}", impl="proxy", baseline=name, stage="final", status="skipped", reason=why); return None


def run_proxy(C, B, name, knobs, g):
    """The in-repo proxy of `name` on the same split; knobs = the official Q_val choice (or defaults). Returns arm/None.
    Proxy exceptions are bugs of this repo: they propagate (rc != 0)."""
    if name not in RUNNERS: return None
    src = "official Q_val choice" if knobs is not None else "default (official not run)"; knobs = knobs or {}
    est = est_proxy(name, C.n, C.d, B)
    if not g.ok(est):
        _row(C, B=B, arm=f"proxy:{name}", impl="proxy", baseline=name, stage="final", status="skipped",
             reason=f"runtime guard: est {est / 3600:.2f} h"); return None
    nb = nbytes_of(C, B); pn = os.environ.get("BF_PROXY_NTRAIN"); note = ""
    if name in ("faiss_pq", "faiss_pq_fastscan"):
        nbits = int(knobs.get("nbits", 8 if name == "faiss_pq" else 4)); cen = int(knobs.get("centred", 0))
        a = proxy_pq(C, B, nbits, cen, int(pn) if pn else PQ_NTRAIN)
    elif name == "faiss_opq":
        a = opq_arm(C, B, nb, int(pn) if pn else OPQ_NTRAIN, int(_env_f("BF_PROXY_OPQ_OUTER", 10)))
    elif name == "faiss_sq":
        if not float(B).is_integer(): return _proxy_skip(C, B, name, "fractional B")
        a = sq_arm(C, int(B), knobs.get("proxy_rs", "minmax")); note = knobs.get("proxy_note", "")
    elif name == "faiss_rabitq":
        if not float(B).is_integer(): return _proxy_skip(C, B, name, "fractional B")
        a = rabitq_arm(C, int(B)); note = "proxy stores 1 float per item; faiss stores its own factor set (see bits)"
    elif name == "scann_ah":
        t_ = float(knobs.get("t", 0.2)); ar = avq_arms(C, B, nb, (t_,), int(pn) if pn else AVQ_NTRAIN, nbits=4)
        if not ar: return _proxy_skip(C, B, name, "avq_arms returned no arm")
        a = ar[0]; note = "proxy: per-item eta = eta_of(t, d) on |x|-normalised direction; ScaNN: absolute T = t rms|x|"
    else:
        return None
    a["name"] = f"proxy:{name}"
    put_bf(C, a, impl="proxy", baseline=name, proxy_of=name, stage="final", status="ok", knob_source=src, proxy_note=note)
    return a


def proxy_check(C, B, name, off, pr, rng):
    md, lo, hi = paired_ci(off["rt"], pr["rt"], rng); tol = _env_f("BF_PROXY_TOL", 0.01); fin = bool(np.isfinite([md, lo, hi]).all())
    verdict = None if not fin else ("match" if abs(md) <= tol else ("official_better" if lo > 0 else ("proxy_better" if hi < 0 else "inconclusive")))
    _row(C, B=B, summary="proxy_check", baseline=name, proxy=pr["name"], cfg_official=off["cfg"], cfg_proxy=pr["cfg"],
         r10_official=off["m"]["r10"], r10_proxy=pr["m"]["r10"], delta_r10=md, ci_lo=lo, ci_hi=hi, significant=bool(lo > 0 or hi < 0),
         delta_r10_val=off["m"]["r10_val"] - pr["m"]["r10_val"], delta_r10_rerank100=off["m"]["r10_rerank100"] - pr["m"]["r10_rerank100"],
         bits_total_official=off["bits"], bits_total_proxy=pr["bits"], equal_bits=bool(abs(off["bits"] - pr["bits"]) < 1e-9),
         tol=tol, verdict=verdict)
    assert fin, ("non-finite proxy_check", name, B, md, lo, hi)          # after the row (lesson r5: rows before asserts)


def setup(C, label):
    env = bf_env.ensure()
    _row(C, summary="host", direction=label, no_install=bool(env["no_install"]), probe_s=env.get("probe_s"),
         pins=";".join(env.get("pins", [])), **{f"host_{k}": (",".join(v) if isinstance(v, list) else v) for k, v in env["host"].items()})
    for k, c in env["candidates"].items():
        _row(C, summary="feasibility", direction=label, candidate=k, status=c["status"], reason=c["reason"][:600],
             version=c.get("version"), commit=c.get("commit"), commit_date=c.get("commit_date"), install_mode=c.get("install_mode"),
             verified=c.get("verified"), location_source=c.get("location_source"), pip=c.get("pip"), repo=c.get("repo"),
             module=c.get("module"), probe_s=c.get("probe_s"), build_flags=c.get("compile_options"),
             attrs=",".join(a for a, v in (c.get("attrs") or {}).items() if v), api=",".join(c.get("api") or [])[:1500],
             rabitq_multibit=c.get("rabitq_multibit"), build_files=",".join(c.get("build_files") or []),
             steps=str([{kk: vv for kk, vv in s.items() if kk != "names"} for s in c.get("steps", [])])[:1500])
    for r in env["matrix"]:
        _row(C, summary="matrix", direction=label, no_install=bool(env["no_install"]),
             **{k: v for k, v in r.items() if k not in RESERVED})
    return env


# ============================================================== BF01, BF02
def flush_arrs(C):
    """Per-query test hits (for seed pooling) are written by Ctx.row only when a row follows; write them at the end."""
    if C.arrs: np.savez_compressed(f"{out_dir()}/{C.tag}.npz", **C.arrs)


@D("BF01", "pilot: every supported OFFICIAL baseline (faiss PQ / OPQ / SQ / fast-scan / RaBitQ, ScaNN AH) at B = 2, 4 (knobs on Q_val), "
           "+ the in-repo proxy of each on the same split (proxy_check); feasibility matrix rows")
def bf01(C):
    g = Guard(); env = setup(C, "BF01"); Bs = parse_B(BF01_B); bases = parse_bases(); prox = _env_f("BF_PROXY", 1) > 0
    drop = plan(C, "BF01", Bs, bases, prox, env); rng = np.random.default_rng(C.seed)
    for B in Bs:
        for name in bases:
            if (B, name) in drop:
                unsup_row(C, B, name, "skipped", "budget: dropped by plan (see summary=budget)", env); continue
            off, knobs = run_official(C, B, name, env, g)
            if not prox or name not in PROXIED: continue
            pr = run_proxy(C, B, name, knobs, g)
            if off is not None and pr is not None: proxy_check(C, B, name, off, pr, rng)
            if off is not None: C.arrs[f"B{B}_{name}_rt"] = off["rt"].astype(F32)
            if pr is not None: C.arrs[f"B{B}_proxy_{name}_rt"] = pr["rt"].astype(F32)
    flush_arrs(C); _row(C, summary="done", direction="BF01")


@D("BF02", "fair table: OFFICIAL baselines (Q_val-tuned) vs joint_qaware (kappa=1), joint (kappa on Q_val) and joint+ rebuilt at "
           "EXACTLY each baseline's bits_total, B in {1,2,3,4}, paired bootstrap CI (split by BF_B / BF_BASE)")
def bf02(C):
    g = Guard(); env = setup(C, "BF02"); Bs = parse_B(BF02_B); bases = parse_bases()
    drop = plan(C, "BF02", Bs, bases, False, env); rng = np.random.default_rng(C.seed); cal = calib_top(C); jc = {}
    for B in Bs:
        for name in bases:
            if (B, name) in drop:
                unsup_row(C, B, name, "skipped", "budget: dropped by plan (see summary=budget)", env); continue
            off, _ = run_official(C, B, name, env, g)
            if off is None: continue
            C.arrs[f"B{B}_{name}_rt"] = off["rt"].astype(F32)
            T = off["bits"]
            if not float(T).is_integer():
                _row(C, B=B, arm="joint+", impl="ours", matched_to=name, status="skipped", reason=f"non-integer bits_total {T}"); continue
            T = int(T)
            if T not in jc:
                if not g.ok(c_jp(C.n, C.d)):
                    _row(C, B=B, arm="joint+", impl="ours", matched_to=name, status="skipped",
                         reason=f"runtime guard: elapsed {g.el() / 3600:.2f} h"); continue
                t = time.time(); jp = JP(C, T, cal, B=B); sel = jp.select(); arms = jp.arms(sel)
                arms["joint+"]["info"]["encode_s"] = round(jp.encode_time(sel["final"]), 2); jp.free()
                arms["joint+"]["info"]["sel_choice"] = f"clip={sel['clip_choice']},ridge={sel['lam']},factor={sel['fk']}"
                for k, a in arms.items():
                    put_bf(C, a, impl="ours", matched_to=name, stage="final", status="ok", wall_s=round(time.time() - t, 1))
                    C.arrs[f"T{T}_{k}_rt"] = a["rt"].astype(F32)
                jc[T] = arms
            arms = jc[T]
            contrast_rows(C, B, [(f"joint+ - {name}", tri(arms["joint+"]), tri(off)),
                                 (f"joint_qaware (kappa=1) - {name}", tri(arms["joint (kappa=1)"]), tri(off)),
                                 (f"joint (kappa on Q_val) - {name}", tri(arms["joint (kappa on Q_val)"]), tri(off))], rng)
    flush_arrs(C); _row(C, summary="done", direction="BF02")


# ============================================================== gates
FINAL_OK = ("ok", "unsupported", "failed", "skipped")


def gate_complete(rows, label):
    """Completeness of the row set of every job (tag) of direction `label`: a plan row, a done row, a final official
    row (status in FINAL_OK) for every planned (B, baseline), and for BF01 a final proxy row for every proxied pair.
    Partial files of crashed sessions are fed to gates (lesson r5): any gap -> complete=False. Returns (complete,
    missing list, number of jobs)."""
    by = {}
    for r in rows:
        by.setdefault(r.get("tag"), []).append(r)
    jobs = [t for t, rs in by.items() if any(r.get("summary") == "plan" and r.get("direction") == label for r in rs)]
    missing = []
    for t in jobs:
        rs = by[t]; pl = [r for r in rs if r.get("summary") == "plan" and r.get("direction") == label][-1]
        if not any(r.get("summary") == "done" and r.get("direction") == label for r in rs): missing.append(f"{t}: no done row")
        fin = {(str(r.get("B")), r.get("baseline")) for r in rs if r.get("impl") == "official" and r.get("stage") == "final"
               and r.get("status") in FINAL_OK}
        prx = {(str(r.get("B")), r.get("baseline")) for r in rs if r.get("impl") == "proxy" and r.get("stage") == "final"
               and r.get("status") in ("ok", "skipped")}
        for key, have in (("planned", fin), ("proxied", prx)):
            for it in filter(None, (pl.get(key) or "").split(";")):
                B, b = it.split(":", 1)
                if (B, b) not in have: missing.append(f"{t}: {key} {B}:{b} has no final row")
    return bool(jobs) and not missing, missing, len(jobs)


def gate_bf(rows):
    """G-BF (W0-04 -> W1-03): passed when at least one OFFICIAL baseline ran (status ok, final row) AND its proxy
    comparison is recorded (summary=proxy_check). evaluable only if (a) every BF01 job's row set is complete
    (gate_complete), (b) the feasibility probe ran with installation allowed (a BF_NO_INSTALL smoke cannot pass or fail
    the gate) and (c) PyPI was reachable, unless an official baseline ran and was checked anyway."""
    rows = list(rows or [])
    complete, missing, njobs = gate_complete(rows, "BF01")
    mat = [r for r in rows if r.get("summary") == "matrix"]
    real = [r for r in mat if not r.get("no_install")]
    ran = sorted({r["baseline"] for r in rows if r.get("impl") == "official" and r.get("stage") == "final" and r.get("status") == "ok"})
    chk = sorted({r["baseline"] for r in rows if r.get("summary") == "proxy_check" and r.get("verdict")})
    both = sorted(set(ran) & set(chk))
    unsup = sorted({r["baseline"] for r in rows if r.get("impl") == "official" and r.get("status") in ("unsupported", "failed")})
    failed = sorted({r["baseline"] for r in rows if r.get("impl") == "official" and r.get("status") == "failed"})
    verdicts = {(r.get("B"), r["baseline"]): r.get("verdict") for r in rows if r.get("summary") == "proxy_check"}
    # review r5: with installation allowed but PyPI unreachable (pip probe failed), a FAIL says nothing about the
    # official code: not evaluable unless an official baseline actually ran and was checked
    offline = any(r.get("summary") == "host" and r.get("host_pypi_reachable") is False for r in rows)
    evaluable = complete and bool(real) and (bool(both) or not offline)
    return dict(passed=bool(evaluable and both), evaluable=evaluable,
                details=dict(complete=complete, n_jobs=njobs, missing=missing[:50], official_ok=ran, proxy_checked=chk,
                             official_ok_and_checked=both, unsupported_or_failed=unsup, failed=failed, pypi_unreachable=offline,
                             proxy_verdicts={f"B{k[0]}:{k[1]}": v for k, v in verdicts.items()},
                             supported_in_matrix=sorted({r["baseline"] for r in real if r.get("status") == "supported"})))
