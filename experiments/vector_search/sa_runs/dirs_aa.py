"""Family AA (round 4): the decisive equal-byte comparison of joint+ against the strongest faithful baselines.

Thesis under test: at the same bytes per item, query-aware scalar quantisation in the joint basis (joint+) beats
datapoint-aware vector quantisation (AVQ-PQ / ScaNN) and the rotation quantisers (OPQ, RaBitQ, LVQ, SQ, LeanVec-OOD-like).

Conventions.
* joint+ = joint code (joint basis, reverse water-filling, random rotation inside equal-bit blocks) + clip chosen on Q_val
  (global kappa or empirical-quantile clip) + per-dimension ridge gain + 4-bit per-vector factor (memory-equal: the factor
  arm is a T-4-bit code + 4 bits). Same grids and the same stage rules as dirs_w.joint_plus (class JP below re-implements it
  with a cache so that selection can be re-run on Q_val subsets, and with switches for the ablations). With the default
  switches JP is exactly dirs_w.joint_plus (the memory-equal-factor definition; not the V-family joint+@eq with an 8-bit
  factor, nor the Z-family one): same encoder, grids, stage order, strict-improvement rule and factor arm; checked by
  tests/test_aa.py (identical choices and recalls given the same clip-quantile sample). Candidates are scored on Q_val
  only (top-10); Q_test is evaluated only for the arms that are reported.
* joint aniso levels (AA01 only, separate arm, never folded into joint+): the T-bit joint code with per-coordinate levels
  learned under the ScaNN loss (dirs_v.AnisoSQ, V11), T on Q_val, no gain / factor.
* Baselines are the faithful implementations of the repo: AVQ-PQ (baselines.AVQPQ, ScaNN loss, uncentred), OPQ
  (baselines.OPQ, 10 Procrustes rounds, centred), PQ with 16 centroids (dirs_v.PQ, fast-scan layout), RaBitQ /
  extended RaBitQ (dirs_v.rabitq_decode), LVQ (dirs_v.lvq_decode), faiss SQ (per-dimension min/max), LeanVec-OOD-like
  (qvs.methods.leanvec_ood_projection). AVQ has no cost cap: codebooks are trained on a sample (25k items by default) and
  ALL items are encoded in chunks; the threshold T is chosen on Q_val when the budget allows (see plan rows).
* Every knob is chosen on Q_val (r10_val, ties -> earlier candidate); Q_test only reports. Contrasts are paired bootstraps
  over test queries (2000 resamples) through dirs_w.contrast_rows, which asserts equal bits_total.

Memory accounting. bits_total = bits stored PER ITEM: code bits + side info (32 bits per stored float, 4 bits for the
quantised factor of joint+). Matrices, codebooks, means, clip scales, gains and factor grids are global (global_floats,
reported separately and amortised only in AA19), as the protocol of DIRECTIONS_R4 asks. Equal-memory pairs:
PQ family: T = 8 * floor(B d / 8) bits (nbytes sub-spaces of 256 centroids, or 2 nbytes of 16; zero-padded dimensions
add NO bytes: code bits = nsub * nbits exactly); RaBitQ: B d + 32; LVQ: B d + 64; SQ: B d; codes of per-dimension
quantisers are counted byte-padded (8 ceil(B d / 8), pad bits recorded in side_bits_item / pad_bits). joint+ codes are
bit-packed to exactly T bits (T is a multiple of 8 in the PQ-matched tables). joint+ is always rebuilt at exactly the
baseline's bits_total, and every equal-memory pair goes through contrast_rows (asserts equal bits_total).

Budget. Costs are estimated from round-3 measurements on Kaggle (AVQ ~4.7e7-5.6e7 units/s with units = nsub K (23 ntrain
+ 3 n) per T; OPQ ~2-3.7 s per sub-space; one exact top-k evaluation of 3000 queries ~1.8e-7 n d s). When the estimate of
a direction exceeds AA_BUDGET_H (default 7.5 h) the training sample / T grid / OPQ rounds are reduced (never test items)
and a row summary='budget' says what was reduced; arms that still do not fit write a row with skipped=<reason>. A runtime
guard (AA_HARD_H, default 8.6 h) skips remaining arms (with a row) if the job runs late."""
import os, time
import numpy as np
from scipy.stats import rankdata, spearmanr
from .directions import D
from .data import log
from .dirs_g import subctx
from .dirs_w import (KAPS, QT, LAMS, rsample, calib_top, yfull, qz, clip_sc, gain_fit, item_stats, factor_q,
                     contrast_rows, paired_ci, LinMap, padc, chunks)
from .dirs_v import Basis, PQ, AnisoSQ, rabitq_decode, lvq_decode
from .baselines import AVQPQ, OPQ, eta_of
from qvs.core import Encoder, allocate_bits, random_orthogonal, second_moment, eig_desc
from qvs.methods import leanvec_ood_projection
from qvs.sa import topk, recall_rows, build_any

F32, F64 = np.float32, np.float64
MAIN_B = (1.0, 1.5, 2.0, 3.0, 4.0)          # AA01 / AA02 main table
SIDE_B = (1.0, 2.0)                          # views of the main table (keep criteria are stated at 1 and 2 bits; cost)
CURVE_B = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
LTOP = 200                                   # depth of every reported top list (rerank up to L = 200)
AVQ_TS = (0.1, 0.2, 0.3, 0.4)                # ScaNN threshold grid (V01 spec; round-3 audit: 0.1 must be in it); T = 0.2 when not tuned
AVQ_NTRAIN, OPQ_NTRAIN, PQ_NTRAIN = 25_000, 20_000, 25_000
FB = 4                                       # bits of the quantised per-vector factor of joint+ (as W19 / W20)
AVQ_RATE = 4.5e7                             # AVQ work units per second (round-3 V01 rows: 4.7e7 - 5.6e7)
EVAL_C = 1.8e-7                              # seconds per (item x dim) of one 3000-query exact top-k (V01 joint rows)
BUDGET_H = float(os.environ.get("AA_BUDGET_H", "7.5"))
HARD_H = float(os.environ.get("AA_HARD_H", "8.6"))


# ============================================================== budget, guard
class Guard:
    """Wall-clock guard of one direction: ok(est_s) is False when the arm would end after HARD_H."""
    def __init__(self):
        self.t0 = time.time()

    def el(self):
        return time.time() - self.t0

    def ok(self, est_s):
        return self.el() + est_s <= HARD_H * 3600.0


def c_eval(n, dim):
    return EVAL_C * n * dim


def c_jp(n, dim, factor=True):
    """joint+ = ~17 Q_val-only candidate evaluations (1/3 of a full one) + 4 full evaluations + encodes / gain fit."""
    return (13.0 if factor else 10.0) * c_eval(n, dim) + 1e-10 * 2000 * 100 * dim * dim * 2


def c_avq(n, nsub, K, ntrain, dp):
    return nsub * K * (23.0 * min(ntrain, n) + 3.0 * n) / AVQ_RATE + c_eval(n, dp)


def c_opq(n, nsub, ds, ntrain, outer, dp):
    return nsub * (1.3 * min(ntrain, n) / 2e4 * outer / 6.0 + 0.1 * ds + 1.5e-6 * n) + c_eval(n, dp)


def c_pq16(n, nsub, ntrain, dp):
    return 2.0 * nsub * 16 * (25.0 * min(ntrain, n) + n) / AVQ_RATE + c_eval(n, dp)


def layout(d, nbytes, nbits=8):
    nsub = nbytes * 8 // nbits; dp = -(-d // nsub) * nsub; return nsub, dp, dp // nsub


def spread_pos(d, nsub, dp):
    """Columns of the d real coordinates in the padded layout dp = nsub * ds: sub-space m holds floor or ceil(d / nsub)
    real coordinates (an uneven, unpadded split; review r4: padding at the END left whole sub-spaces all-zero, e.g. deep
    B = 1.5: 2 of 18 bytes wasted for AVQ / raw PQ, round-3 S3). Zero coordinates cost nothing in the code."""
    ds = dp // nsub; sz = np.full(nsub, d // nsub); sz[:d % nsub] += 1; assert sz.max() <= ds and sz.sum() == d
    return np.concatenate([m * ds + np.arange(k) for m, k in enumerate(sz)]).astype(np.int64)


def spad(Z, pos, dp):
    Z = np.asarray(Z, F32)
    if dp == Z.shape[1]: return Z
    out = np.zeros((len(Z), dp), F32); out[:, pos] = Z; return out


def nbytes_of(C, B):
    return max(1, int(np.floor(B * C.d / 8 + 1e-9)))


RUNGS = (  # (AVQ T mode, AVQ / PQ16 ntrain, OPQ outer, OPQ ntrain)
    ("all", AVQ_NTRAIN, 10, OPQ_NTRAIN), ("b1", AVQ_NTRAIN, 10, OPQ_NTRAIN), ("b1", AVQ_NTRAIN, 6, OPQ_NTRAIN),
    ("b1", 10_000, 6, 10_000), ("fixed", 10_000, 6, 10_000))


def fam_cost(C, fam, B, rung, first, n=None, one_T=False):
    n = C.n if n is None else n; nb = nbytes_of(C, B); tm, nt, outer, ntq = rung
    nts = 1 if one_T else (len(AVQ_TS) if (tm == "all" or (tm == "b1" and first)) else 1)
    if fam == "avq_pq":
        nsub, dp, _ = layout(C.d, nb); return nts * c_avq(n, nsub, 256, nt, dp)
    if fam == "avq16":
        nsub, dp, _ = layout(C.d, nb, 4); return nts * c_avq(n, nsub, 16, nt, dp)
    if fam == "opq":
        nsub, dp, ds = layout(C.d, nb); return c_opq(n, nsub, ds, ntq, outer, dp)
    if fam == "pq16":
        nsub, dp, _ = layout(C.d, nb, 4); return c_pq16(n, nsub, nt, dp)
    if fam == "aniso":                                          # V11 levels: ~d 2^(B+1) levels in total (water-filling)
        return nts * ((6.0 * min(nt, n) + n) * C.d * 2.0 ** (B + 1) * 2.0 / AVQ_RATE + c_eval(n, C.d))
    raise ValueError(fam)


def plan_main(C, Bs, fams, label, extra_s=0.0, n=None, jp_per_B=1.0, grid_all=False, one_T=False):
    """Pick the first rung whose estimate fits BUDGET_H; else the last rung and drop (B, family) pairs (largest B first,
    lowest-priority family first). Writes the summary='budget' row. Returns (rung, set of dropped (B, fam), est hours)."""
    n = C.n if n is None else n; Bs = sorted(Bs)
    base = extra_s + jp_per_B * sum(c_jp(n, C.d) for _ in Bs)
    def est(rung, drop=()):
        return base + sum(fam_cost(C, f, B, rung, i == 0 or grid_all, n, one_T) for i, B in enumerate(Bs) for f in fams if (B, f) not in drop)
    for ri, rung in enumerate(RUNGS):
        e = est(rung)
        if e <= BUDGET_H * 3600: break
    drop = []
    if e > BUDGET_H * 3600:
        for B in sorted(Bs, reverse=True):
            for f in reversed(fams):
                drop.append((B, f)); e = est(rung, drop)
                if e <= BUDGET_H * 3600: break
            if e <= BUDGET_H * 3600: break
    C.row(summary="budget", direction=label, rung=ri, avq_T_mode=rung[0], avq_ntrain=int(min(rung[1], n)), opq_outer=rung[2],
          opq_ntrain=int(min(rung[3], n)), dropped=str(sorted(drop)), est_hours=round(e / 3600, 2), budget_hours=BUDGET_H,
          reduced=int(ri > 0 or bool(drop)), nitems=int(n), dim=int(C.d))
    log("AA budget", label, "rung", ri, rung, "drop", drop, f"est {e / 3600:.2f} h")
    return rung, set(drop), e / 3600


# ============================================================== evaluation and arms
def val_hits(C, qmap, muf, Yh):
    """Per-query recall@10 / 10 on Q_val only (selection)."""
    I, _ = topk(qmap(C.Qv), Yh, 10, C.Qv @ muf); return recall_rows(I, C.gv, 10) / 10.0


def full_eval(C, enc, Yh, L=LTOP):
    """Top-L for Qall (val rows first): standard metrics, per-query val / test recall@10, the index list (int32)."""
    L = min(L, len(Yh)); I, _ = topk(enc.qmap(C.Qall), Yh, L, C.Qall @ enc.muf)
    m = C.evaluate(I)
    rv = recall_rows(I[:C.nv], C.gv, 10) / 10.0; rt = recall_rows(I[C.nv:], C.gt, 10) / 10.0
    assert np.isfinite(list(m.values())).all() and 0 <= m["r10"] <= 1 and 0 <= m["r10_val"] <= 1, m
    return m, rv, rt, I.astype(np.int32)


def mk_arm(name, B, ev, bits, code_bits, side_bits, gfloats, cfg="", **info):
    m, rv, rt, I = ev
    assert abs(code_bits + side_bits - bits) < 1e-9, (name, code_bits, side_bits, bits)
    return dict(name=name, B=B, m=m, rv=rv, rt=rt, I=I, bits=float(bits), code_bits=float(code_bits), side_bits=float(side_bits),
                gfloats=int(gfloats), cfg=str(cfg), info=info)


def sv(a, vsel=None):
    """Selection score of an arm / per-query val array: mean val recall over the (sub)set vsel."""
    rv = a["rv"] if isinstance(a, dict) else a
    return float(np.mean(rv if vsel is None else rv[vsel]))


def best_of(arms, vsel=None):
    """Q_val-best arm (ties -> earlier)."""
    b = None
    for a in arms:
        if a is not None and (b is None or sv(a, vsel) > sv(b, vsel) + 1e-12): b = a
    return b


def tri(a):
    return (a["m"], a["rt"], a["bits"])


def put(C, a, **kw):
    info = {k: v for k, v in a["info"].items() if not isinstance(v, (np.ndarray, list, dict))}
    C.row(B=a["B"], arm=a["name"], bits_total=a["bits"], code_bits=a["code_bits"], side_bits_item=a["side_bits"],
          global_floats=a["gfloats"], cfg=a["cfg"], **info, **kw, **a["m"])


def skip_row(C, B, arm, reason, **kw):
    C.row(B=B, arm=arm, skipped=reason, **kw)


# ============================================================== joint+ with cache and switches
def code_enc(C, base, T, Sq=None):
    """Scalar code with exactly T bits per item. base: joint (water-filling in the joint basis), pca (pca_qaware),
    joint_uniform (joint basis, equal bits), iso (random rotation, equal bits, per-coordinate Gaussian clip, no float)."""
    Sq = C.Sq if Sq is None else Sq; rng = np.random.default_rng(C.seed); d = C.d; T = int(T)
    if base == "joint": e = build_any("joint_qaware", C.Sx, Sq, C.mu, T / d, C.alphas, C.deltas, rng)
    elif base == "pca": e = build_any("pca_qaware", C.Sx, Sq, C.mu, T / d, C.alphas, C.deltas, rng)
    elif base == "iso":
        A = random_orthogonal(d, rng); bits = allocate_bits(np.ones(d), T, C.deltas, 8)
        e = Encoder(A, bits, C.mu, A @ C.Sx @ A.T, C.alphas, block_rotate=False)
    elif base == "joint_uniform":
        from qvs.methods import joint_basis
        W, _ = joint_basis(C.Sx, Sq); bits = allocate_bits(np.ones(d), T, C.deltas, 8)
        e = Encoder(W, bits, C.mu, W @ C.Sx @ W.T, C.alphas, block_rotate=True, rng=rng)
    else: raise ValueError(base)
    assert int(np.sum(e.bits)) == T, (base, int(np.sum(e.bits)), T)
    return e


class JP:
    """joint+ at exactly T bits per item (dirs_w.joint_plus semantics), with a cache so that selection can be re-run on
    Q_val subsets (AA13) and switches for the ablations (AA10 / AA11): base (code_enc), clip (KAPS + QT grid, else
    kappa = 1), gain (ridge grid LAMS), factor (4-bit per-vector factor on a T-4-bit code, memory-equal). A path key is
    (code 'T' | 'T4', clip, lam, factor kind)."""

    def __init__(self, C, T, cal, base="joint", Sq=None, clip=True, gain=True, factor=True, B=None, rseed=None):
        t = time.time(); self.C, self.T, self.cal, self.base, self.Sq = C, int(T), cal, base, Sq
        self.clip, self.gain, self.factor, self.B = clip, gain, factor, (T / C.d if B is None else B)
        self.R = rsample(C, 200_000, seed=1000 + C.seed if rseed is None else rseed)   # rseed=1: dirs_w.joint_plus sample
        self.codes = {"T": self._code(self.T)}; self.g = {}; self.vc = {}; self.fc = {}; self.t_val = 0.0; self.nval = 0
        self.t_build = time.time() - t

    def _code(self, T):
        e = code_enc(self.C, self.base, T, self.Sq); Yf = yfull(e, self.C.X); return e, Yf, Yf[self.R]

    def code(self, c):
        if c not in self.codes:
            t = time.time(); self.codes[c] = self._code(self.T - FB); self.t_build += time.time() - t
        return self.codes[c]

    def yh(self, key):
        c, clip, lam, fk = key; e, Yf, Ys = self.code(c); C = self.C
        Yh = qz(Yf, e.bits, clip_sc(e, Ys, clip, C.alphas))
        if lam is not None: Yh *= self.gains(c, clip)[lam]
        if fk is not None:
            ip, n2, y2 = item_stats(e, C.X, Yh); Yh *= factor_q(ip, n2, y2, fk, FB)[:, None]
        return Yh

    def gains(self, c, clip):
        if (c, clip) not in self.g:
            e, Yf, Ys = self.code(c); t = time.time()
            self.g[(c, clip)] = gain_fit(self.C, e, qz(Yf, e.bits, clip_sc(e, Ys, clip, self.C.alphas)), LAMS, self.cal)
            self.t_build += time.time() - t
        return self.g[(c, clip)]

    def val(self, key):
        if key not in self.vc:
            t = time.time(); e = self.code(key[0])[0]
            self.vc[key] = val_hits(self.C, e.qmap, e.muf, self.yh(key)); self.t_val += time.time() - t; self.nval += 1
        return self.vc[key]

    def select(self, vsel=None):
        """Stage rules of dirs_w.joint_plus. Returns path keys: k1 (kappa = 1), kval (kappa on Q_val), clip (best clip),
        nofac (best T-bit arm), final, plus the choices."""
        s = lambda k: sv(self.val(k), vsel)
        cands = [("T", ("kappa", 1.0), None, None)]
        if self.clip:
            cands = [("T", ("kappa", k), None, None) for k in KAPS] + [("T", ("qclip", t), None, None) for t in QT]
        kap = [k for k in cands if k[1][0] == "kappa"]
        kval = kap[0]
        for k in kap[1:]:
            if s(k) > s(kval) + 1e-12: kval = k
        best = cands[0]
        for k in cands[1:]:
            if s(k) > s(best) + 1e-12: best = k
        cur = best; clipk = best
        if self.gain:
            for l in LAMS:
                k = ("T", best[1], l, None)
                if s(k) > s(cur) + 1e-12: cur = k
        nofac = cur
        if self.factor:
            for kind in ("ls", "unbiased"):
                k = ("T4", best[1], cur[2], kind)
                if s(k) > s(cur) + 1e-12: cur = k
        return dict(k1=cands[0] if cands[0][1] == ("kappa", 1.0) else ("T", ("kappa", 1.0), None, None), kval=kval,
                    clip=clipk, nofac=nofac, final=cur, clip_choice=f"{best[1][0]}={best[1][1]}", lam=cur[2] if cur[0] == "T" else nofac[2],
                    fk=cur[3])

    def arm(self, key, name):
        if key not in self.fc:
            e = self.code(key[0])[0]; Yh = self.yh(key); ev = full_eval(self.C, e, Yh); del Yh
            code = float(np.sum(e.bits)); side = float(FB if key[3] is not None else 0)
            self.fc[key] = mk_arm(name, self.B, ev, code + side, code, side, gf_joint(self.C.d, key),
                                  cfg=f"base={self.base},clip={key[1][0]}={key[1][1]},ridge={key[2]},factor={key[3]}")
        a = dict(self.fc[key]); a["name"] = name; return a

    def arms(self, sel, prefix="joint"):
        p = "joint+" if prefix == "joint" else f"{prefix}+"
        return {f"{prefix} (kappa=1)": self.arm(sel["k1"], f"{prefix} (kappa=1)"),
                f"{prefix} (kappa on Q_val)": self.arm(sel["kval"], f"{prefix} (kappa on Q_val)"),
                p: self.arm(sel["final"], p)}

    def encode_time(self, key):
        """Wall time to encode all items from scratch with the chosen configuration (AA18)."""
        c, clip, lam, fk = key; e, _, Ys = self.code(c); C = self.C; t = time.time()
        Yf = yfull(e, C.X); Yh = qz(Yf, e.bits, clip_sc(e, Ys, clip, C.alphas)); del Yf
        if lam is not None: Yh *= self.gains(c, clip)[lam]
        if fk is not None:
            ip, n2, y2 = item_stats(e, C.X, Yh); Yh *= factor_q(ip, n2, y2, fk, FB)[:, None]
        del Yh; return time.time() - t

    def free(self):
        self.codes.clear(); self.g.clear()


def gf_joint(d, key=None):
    """Global floats of joint+: data map and query map (d x d each, non-orthogonal), mean, clip scales, gains, factor grid."""
    g = 2 * d * d + 2 * d
    if key is not None and key[2] is not None: g += d
    if key is not None and key[3] is not None: g += 2
    return g


# ============================================================== baselines (each returns arms with full evaluation)
def _ok(C, g, est, B, name):
    if g is not None and not g.ok(est):
        skip_row(C, B, name, f"runtime guard: elapsed {g.el() / 3600:.2f} h + est {est / 3600:.2f} h > {HARD_H} h"); return False
    return True


def avq_arms(C, B, nbytes, Ts, ntrain, nbits=8, g=None, name=None):
    """AVQ-PQ (ScaNN loss, uncentred raw coordinates), nbytes * 8 / nbits sub-spaces of 2^nbits centroids, codebooks
    trained on a random sample of ntrain items, ALL items encoded in chunks. One arm per T (eta = eta_of(T, d))."""
    name = name or ("avq_pq" if nbits == 8 else "avq16"); nsub, dp, ds = layout(C.d, nbytes, nbits); K = 2 ** nbits
    R = np.sort(np.random.default_rng(C.seed + 3).choice(C.n, min(ntrain, C.n), replace=False)); out = []
    pos = spread_pos(C.d, nsub, dp); P = np.zeros((C.d, dp)); P[np.arange(C.d), pos] = 1.0; lm = LinMap(P, np.zeros(C.d))
    for T_ in Ts:
        if not _ok(C, g, c_avq(C.n, nsub, K, ntrain, dp), B, f"{name}_T{T_}"): continue
        t = time.time(); a = AVQPQ(nsub, nbits, eta=eta_of(T_, C.d), iters=6, seed=C.seed).fit(spad(C.X[R], pos, dp)); tf = time.time() - t
        t = time.time(); Yh = np.empty((C.n, dp), F32)
        for s, e in chunks(C.n): Yh[s:e] = a.decode(a.encode(spad(C.X[s:e], pos, dp)))
        te = time.time() - t; ev = full_eval(C, lm, Yh); del Yh, a
        out.append(mk_arm(name, B, ev, nsub * nbits, nsub * nbits, 0, K * dp, cfg=f"T={T_},nsub={nsub},ds={ds},K={K}",
                          avq_T=T_, nsub=nsub, ds=ds, ntrain=int(len(R)), train_s=round(tf, 1), encode_s=round(te, 1)))
    return out


def opq_arm(C, B, nbytes, ntrain, outer, g=None):
    nsub, dp, ds = layout(C.d, nbytes)
    if not _ok(C, g, c_opq(C.n, nsub, ds, ntrain, outer, dp), B, "opq"): return None
    R = np.sort(np.random.default_rng(C.seed + 4).choice(C.n, min(ntrain, C.n), replace=False)); mu = C.mu.astype(F32)
    t = time.time(); o = OPQ(nsub, 8, outer=outer, inner=4, seed=C.seed).fit(padc(C.X[R] - mu, dp)); tf = time.time() - t
    t = time.time(); Yh = np.empty((C.n, dp), F32)
    for s, e in chunks(C.n): Yh[s:e] = o.decode(o.encode_rot(padc(C.X[s:e] - mu, dp) @ o.R))
    te = time.time() - t; ev = full_eval(C, LinMap(o.R[:C.d], mu), Yh); del Yh
    return mk_arm("opq", B, ev, 8 * nsub, 8 * nsub, 0, dp * dp + 256 * dp + C.d, cfg=f"nsub={nsub},ds={ds},outer={outer}",
                  nsub=nsub, ds=ds, ntrain=int(len(R)), outer=outer, train_s=round(tf, 1), encode_s=round(te, 1))


def pq16_arms(C, B, nbytes, ntrain, g=None):
    """PQ with 16 centroids per sub-space (fast-scan layout, 2 nbytes sub-spaces): faiss-style raw (uncentred) and
    random rotation (centred); both returned, the family's choice is made on Q_val by the caller."""
    nsub, dp, ds = layout(C.d, nbytes, 4); out = []
    if not _ok(C, g, c_pq16(C.n, nsub, ntrain, dp), B, "pq16"): return out
    R = np.sort(np.random.default_rng(C.seed + 5).choice(C.n, min(ntrain, C.n), replace=False))
    for kind in ("raw", "rand"):
        if kind == "raw":                                       # permutation: real coordinates spread over all sub-spaces
            pos = spread_pos(C.d, nsub, dp); rest = np.setdiff1d(np.arange(dp), pos); Pm = np.zeros((dp, dp))
            Pm[pos, np.arange(C.d)] = 1.0; Pm[rest, np.arange(C.d, dp)] = 1.0; bs = Basis(Pm, None, C.d, 0, "raw")
        else: bs = Basis(random_orthogonal(dp, np.random.default_rng(C.seed + 17)), C.mu, C.d, dp * dp + C.d, "rand")
        t = time.time(); q = PQ(nsub, 4, seed=C.seed).fit(bs.transform(C.X[R])); tf = time.time() - t
        t = time.time(); Yh = np.empty((C.n, dp), F32)
        for s, e in chunks(C.n): Yh[s:e] = q.decode(q.encode(bs.transform(C.X[s:e])))
        te = time.time() - t; ev = full_eval(C, bs, Yh); del Yh
        out.append(mk_arm("pq16", B, ev, 4 * nsub, 4 * nsub, 0, bs.gf + 16 * dp, cfg=f"basis={kind},nsub={nsub},ds={ds}",
                          basis=kind, nsub=nsub, ds=ds, ntrain=int(len(R)), train_s=round(tf, 1), encode_s=round(te, 1)))
    return out


def pad8(bits):
    return int(8 * -(-int(bits) // 8)) - int(bits)


def rabitq_arm(C, B):
    """RaBitQ (B = 1) / extended RaBitQ (B >= 2) on the centred, randomly rotated data; one stored float per item (the
    unbiased estimator's scalar), counted in bits_total (the paper stores a second float for its error bound)."""
    bs = Basis(random_orthogonal(C.d, np.random.default_rng(C.seed + 31)), C.mu, C.d, C.d * C.d + C.d, "rand")
    Yh = np.empty((C.n, C.d), F32); cs = np.empty(C.n); ch = int(max(2048, min(65536, 2e7 // C.d))); t = time.time()
    for s in range(0, C.n, ch): Yh[s:s + ch], cs[s:s + ch] = rabitq_decode(bs.transform(C.X[s:s + ch]), int(B))
    te = time.time() - t; ev = full_eval(C, bs, Yh); del Yh
    pb = pad8(B * C.d)
    return mk_arm("rabitq" if B == 1 else "ext_rabitq", B, ev, B * C.d + pb + 32, B * C.d, 32 + pb, bs.gf, cfg="rot=rand,floats=1",
                  mean_cos=float(cs.mean()), encode_s=round(te, 1), pad_bits=pb)


def lvq_arm(C, B, rot):
    """LVQ: centred (optionally randomly rotated) vectors, per-vector [min, max] grid, 2 stored floats per item."""
    A = random_orthogonal(C.d, np.random.default_rng(C.seed + 41)) if rot else np.eye(C.d)
    bs = Basis(A, C.mu, C.d, C.d + (C.d * C.d if rot else 0), "rand" if rot else "raw"); Yh = np.empty((C.n, C.d), F32); t = time.time()
    for s, e in chunks(C.n): Yh[s:e] = lvq_decode(bs.transform(C.X[s:e]), int(B))
    te = time.time() - t; ev = full_eval(C, bs, Yh); del Yh
    pb = pad8(B * C.d)
    return mk_arm("lvq", B, ev, B * C.d + pb + 64, B * C.d, 64 + pb, bs.gf, cfg=f"rot={int(rot)}", rot=int(rot), encode_s=round(te, 1), pad_bits=pb)


def sq_arm(C, B, rs):
    """faiss ScalarQuantizer (per-dimension range, no centring / rotation, faiss codec rounding); range = min/max or the
    p / 1-p quantiles of a 100k sample."""
    if rs == "minmax": vmin = np.min(C.X, 0).astype(F64); vmax = np.max(C.X, 0).astype(F64)
    else:
        p = float(rs[1:]); Xs = C.X[rsample(C, 100_000, seed=C.seed + 6)]; vmin, vmax = np.quantile(Xs, [p, 1 - p], axis=0)
    vdiff = np.maximum(vmax - vmin, 1e-30).astype(F32); vmin = vmin.astype(F32); L = 2 ** int(B) - 1
    bs = Basis(np.eye(C.d), None, C.d, 2 * C.d, "raw"); Yh = np.empty((C.n, C.d), F32)
    for s, e in chunks(C.n):
        z = np.clip((C.X[s:e] - vmin) / vdiff, 0, 1); Yh[s:e] = vmin + (np.floor(z * L) + 0.5) / L * vdiff
    ev = full_eval(C, bs, Yh); del Yh
    pb = pad8(B * C.d)
    return mk_arm("sq", B, ev, B * C.d + pb, B * C.d, pb, 2 * C.d, cfg=f"range={rs}", range_stat=rs, pad_bits=pb)


def aniso_arms(C, jp, sel, B, Ts, ntrain, g=None):
    """V11-style joint code with anisotropic (ScaNN-loss) per-coordinate levels: the T-bit joint code of jp, levels
    initialised at the Q_val-chosen Gaussian kappa, trained on ntrain items, all items encoded. One arm per T."""
    e, Yf, _ = jp.code("T"); kap = sel["kval"][1][1]; sc = np.asarray(e.scale, F64) * kap; out = []
    idx = rsample(C, ntrain, seed=C.seed + 21)
    for T_ in Ts:
        if not _ok(C, g, 4 * c_eval(C.n, C.d), B, f"joint aniso levels T{T_}"): continue
        t = time.time(); q = AnisoSQ(e.bits, sc, float(eta_of(T_, C.d))).fit(Yf[idx]); tf = time.time() - t
        t = time.time(); Yh = q.decode(q.encode(Yf)); te = time.time() - t; ev = full_eval(C, e, Yh); del Yh
        code = float(np.sum(e.bits))
        out.append(mk_arm("joint aniso levels", B, ev, code, code, 0, 2 * C.d * C.d + C.d + q.nlevels(), cfg=f"T={T_},kappa_init={kap}",
                          aniso_T=T_, ntrain=int(len(idx)), train_s=round(tf, 1), encode_s=round(te, 1)))
    return out


# ============================================================== the main table (AA01 and its views)
BASE_FAMS = ("avq_pq", "opq")


def main_table(C, g, Bs, fams=BASE_FAMS, label="AA01", rows=True, timing=False, extra_s=0.0, rung=None, drop=None, aniso=False):
    """joint+ (and its references) and the baselines `fams` at each B, all at T = 8 floor(B d / 8) bits per item.
    Returns {B: dict(T, arms={name: arm}, jp=JP, sel=selection, base=[baseline arms chosen on Q_val per family])}."""
    Bs = sorted(Bs)
    if rung is None: rung, drop, _ = plan_main(C, Bs, tuple(fams) + (("aniso",) if aniso else ()), label, extra_s)
    Tani = None
    tm, nt, outer, ntq = rung; cal = calib_top(C); out = {}; Tsel = None
    for i, B in enumerate(Bs):
        nb = nbytes_of(C, B); T = 8 * nb; arms = {}; fbest = {}
        if not _ok(C, g, c_jp(C.n, C.d), B, "joint+"): continue
        t = time.time(); jp = JP(C, T, cal, B=B); sel = jp.select(); tsel = time.time() - t
        arms.update(jp.arms(sel))
        if timing: arms["joint+"]["info"].update(select_s=round(tsel, 3), n_val_evals=jp.nval, build_s=round(jp.t_build, 3),
                                                encode_s=round(jp.encode_time(sel["final"]), 3))
        for f in fams:
            if (B, f) in drop:
                skip_row(C, B, f, "budget: dropped by plan (see summary=budget)"); continue
            if f in ("avq_pq", "avq16"):
                Ts = AVQ_TS if (tm == "all" or (tm == "b1" and (i == 0 or Tsel is None))) else ((Tsel,) if Tsel is not None else (0.2,))
                ta = avq_arms(C, B, nb, Ts, nt, nbits=8 if f == "avq_pq" else 4, g=g)
                if rows:
                    for a in ta: put(C, a, stage="avq_T", avq_T_tuned=int(len(Ts) > 1))
                fbest[f] = best_of(ta)
                if f == "avq_pq" and fbest[f] is not None and len(Ts) > 1: Tsel = fbest[f]["info"]["avq_T"]
                if fbest[f] is not None: fbest[f]["info"]["avq_T_tuned"] = int(len(Ts) > 1); fbest[f]["info"]["avq_T_on_edge"] = int(
                    len(Ts) > 1 and fbest[f]["info"]["avq_T"] in (AVQ_TS[0], AVQ_TS[-1]))
            elif f == "opq": fbest[f] = opq_arm(C, B, nb, ntq, outer, g=g)
            elif f == "pq16":
                ta = pq16_arms(C, B, nb, nt, g=g)
                if rows:
                    for a in ta: put(C, a, stage="pq16_basis")
                fbest[f] = best_of(ta)
        if aniso and (B, "aniso") in drop: skip_row(C, B, "joint aniso levels", "budget: dropped by plan (see summary=budget)")
        elif aniso:
            Ts = AVQ_TS if (tm == "all" or (tm == "b1" and Tani is None)) else ((Tani,) if Tani is not None else (0.2,))
            ta = aniso_arms(C, jp, sel, B, Ts, nt, g=g)
            if rows:
                for a in ta: put(C, a, stage="aniso_T", aniso_T_tuned=int(len(Ts) > 1))
            ab = best_of(ta)
            if ab is not None:
                arms["joint aniso levels"] = ab
                if len(Ts) > 1: Tani = ab["info"]["aniso_T"]
        for f, a in fbest.items():
            if a is not None: arms[f] = a
        base = [a for f, a in fbest.items() if a is not None]
        out[B] = dict(T=T, nbytes=nb, arms=arms, jp=jp, sel=sel, base=base)
        if rows:
            for k, a in arms.items():
                put(C, a, table=label, sel_choice=f"clip={sel['clip_choice']},ridge={sel['lam']},factor={sel['fk']}" if k == "joint+" else None)
            pairs = [("joint+ - joint(kappa_val)", tri(arms["joint+"]), tri(arms["joint (kappa on Q_val)"]))]
            if base:
                bb = best_of(base)
                pairs += [(f"joint+ - {bb['name']} (best baseline on Q_val)", tri(arms["joint+"]), tri(bb)),
                          (f"joint(kappa_val) - {bb['name']} (best baseline on Q_val)", tri(arms["joint (kappa on Q_val)"]), tri(bb))]
                pairs += [(f"joint+ - {a['name']}", tri(arms["joint+"]), tri(a)) for a in base if a is not bb]
                if "joint aniso levels" in arms:
                    pairs += [(f"joint aniso levels - {bb['name']} (best baseline on Q_val)", tri(arms["joint aniso levels"]), tri(bb))]
            if "joint aniso levels" in arms:
                pairs += [("joint aniso levels - joint+", tri(arms["joint aniso levels"]), tri(arms["joint+"]))]
            contrast_rows(C, B, pairs, np.random.default_rng(C.seed))
        jp.free()
    return out


def baseline_best(res_B):
    return best_of(res_B["base"]) if res_B["base"] else None


# ============================================================== AA01-AA02
@D("AA01", "main table: joint+ vs {AVQ-PQ, OPQ} at B in {1,1.5,2,3,4}, equal bits_total, no AVQ cost cap (sample-trained, chunk-encoded), AVQ T on Q_val within budget")
def aa01(C):
    main_table(C, Guard(), MAIN_B, BASE_FAMS, "AA01", aniso=True)


@D("AA02", "AA01 + PQ / AVQ with 16 centroids per sub-space (fast-scan layout: 2x sub-spaces, same bytes) as extra baselines")
def aa02(C):
    main_table(C, Guard(), MAIN_B, ("pq16", "avq16", "avq_pq", "opq"), "AA02")


# ============================================================== AA03-AA06
def matched_jp(C, B, T, cal, g, label):
    """joint+ rebuilt at exactly T bits per item (the baseline's bits_total)."""
    if not _ok(C, g, c_jp(C.n, C.d), B, f"joint+@{label}"): return None
    jp = JP(C, T, cal, B=B); a = jp.arm(jp.select()["final"], "joint+"); jp.free(); a["info"]["matched_to"] = label; return a


@D("AA03", "RaBitQ (1 bit) and extended RaBitQ (2-4 bits per dim), one stored float per item counted, vs joint+ at exactly the same bits_total")
def aa03(C):
    g = Guard(); cal = calib_top(C); rng = np.random.default_rng(C.seed)
    C.row(summary="budget", direction="AA03", est_hours=round(sum(c_jp(C.n, C.d) + 3 * c_eval(C.n, C.d) for _ in range(4)) / 3600, 2),
          budget_hours=BUDGET_H, reduced=0)
    for B in (1, 2, 3, 4):
        r = rabitq_arm(C, B); put(C, r)
        j = matched_jp(C, B, r["bits"], cal, g, r["name"])
        if j is None: continue
        put(C, j); contrast_rows(C, B, [(f"joint+ - {r['name']} (equal bits incl. 1 float)", tri(j), tri(r))], rng)


@D("AA04", "LVQ (per-vector min / step, 2 floats counted; plain / rotated on Q_val) and faiss SQ (per-dim range on Q_val) vs joint+ at the same bits_total")
def aa04(C):
    g = Guard(); cal = calib_top(C); rng = np.random.default_rng(C.seed)
    C.row(summary="budget", direction="AA04", est_hours=round(sum(2 * c_jp(C.n, C.d) + 5 * c_eval(C.n, C.d) for _ in range(4)) / 3600, 2),
          budget_hours=BUDGET_H, reduced=0)
    for B in (1, 2, 3, 4):
        lv = [lvq_arm(C, B, False), lvq_arm(C, B, True)]; sq = [sq_arm(C, B, rs) for rs in ("minmax", "q0.001", "q0.01")]
        for a in lv + sq: put(C, a, stage="variant")
        for fam, arms in (("lvq", lv), ("sq", sq)):
            b = best_of(arms); put(C, b, summary="val_choice", family=fam)
            j = matched_jp(C, B, b["bits"], cal, g, fam)
            if j is None: continue
            put(C, j); contrast_rows(C, B, [(f"joint+ - {fam} (val-best variant, equal bits)", tri(j), tri(b))], rng)


def reduced_arm(C, B, T, Tm, label, cand_b, kaps, Sq=None):
    """Projection rows Tm (orthogonal d x d; the first r rows span the kept subspace) + uniform b bits on the first r
    coordinates (r = T // b; T - r b leftover bits as 1-bit coordinates next), per-coordinate Gaussian clip x kappa.
    b and kappa chosen on Q_val. Exactly T bits."""
    rng = np.random.default_rng(C.seed); best = None; tried = []
    for b in cand_b:
        r = min(C.d, T // b); rem = T - r * b
        if r * b + rem > C.d * 8 or (rem and r + rem > C.d): continue
        bits = np.zeros(C.d, np.int64); bits[:r] = b; bits[r:r + rem] += 1
        if int(bits.sum()) != T: continue
        e = Encoder(Tm, bits, C.mu, Tm @ C.Sx @ Tm.T, C.alphas, block_rotate=True, rng=rng); Yf = yfull(e, C.X); base = np.asarray(e.scale)
        for k in kaps:
            rv = val_hits(C, e.qmap, e.muf, qz(Yf, e.bits, base * k)); tried.append((b, k))
            if best is None or rv.mean() > best[0].mean() + 1e-12: best = (rv, b, k, e)
        del Yf
    if best is None: return None
    rv, b, k, e = best; ev = full_eval(C, e, qz(yfull(e, C.X), e.bits, np.asarray(e.scale) * k))
    return mk_arm(label, B, ev, T, T, 0, 2 * C.d * C.d + 2 * C.d, cfg=f"b={b},r={min(C.d, T // b)},kappa={k}", b_keep=b,
                  r_keep=int(min(C.d, T // b)), kappa=k, n_cands=len(tried))


@D("AA05", "LeanVec-OOD-like (projection learned from Sq, Sx, then uniform SQ) vs PCA projection + uniform SQ vs joint uniform bits vs joint+, equal bits: query-awareness vs dimension reduction")
def aa05(C):
    g = Guard(); cal = calib_top(C); rng = np.random.default_rng(C.seed); kaps = (1.0, 1.5, 2.0, 3.0); cb = (1, 2, 4, 8)
    C.row(summary="budget", direction="AA05", est_hours=round(2 * (2 * c_jp(C.n, C.d) + 2 * 17 * c_eval(C.n, C.d) / 3) / 3600, 2),
          budget_hours=BUDGET_H, reduced=0)
    _, Upca = eig_desc(C.Sx)
    for B in SIDE_B:
        T = 8 * nbytes_of(C, B); arms = {}
        if not _ok(C, g, 2 * c_jp(C.n, C.d), B, "AA05"): continue
        jp = JP(C, T, cal, B=B); arms["joint+"] = jp.arm(jp.select()["final"], "joint+"); jp.free()
        ju = JP(C, T, cal, base="joint_uniform", gain=False, factor=False, B=B)
        arms["joint basis, uniform bits"] = ju.arm(ju.select()["kval"], "joint basis, uniform bits"); ju.free()
        lv = {}
        for b in cb:
            r = min(C.d, T // b)
            if r not in lv: t = time.time(); lv[r] = leanvec_ood_projection(C.Sx, C.Sq, r)[0]; log("AA05 leanvec r", r, f"{time.time() - t:.0f}s")
        best = None
        for b in cb:                                            # each b has its own projection rank r = T // b
            r = min(C.d, T // b); a = reduced_arm(C, B, T, lv[r], "leanvec_ood_like+SQ", (b,), kaps)
            if a is not None and (best is None or sv(a) > sv(best) + 1e-12): best = a
        arms["leanvec_ood_like+SQ"] = best
        arms["pca+SQ"] = reduced_arm(C, B, T, Upca, "pca+SQ", cb, kaps)
        for k, a in arms.items():
            if a is None: skip_row(C, B, k, "no feasible (b, r) at this T")
            else: put(C, a)
        pairs = [(f"joint+ - {k}", tri(arms["joint+"]), tri(a)) for k, a in arms.items() if k != "joint+" and a is not None]
        if arms["leanvec_ood_like+SQ"] is not None and arms["pca+SQ"] is not None:
            pairs.append(("leanvec_ood_like+SQ - pca+SQ (query-awareness under reduction)", tri(arms["leanvec_ood_like+SQ"]), tri(arms["pca+SQ"])))
        if arms["leanvec_ood_like+SQ"] is not None:
            pairs.append(("joint basis, uniform bits - leanvec_ood_like+SQ (no reduction vs reduction)", tri(arms["joint basis, uniform bits"]), tri(arms["leanvec_ood_like+SQ"])))
        contrast_rows(C, B, pairs, rng)


@D("AA06", "AVQ-PQ codebooks trained on ALL items (or the largest affordable sample) vs the 25k sample (T fixed at its Q_val choice): cost of sampling")
def aa06(C):
    g = Guard(); rng = np.random.default_rng(C.seed); plan = []; left = BUDGET_H * 3600.0
    for B in SIDE_B:
        nb = nbytes_of(C, B); nsub, dp, _ = layout(C.d, nb); left -= len(AVQ_TS) * c_avq(C.n, nsub, 256, AVQ_NTRAIN, dp)
    for B in SIDE_B:                                           # largest affordable training size per B (smaller B first)
        nb = nbytes_of(C, B); nsub, dp, _ = layout(C.d, nb); sizes = [s for s in (C.n, 300_000, 100_000) if s <= C.n and s > AVQ_NTRAIN]
        ch = None
        for s in sizes:
            c = c_avq(C.n, nsub, 256, s, dp)
            if c <= left: ch = s; left -= c; break
        plan.append((B, ch))
    C.row(summary="budget", direction="AA06", plan=str(plan), full_items=str([int(s == C.n) if s else 0 for _, s in plan]),
          budget_hours=BUDGET_H, reduced=int(any(s != C.n for _, s in plan)))
    for B, ntr in plan:
        nb = nbytes_of(C, B); ta = avq_arms(C, B, nb, AVQ_TS, AVQ_NTRAIN, g=g)
        for a in ta: put(C, a, stage="sample25k_T")
        if not ta: continue
        b25 = best_of(ta); put(C, b25, summary="sample25k_val_choice")
        if ntr is None:
            skip_row(C, B, "avq_pq_large_train", "budget: no training size > 25k fits"); continue
        tb = avq_arms(C, B, nb, (b25["info"]["avq_T"],), ntr, g=g)
        if not tb: continue
        big = tb[0]; big["name"] = "avq_pq_large_train"; put(C, big, full_train=int(ntr >= C.n))
        contrast_rows(C, B, [(f"avq trained on {ntr} - avq trained on {AVQ_NTRAIN}", tri(big), tri(b25))], rng)


# ============================================================== AA07-AA09: views of the main table, byte curve
def rerank_hits(C, I, L):
    """Per-test-query recall@10 after exact rerank of the first L candidates (top-10 of the reranked list; Q19: the
    list is truncated to 10 only AFTER the rerank)."""
    It = I[C.nv:, :L].astype(np.int64); from qvs.sa import gather_scores
    ex = gather_scores(C.Qt, C.X, It); rr = np.take_along_axis(It, np.argsort(-ex, 1, kind="stable"), 1)
    return recall_rows(rr[:, :10], C.gt, 10) / 10.0


@D("AA07", "main table after exact rerank: recall@10 after reranking the top-L (L = 20, 50, 100, 200) for every AA01 method (B = 1, 2)")
def aa07(C):
    res = main_table(C, Guard(), SIDE_B, BASE_FAMS, "AA07"); rng = np.random.default_rng(C.seed)
    for B, R in res.items():
        bb = baseline_best(R); per = {}
        for k, a in R["arms"].items():
            for L in (20, 50, 100, 200):
                h = rerank_hits(C, a["I"], L); per[(k, L)] = h; assert np.isfinite(h).all() and 0 <= h.mean() <= 1
                C.row(B=B, arm=k, view="rerank", L_rerank=L, bits_total=a["bits"], r10_rerank=float(h.mean()), r10=a["m"]["r10"],
                      r10_val=a["m"]["r10_val"])
        if bb is None: continue
        pairs = []
        for L in (20, 50, 100, 200):
            ja = R["arms"]["joint+"]
            pairs.append((f"rerank@{L}: joint+ - {bb['name']} (best baseline on Q_val)",
                          ({"r10": float(per[("joint+", L)].mean())}, per[("joint+", L)], ja["bits"]),
                          ({"r10": float(per[(bb['name'], L)].mean())}, per[(bb['name'], L)], bb["bits"])))
        contrast_rows(C, B, pairs, rng)


def ndcg10(C, I):
    """Per-test-query nDCG@10 with binary relevance = membership in the exact top-10."""
    It = I[C.nv:, :10]; disc = 1.0 / np.log2(np.arange(2, 12)); G = C.gt[:, :10]
    rel = np.array([np.isin(a, b) for a, b in zip(It, G)], F64)
    return (rel * disc).sum(1) / disc.sum()


@D("AA08", "recall@1, @10, @100 and nDCG@10 for every AA01 method (B = 1, 2): does the conclusion depend on the metric?")
def aa08(C):
    res = main_table(C, Guard(), SIDE_B, BASE_FAMS, "AA08"); rng = np.random.default_rng(C.seed)
    for B, R in res.items():
        per = {}
        for k, a in R["arms"].items():
            It = a["I"][C.nv:].astype(np.int64)
            per[k] = dict(r1=(It[:, 0] == C.gt[:, 0]).astype(F64), r10=a["rt"], r100=recall_rows(It, C.gt, 100) / 100.0, ndcg10=ndcg10(C, a["I"]))
            vals = {mn: float(v.mean()) for mn, v in per[k].items()}; assert np.isfinite(list(vals.values())).all()
            C.row(B=B, arm=k, view="metrics", bits_total=a["bits"], r10_val=a["m"]["r10_val"], **vals)
        bb = baseline_best(R)
        if bb is None: continue
        ja = R["arms"]["joint+"]
        contrast_rows(C, B, [(f"{mn}: joint+ - {bb['name']} (best baseline on Q_val)", ({"r10": float(per["joint+"][mn].mean())}, per["joint+"][mn], ja["bits"]),
                              ({"r10": float(per[bb["name"]][mn].mean())}, per[bb["name"]][mn], bb["bits"])) for mn in ("r1", "r10", "r100", "ndcg10")], rng)


@D("AA09", "recall@10 vs bytes (B = 0.5 .. 8) for joint+ and the best baseline family (chosen on Q_val at B = 1): crossing point")
def aa09(C):
    g = Guard(); rng = np.random.default_rng(C.seed); cal = calib_top(C)
    Bs = sorted(B for B in CURVE_B if 8 * nbytes_of(C, B) <= 8 * C.d)
    r1 = main_table(C, g, (1.0,), BASE_FAMS, "AA09@B1", rows=True)
    fam = baseline_best(r1[1.0])["name"] if 1.0 in r1 and r1[1.0]["base"] else "opq"
    Tsel = r1[1.0]["arms"]["avq_pq"]["info"]["avq_T"] if 1.0 in r1 and "avq_pq" in r1[1.0]["arms"] else 0.2
    rest = [B for B in Bs if B != 1.0]
    rung, drop, _ = plan_main(C, rest, (fam,), "AA09_curve", extra_s=g.el(), one_T=True)   # T fixed at its B = 1 choice
    pts = {1.0: (r1[1.0]["arms"]["joint+"], r1[1.0]["arms"].get(fam))} if 1.0 in r1 else {}
    for B in rest:
        nb = nbytes_of(C, B); T = 8 * nb
        if not _ok(C, g, c_jp(C.n, C.d), B, "joint+"): continue
        jp = JP(C, T, cal, B=B); ja = jp.arm(jp.select()["final"], "joint+"); jp.free(); put(C, ja, curve=1)
        ba = None
        if (B, fam) in drop: skip_row(C, B, fam, "budget: dropped by plan (see summary=budget)")
        elif fam == "avq_pq":
            ta = avq_arms(C, B, nb, (Tsel,), rung[1], g=g); ba = ta[0] if ta else None
        else: ba = opq_arm(C, B, nb, rung[3], rung[2], g=g)
        if ba is not None: put(C, ba, curve=1)
        pts[B] = (ja, ba)
    xs, dl = [], []
    for B in sorted(pts):
        ja, ba = pts[B]
        if ba is None: continue
        contrast_rows(C, B, [(f"curve: joint+ - {fam}", tri(ja), tri(ba))], rng)
        xs.append(B); dl.append(ja["m"]["r10"] - ba["m"]["r10"])
    cross = []
    for i in range(1, len(xs)):
        if np.sign(dl[i]) != np.sign(dl[i - 1]) and dl[i] != dl[i - 1]:
            l0, l1 = np.log2(xs[i - 1]), np.log2(xs[i]); f = dl[i - 1] / (dl[i - 1] - dl[i])
            cross.append(round(float(2 ** (l0 + f * (l1 - l0))), 3))
    C.row(summary="crossing", baseline_family=fam, B_points=str(xs), delta_r10=str([round(v, 4) for v in dl]), crossings_B=str(cross),
          n_cross=len(cross), joint_plus_ahead_at_all=int(len(dl) > 0 and min(dl) > 0))


# ============================================================== AA10-AA11: ablations at equal bytes
ABL = (("joint+ (full)", dict()), ("basis joint -> pca", dict(base="pca")), ("basis joint -> iso (random rotation)", dict(base="iso")),
       ("water-filling -> uniform bits", dict(base="joint_uniform")), ("clip on Q_val -> Gaussian (kappa=1)", dict(clip=False)),
       ("no gain", dict(gain=False)), ("no factor", dict(factor=False)))


@D("AA10", "leave-one-out ablation of joint+ at equal bytes (basis -> pca / iso, water-filling -> uniform, val clip -> Gaussian, no gain, no factor); remaining knobs re-chosen on Q_val")
def aa10(C):
    g = Guard(); cal = calib_top(C); rng = np.random.default_rng(C.seed)
    C.row(summary="budget", direction="AA10", est_hours=round(len(SIDE_B) * len(ABL) * c_jp(C.n, C.d) / 3600, 2), budget_hours=BUDGET_H, reduced=0)
    for B in SIDE_B:
        T = 8 * nbytes_of(C, B); arms = {}
        for name, kw in ABL:
            if not _ok(C, g, c_jp(C.n, C.d), B, name): continue
            jp = JP(C, T, cal, B=B, **kw); sel = jp.select(); a = jp.arm(sel["final"], name); jp.free()
            put(C, a, ablation=name, sel_choice=f"clip={sel['clip_choice']},ridge={sel['lam']},factor={sel['fk']}"); arms[name] = a
        if "joint+ (full)" in arms:
            contrast_rows(C, B, [(f"full - [{k}]", tri(arms["joint+ (full)"]), tri(a)) for k, a in arms.items() if k != "joint+ (full)"], rng)


@D("AA11", "cumulative ablation at equal bytes: iso -> +joint basis/water-filling -> +clip (Q_val) -> +gain -> +factor, paired CI per step")
def aa11(C):
    g = Guard(); cal = calib_top(C); rng = np.random.default_rng(C.seed)
    C.row(summary="budget", direction="AA11", est_hours=round(len(SIDE_B) * 2 * c_jp(C.n, C.d) / 3600, 2), budget_hours=BUDGET_H, reduced=0)
    for B in SIDE_B:
        T = 8 * nbytes_of(C, B)
        if not _ok(C, g, 2 * c_jp(C.n, C.d), B, "AA11"): continue
        iso = JP(C, T, cal, base="iso", clip=False, gain=False, factor=False, B=B); s0 = iso.select()
        steps = [("iso (random rotation, uniform bits, kappa=1)", iso.arm(s0["final"], "step0 iso"))]; iso.free()
        jp = JP(C, T, cal, B=B); sel = jp.select()
        steps += [("+ joint basis & water-filling (kappa=1)", jp.arm(sel["k1"], "step1 +joint")),
                  ("+ clip (Q_val)", jp.arm(sel["clip"], "step2 +clip")),
                  ("+ gain (Q_val)", jp.arm(sel["nofac"], "step3 +gain")),
                  ("+ factor (Q_val, memory-equal)", jp.arm(sel["final"], "step4 +factor"))]
        jp.free()
        chosen = dict(clip=sel["clip_choice"], gain=str(sel["nofac"][2]), factor=str(sel["fk"]))
        for i, (nm, a) in enumerate(steps): put(C, a, step=i, step_name=nm, component_chosen_on_val=str(chosen))
        contrast_rows(C, B, [(f"step{i}: {steps[i][0]} vs previous", tri(steps[i][1]), tri(steps[i - 1][1])) for i in range(1, len(steps))]
                      + [("step4 - step0 (total)", tri(steps[-1][1]), tri(steps[0][1]))], rng)


# ============================================================== AA12-AA14: sensitivity
@D("AA12", "query-log size (1k, 10k, 90k) for joint+ (Sq and calibration from the log) vs AVQ-PQ (query-free, T on Q_val), B = 1, 2")
def aa12(C):
    g = Guard(); rng = np.random.default_rng(C.seed); perm = np.random.default_rng(C.seed + 12).permutation(len(C.Qc))
    rung, drop, _ = plan_main(C, SIDE_B, ("avq_pq",), "AA12", jp_per_B=3.0); Tsel = None
    for i, B in enumerate(SIDE_B):
        nb = nbytes_of(C, B); T = 8 * nb; ja = {}
        for m in (1000, 10_000, 90_000):
            m = min(m, len(C.Qc)); Ql = np.ascontiguousarray(C.Qc[np.sort(perm[:m])])
            Sq = second_moment(Ql); nq = min(2000, m); Qcal = Ql[:nq]; I, V = topk(Qcal, C.X, 100)
            if not _ok(C, g, c_jp(C.n, C.d), B, f"joint+ log={m}"): continue
            jp = JP(C, T, (Qcal, I, V), Sq=Sq, B=B); a = jp.arm(jp.select()["final"], f"joint+ (log {m})"); jp.free()
            put(C, a, log_size=m); ja[m] = a
        if (B, "avq_pq") in drop: skip_row(C, B, "avq_pq", "budget: dropped by plan"); continue
        Ts = AVQ_TS if (rung[0] == "all" or (rung[0] == "b1" and Tsel is None)) else ((Tsel,) if Tsel is not None else (0.2,))
        ta = avq_arms(C, B, nb, Ts, rung[1], g=g)
        for a in ta: put(C, a, stage="avq_T", avq_T_tuned=int(len(Ts) > 1))
        av = best_of(ta)
        if av is None: continue
        if len(Ts) > 1: Tsel = av["info"]["avq_T"]
        put(C, av, summary="avq_val_choice")
        pairs = [(f"joint+ (log {m}) - avq_pq", tri(a), tri(av)) for m, a in ja.items()]
        big = max(ja) if ja else None
        pairs += [(f"joint+ (log {m}) - joint+ (log {big})", tri(a), tri(ja[big])) for m, a in ja.items() if m != big]
        contrast_rows(C, B, pairs, rng)


@D("AA13", "Q_val size used for every choice (100 / 300 / 1000; disjoint subsets): stability of the joint+ and AVQ-PQ choices and of the test recall")
def aa13(C):
    g = Guard(); cal = calib_top(C); nv = C.nv; perm = np.random.default_rng(C.seed + 13).permutation(nv)
    rung, drop, _ = plan_main(C, SIDE_B, ("avq_pq",), "AA13", jp_per_B=1.5, grid_all=True)
    for B in SIDE_B:
        nb = nbytes_of(C, B); T = 8 * nb
        if not _ok(C, g, 1.5 * c_jp(C.n, C.d), B, "joint+"): continue
        jp = JP(C, T, cal, B=B)
        ta = [] if (B, "avq_pq") in drop else avq_arms(C, B, nb, AVQ_TS if rung[0] != "fixed" else (0.2,), rung[1], g=g)
        ref = {}
        for size in (1000, 300, 100):
            size = min(size, nv); nsplit = max(1, nv // size); recs = []
            for j in range(nsplit):
                vs = np.sort(perm[j * size:(j + 1) * size]); assert len(vs) == size > 0
                sel = jp.select(vs); a = jp.arm(sel["final"], "joint+")
                ch = f"clip={sel['clip_choice']},ridge={sel['lam']},factor={sel['fk']}"
                av = best_of(ta, vs)
                if size == min(1000, nv): ref = dict(jp=ch, avq=av["info"]["avq_T"] if av else None)
                recs.append((a["m"]["r10"], av["m"]["r10"] if av else np.nan))
                C.row(B=B, val_size=size, split=j, joint_plus_choice=ch, joint_plus_r10=a["m"]["r10"], joint_plus_same_as_full=int(ch == ref.get("jp")),
                      avq_T_choice=av["info"]["avq_T"] if av else None, avq_r10=av["m"]["r10"] if av else None,
                      avq_same_as_full=int(av is not None and av["info"]["avq_T"] == ref.get("avq")), bits_total=float(T))
            r = np.array(recs, F64)
            C.row(summary="stability", B=B, val_size=size, n_splits=nsplit, joint_plus_r10_mean=float(r[:, 0].mean()),
                  joint_plus_r10_sd=float(r[:, 0].std()), joint_plus_r10_range=float(np.ptp(r[:, 0])),
                  avq_r10_mean=float(np.nanmean(r[:, 1])) if np.isfinite(r[:, 1]).any() else None,
                  avq_r10_sd=float(np.nanstd(r[:, 1])) if np.isfinite(r[:, 1]).any() else None, n_val_evals=jp.nval)
        jp.free()


@D("AA14", "item bootstrap (5 x 80% of the items, GT recomputed): spread of Delta(joint+ - best baseline on Q_val), B = 1, 2")
def aa14(C):
    g = Guard(); n8 = int(0.8 * C.n); reps = 5
    per_rep = lambda rung, fams: sum(c_jp(n8, C.d) + c_eval(n8, C.d) / 3 + sum(fam_cost(C, f, B, rung, True, n8) for f in fams) for B in SIDE_B)
    first = None; mode = None
    for ri, rung in enumerate(RUNGS[:4]):
        for m, fams_after in (("both", BASE_FAMS), ("best_only", ("avq_pq",))):
            e = per_rep(rung, BASE_FAMS) + (reps - 1) * per_rep(rung, fams_after)
            if e <= BUDGET_H * 3600: first, mode = rung, m; break
        if first: break
    if first is None:
        first, mode = RUNGS[3], "best_only"; e = per_rep(first, BASE_FAMS)
        reps = int(max(2, min(5, 1 + (BUDGET_H * 3600 - e) // max(per_rep(first, ("avq_pq",)), 1))))
    C.row(summary="budget", direction="AA14", rung=str(first), later_reps=mode, reps=reps, est_hours=round(e / 3600, 2), budget_hours=BUDGET_H,
          reduced=int(first != RUNGS[0] or mode != "both" or reps < 5))
    deltas = {B: [] for B in SIDE_B}; fam_keep = {}
    for rep in range(reps):
        idx = np.sort(np.random.default_rng(C.seed * 100 + rep).choice(C.n, n8, replace=False))
        S = subctx(C, C.X[idx], C.Qc, C.Qv, C.Qt); del idx
        for B in SIDE_B:
            fb = BASE_FAMS if rep == 0 or mode == "both" else (fam_keep.get(B, "avq_pq"),)
            res = main_table(S, g, (B,), fb, f"AA14_rep{rep}", rows=False, rung=first, drop=set())
            if B not in res or not res[B]["base"]: continue
            ja = res[B]["arms"]["joint+"]; bb = baseline_best(res[B])
            if rep == 0: fam_keep[B] = bb["name"]
            md, lo, hi = paired_ci(ja["rt"], bb["rt"], np.random.default_rng(C.seed + rep)); assert abs(ja["bits"] - bb["bits"]) < 1e-9
            deltas[B].append(ja["m"]["r10"] - bb["m"]["r10"])
            S.row(B=B, rep=rep, best_baseline=bb["name"], bits_total=ja["bits"], joint_plus_r10=ja["m"]["r10"], baseline_r10=bb["m"]["r10"],
                  delta=md, ci_lo=lo, ci_hi=hi, joint_plus_r10_val=ja["m"]["r10_val"], baseline_r10_val=bb["m"]["r10_val"])
        del S
    for B, dl in deltas.items():
        if not dl: continue
        dl = np.array(dl)
        C.row(summary="item_bootstrap", B=B, reps=len(dl), delta_mean=float(dl.mean()), delta_sd=float(dl.std(ddof=1)) if len(dl) > 1 else 0.0,
              delta_min=float(dl.min()), delta_max=float(dl.max()), n_sign_flips=int(min((dl > 0).sum(), (dl < 0).sum())))


# ============================================================== AA15-AA17
def auroc(score, label):
    """Mann-Whitney AUROC of score for label = 1 (None when one class is empty or the score is constant)."""
    label = np.asarray(label, bool); n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0 or np.ptp(score) == 0: return None
    r = rankdata(score); return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@D("AA15", "per-query analysis joint+ vs AVQ-PQ (B = 1, 2): share of test queries won / tied / lost, and features of the losers (|q|, energy of q in Sx, angle to the query mean)")
def aa15(C):
    g = Guard(); res = main_table(C, g, SIDE_B, ("avq_pq",), "AA15")
    Q = C.Qt.astype(F64); qn = np.linalg.norm(Q, axis=1); mq = C.Qc.mean(0).astype(F64)
    feats = dict(q_norm=qn, q_energy_in_Sx=np.sqrt(np.maximum(np.einsum("qi,ij,qj->q", Q, C.Sx, Q), 0.0)) / np.maximum(qn, 1e-30),
                 cos_q_meanq=(Q @ mq) / np.maximum(qn * np.linalg.norm(mq), 1e-30))
    for B, R in res.items():
        if "avq_pq" not in R["arms"]: continue
        ja, av = R["arms"]["joint+"], R["arms"]["avq_pq"]; dlt = ja["rt"] - av["rt"]; lose = dlt < 0; win = dlt > 0
        C.row(B=B, summary="win_tie_lose", bits_total=ja["bits"], frac_win=float(win.mean()), frac_tie=float((dlt == 0).mean()),
              frac_lose=float(lose.mean()), mean_delta=float(dlt.mean()), mean_delta_on_lost=float(dlt[lose].mean()) if lose.any() else 0.0)
        for fn, v in feats.items():
            assert np.isfinite(v).all(), fn
            rho = spearmanr(v, dlt)[0] if np.ptp(dlt) > 0 and np.ptp(v) > 0 else None
            au = auroc(v, lose)
            C.row(B=B, feature=fn, mean_lost=float(v[lose].mean()) if lose.any() else None, mean_won=float(v[win].mean()) if win.any() else None,
                  mean_tied=float(v[dlt == 0].mean()) if (dlt == 0).any() else None, auroc_lost_vs_rest=au, auroc_evaluable=int(au is not None),
                  spearman_feature_delta=float(rho) if rho is not None and np.isfinite(rho) else None)


def cvar(x, p=0.1):
    x = np.sort(np.asarray(x, F64)); k = max(1, int(np.ceil(p * len(x)))); return float(x[:k].mean())


@D("AA16", "worst-10% recall@10 (CVaR over test queries) for every AA01 method (B = 1, 2), paired bootstrap of the CVaR difference")
def aa16(C):
    res = main_table(C, Guard(), SIDE_B, BASE_FAMS, "AA16"); rng = np.random.default_rng(C.seed)
    for B, R in res.items():
        for k, a in R["arms"].items():
            C.row(B=B, arm=k, view="cvar", bits_total=a["bits"], cvar10=cvar(a["rt"]), cvar25=cvar(a["rt"], 0.25), r10=a["m"]["r10"],
                  frac_zero=float((a["rt"] == 0).mean()), r10_val=a["m"]["r10_val"])
        bb = baseline_best(R)
        if bb is None: continue
        ja = R["arms"]["joint+"]; assert abs(ja["bits"] - bb["bits"]) < 1e-9
        ii = rng.integers(0, len(ja["rt"]), (2000, len(ja["rt"])))
        bs = np.array([cvar(ja["rt"][j]) - cvar(bb["rt"][j]) for j in ii]); md = cvar(ja["rt"]) - cvar(bb["rt"])
        lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)); assert np.isfinite([md, lo, hi]).all()
        C.row(B=B, contrast=f"cvar10: joint+ - {bb['name']} (best baseline on Q_val)", bits_total_a=ja["bits"], bits_total_b=bb["bits"],
              mean_delta=md, ci_lo=lo, ci_hi=hi, significant=bool(lo > 0 or hi < 0), verdict="a>b" if lo > 0 else ("a<b" if hi < 0 else "tie"))


@D("AA17", "query-log-free joint+: Sq and gain calibration from items-as-queries (Sx) vs AVQ-PQ / OPQ and vs joint+ with the log, equal bytes (B = 1, 2)")
def aa17(C):
    g = Guard(); rng = np.random.default_rng(C.seed)
    res = main_table(C, g, SIDE_B, BASE_FAMS, "AA17", extra_s=len(SIDE_B) * c_jp(C.n, C.d))
    idx = rsample(C, 90_000, seed=C.seed + 17); Xq = np.ascontiguousarray(C.X[idx])
    Sxq = second_moment(Xq)                                     # uncentred, like Sq
    pc = np.random.default_rng(C.seed + 18).permutation(len(Xq))[:2000]; Qi = Xq[pc]; I, V = topk(Qi, C.X, 100)
    for B, R in res.items():
        if not _ok(C, g, c_jp(C.n, C.d), B, "joint+ (no log)"): continue
        jp = JP(C, R["T"], (Qi, I, V), Sq=Sxq, B=B); sel = jp.select(); a = jp.arm(sel["final"], "joint+ (no log: Sq := items)"); jp.free()
        put(C, a, sel_choice=f"clip={sel['clip_choice']},ridge={sel['lam']},factor={sel['fk']}", note="selection still on Q_val (as for AVQ T)")
        pairs = [("joint+ (log) - joint+ (no log)", tri(R["arms"]["joint+"]), tri(a))]
        for b in R["base"]: pairs.append((f"joint+ (no log) - {b['name']}", tri(a), tri(b)))
        contrast_rows(C, B, pairs, rng)


# ============================================================== AA18-AA20
@D("AA18", "cost: training + encoding time (s per million items) and selection time for every AA01 method (B = 1, 2)")
def aa18(C):
    t = time.time(); second_moment(C.X, C.mu); second_moment(C.Qc); t_mom = time.time() - t
    res = main_table(C, Guard(), SIDE_B, BASE_FAMS, "AA18", timing=True)
    env = dict(threads_omp=os.environ.get("OMP_NUM_THREADS", "unset"), cpus=os.cpu_count())
    for B, R in res.items():
        for k, a in R["arms"].items():
            inf = a["info"]
            if k.startswith("joint (") : continue
            tr = inf.get("train_s", inf.get("build_s")); en = inf.get("encode_s")
            C.row(B=B, arm=k, view="cost", bits_total=a["bits"], train_s=tr, encode_s=en, select_s=inf.get("select_s"),
                  moments_s=round(t_mom, 3) if k == "joint+" else None, train_items=inf.get("ntrain", C.n),
                  encode_s_per_M=round(en * 1e6 / C.n, 3) if en is not None else None, r10=a["m"]["r10"],
                  note={"joint+": "train = encoders + gain fit + clip quantiles (moments separate); select = Q_val evaluations",
                        "avq_pq": "chosen T only; the T grid multiplies train + encode", "opq": "train = codebooks + Procrustes rounds"}.get(k, ""), **env)


def mem_rows(C, B):
    """Analytic memory of every compared method at B (equal per-item bits; global floats as built in this module)."""
    d = C.d; nb = nbytes_of(C, B); T = 8 * nb
    n8, dp8, _ = layout(d, nb); n4, dp4, _ = layout(d, nb, 4)
    out = [("joint+", T, gf_joint(d, (0, 0, 1, "ls"))), ("avq_pq", T, 256 * dp8), ("opq", T, dp8 * dp8 + 256 * dp8 + d),
           ("pq16 (raw)", T, 16 * dp4), ("pq16 (rand)", T, dp4 * dp4 + d + 16 * dp4), ("avq16", T, 16 * dp4)]
    if float(B).is_integer():
        b = int(B); out += [("rabitq / ext_rabitq", b * d + 32, d * d + d), ("lvq", b * d + 64, d), ("sq (faiss)", b * d, 2 * d),
                            ("joint+ @rabitq bytes", b * d + 32, gf_joint(d, (0, 0, 1, "ls")))]
    return out


@D("AA19", "full memory (code, per-item side info, codebooks / matrices) and break-even n for every method; global floats verified on built objects at B = 1")
def aa19(C):
    e = code_enc(C, "joint", 8 * nbytes_of(C, 1.0)); real_joint = e.Tf.size + e.Qf.size + e.muf.size + np.asarray(e.scale).size
    assert real_joint == 2 * C.d * C.d + 2 * C.d, real_joint
    nb = nbytes_of(C, 1.0); nsub, dp, _ = layout(C.d, nb)
    o = OPQ(nsub, 8, outer=1, inner=1, seed=C.seed).fit(padc(C.X[rsample(C, 3000, seed=C.seed)] - C.mu.astype(F32), dp))
    real_opq = o.R.size + sum(c.size for c in o.cb) + C.d; assert real_opq == dp * dp + 256 * dp + C.d, real_opq
    C.row(summary="verify_global_floats", joint_plus_matrices=int(real_joint), opq=int(real_opq))
    for B in MAIN_B:
        for name, bits, gfl in mem_rows(C, B):
            tot = lambda nn: (nn * bits + 32.0 * gfl) / 8 / 2 ** 20
            C.row(B=B, arm=name, view="memory", bits_total=float(bits), bytes_item=bits / 8.0, global_floats=int(gfl), global_MB=4.0 * gfl / 2 ** 20,
                  total_MB_this_n=tot(C.n), total_MB_1e6=tot(1e6), total_MB_1e8=tot(1e8),
                  amortised_bits_per_item=32.0 * gfl / C.n, n_global_le_1bit=int(np.ceil(32.0 * gfl)),
                  n_global_le_1pct=int(np.ceil(32.0 * gfl / (0.01 * bits))))
        ref = dict((k, (b, gfl)) for k, b, gfl in mem_rows(C, B))
        jb, jg = ref["joint+"]
        for k, (b, gfl) in ref.items():
            if k == "joint+" or b != jb: continue
            dg = 32.0 * (jg - gfl)            # extra global bits of joint+ (equal per-item bits -> constant difference)
            C.row(B=B, arm=k, view="breakeven_vs_joint+", bits_total=float(b), delta_global_MB=dg / 8 / 2 ** 20,
                  n_delta_le_1pct_of_total=int(np.ceil(max(dg, 0) / (0.01 * b))) if dg > 0 else 0,
                  note="same per-item bits: joint+ - baseline total memory is constant in n")


@D("AA20", "summary per (data, seed): compact final table at B = 1, 2 (joint+, AVQ-PQ, OPQ, best baseline), CI, keep-criterion flags; per-query hits saved for seed pooling")
def aa20(C):
    res = main_table(C, Guard(), SIDE_B, BASE_FAMS, "AA20"); rng = np.random.default_rng(C.seed)
    for B, R in res.items():
        for k, a in R["arms"].items():
            C.arrs[f"B{B:g}_{k.replace(' ', '_')}_rt"] = np.round(a["rt"] * 10).astype(np.int8)
        bb = baseline_best(R); ja = R["arms"]["joint+"]
        if bb is None:
            C.row(summary="final", B=B, joint_plus_r10=ja["m"]["r10"], skipped="no baseline arm"); continue
        md, lo, hi = paired_ci(ja["rt"], bb["rt"], rng); assert abs(ja["bits"] - bb["bits"]) < 1e-9 and np.isfinite([md, lo, hi]).all()
        C.row(summary="final", B=B, bits_total=ja["bits"], joint_plus_r10=ja["m"]["r10"], joint_plus_r10_val=ja["m"]["r10_val"],
              avq_pq_r10=R["arms"]["avq_pq"]["m"]["r10"] if "avq_pq" in R["arms"] else None,
              opq_r10=R["arms"]["opq"]["m"]["r10"] if "opq" in R["arms"] else None, best_baseline=bb["name"], best_r10=bb["m"]["r10"],
              delta=md, ci_lo=lo, ci_hi=hi, keep_ge_best=int(md >= 0), keep_2bit_delta_ge_002_ci_pos=int(B == 2.0 and md >= 0.02 and lo > 0) if B == 2.0 else None,
              refute_ci_le_0=int(hi <= 0),
              # review r4 (round-3 S1): global matrices / codebooks amortised over this n, so the reader sees when the
              # per-item equality hides a global-memory gap (dbp: 2 d^2 floats of joint+ ~ +500 bits / item at 300k)
              global_bits_item_joint_plus=32.0 * ja["gfloats"] / C.n, global_bits_item_best=32.0 * bb["gfloats"] / C.n,
              total_bits_gap_frac=(32.0 * (ja["gfloats"] - bb["gfloats"]) / C.n) / ja["bits"])
        C.arrs[f"B{B:g}_best_baseline_rt"] = np.round(bb["rt"] * 10).astype(np.int8)
