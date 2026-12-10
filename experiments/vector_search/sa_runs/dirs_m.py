"""Family M (round 2): cross-tier score calibration for item-level bit tiers.
Wave-1 evidence: on DBpedia, RANDOM 1/3-bit tiers (0.52) fall below uniform 1-bit (0.80) and uniform 2-bit (0.89):
estimated scores of 1-bit and 3-bit codes are not on the same scale, so the top-k merge is biased against the low tier.
Each calibration below keeps the codes and only rescales scores (no extra bits, or one float per item where stated)."""
import numpy as np
from .directions import D
from .dirs_d import emp
import hashlib
from qvs.sa import topk, gather_scores, tier_assign, recall_rows

F32 = np.float32
CALS = ("none", "tier_ls", "tier_unbiased", "item_unbiased", "item_ls", "affine", "val", "val0")
VAL_CANDS = ("none", "tier_ls", "item_ls", "item_unbiased", "affine")   # "val": the one with the best recall on Q_val
VAL_CANDS0 = ("none", "tier_ls", "affine")     # "val0": same, but no per-item float (memory-equal comparisons)
VAL_MODES = {"val": VAL_CANDS, "val0": VAL_CANDS0}


class CTiers:
    """Per bit level b: encoder e_b (same base, same rotation seed), decoded codes, and per-item statistics
    ip = <y, yhat>, n2 = |yhat|^2, y2 = |y|^2 (y = e_b.transform(x)), from which every calibration is formed."""
    def __init__(self, C, base="iso_identity", levels=(1, 3), kappa=None):
        self.C = C; self.base = base; self.e, self.Yh, self.st = {}, {}, {}
        for b in levels:
            k = (kappa or {}).get(b, 1.0); e = C.enc(base, b, k); self.e[b] = e
            Yh = np.empty((C.n, C.d), np.float16); ip = np.empty(C.n); n2 = np.empty(C.n); y2 = np.empty(C.n)
            for s in range(0, C.n, 131072):
                X = C.X[s:s + 131072]; Y = e.transform(X); Z = e.encode(X)
                Yh[s:s + len(X)] = Z; ip[s:s + len(X)] = (Y * Z).sum(1); n2[s:s + len(X)] = (Z * Z).sum(1); y2[s:s + len(X)] = (Y * Y).sum(1)
            self.Yh[b] = Yh; self.st[b] = (ip, n2, y2)
        self.Qm = {b: e.qmap(C.Qall) for b, e in self.e.items()}; self.off = {b: C.Qall @ e.muf for b, e in self.e.items()}
        self.aff, self.affkey = {}, None

    def factor(self, b, cal, idx):
        ip, n2, y2 = (v[idx] for v in self.st[b])
        if cal in ("none", "affine"): return np.ones(len(idx))
        if cal == "tier_ls": return np.full(len(idx), ip.sum() / max(n2.sum(), 1e-30))
        if cal == "tier_unbiased": return np.full(len(idx), y2.sum() / max(ip.sum(), 1e-30))
        if cal == "item_ls": return ip / np.maximum(n2, 1e-30)
        if cal == "item_unbiased": return y2 / np.maximum(ip, 1e-3 * y2 + 1e-30)
        raise ValueError(cal)

    def fit_affine(self, bits, nq=2000, L=100):
        """Per tier b: regress the exact score on the estimated one over (calibration query, candidate) pairs, where
        candidates are each query's top-L items of tier b (Q_cal only: no val/test labels). This is E[s | s_hat]."""
        self.aff = {}; self.affkey = hashlib.md5(np.ascontiguousarray(bits).tobytes()).hexdigest()
        C = self.C; Q = C.Qc[:nq]
        for b in np.unique(bits):
            idx = np.nonzero(bits == b)[0]; e = self.e[b]
            I, V = topk(e.qmap(Q), self.Yh[b][idx], min(L, len(idx)), Q @ e.muf)
            S = gather_scores(Q, C.X[idx], I)
            A = np.c_[V.ravel(), np.ones(V.size)]; coef, *_ = np.linalg.lstsq(A, S.ravel(), rcond=None)
            self.aff[int(b)] = (float(coef[0]), float(coef[1]))

    def choose_cal(self, bits, cands=VAL_CANDS):
        """Calibration chosen on Q_val only (recall@10 of the val rows vs the val GT); ties -> earlier in VAL_CANDS."""
        key = hashlib.md5(np.ascontiguousarray(bits).tobytes()).hexdigest() + "|" + ",".join(cands); self._calc = getattr(self, "_calc", {})
        if key not in self._calc:
            rows = np.arange(self.C.nv); best = None
            for cal in cands:
                r = float(recall_rows(self.topk(bits, cal, rows=rows), self.C.gv, 10).mean())
                if best is None or r > best[1] + 1e-9: best = (cal, r)
            self._calc[key] = best[0]
            self.C.row(diag="cal_choice", base=getattr(self, "base", "?"), cands=",".join(cands), avgbits=float(np.mean(bits)), cal_chosen=best[0], val_r10=best[1] / 10)
        return self._calc[key]

    def topk(self, bits, cal="none", rows=None, K=100, optimism=0.0):
        Is, Vs = [], []
        if cal in VAL_MODES: cal = self.choose_cal(bits, VAL_MODES[cal])
        if cal == "affine" and self.affkey != hashlib.md5(np.ascontiguousarray(bits).tobytes()).hexdigest(): self.fit_affine(bits)
        for b in np.unique(bits):
            idx = np.nonzero(bits == b)[0]; f = self.factor(b, cal, idx).astype(F32)
            Y = self.Yh[b][idx].astype(F32) * f[:, None]
            Qm = self.Qm[b] if rows is None else self.Qm[b][rows]; off = self.off[b] if rows is None else self.off[b][rows]
            if cal == "affine":
                a, c = self.aff[int(b)]; Y = Y * a; off = off * a + c
            if optimism:                                  # UCB-style: + optimism * (noise scale of this tier) per query
                off = off + optimism * self.noise[int(b)] * np.linalg.norm(Qm, axis=1)
            I, V = topk(Qm, Y, min(K, len(idx)), off); Is.append(idx[I]); Vs.append(V)
        I = np.concatenate(Is, 1); V = np.concatenate(Vs, 1)
        return np.take_along_axis(I, np.argsort(-V, 1)[:, :K], 1)

    def eval(self, bits, cal="none", **kw):
        m = self.C.evaluate(self.topk(bits, cal, **kw))
        if cal in VAL_MODES: m["cal_chosen"] = self.choose_cal(bits, VAL_MODES[cal])
        return m

    def set_noise(self):
        """Per-tier RMS coordinate error |y - yhat| / sqrt(d) (for the optimism term)."""
        self.noise = {}
        for b in self.e:
            ip, n2, y2 = self.st[b]; self.noise[int(b)] = float(np.sqrt(max((y2 - 2 * ip + n2).mean(), 0.0) / self.C.d))


def bits_random(C, plan, seed=0):
    return tier_assign(np.random.default_rng(seed).random(C.n), C.n, plan)


@D("M01", "random 1/3 tiers (no propensity): does calibration alone close the gap to uniform 2-bit? (isolates calibration)")
def m01(C):
    for base in ("iso_identity", "rand", "joint_qaware"):
        T = CTiers(C, base, (1, 2, 3)); bits = bits_random(C, (1, 3, 0.5), C.seed)
        for cal in CALS: C.row(base=base, plan="random1/3@0.5", cal=cal, **T.eval(bits, cal))
        C.row(base=base, plan="uniform2", cal="none", **T.eval(np.full(C.n, 2, np.int8)))
        C.row(base=base, plan="uniform1", cal="none", **T.eval(np.full(C.n, 1, np.int8)))


@D("M02", "diagnosis: per-tier score shrinkage (slope / bias of estimated vs exact score on top-100 pairs) per level and kappa")
def m02(C):
    Q = C.Qt[:500]; I, _ = topk(Q, C.X, 100); S = gather_scores(Q, C.X, I)
    for base in ("iso_identity", "rand", "joint_qaware"):
        for k in (1.0, 2.0):
            for b in (1, 2, 3, 4):
                U = np.unique(I); e = C.enc(base, b, k); Yh = e.encode(C.X[U])
                J = np.searchsorted(U, I); V = gather_scores(e.qmap(Q), Yh, J, Q @ e.muf)
                A = np.c_[S.ravel(), np.ones(S.size)]; (sl, ic), *_ = np.linalg.lstsq(A, V.ravel(), rcond=None)
                C.row(base=base, kappa=k, bits=b, slope_est_vs_true=float(sl), intercept=float(ic),
                      mean_bias=float((V - S).mean()), rmse=float(np.sqrt(((V - S) ** 2).mean())))


@D("M03", "calibrated BTQ (empirical propensity) vs uncalibrated vs uniform, plans 1/2 1/3 1/4 2/3 2/4")
def m03(C):
    p = emp(C)
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(C, base, (1, 2, 3, 4))
        for plan in ((1, 2, 0.5), (1, 3, 0.5), (1, 4, 1 / 3), (2, 3, 0.5), (2, 4, 0.5), (1, 3, 0.25)):
            bits = tier_assign(p, C.n, plan)
            for cal in CALS: C.row(base=base, plan=f"{plan[0]}/{plan[1]}@{plan[2]:.3f}", avgbits=float(bits.mean()), cal=cal, **T.eval(bits, cal))
        for b in (1, 2, 3, 4): C.row(base=base, plan=f"uniform{b}", avgbits=float(b), cal="none", **T.eval(np.full(C.n, b, np.int8)))


@D("M04", "optimistic merge for candidate generation: score + beta * tier noise (UCB) -> recall@100 / rerank")
def m04(C):
    p = emp(C); T = CTiers(C, "iso_identity", (1, 3)); T.set_noise(); bits = tier_assign(p, C.n, (1, 3, 0.5))
    for cal in ("none", "item_unbiased"):
        for beta in (0.0, 0.5, 1.0, 2.0, 4.0):
            C.row(cal=cal, beta=beta, noise=str(T.noise), **T.eval(bits, cal, optimism=beta))


@D("M05", "kappa = 2 collapse: does calibration rescue BTQ with clipped codes?")
def m05(C):
    p = emp(C)
    for k in (1.0, 1.5, 2.0):
        T = CTiers(C, "joint_qaware", (1, 3), kappa={1: k, 3: k}); bits = tier_assign(p, C.n, (1, 3, 0.5))
        for cal in ("none", "tier_ls", "item_unbiased", "affine"): C.row(kappa=k, cal=cal, **T.eval(bits, cal))


@D("M06", "kappa per tier chosen on Q_val WITH calibration (item_unbiased) vs without")
def m06(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); res = []
    for klo in (1.0, 1.5, 2.0):
        for khi in (1.0, 1.25):
            T = CTiers(C, "joint_qaware", (1, 3), kappa={1: klo, 3: khi})
            for cal in ("none", "item_unbiased"):
                m = T.eval(bits, cal); res.append((cal, klo, khi, m)); C.row(k_lo=klo, k_hi=khi, cal=cal, **m)
    for cal in ("none", "item_unbiased"):
        b = max((r for r in res if r[0] == cal), key=lambda r: (round(r[3]["r10_val"], 6), r[1] == 1.0 and r[2] == 1.0))
        C.row(summary="val_choice", cal=cal, k_lo=b[1], k_hi=b[2], r10=b[3]["r10"], r10_rerank100=b[3]["r10_rerank100"])


@D("M07", "calibrated BTQ + exact rerank: does calibration also repair the rerank loss of tiers?")
def m07(C):
    p = emp(C); T = CTiers(C, "joint_qaware", (1, 2, 3))
    for plan in ((1, 3, 0.5), (1, 2, 0.5), (2, 3, 0.5)):
        bits = tier_assign(p, C.n, plan)
        for cal in ("none", "tier_unbiased", "item_unbiased", "affine"):
            I = T.topk(bits, cal, K=400); m = C.evaluate(I[:, :100])
            ex = gather_scores(C.Qt, C.X, I[C.nv:]); rr = np.take_along_axis(I[C.nv:], np.argsort(-ex, 1), 1)
            C.row(plan=str(plan), cal=cal, r10_rerank400=float(recall_rows(rr, C.gt, 10).mean() / 10), **m)


@D("M08", "affine calibration from few calibration queries (50 / 200 / 1000 / 5000): sample efficiency")
def m08(C):
    p = emp(C); T = CTiers(C, "iso_identity", (1, 3)); bits = tier_assign(p, C.n, (1, 3, 0.5))
    for nq in (50, 200, 1000, 5000):
        T.fit_affine(bits, nq=nq); C.row(nq=nq, coef=str(T.aff), **T.eval(bits, "affine"))
    C.row(nq=0, **T.eval(bits, "none"))


@D("M09", "calibrated mixed precision without propensity: random / norm-ranked tiers at 1.5 and 2 bits vs uniform")
def m09(C):
    T = CTiers(C, "joint_qaware", (1, 2, 3)); nrm = np.linalg.norm(C.X - C.mu.astype(F32), axis=1)
    for avg, plan in ((1.5, (1, 2, 0.5)), (2.0, (1, 3, 0.5))):
        for nm, sc in (("random", np.random.default_rng(C.seed).random(C.n)), ("norm", nrm), ("emp", emp(C))):
            bits = tier_assign(sc, C.n, plan)
            for cal in ("none", "item_unbiased"): C.row(avg=avg, score=nm, cal=cal, **T.eval(bits, cal))


@D("M10", "per-vector unbiased factor for UNIFORM codes (no tiers) across bases: the calibration gain without mixing")
def m10(C):
    for base in ("iso_identity", "rand", "joint_qaware", "pca_qaware"):
        for b in (1, 2, 3):
            T = CTiers(C, base, (b,)); u = np.full(C.n, b, np.int8)
            for cal in ("none", "item_unbiased", "item_ls"): C.row(base=base, B=b, cal=cal, **T.eval(u, cal))
