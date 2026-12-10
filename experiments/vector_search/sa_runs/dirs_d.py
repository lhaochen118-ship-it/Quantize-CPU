"""Family D: item-level bit tiers (BTQ) beyond wave 1: better propensities, more tiers, drift, continuous bits."""
import numpy as np
from scipy.special import ndtr
from .directions import D
from qvs.sa import topk, recall_rows, empirical_propensity, propensities, tier_assign


class Tiers:
    """Encoders at levels 1..6 (same base / rotation); evaluate any per-item bit vector by per-tier top-K + merge."""
    def __init__(self, C, base="iso_identity", levels=(1, 2, 3, 4, 5, 6), exact=False):
        self.C = C; self.Yh, self.Qm, self.off = {}, {}, {}
        for b in levels:
            e = C.enc(base, b); self.Yh[b] = e.encode(C.X).astype(np.float16)
            self.Qm[b] = e.qmap(C.Qall); self.off[b] = C.Qall @ e.muf
        if exact:
            self.Yh[32] = C.X; self.Qm[32] = C.Qall; self.off[32] = np.zeros(len(C.Qall), np.float32)

    def topk(self, bits, rows=None):
        Is, Vs = [], []
        for b in np.unique(bits):
            idx = np.nonzero(bits == b)[0]
            Qm = self.Qm[b] if rows is None else self.Qm[b][rows]; off = self.off[b] if rows is None else self.off[b][rows]
            I, V = topk(Qm, self.Yh[b][idx], min(100, len(idx)), off); Is.append(idx[I]); Vs.append(V)   # a tier may hold < 100 items
        I = np.concatenate(Is, 1); V = np.concatenate(Vs, 1)
        return np.take_along_axis(I, np.argsort(-V, 1)[:, :100], 1)

    def eval(self, bits, name=None):
        return self.C.evaluate(self.topk(bits), name)


def emp(C, m=90000, kp=100):
    """Empirical propensity (top-kp counts over the first m calibration queries); cached on the context."""
    cache = C.__dict__.setdefault("_emp_cache", {})
    if (m, kp) not in cache:
        cache[(m, kp)] = empirical_propensity(C.X, C.Qc[:m], kp) + 1e-9 * np.arange(C.n)[::-1] / C.n
    return cache[(m, kp)]


def report(C, T, tag, plan, score, **kw):
    bits = tier_assign(score, C.n, plan); m = T.eval(bits)
    C.row(variant=tag, plan=f"{plan[0]}/{plan[1]}@{plan[2]:.3f}", avgbits=float(bits.mean()), **kw, **m); return m


PLANS2 = [(1, 3, 0.5), (1, 4, 1 / 3), (1, 6, 0.2)]


@D("D01", "three tiers (lo / mid / hi) at 2 bits per dimension")
def d01(C):
    T = Tiers(C); p = emp(C); o = np.argsort(-p)
    for lv in ((1, 2, 4), (1, 3, 6), (1, 2, 6), (1, 4, 6)):
        lo, mid, hi = lv
        for fh in (0.05, 0.1, 0.2):
            fm = (2.0 - lo - fh * (hi - lo)) / (mid - lo)
            if not (0 <= fm <= 1 - fh): continue
            bits = np.full(C.n, lo, np.int8); nh = int(round(fh * C.n)); nm = int(round(fm * C.n))
            bits[o[:nh]] = hi; bits[o[nh:nh + nm]] = mid
            m = T.eval(bits); C.row(levels=f"{lo}/{mid}/{hi}", f_hi=fh, f_mid=round(fm, 4), avgbits=float(bits.mean()), **m)
    for pl in PLANS2: report(C, T, "two_tier", pl, p)
    m = T.eval(np.full(C.n, 2, np.int8)); C.row(levels="uniform2", **m)


def kmeans(Xs, k, iters=10, seed=0):
    rng = np.random.default_rng(seed); Cn = Xs[rng.choice(len(Xs), k, replace=False)].astype(np.float32)
    for _ in range(iters):
        a = np.argmin((Xs ** 2).sum(1, keepdims=True) - 2 * Xs @ Cn.T + (Cn ** 2).sum(1), 1)
        for j in range(k):
            sel = a == j
            if sel.any(): Cn[j] = Xs[sel].mean(0)
    return Cn


def assign(X, Cn, chunk=1 << 17):
    out = np.empty(len(X), np.int64); cn = (Cn ** 2).sum(1)
    for s in range(0, len(X), chunk):
        out[s:s + chunk] = np.argmin(cn - 2 * np.asarray(X[s:s + chunk], np.float32) @ Cn.T, 1)
    return out


@D("D02", "cluster (IVF-cell) propensity: how often a cell is probed by calibration queries")
def d02(C):
    T = Tiers(C); rng = np.random.default_rng(0)
    Cn = kmeans(C.X[rng.choice(C.n, min(100000, C.n), replace=False)], 1024); cell = assign(C.X, Cn)
    an, _, _ = propensities(C.X, C.Qc[:90000]); p_emp = emp(C)
    for nprobe in (4, 16, 64):
        hits = np.bincount(topk(C.Qc[:20000], Cn, nprobe)[0].ravel(), minlength=len(Cn)).astype(np.float64)
        pc = hits[cell]
        for pl in PLANS2:
            report(C, T, f"cell_np{nprobe}", pl, pc + 1e-6 * an)
            report(C, T, f"cell_np{nprobe}_x_analytic", pl, pc * an + 1e-12 * an)
    for pl in PLANS2:
        report(C, T, "empirical_90k", pl, p_emp); report(C, T, "analytic_90k", pl, an)


@D("D03", "soft empirical propensity: rank-weighted counts over each query's top-300")
def d03(C):
    T = Tiers(C)
    for m in (1000, 5000, 20000):
        I, V = topk(C.Qc[:m], C.X, 300)
        hard = np.bincount(I[:, :100].ravel(), minlength=C.n).astype(np.float64)
        for tau_r in (50, 100, 200):
            sd = (V[:, tau_r - 1:tau_r] - V[:, 299:300]) / 2 + 1e-12
            w = ndtr((V - V[:, 99:100]) / sd)
            soft = np.bincount(I.ravel(), w.ravel(), C.n)
            for pl in PLANS2: report(C, T, f"soft_m{m}_r{tau_r}", pl, soft + 1e-9 * hard)
        for pl in PLANS2: report(C, T, f"hard_m{m}", pl, hard + 1e-9 * np.arange(C.n) / C.n)


@D("D04", "mixture analytic propensity: k-means of queries, one Gaussian per cluster")
def d04(C):
    T = Tiers(C); Q = C.Qc[:90000]
    for k in (1, 4, 16):
        Cq = kmeans(Q[:30000], k) if k > 1 else Q.mean(0, keepdims=True); a = assign(Q, Cq)
        pi = np.zeros(C.n)
        for c in range(k):
            Qs = Q[a == c]
            if len(Qs) < 50: continue
            p, _, _ = propensities(C.X, Qs); pi += len(Qs) / len(Q) * p
        for pl in PLANS2: report(C, T, f"gmm{k}", pl, pi)


@D("D05", "no query log: propensity from items used as pseudo-queries")
def d05(C):
    T = Tiers(C); rng = np.random.default_rng(5)
    for m in (5000, 20000):
        Pq = C.X[rng.choice(C.n, m, replace=False)]
        pc = empirical_propensity(C.X, Pq)
        an, _, _ = propensities(C.X, Pq)
        for pl in PLANS2:
            report(C, T, f"pseudo_emp{m}", pl, pc + 1e-9 * an); report(C, T, f"pseudo_analytic{m}", pl, an)
    for pl in PLANS2: report(C, T, "real_emp90k", pl, emp(C))


@D("D06", "Bayesian shrinkage: few empirical counts + analytic prior")
def d06(C):
    T = Tiers(C); an, _, _ = propensities(C.X, C.Qc[:90000])
    for m in (500, 2000):
        cnt = empirical_propensity(C.X, C.Qc[:m]); prior = an / an.sum() * cnt.sum()
        for lam in (0.0, 0.3, 1.0, 3.0):
            for pl in PLANS2: report(C, T, f"m{m}_lam{lam}", pl, cnt + lam * prior + 1e-12 * an)


@D("D07", "query drift: propensity from half of the query clusters, test on queries near the held-out clusters")
def d07(C):
    T = Tiers(C); Q = C.Qc[:90000]; Cq = kmeans(Q[:30000], 10, seed=1); a = assign(Q, Cq)
    seen = np.arange(10) < 5; pi = empirical_propensity(C.X, Q[seen[a]])
    full = emp(C); at = assign(C.Qt, Cq); grp = seen[at]
    for pl in PLANS2:
        for nm, sc in (("seen_clusters_only", pi + 1e-9 * full), ("all_clusters", full)):
            bits = tier_assign(sc, C.n, pl); I = T.topk(bits)[C.nv:]
            rt = recall_rows(I, C.gt, 10) / 10
            C.row(variant=nm, plan=f"{pl[0]}/{pl[1]}@{pl[2]:.3f}", r10_test_seen=float(rt[grp].mean()),
                  r10_test_unseen=float(rt[~grp].mean()), n_unseen=int((~grp).sum()))
    It = T.topk(np.full(C.n, 2, np.int8))[C.nv:]; rt = recall_rows(It, C.gt, 10) / 10
    C.row(variant="uniform2", r10_test_seen=float(rt[grp].mean()), r10_test_unseen=float(rt[~grp].mean()))


@D("D08", "continuous per-item bits: b_j = clip(round(b0 + gamma*log pi_j), 1, 6) at the same average")
def d08(C):
    T = Tiers(C); p = emp(C); lp = np.log(p + 1)
    for B in (1.5, 2.0, 3.0):
        for g in (0.5, 1.0, 2.0, 4.0):
            lo, hi = -20.0, 20.0
            for _ in range(50):
                b0 = (lo + hi) / 2; bits = np.clip(np.round(b0 + g * lp), 1, 6)
                lo, hi = (b0, hi) if bits.mean() < B else (lo, b0)
            bits = np.clip(np.round(b0 + g * lp), 1, 6).astype(np.int8)
            m = T.eval(bits); C.row(budget=B, gamma=g, avgbits=float(bits.mean()), **m)


@D("D09", "exact cache tier: top-f items kept in float32, the rest at 1 bit (same total memory)")
def d09(C):
    T = Tiers(C, levels=(1, 2, 3), exact=True); p = emp(C)
    for B in (1.5, 2.0, 3.0):
        f = (B - 1) / 31.0; bits = tier_assign(p, C.n, (1, 32, f)); m = T.eval(bits)
        C.row(budget=B, variant="exact_cache", f_exact=round(f, 4), **m)
        if B <= 3:
            bits = tier_assign(p, C.n, (1, 3, (B - 1) / 2)); m = T.eval(bits); C.row(budget=B, variant="1/3 tiers", **m)


@D("D10", "online propensity: counts from the first half of the TEST stream, evaluated on the second half")
def d10(C):
    T = Tiers(C); nt = len(C.Qt); h = nt // 2
    stream = empirical_propensity(C.X, C.Qt[:h]); cal = emp(C)
    rows = np.arange(C.nv + h, C.nv + nt)
    for pl in PLANS2:
        for nm, sc in (("stream_first_half", stream + 1e-9 * cal), ("calibration_90k", cal), ("both", stream / max(stream.sum(), 1) + cal / cal.sum())):
            bits = tier_assign(sc, C.n, pl); I = T.topk(bits, rows)
            rt = recall_rows(I, C.gt[h:], 10) / 10
            C.row(variant=nm, plan=f"{pl[0]}/{pl[1]}@{pl[2]:.3f}", r10_second_half=float(rt.mean()))
    I = T.topk(np.full(C.n, 2, np.int8), rows); C.row(variant="uniform2", r10_second_half=float((recall_rows(I, C.gt[h:], 10) / 10).mean()))
