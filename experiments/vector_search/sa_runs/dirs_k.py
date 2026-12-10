"""Family K (round 2): where does selection propensity come from, how concentrated is it, does it transfer?
Wave 1: item tiers help strongly on T2I (cross-modal) and not on DBpedia. Hypothesis: the benefit is governed by the
concentration of propensity (hubness) and by its learn->test transfer; K measures both, and tests cheaper / safer sources.
Test-query labels are used only in rows marked oracle=1 (diagnostics / upper bounds), never to choose a method."""
import numpy as np
from scipy.stats import spearmanr, skew
from .directions import D
from .dirs_d import emp
from .dirs_m import CTiers
from .dirs_h import kmeans_w, assign_pq
from qvs.sa import topk, tier_assign, empirical_propensity, recall_rows


def gini(p):
    p = np.sort(np.asarray(p, np.float64)); n = len(p); c = np.cumsum(p)
    return float((n + 1 - 2 * (c / max(c[-1], 1e-300)).sum()) / n)


def counts(C, Q, kp=100):
    return empirical_propensity(C.X, np.asarray(Q, np.float32), kp).astype(np.float64)


def gt_hits(C, k=10):
    """Per item: number of test queries that hold it in their exact top-k (oracle; diagnostics only)."""
    return np.bincount(C.gt[:, :k].ravel(), minlength=C.n).astype(np.float64)


@D("K01", "propensity concentration (Gini, top-1% mass) and transfer: split-half Spearman of learn counts; learn vs test-oracle")
def k01(C):
    h = len(C.Qc) // 2; a = counts(C, C.Qc[:h]); b = counts(C, C.Qc[h:2 * h]); full = a + b; o = gt_hits(C, 100)
    s = np.sort(full)[::-1]
    C.row(gini=gini(full), top1pct_mass=float(s[: C.n // 100].sum() / s.sum()), zero_frac=float((full == 0).mean()),
          spearman_split_half=float(spearmanr(a, b)[0]), spearman_learn_vs_test=float(spearmanr(full, o)[0]), oracle=1,
          n_learn=2 * h, n_test=len(C.Qt))
    for kp in (10, 100):
        f = counts(C, C.Qc[:h], kp); g = counts(C, C.Qc[h:2 * h], kp)
        C.row(kp=kp, gini=gini(f), spearman_split_half=float(spearmanr(f, g)[0]))


@D("K02", "coverage curve: share of test top-10 / top-100 neighbours inside the top-f items by each propensity score (oracle diagnostic)")
def k02(C):
    nrm = np.linalg.norm(C.X, axis=1); scores = dict(emp=emp(C), norm=nrm, random=np.random.default_rng(C.seed).random(C.n))
    from qvs.sa import propensities
    scores["analytic"] = propensities(C.X, C.Qc[:20000])[0]
    for k in (10, 100):
        hit = gt_hits(C, k); tot = hit.sum()
        for nm, sc in scores.items():
            o = np.argsort(-sc)
            for f in (0.01, 0.05, 0.1, 0.25, 0.5):
                C.row(k=k, score=nm, f=f, coverage=float(hit[o[: int(f * C.n)]].sum() / tot), oracle=1)


@D("K03", "hubness: skewness of N_10 (test queries -> items) vs in-modal N_10 (items as queries); predicts tier gains?")
def k03(C):
    rng = np.random.default_rng(C.seed); Xq = C.X[rng.choice(C.n, min(5000, C.n), replace=False)]
    nq = counts(C, C.Qc[:5000], 10); ni = counts(C, Xq, 11)
    C.row(skew_N10_queries=float(skew(nq)), skew_N10_items=float(skew(ni)), gini_queries=gini(nq), gini_items=gini(ni),
          max_N10_queries=float(nq.max()), max_N10_items=float(ni.max()),
          q_norm_cv=float(np.std(np.linalg.norm(C.Qc[:5000], axis=1)) / np.mean(np.linalg.norm(C.Qc[:5000], axis=1))),
          cos_mean_q_mean_x=float(C.Qc[:5000].mean(0) @ C.mu / (np.linalg.norm(C.Qc[:5000].mean(0)) * np.linalg.norm(C.mu) + 1e-30)))


@D("K04", "controlled modality gap: queries moved toward the item distribution, q_t = (1-t) q + t x_rand; tier gain vs t")
def k04(C):
    from .dirs_g import subctx
    rng = np.random.default_rng(C.seed); xn = float(np.linalg.norm(C.X[:10000], axis=1).mean())
    for t in (0.0, 0.25, 0.5, 0.75):
        def mix(Q):
            R = C.X[rng.integers(0, C.n, len(Q))] * (np.linalg.norm(Q, axis=1, keepdims=True) / max(xn, 1e-30))
            return np.ascontiguousarray((1 - t) * Q + t * R, np.float32)
        S = subctx(C, C.X, mix(C.Qc[:30000]), mix(C.Qv), mix(C.Qt))
        p = emp(S, 30000); T = CTiers(S, "iso_identity", (1, 2, 3)); bits = tier_assign(p, S.n, (1, 3, 0.5))
        h = counts(S, S.Qc[:5000], 10)
        C.row(t=t, gini_N10=gini(h), skew_N10=float(skew(h)), uniform2=T.eval(np.full(S.n, 2, np.int8))["r10"],
              tiers_none=T.eval(bits)["r10"], tiers_unb=T.eval(bits, "item_unbiased")["r10"], tiers_aff=T.eval(bits, "affine")["r10"], tiers_val=T.eval(bits, "val")["r10"])


@D("K05", "safe BTQ: choose {uniform, tier plans} x {none, calibrated} on Q_val only; report the chosen test recall vs uniform")
def k05(C):
    p = emp(C)
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(C, base, (1, 2, 3, 4)); u2 = np.full(C.n, 2, np.int8)
        cands = [("uniform2", "none", u2), ("uniform2", "item_unbiased", u2), ("uniform2", "item_ls", u2)]
        for pl in ((1, 3, 0.5), (1, 4, 1 / 3), (1, 2, 0.5)):
            cands += [(str(pl), cal, tier_assign(p, C.n, pl)) for cal in ("none", "item_unbiased", "item_ls", "affine")]
        res = [(nm, cal, T.eval(b, cal)) for nm, cal, b in cands if b.mean() <= 2.0 + 1e-6]
        for nm, cal, m in res: C.row(base=base, plan=nm, cal=cal, **m)
        best = max(res, key=lambda r: (round(r[2]["r10_val"], 6), r[0] == "uniform2"))
        C.row(base=base, summary="val_choice", plan=best[0], cal=best[1], r10=best[2]["r10"], r10_uniform2=res[0][2]["r10"])


@D("K06", "pseudo-query propensity without a query log: items recoloured to the query mean / covariance (needs Sigma_q only)")
def k06(C):
    rng = np.random.default_rng(C.seed); Xs = C.X[rng.choice(C.n, min(30000, C.n // 2), replace=False)].astype(np.float64)
    mq = C.Qc[:20000].mean(0); Sq = np.cov(C.Qc[:20000].T.astype(np.float64)); Sx = np.cov(Xs.T)
    def msqrt(S, inv=False):
        w, U = np.linalg.eigh(S); w = np.maximum(w, 1e-9 * w.max()); return (U * (w ** (-0.5 if inv else 0.5))) @ U.T
    Z = ((Xs - Xs.mean(0)) @ msqrt(Sx, True) @ msqrt(Sq) + mq).astype(np.float32)
    srcs = dict(learn=emp(C, 30000), raw_items=counts(C, Xs.astype(np.float32)), recoloured=counts(C, Z),
                mean_shift=counts(C, (Xs - Xs.mean(0) + mq).astype(np.float32)))
    T = CTiers(C, "iso_identity", (1, 2, 3)); C.row(score="uniform2", **T.eval(np.full(C.n, 2, np.int8)))
    o = gt_hits(C, 100)
    for nm, p in srcs.items():
        bits = tier_assign(p, C.n, (1, 3, 0.5))
        C.row(score=nm, spearman_vs_learn=float(spearmanr(p, srcs["learn"])[0]), spearman_vs_test_oracle=float(spearmanr(p, o)[0]),
              cal="val", **T.eval(bits, "val"))


@D("K07", "learn -> test shift: propensity from test-query half A (queries only, no labels) evaluated on half B vs from learn")
def k07(C):
    m = len(C.Qt) // 2; A, Bq = C.Qt[:m], C.Qt[m:]
    pA = counts(C, A); pL = emp(C, m); pL90 = emp(C)
    T = CTiers(C, "iso_identity", (1, 2, 3)); rows = np.arange(C.nv + m, len(C.Qall))
    def r10(bits, cal):
        I = T.topk(bits, cal, rows=rows); return float(recall_rows(I, C.gt[m:], 10).mean() / 10)
    C.row(score="uniform2", r10_half_B=r10(np.full(C.n, 2, np.int8), "none"))
    for nm, p in (("test_half_A", pA), ("learn_same_size", pL), ("learn_90k", pL90)):
        bits = tier_assign(p, C.n, (1, 3, 0.5))
        C.row(score=nm, nq=len(A) if nm != "learn_90k" else 90000, r10_half_B_none=r10(bits, "none"), r10_half_B_cal=r10(bits, "val"))


@D("K08", "who loses under tiers: per-query recall change (tiers+cal vs uniform 2) vs query propensity mass of its true top-10")
def k08(C):
    p = emp(C); T = CTiers(C, "iso_identity", (1, 2, 3)); bits = tier_assign(p, C.n, (1, 3, 0.5))
    from qvs.sa import recall_rows as rr
    u = rr(T.topk(np.full(C.n, 2, np.int8))[C.nv:], C.gt, 10); t = rr(T.topk(bits, "val")[C.nv:], C.gt, 10)
    hi = (bits[C.gt[:, :10]] == 3).mean(1); d = (t - u) / 10
    for lo, up in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
        s = (hi >= lo) & (hi < up)
        if s.any(): C.row(hi_tier_share_of_true_top10=f"[{lo},{up})", nq=int(s.sum()), mean_delta=float(d[s].mean()),
                          frac_lose=float((d[s] < 0).mean()), frac_gain=float((d[s] > 0).mean()))
    C.row(summary=1, mean_delta=float(d.mean()), cvar10_uniform=float(np.sort(u)[: len(u) // 10].mean() / 10),
          cvar10_tiers=float(np.sort(t)[: len(t) // 10].mean() / 10))


@D("K09", "propensity from query k-means centroids (m = 100 / 1k / 10k centroids, size-weighted) vs 90k raw queries")
def k09(C):
    T = CTiers(C, "iso_identity", (1, 2, 3)); ref = emp(C)
    for m in (100, 1000, 10000):
        Cn = kmeans_w(C.Qc[:90000], m, iters=8, seed=C.seed); lab = assign_pq(np.asarray(C.Qc[:90000], np.float32), Cn)
        w = np.bincount(lab, minlength=m).astype(np.float64)
        I, _ = topk(np.asarray(Cn, np.float32), C.X, 100)
        p = np.bincount(I.ravel(), weights=np.repeat(w, 100), minlength=C.n) + 1e-9 * np.arange(C.n)[::-1] / C.n
        bits = tier_assign(p, C.n, (1, 3, 0.5))
        C.row(centroids=m, spearman_vs_90k=float(spearmanr(p, ref)[0]), **T.eval(bits, "val"))
    C.row(centroids=0, source="90k_raw", **T.eval(tier_assign(ref, C.n, (1, 3, 0.5)), "val"))


@D("K10", "hi-tier stability: Jaccard of hi-tier sets from disjoint calibration halves at f = 0.05 / 0.1 / 0.25 / 0.5")
def k10(C):
    h = len(C.Qc) // 2; a = counts(C, C.Qc[:h]); b = counts(C, C.Qc[h:2 * h]); rng = np.random.default_rng(C.seed)
    for f in (0.05, 0.1, 0.25, 0.5):
        k = int(f * C.n); jit = rng.random(C.n) * 1e-6
        A = set(np.argsort(-(a + jit))[:k]); Bs = set(np.argsort(-(b + jit))[:k])
        C.row(f=f, jaccard=len(A & Bs) / len(A | Bs), random_baseline=f / (2 - f))
