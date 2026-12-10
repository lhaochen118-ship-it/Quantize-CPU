"""Family T (round 2): robustness and transfer of calibrated item tiers (the round-2 candidate method).
Tiers are built from a query log; T stresses that dependence: drift to unseen query clusters, small / deduplicated logs,
in-modal (out-of-distribution) queries, noisy queries, cheap approximate logs, and per-cluster (subgroup) losses."""
import numpy as np
from .directions import D
from .dirs_d import emp
from .dirs_m import CTiers
from .dirs_k import counts
from .dirs_g import subctx
from .dirs_h import kmeans_w, assign_pq
from qvs.sa import topk, tier_assign, recall_rows

CAL = "val"; F32 = np.float32


def compare(C, T, bits, rows=None, gt=None, **kw):
    """recall@10 of uniform 2 / tiers / tiers+cal on the given Qall rows (default: all test rows)."""
    rows = np.arange(C.nv, len(C.Qall)) if rows is None else rows; gt = C.gt if gt is None else gt
    r = lambda b, cal: float(recall_rows(T.topk(b, cal, rows=rows), gt, 10).mean() / 10)
    C.row(**kw, nq=len(rows), uniform2=r(np.full(C.n, 2, np.int8), "none"), tiers=r(bits, "none"), tiers_cal=r(bits, CAL), cal_chosen=T.choose_cal(bits) if CAL == "val" else CAL)


@D("T01", "drift: propensity from half of 16 query clusters; test on test queries of the held-out clusters vs of the seen clusters")
def t01(C):
    Cn = kmeans_w(C.Qc[:90000], 16, iters=10, seed=C.seed); lc = assign_pq(np.asarray(C.Qc[:90000], F32), Cn); lt = assign_pq(C.Qt, Cn)
    seen = np.arange(16) < 8; p = counts(C, C.Qc[:90000][seen[lc]]); bits = tier_assign(p, C.n, (1, 3, 0.5))
    T = CTiers(C, "iso_identity", (1, 2, 3))
    for nm, msk in (("seen_clusters", seen[lt]), ("held_out_clusters", ~seen[lt])):
        compare(C, T, bits, rows=C.nv + np.nonzero(msk)[0], gt=C.gt[msk], split=nm)


@D("T02", "small query logs: propensity from 100 / 1k / 10k / 90k calibration queries, calibrated 1/3 tiers")
def t02(C):
    T = CTiers(C, "iso_identity", (1, 2, 3))
    for m in (100, 1000, 10000, 90000):
        compare(C, T, tier_assign(emp(C, m), C.n, (1, 3, 0.5)), log_size=m)


@D("T03", "out-of-distribution queries: items used as queries (in-modal) on tiers built from the real query log")
def t03(C):
    rng = np.random.default_rng(C.seed); q = rng.choice(C.n, 3000, replace=False)
    Xq = C.X[q] + 0.01 * rng.standard_normal((3000, C.d)).astype(F32) * np.linalg.norm(C.X[q], axis=1, keepdims=True) / np.sqrt(C.d)
    S = subctx(C, C.X, C.Qc, Xq[:1000], Xq[1000:]); p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    T = CTiers(S, "iso_identity", (1, 2, 3)); compare(S, T, bits, queries="items_as_queries")
    T0 = CTiers(C, "iso_identity", (1, 2, 3)); compare(C, T0, bits, queries="real_test")


@D("T04", "query noise: test queries + Gaussian noise (relative 0.1 / 0.3 / 0.5), GT recomputed; tier gain vs noise")
def t04(C):
    rng = np.random.default_rng(C.seed); p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    for s in (0.0, 0.1, 0.3, 0.5):
        nz = lambda Q: (Q + s * rng.standard_normal(Q.shape).astype(F32) * np.linalg.norm(Q, axis=1, keepdims=True) / np.sqrt(C.d)).astype(F32)
        S = subctx(C, C.X, C.Qc, nz(C.Qv), nz(C.Qt)); T = CTiers(S, "iso_identity", (1, 2, 3)); compare(S, T, bits, noise=s)


@D("T05", "calibration under drift: affine calibration fitted on seen-cluster queries vs query-free item_unbiased, on held-out clusters")
def t05(C):
    Cn = kmeans_w(C.Qc[:90000], 16, iters=10, seed=C.seed); lc = assign_pq(np.asarray(C.Qc[:90000], F32), Cn); lt = assign_pq(C.Qt, Cn)
    seen = np.arange(16) < 8; Qs = C.Qc[:90000][seen[lc]]; p = counts(C, Qs); bits = tier_assign(p, C.n, (1, 3, 0.5))
    T = CTiers(C, "iso_identity", (1, 3)); Qc0 = C.Qc; C.Qc = Qs; T.fit_affine(bits); C.Qc = Qc0
    for nm, msk in (("seen", seen[lt]), ("held_out", ~seen[lt])):
        rows = C.nv + np.nonzero(msk)[0]
        for cal in ("none", "affine", CAL):
            C.row(split=nm, cal=cal, r10=float(recall_rows(T.topk(bits, cal, rows=rows), C.gt[msk], 10).mean() / 10))


@D("T06", "kappa transfer: kappa* chosen for uniform codes reused inside tiers vs kappa chosen for the tiered system (joint basis)")
def t06(C):
    from .dirs_i import choose_kappa
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    ku = {b: choose_kappa(C, "joint_qaware", b)[0] for b in (1, 3)}; best = None
    for k1 in (1.0, 1.25, 1.5, 2.0):
        T = CTiers(C, "joint_qaware", (1, 3), kappa={1: k1, 3: ku[3]}); m = T.eval(bits, CAL); C.row(k_lo=k1, k_hi=ku[3], **m)
        if best is None or m["r10_val"] > best[1]["r10_val"] + 1e-9: best = (k1, m)
    T = CTiers(C, "joint_qaware", (1, 3), kappa=ku); m = T.eval(bits, CAL)
    C.row(summary="transfer", k_lo=ku[1], r10=m["r10"]); C.row(summary="tiered_val_choice", k_lo=best[0], r10=best[1]["r10"])


@D("T07", "worst subgroup: test queries whose true top-10 is >= 50% low-tier items; recall uniform vs tiers vs tiers+cal (+ bootstrap CI)")
def t07(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); T = CTiers(C, "iso_identity", (1, 2, 3))
    lo = (bits[C.gt[:, :10]] == 1).mean(1) >= 0.5; rows = C.nv + np.nonzero(lo)[0]
    if not lo.any(): C.row(subgroup_size=0); return
    a = recall_rows(T.topk(bits, CAL, rows=rows), C.gt[lo], 10) / 10; b = recall_rows(T.topk(np.full(C.n, 2, np.int8), rows=rows), C.gt[lo], 10) / 10
    rng = np.random.default_rng(C.seed); d = a - b; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    C.row(subgroup_size=int(lo.sum()), subgroup_share=float(lo.mean()), r10_uniform2=float(b.mean()), r10_tiers_cal=float(a.mean()),
          delta=float(d.mean()), ci_lo=float(np.quantile(bs, 0.025)), ci_hi=float(np.quantile(bs, 0.975)))


@D("T08", "cheap logs: propensity from code-based top-100 (1-bit iso / 4-bit iso codes) instead of exact top-100")
def t08(C):
    T = CTiers(C, "iso_identity", (1, 2, 3)); Q = np.asarray(C.Qc[:30000], F32)
    for b in (1, 4):
        e = C.enc("iso_identity", b); I, _ = topk(e.qmap(Q), e.encode(C.X), 100, Q @ e.muf)
        p = np.bincount(I.ravel(), minlength=C.n) + 1e-9 * np.arange(C.n)[::-1] / C.n; compare(C, T, tier_assign(p, C.n, (1, 3, 0.5)), log=f"code{b}bit_30k")
    compare(C, T, tier_assign(emp(C, 30000), C.n, (1, 3, 0.5)), log="exact_30k")


@D("T09", "deduplicated log: calibration queries with a near-duplicate (cos > 0.95) earlier in the log removed")
def t09(C):
    Q = np.asarray(C.Qc[:30000], F32); Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True); keep = np.ones(len(Q), bool)
    for s in range(0, len(Q), 2048):
        G = Qn[s:s + 2048] @ Qn[:s + 2048].T
        for i in range(G.shape[0]):
            G[i, s + i:] = -1
        keep[s:s + 2048] = G.max(1) <= 0.95
    T = CTiers(C, "iso_identity", (1, 2, 3)); C.row(dup_frac=float(1 - keep.mean()))
    compare(C, T, tier_assign(counts(C, Q[keep]), C.n, (1, 3, 0.5)), log="dedup")
    compare(C, T, tier_assign(counts(C, Q[: int(keep.sum())]), C.n, (1, 3, 0.5)), log="raw_same_size")


@D("T10", "per-cluster fairness: recall change (tiers+cal - uniform 2) in each of 16 query clusters; worst cluster and its CI")
def t10(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); T = CTiers(C, "iso_identity", (1, 2, 3))
    Cn = kmeans_w(C.Qc[:90000], 16, iters=10, seed=C.seed); lt = assign_pq(C.Qt, Cn)
    a = recall_rows(T.topk(bits, CAL)[C.nv:], C.gt, 10) / 10; b = recall_rows(T.topk(np.full(C.n, 2, np.int8))[C.nv:], C.gt, 10) / 10
    rng = np.random.default_rng(C.seed); d = a - b
    for c in range(16):
        s = d[lt == c]
        if len(s) < 5: continue
        bs = [s[rng.integers(0, len(s), len(s))].mean() for _ in range(1000)]
        C.row(cluster=c, nq=len(s), delta=float(s.mean()), ci_lo=float(np.quantile(bs, 0.025)), ci_hi=float(np.quantile(bs, 0.975)))
