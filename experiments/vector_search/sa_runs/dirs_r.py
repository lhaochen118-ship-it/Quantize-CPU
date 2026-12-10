"""Family R (round 2): exact low-rank side channels in the QUERY metric.
<q, x> = <q - mq, x> + <mq, x>: the second term depends on the item only, so one float per item (b_j = <mq, x_j>) makes it
exact, and the coded part only has to carry <q - mq, x>. In cross-modal data (T2I) the query mean is a dominant direction
(modality gap), so its quantisation error is a large shared error source. R tests this channel, its rank-r
generalisation, and b_j as a log-free propensity. All memory is accounted (32 bits per stored float)."""
import numpy as np
from scipy.stats import spearmanr
from .directions import D
from .dirs_d import emp
from .dirs_m import CTiers
from qvs.sa import topk, tier_assign, recall_rows

F32 = np.float32


def qdirs(C, r, centred=False):
    """Top-r eigenvectors of the query second moment (or the query mean direction for r = 'mean')."""
    if r == "mean":
        m = C.Qc[:90000].mean(0).astype(np.float64); return (m / np.linalg.norm(m))[:, None]
    S = np.cov(C.Qc[:90000].T.astype(np.float64)) if centred else C.Sq
    w, U = np.linalg.eigh(S); return U[:, np.argsort(-w)[:r]]


def channel_eval(C, base, B, P, kappa=1.0, cal="none"):
    """Exact scores in span(P) (r floats per item) + code of the projection of x - mu onto the complement of span(P)."""
    P = np.asarray(P, np.float64); proj = lambda Z: Z - (Z @ P) @ P.T
    from .dirs_g import subctx
    Xr = (C.mu + proj(C.X.astype(np.float64) - C.mu)).astype(F32)              # item with the P-part removed (around mu)
    S = subctx(C, Xr, proj(C.Qc[:90000].astype(np.float64)).astype(F32), C.Qv, C.Qt)   # moments of the coded remainder
    S.gt, S.gv = C.gt, C.gv
    e = S.enc(base, B, kappa); Yh = e.encode(Xr)
    if cal == "item_unbiased":
        from .dirs_e import corrected
        Yh, _ = corrected(e, Xr, Yh, "unbiased")
    exact = (C.X.astype(np.float64) - C.mu) @ P                                  # r floats per item
    Qm = np.c_[e.qmap(C.Qall), C.Qall @ P].astype(F32); Y = np.c_[Yh, exact].astype(F32)
    I, _ = topk(Qm, Y, 100, C.Qall @ e.muf); return C.evaluate(I)


@D("R01", "exact query-mean channel: one float <mq, x - mu> per item + code of the rest, vs codes alone (iso / rand / joint, B = 1, 2)")
def r01(C):
    Pm = qdirs(C, "mean")
    for base in ("iso_identity", "rand", "joint_qaware"):
        for B in (1, 2):
            m0, _ = C.eval_enc(C.enc(base, B)); C.row(base=base, B=B, channel="none", bits_per_dim=float(B), **m0)
            C.row(base=base, B=B, channel="query_mean", bits_per_dim=B + 32 / C.d, **channel_eval(C, base, B, Pm))


@D("R02", "rank-r exact query-PC channel (r = 1, 2, 4, 8, 16) + coded remainder, vs spending 32r bits on more code bits")
def r02(C):
    for base, B in (("iso_identity", 1), ("joint_qaware", 1), ("rand", 2)):
        for r in (1, 2, 4, 8, 16):
            C.row(base=base, B=B, r=r, bits_per_dim=B + 32 * r / C.d, **channel_eval(C, base, B, qdirs(C, r)))
        T = CTiers(C, base, (B, B + 1)); rng = np.random.default_rng(C.seed)
        for r in (4, 16):
            frac = min(1.0, 32 * r / C.d); bits = tier_assign(rng.random(C.n), C.n, (B, B + 1, frac))
            C.row(base=base, B=B, r=r, variant="same_bits_as_extra_code", bits_per_dim=float(bits.mean()), **T.eval(bits, "val0"))


@D("R03", "what explains propensity? Spearman of empirical propensity with <mq, x>, |x|, x' Sq x, and the analytic propensity")
def r03(C):
    from qvs.sa import propensities
    p = emp(C); mq = C.Qc[:90000].mean(0); b = C.X @ mq; nr = np.linalg.norm(C.X, axis=1)
    Xs = C.X[:200000].astype(np.float64); quad = ((Xs @ C.Sq) * Xs).sum(1)
    pa = propensities(C.X, C.Qc[:20000])[0]
    C.row(rho_mean_proj=float(spearmanr(p, b)[0]), rho_norm=float(spearmanr(p, nr)[0]), rho_quad=float(spearmanr(p[:200000], quad)[0]),
          rho_analytic=float(spearmanr(p, pa)[0]), cos_mq_mu=float(mq @ C.mu / (np.linalg.norm(mq) * np.linalg.norm(C.mu) + 1e-30)),
          mean_share_of_q_energy=float(np.linalg.norm(mq) ** 2 / np.mean((C.Qc[:90000] ** 2).sum(1))))


@D("R04", "log-free tiers: score = <mq, x> (needs only the mean query) vs empirical / analytic propensity, calibrated merge")
def r04(C):
    from qvs.sa import propensities
    T = CTiers(C, "iso_identity", (1, 2, 3)); mq = C.Qc[:90000].mean(0)
    for nm, sc in (("mean_proj", C.X @ mq), ("mean_proj_from_100q", C.X @ C.Qc[:100].mean(0)), ("analytic", propensities(C.X, C.Qc[:20000])[0]),
                   ("empirical", emp(C))):
        for pl in ((1, 3, 0.5), (1, 2, 0.5)):
            bits = tier_assign(sc, C.n, pl)
            for cal in ("none", "item_unbiased", "val"): C.row(score=nm, plan=str(pl), cal=cal, **T.eval(bits, cal))
    C.row(score="uniform2", **T.eval(np.full(C.n, 2, np.int8)))


@D("R05", "share of the boundary score spread explained by the query-mean part: var_j<mq,x_j> / var_j<q,x_j> over each query's top-100")
def r05(C):
    I = C.gt[:, :100]; mq = C.Qc[:90000].mean(0); Q = C.Qt
    S = np.einsum("md,mkd->mk", Q, C.X[I]); Bm = (C.X @ mq)[I]
    C.row(var_share_mean_part=float(np.median(Bm.var(1) / np.maximum(S.var(1), 1e-30))),
          corr_mean_part_vs_score=float(np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(S, Bm)])))


@D("R06", "query-mean channel + calibrated tiers (1/3 at 2 bits) vs tiers alone vs channel alone")
def r06(C):
    Pm = qdirs(C, "mean"); p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    from .dirs_g import subctx
    proj = lambda Z: Z - (Z @ Pm) @ Pm.T; Xr = (C.mu + proj(C.X.astype(np.float64) - C.mu)).astype(F32)
    S = subctx(C, Xr, proj(C.Qc[:90000].astype(np.float64)).astype(F32), C.Qv, C.Qt); S.gt, S.gv = C.gt, C.gv
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(S, base, (1, 3)); ex = ((C.X.astype(np.float64) - C.mu) @ Pm).astype(F32); add = (C.Qall @ Pm).astype(F32)
        Yc = {b: T.Yh[b] for b in (1, 3)}; Qc = {b: T.Qm[b] for b in (1, 3)}
        for cal in ("none", "item_unbiased", "item_ls"):
            for b in (1, 3):                    # factor on the code part only, then append the exact channel column
                idx = np.arange(C.n); f = T.factor(b, cal, idx).astype(F32)
                T.Yh[b] = np.c_[Yc[b].astype(F32) * f[:, None], ex]; T.Qm[b] = np.c_[Qc[b], add]
            C.row(base=base, variant="channel+tiers", cal=cal, **C.evaluate(T.topk(bits, "none")))   # C, not S: rerank on the true x
        T2 = CTiers(C, base, (1, 3))
        for cal in ("none", "item_unbiased", "val"): C.row(base=base, variant="tiers", cal=cal, **T2.eval(bits, cal))
        C.row(base=base, variant="channel_uniform2", **channel_eval(C, base, 2, Pm))


@D("R07", "centred-query basis: joint basis built from the centred query covariance + exact mean channel vs joint from the second moment")
def r07(C):
    from .dirs_g import subctx
    Pm = qdirs(C, "mean")
    for B in (1, 2):
        m0, _ = C.eval_enc(C.enc("joint_qaware", B)); C.row(B=B, variant="joint_second_moment", **m0)
        C.row(B=B, variant="joint_mean_projected+mean_channel", **channel_eval(C, "joint_qaware", B, Pm))
        mq = C.Qc[:90000].mean(0).astype(F32); S = subctx(C, C.X, C.Qc[:90000] - mq, C.Qv, C.Qt); S.gt, S.gv = C.gt, C.gv
        e = S.enc("joint_qaware", B); Yh = e.encode(C.X); Qa = C.Qall - mq      # <q, x> = <q - mq, x> + <mq, x> (exact float)
        Qm = np.c_[e.qmap(Qa), np.ones(len(Qa), F32)].astype(F32); Y = np.c_[Yh, C.X @ mq].astype(F32)
        I, _ = topk(Qm, Y, 100, Qa @ e.muf); C.row(B=B, variant="joint_centred+mean_channel", **C.evaluate(I))


@D("R08", "which subspace to keep exact (r = 8 floats): top query PCs vs top item PCs vs random directions")
def r08(C):
    w, U = np.linalg.eigh(C.Sx); Ux = U[:, np.argsort(-w)[:8]]; Ur = np.linalg.qr(np.random.default_rng(C.seed).standard_normal((C.d, 8)))[0]
    for base, B in (("iso_identity", 1), ("joint_qaware", 1)):
        for nm, P in (("query_pcs", qdirs(C, 8)), ("item_pcs", Ux), ("random", Ur)):
            C.row(base=base, B=B, subspace=nm, **channel_eval(C, base, B, P))


@D("R09", "span of 16 query k-means centroids kept exact (16 floats per item) vs the top-16 query PCs")
def r09(C):
    from .dirs_h import kmeans_w, assign_pq
    Cn = kmeans_w(C.Qc[:90000], 16, iters=10, seed=C.seed).astype(np.float64); lab = assign_pq(C.Qall, Cn.astype(F32))
    G = np.linalg.qr(Cn.T)[0]                                                    # span of the 16 centroids (16 floats per item)
    for base, B in (("iso_identity", 1), ("joint_qaware", 1)):
        C.row(base=base, B=B, variant="centroid_span_16", bits_per_dim=B + 512 / C.d, **channel_eval(C, base, B, G))
        C.row(base=base, B=B, variant="query_pcs_16", bits_per_dim=B + 512 / C.d, **channel_eval(C, base, B, qdirs(C, 16)))
    C.row(cluster_sizes=str(np.bincount(lab, minlength=16).tolist()))


@D("R10", "channel + unbiased factor (2 floats per item) vs factor alone vs channel alone, iso 1/2-bit")
def r10(C):
    Pm = qdirs(C, "mean")
    for B in (1, 2):
        for cal in ("none", "item_unbiased"):
            T = CTiers(C, "iso_identity", (B,)); C.row(B=B, variant="codes", cal=cal, **T.eval(np.full(C.n, B, np.int8), cal))
            C.row(B=B, variant="codes+mean_channel", cal=cal, **channel_eval(C, "iso_identity", B, Pm, cal=cal))
