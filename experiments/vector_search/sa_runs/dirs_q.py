"""Family Q (round 2): noise-aware score estimators for uniform codes (one or two side floats per item).
Wave-1 / round-1: the RaBitQ-style unbiased factor helps iso codes (+0.01..+0.02) and is what rescues tiers on DBpedia.
Q asks what else per-item side information buys: optimism for candidate generation, item-dependent shrinkage,
error sketches, cheaper (quantised) factors, and an honest memory-equal comparison against spending the bits on codes."""
import numpy as np
from .directions import D
from .dirs_m import CTiers
from qvs.sa import topk, recall_rows, gather_scores

F32 = np.float32


def single(C, base, b, kappa=1.0):
    T = CTiers(C, base, (b,), kappa={b: kappa}); return T, np.full(C.n, b, np.int8)


def resid_norm(T, b):
    ip, n2, y2 = T.st[b]; f = y2 / np.maximum(ip, 1e-3 * y2 + 1e-30)
    return f, np.sqrt(np.maximum(y2 - 2 * f * ip + f * f * n2, 0.0))


def scored_topk(C, T, b, f, add=None, mult=None, K=100):
    """Top-K of f*yhat scores (+ add[q, j] via per-item vectors: add = (a_item, kind)) for all Qall rows."""
    Y = T.Yh[b].astype(F32) * f[:, None].astype(F32); Qm, off = T.Qm[b], T.off[b]
    if add is None and mult is None: return topk(Qm, Y, K, off)[0]
    qn = np.linalg.norm(Qm, axis=1).astype(F32); out = np.empty((len(Qm), K), np.int64); d = Y.shape[1]
    for s in range(0, len(Qm), 128):
        S = Qm[s:s + 128] @ Y.T + off[s:s + 128, None]
        if mult is not None: mu = S.mean(1, keepdims=True); S = mu + (S - mu) * mult[None, :]
        if add is not None: S = S + qn[s:s + 128, None] * add[None, :] / np.sqrt(d)
        p = np.argpartition(-S, K - 1, 1)[:, :K]; v = np.take_along_axis(S, p, 1); out[s:s + 128] = np.take_along_axis(p, np.argsort(-v, 1), 1)
    return out


@D("Q01", "optimistic candidate generation: score + beta * |q'| * residual_norm_j / sqrt(d), beta in {-1, 0, .5, 1, 2}; rerank 100")
def q01(C):
    for base, b in (("iso_identity", 1), ("joint_qaware", 1), ("iso_identity", 2)):
        T, _ = single(C, base, b); f, rn = resid_norm(T, b)
        for beta in (-1.0, 0.0, 0.5, 1.0, 2.0):
            C.row(base=base, B=b, beta=beta, **C.evaluate(scored_topk(C, T, b, f, add=(beta * rn).astype(F32))))


@D("Q02", "item-dependent posterior shrinkage: s = mu_q + (s_hat - mu_q) * rho_j, rho_j = 1 / (1 + c * resid_j^2 / |y_j|^2)")
def q02(C):
    for base, b in (("iso_identity", 1), ("joint_qaware", 1), ("rand", 2)):
        T, _ = single(C, base, b); f, rn = resid_norm(T, b); y2 = T.st[b][2]
        for c in (0.0, 0.5, 1.0, 2.0):
            rho = (1.0 / (1.0 + c * rn ** 2 / np.maximum(y2, 1e-30))).astype(F32)
            C.row(base=base, B=b, c=c, **C.evaluate(scored_topk(C, T, b, f, mult=rho)))


@D("Q03", "memory-equal: +1 float per item (unbiased factor) vs the same 32 bits spent on codes (B + 32/d bits per dim, fractional plan)")
def q03(C):
    from .dirs_m import bits_random
    for base, b in (("iso_identity", 1), ("joint_qaware", 1), ("iso_identity", 2), ("joint_qaware", 2)):
        T = CTiers(C, base, (b, b + 1)); extra = 32.0 / C.d
        C.row(base=base, B=b, variant="codes_only", bits_total=float(b), **T.eval(np.full(C.n, b, np.int8)))
        C.row(base=base, B=b, variant="codes+factor", bits_total=b + extra, **T.eval(np.full(C.n, b, np.int8), "item_unbiased"))
        bits = bits_random(C, (b, b + 1, extra), C.seed)                            # extra bits spread over random items
        C.row(base=base, B=b, variant="codes+random_extra_bits", bits_total=float(bits.mean()), **T.eval(bits, "val0"))   # no per-item float: memory-equal


@D("Q04", "per-dimension-group factors: G = 1, 2, 4, 8 unbiased factors per item (G floats) for iso 1-bit and joint 1-bit")
def q04(C):
    for base, b in (("iso_identity", 1), ("joint_qaware", 1)):
        e = C.enc(base, b); d = C.d; Qm = e.qmap(C.Qall); off = C.Qall @ e.muf
        for G in (1, 2, 4, 8):
            gs = np.array_split(np.arange(d), G); Z = np.empty((C.n, d), np.float16)
            for s in range(0, C.n, 131072):
                X = C.X[s:s + 131072]; Y = e.transform(X); Yh = e.encode(X)
                for g in gs:
                    ip = (Y[:, g] * Yh[:, g]).sum(1); y2 = (Y[:, g] ** 2).sum(1)
                    Z[s:s + len(X)][:, g] = Yh[:, g] * (y2 / np.maximum(ip, 1e-3 * y2 + 1e-30))[:, None]
            I, _ = topk(Qm, Z, 100, off); C.row(base=base, B=b, G=G, floats_per_item=G, **C.evaluate(I))


@D("Q05", "error sketch: m sign bits of <y - f yhat, u_k> (random u_k) + one scale; score += scale * sum_k sign_k <q', u_k> / m")
def q05(C):
    rng = np.random.default_rng(C.seed)
    for base, b in (("iso_identity", 1), ("joint_qaware", 1)):
        T, _ = single(C, base, b); f, rn = resid_norm(T, b); e = T.e[b]; Qm, off = T.Qm[b], T.off[b]
        C.row(base=base, B=b, m=0, **C.evaluate(scored_topk(C, T, b, f)))
        for m in (8, 16, 32):
            U = np.linalg.qr(rng.standard_normal((C.d, m)))[0].astype(F32); Z = np.empty((C.n, C.d), np.float16)
            for s in range(0, C.n, 131072):
                X = C.X[s:s + 131072]; Y = e.transform(X); Yh = T.Yh[b][s:s + len(X)].astype(F32) * f[s:s + len(X), None].astype(F32)
                R = Y - Yh; P = R @ U; sg = np.sign(P); sc = np.abs(P).mean(1, keepdims=True)
                Z[s:s + len(X)] = Yh + (sc * sg) @ U.T                         # reconstructed residual from the sketch
            I, _ = topk(Qm, Z, 100, off); C.row(base=base, B=b, m=m, extra_bits_per_dim=float((m + 32) / C.d), **C.evaluate(I))


@D("Q06", "factor quantised to 2 / 4 / 8 bits (log-uniform grid) vs float32: is a 1-byte calibration enough?")
def q06(C):
    for base, b in (("iso_identity", 1), ("iso_identity", 2), ("rand", 2)):
        T, _ = single(C, base, b); f, _ = resid_norm(T, b); lf = np.log(np.maximum(f, 1e-6)); lo, hi = np.quantile(lf, [0.001, 0.999])
        C.row(base=base, B=b, factor_bits=0, **C.evaluate(scored_topk(C, T, b, np.ones(C.n))))
        for fb in (2, 4, 8):
            L = 2 ** fb; q = np.clip(np.round((lf - lo) / max(hi - lo, 1e-12) * (L - 1)), 0, L - 1); fq = np.exp(lo + q / (L - 1) * (hi - lo))
            C.row(base=base, B=b, factor_bits=fb, **C.evaluate(scored_topk(C, T, b, fq)))
        C.row(base=base, B=b, factor_bits=32, **C.evaluate(scored_topk(C, T, b, f)))


@D("Q07", "diagnostic: spread of the unbiased factor across items (CV, quantiles) and its correlation with propensity / norm, per level")
def q07(C):
    from .dirs_d import emp
    from scipy.stats import spearmanr
    p = emp(C); nr = np.linalg.norm(C.X, axis=1)
    for base in ("iso_identity", "rand", "joint_qaware"):
        T = CTiers(C, base, (1, 2, 3))
        for b in (1, 2, 3):
            f, rn = resid_norm(T, b); q = np.quantile(f, [0.01, 0.5, 0.99])
            C.row(base=base, B=b, f_cv=float(f.std() / f.mean()), f_q01=float(q[0]), f_med=float(q[1]), f_q99=float(q[2]),
                  rho_f_propensity=float(spearmanr(f, p)[0]), rho_f_norm=float(spearmanr(f, nr)[0]),
                  f_ratio_mean_hi_vs_lo=float(f[p >= np.median(p)].mean() / f[p < np.median(p)].mean()))


@D("Q08", "does the factor subsume RC-Clip? kappa sweep with and without the unbiased factor, iso / rand / joint at B = 1, 2")
def q08(C):
    for base in ("iso_identity", "rand", "joint_qaware"):
        for b in (1, 2):
            for k in (1.0, 1.25, 1.5, 2.0):
                if base == "iso_identity" and k != 1.0 and b == 1: continue
                T, u = single(C, base, b, k)
                for cal in ("none", "item_unbiased"): C.row(base=base, B=b, kappa=k, cal=cal, **T.eval(u, cal))


@D("Q09", "k-dependence of the factor's gain: recall@1 / @10 / @100 (codes only), iso 1/2-bit and rand 2-bit")
def q09(C):
    for base, b in (("iso_identity", 1), ("iso_identity", 2), ("rand", 2)):
        T, u = single(C, base, b)
        for cal in ("none", "item_unbiased"):
            I = T.topk(u, cal)[C.nv:]
            C.row(base=base, B=b, cal=cal, **{f"r{k}": float(recall_rows(I, C.gt, k).mean() / k) for k in (1, 10, 100)})


@D("Q10", "probabilistic candidate lists: rank the top-400 by z = (s_hat - tau_L) / sigma_j (per-item sigma, tau_L = estimated L-th score), L = 50 / 100; recall@100 and rerank")
def q10(C):
    """Note: ranking by Phi(z / c) equals ranking by z for every c > 0, and with tau at rank 10 the top-10 SET is unchanged
    by construction; the knob that matters is the list boundary tau_L, so only candidate-list metrics can move."""
    from .dirs_l import in_list
    for base, b in (("iso_identity", 1), ("joint_qaware", 1)):
        T, _ = single(C, base, b); f, rn = resid_norm(T, b); I0 = scored_topk(C, T, b, f, K=400)
        C.row(base=base, B=b, rank="mean", r100_in_list100=in_list(I0[C.nv:, :100], C.gt, 100), **C.evaluate(I0[:, :100]))
        Y = T.Yh[b].astype(F32) * f[:, None].astype(F32); Qm, off = T.Qm[b], T.off[b]; qn = np.linalg.norm(Qm, axis=1)
        S = gather_scores(Qm, Y, I0, off).astype(np.float64); sig = np.maximum(qn[:, None] * rn[I0] / np.sqrt(C.d), 1e-12)
        for L in (50, 100):
            z = (S - S[:, L - 1:L]) / sig; I = np.take_along_axis(I0, np.argsort(-z, 1, kind="stable")[:, :100], 1)
            C.row(base=base, B=b, rank=f"z_tau{L}", r100_in_list100=in_list(I[C.nv:], C.gt, 100), **C.evaluate(I))
