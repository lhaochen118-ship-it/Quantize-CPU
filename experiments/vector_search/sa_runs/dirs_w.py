"""Family W (round 3): robust quantisation for non-Gaussian coordinates (the MSMARCO error floor).

Round-2 smoke: on msm (e5-small, d=384) the joint code at kappa = 1 had a score-error floor (RMSE flat from 2 to 4 bits,
rerank recall 0.906 vs iso 0.987); at kappa = 2 it went away. The clip table is Gaussian (alpha_b * sigma_i), and the
items that get SELECTED are the ones with large values on the leading (high-bit) joint coordinates, i.e. exactly the
ones that get clipped. W measures the tails (W01, W18), and tests robust alternatives to the Gaussian clip / levels /
allocation / decoder (W02-W17), then assembles them into joint+ (W19, W20).

Conventions. Base code = joint_qaware (joint basis W, reverse water-filling bits, random rotation inside equal-bit
blocks). In the joint coordinates the query metric is ~identity (a_i = E q'_i^2 ~ 1), so squared coordinate error =
expected squared score error. Every knob is chosen on Q_val (r10_val); Q_test only reports. "Label-free" fits use
calibration queries Q_cal[:2000] (exact top-k on X), never Q_val / Q_test. Memory: bits_total = bits per item including
side info (32 bits per stored float, 4 bits for a quantised factor); per-coordinate tables (scales, levels, decoder
matrices, PQ codebooks) are codebooks, amortised over n (not per item)."""
import numpy as np
from scipy.special import ndtr
from scipy.stats import kurtosis, skew, spearmanr
from .directions import D
from .dirs_b import transform_chunks, enc_scale, lloyd
from .dirs_c import joint_enc
from .baselines import AVQPQ, OPQ, eta_of
from qvs.core import Encoder, allocate_bits, quantize_codes, second_moment
from qvs.methods import joint_basis
from qvs.sa import topk, recall_rows, gather_scores, build_any, boundary_sigma

F32 = np.float32
KG = (1.0, 1.25, 1.5, 2.0, 2.5)                       # global kappa grid (val choice)
LAMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)                 # ridge grid for per-dimension gains (W11; E09 grid edge fixed)


# ---------------------------------------------------------------- shared helpers
def chunks(n, c=131072):
    for s in range(0, n, c): yield s, min(n, s + c)


def rsample(C, m=100_000, seed=1):
    rng = np.random.default_rng(seed); return np.sort(rng.choice(C.n, min(m, C.n), replace=False))


def rsub(R, m, seed=7):
    """A random subset of m indices of R (rsample returns SORTED indices, so R[:m] would be the low-index items)."""
    return np.sort(np.asarray(R)[np.random.default_rng(seed).permutation(len(R))[:min(m, len(R))]])


def calib_top(C, nq=2000, k=100):
    """Exact top-k of calibration queries Q_cal[:nq] (label-free)."""
    Q = np.ascontiguousarray(C.Qc[:nq]); I, V = topk(Q, C.X, k); return Q, I, V


def sel_items(I, cap=100_000):
    """Items selected by calibration queries (union of their exact top-k), subsampled to cap."""
    u = np.unique(I.ravel())
    return np.sort(np.random.default_rng(2).choice(u, cap, replace=False)) if len(u) > cap else u


def jenc(C, B, kappa=1.0, seed=None):
    return C.enc("joint_qaware", B, kappa, seed=seed)


def yfull(e, X):
    return transform_chunks(e, X, lambda Y: Y)


def qz(Yf, bits, scale):
    out = np.empty_like(Yf)
    for s, t in chunks(len(Yf)): out[s:t] = quantize_codes(Yf[s:t], bits, np.asarray(scale))[1]
    return out


def uq1(y, b, c):
    """Uniform midrise quantise-dequantise of one column (b bits clamped to 0..8, range +-c)."""
    b = int(min(max(b, 0), 8))
    if b == 0: return np.zeros_like(y)
    L = 1 << b; st = 2.0 * float(c) / L
    k = np.clip(np.floor(y / st) + L // 2, 0, L - 1); return ((k - L // 2 + 0.5) * st).astype(y.dtype)


def tables_dec(e, X, tables):
    """Per-coordinate scalar quantiser given by tables[i] = (thresholds (L-1,), levels (L,)) or None (0 bits)."""
    def f(Y):
        Z = np.zeros_like(Y)
        for i, t in enumerate(tables):
            if t is not None: Z[:, i] = t[1][np.searchsorted(t[0], Y[:, i])]
        return Z
    return transform_chunks(e, X, f)


def cond_means(y, thr):
    """Conditional mean of y in each cell of the sorted thresholds (fallback: cell midpoint / edge)."""
    L = len(thr) + 1; a = np.searchsorted(thr, y)
    num = np.bincount(a, y, L); den = np.bincount(a, minlength=L)
    fb = np.r_[thr[:1], (thr[1:] + thr[:-1]) / 2, thr[-1:]] if L > 1 else np.zeros(1)
    return np.where(den > 0, num / np.maximum(den, 1), fb)


def qsorted(ys_sorted, p):
    """Linear-interpolated quantiles of a pre-sorted column at probabilities p."""
    m = len(ys_sorted); x = np.clip(np.asarray(p, np.float64), 0, 1) * (m - 1)
    lo = np.floor(x).astype(int); hi = np.minimum(lo + 1, m - 1); f = x - lo
    return ys_sorted[lo] * (1 - f) + ys_sorted[hi] * f


def qweights(e, Sq):
    """a_i = E_q q'_i^2 of the coded coordinates (= 1 in the joint basis up to the eigenvalue floor)."""
    Qf = e.Qf.astype(np.float64); return ((Sq @ Qf) * Qf).sum(0)


def gexc(alphas, b):
    """Gaussian exceedance P(|z| > alpha_b) of the clip table."""
    return float(2 * ndtr(-alphas[int(min(b, 8))]))


def qclip_scale(e, Ys, t, alphas):
    """Empirical clip per coordinate: quantile of |y_i| at exceedance t * P_gauss(|z| > alpha_{b_i}) (t = 1: the Gaussian
    table's tail probability, but measured on the real tail)."""
    sc = np.asarray(e.scale, np.float64).copy()
    for b in np.unique(e.bits):
        if b == 0: continue
        cols = np.nonzero(e.bits == b)[0]; p = min(0.5, t * gexc(alphas, b))
        sc[cols] = np.quantile(np.abs(Ys[:, cols]), 1 - p, axis=0)
    return np.maximum(sc, 1e-12)


def kurt_cols(Ys):
    return np.nan_to_num(kurtosis(Ys.astype(np.float64), axis=0), nan=0.0)


def kurt_summary(e, Ys):
    k = kurt_cols(Ys); b = np.asarray(e.bits); c = b > 0
    return dict(kurt_max=float(k[c].max()) if c.any() else 0.0, kurt_med=float(np.median(k[c])) if c.any() else 0.0,
                kurt_bitw=float((k * b).sum() / max(b.sum(), 1)), kurt_topbits=float(k[b == b.max()].mean()),
                n_kurt_gt1=int((k[c] > 1).sum()), n_kurt_gt5=int((k[c] > 5).sum()))


def ev(C, e, Yh):
    """Standard metrics + per-test-query recall@10 (for paired bootstrap)."""
    Qm, Y, off = C.scores_fn(e, Yh); I, _ = topk(Qm, Y, 100, off)
    return C.evaluate(I), recall_rows(I[C.nv:], C.gt, 10) / 10.0


def score_err(C, e, Yh, k=100):
    """Score error of the code on each analysis test query's exact top-k (diagnostic, no selection): RMSE, slope and
    intercept of estimated vs exact score."""
    Iex, Vex = C.ex; Qa = C.Qt[:C.nana]
    est = gather_scores(e.qmap(Qa), Yh, Iex[:, :k], Qa @ e.muf); tru = Vex[:, :k]
    E = (est - tru).astype(np.float64); A = np.c_[tru.ravel(), np.ones(tru.size)]
    coef, *_ = np.linalg.lstsq(A, est.ravel().astype(np.float64), rcond=None)
    return dict(rmse_top100=float(np.sqrt(np.mean(E ** 2))), slope_top100=float(coef[0]), icpt_top100=float(coef[1]))


def pick(res, key="r10_val"):
    """res: list of (param, metrics); first strict maximum of r10_val (ties -> earlier = default)."""
    best = res[0]
    for r in res[1:]:
        if r[1][key] > best[1][key] + 1e-12: best = r
    return best


def gain_fit(C, e, Yh, lams, cal, qchunk=100):
    """E09-style per-dimension gains: ridge regression of the exact score on per-dimension contributions q'_i * yhat_i over
    calibration (query, exact top-100 item) pairs; lambda relative to tr(G)/d. Returns {lam: g}."""
    Q, I, V = cal; Qm = e.qmap(Q).astype(F32); off = Q @ e.muf; dd = Yh.shape[1]
    G = np.zeros((dd, dd)); h = np.zeros(dd)
    for s in range(0, len(Q), qchunk):
        F = (Qm[s:s + qchunk, None, :] * Yh[I[s:s + qchunk]]).reshape(-1, dd).astype(np.float64)
        y = (V[s:s + qchunk] - off[s:s + qchunk, None]).reshape(-1).astype(np.float64)
        G += F.T @ F; h += F.T @ y
    tr = np.trace(G) / dd
    return {lam: np.linalg.solve(G + lam * tr * np.eye(dd), h).astype(F32) for lam in lams}


def item_stats(e, X, Yh):
    n = len(Yh); ip = np.empty(n); n2 = np.empty(n); y2 = np.empty(n)
    for s, t in chunks(n):
        Y = e.transform(X[s:t]); Z = Yh[s:t]
        ip[s:t] = (Y * Z).sum(1); n2[s:t] = (Z * Z).sum(1); y2[s:t] = (Y * Y).sum(1)
    return ip, n2, y2


def factor_q(ip, n2, y2, kind, fbits=4):
    """Per-vector factor (LS: <y,yh>/|yh|^2; unbiased: |y|^2/<y,yh>) quantised to fbits on a log-uniform grid between the
    0.1% / 99.9% quantiles (2 floats of codebook)."""
    f = ip / np.maximum(n2, 1e-30) if kind == "ls" else y2 / np.maximum(ip, 1e-3 * y2 + 1e-30)
    lf = np.log(np.maximum(f, 1e-6)); lo, hi = np.quantile(lf, [0.001, 0.999]); L = 2 ** fbits
    q = np.clip(np.round((lf - lo) / max(hi - lo, 1e-12) * (L - 1)), 0, L - 1)
    return np.exp(lo + q / (L - 1) * (hi - lo)).astype(F32)


def bits_of(C, e, extra=0.0):
    return float(np.sum(e.bits)) + extra


# ---------------------------------------------------------------- joint+ (W19 / W20)
KAPS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
QT = (0.1, 0.3, 1.0)                                  # selection favours less clipping than the Gaussian tail


def clip_sc(e, Ys, clip, alphas):
    return np.asarray(e.scale, np.float64) * clip[1] if clip[0] == "kappa" else qclip_scale(e, Ys, clip[1], alphas)


def jenc_total(C, T):
    """Joint code with exactly T bits per item (integer; asserted)."""
    e = jenc(C, T / C.d); assert int(np.sum(e.bits)) == int(T), (int(np.sum(e.bits)), T); return e


def plus_variant(C, e, Yf, Ys, clip, lam, fk, cal):
    """A joint+ variant with fixed (already chosen) settings on encoder e (gain refitted with the chosen lambda, factor
    recomputed): used for the memory-equal factor arm and the leave-one-out ablations (no re-selection)."""
    Yh = qz(Yf, e.bits, clip_sc(e, Ys, clip, C.alphas))
    if lam is not None: Yh = Yh * gain_fit(C, e, Yh, (lam,), cal)[lam]
    if fk is not None:
        ip, n2, y2 = item_stats(e, C.X, Yh); Yh = Yh * factor_q(ip, n2, y2, fk)[:, None]
    return Yh


def joint_plus(C, T, cal, log=True, label="W19"):
    """joint+ at a total of exactly T bits per item (side info included):
    stage 1 clip (global kappa over KAPS or empirical-quantile clip over QT), stage 2 per-dimension gain, each kept only if
    r10_val strictly improves; stage 3 the 4-bit per-vector factor, MEMORY-EQUAL: the factor arm is rebuilt on a joint
    code of T - 4 bits (same clip setting and lambda) and must beat the T-bit arm without a factor on Q_val.
    Also returns the references joint (kappa = 1) and joint_kval (kappa chosen on Q_val over KAPS), both at T bits."""
    e = jenc_total(C, T); Yf = yfull(e, C.X); R = rsample(C, 200_000); Ys = Yf[R]; base = np.asarray(e.scale, np.float64)
    out = {"T": int(T)}; res = []; kres = []
    for kap in KAPS:
        m, rt = ev(C, e, qz(Yf, e.bits, base * kap)); res.append((("kappa", kap), m, rt)); kres.append((kap, m, rt))
        if log: C.row(dirn=label, B=T / C.d, stage="clip", cand=f"kappa={kap}", bits_total=float(T), **m)
    for t in QT:
        m, rt = ev(C, e, qz(Yf, e.bits, qclip_scale(e, Ys, t, C.alphas))); res.append((("qclip", t), m, rt))
        if log: C.row(dirn=label, B=T / C.d, stage="clip", cand=f"qclip_t={t}", bits_total=float(T), **m)
    out["joint"] = (kres[0][1], kres[0][2], float(T))
    kb = kres[0]
    for r in kres[1:]:
        if r[1]["r10_val"] > kb[1]["r10_val"] + 1e-12: kb = r
    out["joint_kval"] = (kb[1], kb[2], float(T)); out["kappa_val"] = kb[0]
    best = res[0]
    for r in res[1:]:
        if r[1]["r10_val"] > best[1]["r10_val"] + 1e-12: best = r
    clip = best[0]; Yh = qz(Yf, e.bits, clip_sc(e, Ys, clip, C.alphas)); cur = best[1:]
    gs = gain_fit(C, e, Yh, LAMS, cal); lam = None
    for l in LAMS:
        m, rt = ev(C, e, Yh * gs[l])
        if log: C.row(dirn=label, B=T / C.d, stage="gain", cand=f"ridge={l:g}", clip=f"{clip[0]}={clip[1]}", bits_total=float(T), **m)
        if m["r10_val"] > cur[0]["r10_val"] + 1e-12: lam, cur = l, (m, rt)
    del Yh
    nofac = cur                                                    # best T-bit arm without a factor
    e4 = jenc_total(C, T - 4); Yf4 = yfull(e4, C.X); Ys4 = Yf4[R]; fk = None
    Yh4 = plus_variant(C, e4, Yf4, Ys4, clip, lam, None, cal); ip, n2, y2 = item_stats(e4, C.X, Yh4)
    for kind in ("ls", "unbiased"):
        m, rt = ev(C, e4, Yh4 * factor_q(ip, n2, y2, kind)[:, None])
        if log: C.row(dirn=label, B=T / C.d, stage="factor4", cand=kind, code_bits=float(T - 4), bits_total=float(T), **m)
        if m["r10_val"] > cur[0]["r10_val"] + 1e-12: fk, cur = kind, (m, rt)
    del Yh4
    if fk is None: del Yf4, Ys4; fe, fYf, fYs = e, Yf, Ys
    else: del Yf, Ys; fe, fYf, fYs = e4, Yf4, Ys4
    out.update(final=(cur[0], cur[1], float(T)), nofac=(nofac[0], nofac[1], float(T)), clip=clip, lam=lam, fk=fk,
               e=fe, Yf=fYf, Ys=fYs, code_bits=float(np.sum(fe.bits)), bits_total=float(T))
    return out


def contrast_rows(C, B, pairs, rng):
    """pairs: (name, (metrics, per-query r10, bits_total) of arm a, same of arm b). Asserts equal memory."""
    for nm, a, b in pairs:
        assert abs(a[2] - b[2]) < 1e-9, (nm, a[2], b[2])
        md, lo, hi = paired_ci(a[1], b[1], rng)
        assert np.isfinite([md, lo, hi, a[0]["r10"], b[0]["r10"]]).all(), (nm, md, lo, hi)   # review 3: no silent NaN
        # review 3: explicit sign verdict + ratio of test r10 (a / b), so tables need no re-derivation
        verdict = "a>b" if lo > 0 else ("a<b" if hi < 0 else "tie")
        C.row(B=B, contrast=nm, bits_total_a=a[2], bits_total_b=b[2], r10_a=a[0]["r10"], r10_b=b[0]["r10"],
              r10_ratio_a_over_b=float(a[0]["r10"] / max(b[0]["r10"], 1e-12)), mean_delta=md, ci_lo=lo, ci_hi=hi,
              significant=bool(lo > 0 or hi < 0), verdict=verdict)


# ---------------------------------------------------------------- W01-W20
@D("W01", "diagnosis: skew / kurtosis / clip-exceedance per joint coordinate (all vs selected items); which coordinates carry the error")
def w01(C):
    cal = calib_top(C); bnd = sel_items(cal[1]); R = rsample(C, 100_000)
    kr = kurt_cols(C.X[rsub(R, 50000)].astype(np.float64))
    C.row(view="raw_coordinates", kurt_raw_max=float(kr.max()), kurt_raw_med=float(np.median(kr)), n_sel_items=int(len(bnd)),
          norm_cv=float(np.std(np.linalg.norm(C.X[R], axis=1)) / np.mean(np.linalg.norm(C.X[R], axis=1))))
    for B in (1, 2, 4):
        e = jenc(C, B); sc = np.asarray(e.scale, np.float64); act = e.bits > 0; a = qweights(e, C.Sq)
        Ya = e.transform(C.X[R]); Yb = e.transform(C.X[bnd]); Ea = e.encode(C.X[R]) - Ya; Eb = e.encode(C.X[bnd]) - Yb
        ca = (np.abs(Ya) > sc) & act; cb = (np.abs(Yb) > sc) & act
        ka, kb = kurt_cols(Ya), kurt_cols(Yb); sa = np.nan_to_num(skew(Ya.astype(np.float64), axis=0))
        sd = np.sqrt(np.maximum(Ya.var(0), 1e-30)); shift = Yb.mean(0) / sd; vr = Yb.var(0) / sd ** 2
        ea = (a * Ea.astype(np.float64) ** 2).mean(0); eb = (a * Eb.astype(np.float64) ** 2).mean(0)
        eca = (a * np.where(ca, Ea, 0).astype(np.float64) ** 2).mean(0); ecb = (a * np.where(cb, Eb, 0).astype(np.float64) ** 2).mean(0)
        o = np.argsort(-eb); top5b = float(eb[o[:5]].sum() / eb.sum()); top5a = float(np.sort(ea)[::-1][:5].sum() / ea.sum())
        m, _ = C.eval_enc(e)
        C.row(view="summary", B=B, a_mean=float(a.mean()), a_min=float(a.min()), a_max=float(a.max()),
              kurt_all_max=float(ka[act].max()), kurt_all_med=float(np.median(ka[act])), n_kurt_gt1=int((ka[act] > 1).sum()),
              n_kurt_gt5=int((ka[act] > 5).sum()), kurt_sel_max=float(kb[act].max()), skew_abs_max=float(np.abs(sa[act]).max()),
              clipfrac_all=float(ca[:, act].mean()), clipfrac_sel=float(cb[:, act].mean()),
              clipfrac_gauss_bitw=float(np.mean([gexc(C.alphas, b) for b in e.bits[act]])),
              sel_shift_max=float(np.abs(shift[act]).max()), sel_var_ratio_max=float(vr[act].max()),
              err_all=float(ea.sum()), err_sel=float(eb.sum()), clip_share_all=float(eca.sum() / ea.sum()), clip_share_sel=float(ecb.sum() / eb.sum()),
              top5_err_share_all=top5a, top5_err_share_sel=top5b,
              rho_kurt_err_sel=float(np.nan_to_num(spearmanr(ka[act], eb[act])[0])) if act.sum() > 2 else 0.0,
              rho_bits_errsel=float(np.nan_to_num(spearmanr(e.bits, eb)[0])), r10=m["r10"], r10_val=m["r10_val"], r10_rerank100=m["r10_rerank100"])
        for rnk, i in enumerate(o[:10]):
            C.row(view="top_err_coord", B=B, rank=rnk, coord=int(i), bits=int(e.bits[i]), var=float(sd[i] ** 2), kurt_all=float(ka[i]),
                  kurt_sel=float(kb[i]), skew_all=float(sa[i]), clip_all=float(ca[:, i].mean()), clip_sel=float(cb[:, i].mean()),
                  sel_shift=float(shift[i]), sel_var_ratio=float(vr[i]), err_share_all=float(ea[i] / ea.sum()),
                  err_share_sel=float(eb[i] / eb.sum()), clip_share_sel_coord=float(ecb[i] / max(eb[i], 1e-30)))


@D("W02", "kappa* per B on a fine grid (1..3, + 3.5 / 4 edge guard) for joint, chosen on Q_val; does kappa* track the coordinate kurtosis?")
def w02(C):
    R = rsample(C, 100_000)
    for B in (1, 2, 3, 4):
        e = jenc(C, B); Yf = yfull(e, C.X); base = np.asarray(e.scale, np.float64); res = []
        for kap in (1.0, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0):   # 3.5 / 4: grid-edge guard
            Yh = qz(Yf, e.bits, base * kap); m, _ = ev(C, e, Yh); res.append((kap, m))
            C.row(B=B, kappa=kap, bits_total=bits_of(C, e), **m, **score_err(C, e, Yh))
        kv, mv = pick(res); kt = max(res, key=lambda r: r[1]["r10"])
        C.row(summary=1, B=B, kappa_star_val=kv, r10_at_val=mv["r10"], r10_kappa1=res[0][1]["r10"], gain_test=mv["r10"] - res[0][1]["r10"],
              oracle=False, on_grid_edge=bool(kv in (1.0, 4.0)), **kurt_summary(e, Yf[R]))
        C.row(summary="oracle", B=B, kappa_best_test=kt[0], r10_best_test=kt[1]["r10"], oracle=True)
        del Yf


@D("W03", "empirical per-coordinate quantile clip (exceedance t x Gaussian tail, t on Q_val) vs Gaussian table x global kappa")
def w03(C):
    R = rsample(C, 200_000)
    for B in (1, 2, 4):
        e = jenc(C, B); Yf = yfull(e, C.X); Ys = Yf[R]; base = np.asarray(e.scale, np.float64); fam = {}
        for kap in KG + (3.0,):
            m, _ = ev(C, e, qz(Yf, e.bits, base * kap)); fam.setdefault("gauss_kappa", []).append((kap, m))
            C.row(B=B, family="gauss_kappa", param=kap, bits_total=bits_of(C, e), **m)
        for t in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            sc = qclip_scale(e, Ys, t, C.alphas); m, _ = ev(C, e, qz(Yf, e.bits, sc)); fam.setdefault("qclip_matched", []).append((t, m))
            C.row(B=B, family="qclip_matched", param=t, mean_ratio_to_gauss=float(np.mean(sc[e.bits > 0] / base[e.bits > 0])), bits_total=bits_of(C, e), **m)
        for q in (0.99, 0.999, 0.9999):
            sc = np.maximum(np.quantile(np.abs(Ys), q, axis=0), 1e-12); m, _ = ev(C, e, qz(Yf, e.bits, sc)); fam.setdefault("qclip_fixed", []).append((q, m))
            C.row(B=B, family="qclip_fixed", param=q, bits_total=bits_of(C, e), **m)
        for f, res in fam.items():
            p, m = pick(res); C.row(summary=1, B=B, family=f, param_val=p, r10=m["r10"], r10_val=m["r10_val"], r10_rerank100=m["r10_rerank100"])
        del Yf, Ys


@D("W04", "empirical Lloyd-Max levels per joint coordinate (all items / 50-50 mix with selected items) vs uniform (kappa 1 / kappa_val)")
def w04(C):
    R = rsample(C, 100_000); bnd = sel_items(calib_top(C)[1], 50_000)
    for B in (1, 2, 3, 4):
        e = jenc(C, B); Yf = yfull(e, C.X); base = np.asarray(e.scale, np.float64); res = []
        for kap in KG:
            m, _ = ev(C, e, qz(Yf, e.bits, base * kap)); res.append((kap, m)); C.row(B=B, arm="uniform", kappa=kap, bits_total=bits_of(C, e), **m)
        kv, mv = pick(res); C.row(B=B, arm="uniform_kappa_val", kappa=kv, summary=1, **mv)
        del Yf
        Ys = e.transform(C.X[R]); Ym = np.r_[e.transform(C.X[rsub(R, len(bnd))]), e.transform(C.X[bnd])]
        for name, S in (("lloyd_all", Ys), ("lloyd_mix_selected", Ym)):
            tabs = []
            for i, b in enumerate(e.bits):
                if b == 0: tabs.append(None); continue
                lv = lloyd(S[:, i], 1 << int(min(b, 8))); tabs.append(((lv[1:] + lv[:-1]) / 2, lv))
            Yh = tables_dec(e, C.X, tabs); m, _ = ev(C, e, Yh)
            # review 2: Lloyd has no val-tuned knob; the equal-freedom reference is arm=uniform kappa=1 (uniform_kappa_val has more)
            C.row(B=B, arm=name, calib="label-free fit, no Q_val knob", bits_total=bits_of(C, e), **m, **score_err(C, e, Yh))


@D("W05", "companding: per-coordinate empirical CDF -> Gaussian -> uniform levels, conditional-mean decoding, vs uniform")
def w05(C):
    R = rsample(C, 100_000)
    for B in (1, 2, 3, 4):
        e = jenc(C, B); Ys = e.transform(C.X[R]); Ss = np.sort(Ys, 0); base = np.asarray(e.scale, np.float64)
        ru, rc = [], []
        for kap in (1.0, 1.5, 2.0):
            Yh = enc_scale(e, C.X, base * kap); m, _ = ev(C, e, Yh); ru.append((kap, m))
            C.row(B=B, arm="uniform", kappa=kap, bits_total=bits_of(C, e), **m)
            tabs = []
            for i, b in enumerate(e.bits):
                if b == 0: tabs.append(None); continue
                L = 1 << int(min(b, 8)); al = C.alphas[int(min(b, 8))] * kap; st = 2 * al / L
                thr = qsorted(Ss[:, i], ndtr(-al + st * np.arange(1, L)))
                tabs.append((thr, cond_means(Ys[:, i].astype(np.float64), thr)))
            Yh = tables_dec(e, C.X, tabs); m, _ = ev(C, e, Yh); rc.append((kap, m))
            C.row(B=B, arm="compand", kappa=kap, bits_total=bits_of(C, e), **m, **score_err(C, e, Yh))
        for nm, res in (("uniform", ru), ("compand", rc)):
            k, m = pick(res); C.row(summary=1, B=B, arm=nm, kappa_val=k, r10=m["r10"], r10_val=m["r10_val"], r10_rerank100=m["r10_rerank100"])


def proxy_state(C, e, nq=500, k=200):
    """Label-free sigma_b proxy: exact top-k of calibration queries Q_cal[:nq], the coded coordinates of those items."""
    Q = np.ascontiguousarray(C.Qc[:nq]); I, V = topk(Q, C.X, k)
    items, Il = np.unique(I, return_inverse=True); Il = Il.reshape(I.shape)
    return e.qmap(Q).astype(np.float64), V.astype(np.float64), e.transform(C.X[items]), Il


def proxy_E(Qm, Err, Il, qc=50):
    E = np.empty(Il.shape)
    for s in range(0, len(Il), qc): E[s:s + qc] = np.einsum("qd,qkd->qk", Qm[s:s + qc], Err[Il[s:s + qc]].astype(np.float64))
    return E


@D("W06", "per-coordinate kappa chosen by the label-free sigma_b proxy (coordinate descent) vs global kappa (proxy / Q_val)")
def w06(C):
    G = (1.0, 0.75, 1.25, 1.5, 2.0, 2.5, 3.0); R = rsample(C, 50_000)
    for B in (1, 2, 4):
        e = jenc(C, B); base = np.asarray(e.scale, np.float64); res = []
        for kap in G:
            m, _ = ev(C, e, enc_scale(e, C.X, base * kap)); res.append((kap, m)); C.row(B=B, arm="global", kappa=kap, **m)
        kv, mv = pick(res)
        Qm, V, Yi, Il = proxy_state(C, e); act = np.nonzero(e.bits > 0)[0]
        obj = lambda E: float(np.mean(boundary_sigma(V, E)[0]))
        errk = lambda i, k: (uq1(Yi[:, i], e.bits[i], base[i] * k) - Yi[:, i]).astype(np.float64)
        gobj = {}
        for kap in G:
            Err = np.zeros_like(Yi)
            for i in act: Err[:, i] = errk(i, kap)
            gobj[kap] = obj(proxy_E(Qm, Err, Il))
        kp = min(G, key=lambda k: gobj[k])
        Err = np.zeros(Yi.shape)
        for i in act: Err[:, i] = errk(i, kp)
        E0 = proxy_E(Qm, Err, Il)
        # per-bit-level groups
        kg = {int(b): kp for b in np.unique(e.bits[act])}; E = E0.copy(); cur = obj(E)
        for b in kg:
            cols = act[e.bits[act] == b]
            for kc in G:
                if kc == kg[b]: continue
                dE = proxy_E(Qm[:, cols], np.stack([errk(i, kc) - errk(i, kg[b]) for i in cols], 1), Il)
                o = obj(E + dE)
                if o < cur - 1e-12: cur, kg[b], E = o, kc, E + dE
        kgrp = np.array([kg.get(int(b), 1.0) for b in e.bits])
        # per coordinate (2 passes, start from the global proxy choice)
        kc_ = np.full(C.d, kp); E = E0.copy(); cur = obj(E)
        for _ in range(2):
            for i in act:
                ecur = errk(i, kc_[i]); best = None
                for kc in G:
                    if kc == kc_[i]: continue
                    En = E + Qm[:, i:i + 1] * (errk(i, kc) - ecur)[Il]; o = obj(En)
                    if o < cur - 1e-12: cur, best, Ebest = o, kc, En
                if best is not None: kc_[i], E = best, Ebest
        ka = kurt_cols(e.transform(C.X[R]))
        for nm, kv_ in (("global_proxy", np.full(C.d, kp)), ("group_proxy", kgrp), ("coord_proxy", kc_)):
            m, _ = ev(C, e, enc_scale(e, C.X, base * kv_))
            C.row(B=B, arm=nm, kappa_mean=float(kv_[act].mean()), frac_kappa_gt1=float((kv_[act] > 1).mean()),
                  rho_kappa_kurt=float(np.nan_to_num(spearmanr(kv_[act], ka[act])[0])) if len(set(kv_[act])) > 1 else 0.0, **m)  # review 2: NaN guard
        # review 2: key renamed (was r10_val_choice, but the value is the TEST r10 of the val-chosen kappa)
        C.row(summary=1, B=B, kappa_val=kv, r10_at_val_choice=mv["r10"], r10_val=mv["r10_val"], kappa_proxy=kp,
              proxy_obj=";".join(f"{k}:{gobj[k]:.4g}" for k in G), group_kappas=";".join(f"{b}:{k}" for b, k in sorted(kg.items())))


@D("W07", "heavy-tailed coordinates kept exact (r = 1, 2, 4 floats; by kurtosis or by selected-item error) vs the same memory as code bits")
def w07(C):
    cal = calib_top(C); bnd = sel_items(cal[1], 50_000); R = rsample(C, 100_000); done = {}
    for B in (1, 2, 4):
        e = jenc(C, B); Yh = e.encode(C.X); base_bt = bits_of(C, e)
        m, _ = ev(C, e, Yh); C.row(B=B, arm="joint", r=0, bits_total=base_bt, **m)
        ka = kurt_cols(e.transform(C.X[R])); Yb = e.transform(C.X[bnd]); eb = ((e.encode(C.X[bnd]) - Yb).astype(np.float64) ** 2).mean(0)
        for crit, sc in (("kurtosis", ka), ("sel_err", eb)):
            o = np.argsort(-sc)
            for r in (1, 2, 4):
                sel = o[:r]; bt = base_bt - float(e.bits[sel].sum()) + 32 * r
                old = Yh[:, sel].copy()
                for s, t in chunks(C.n): Yh[s:t, sel] = e.transform(C.X[s:t])[:, sel]
                m, _ = ev(C, e, Yh); Yh[:, sel] = old
                C.row(B=B, arm="exact_coords", crit=crit, r=r, coords=",".join(map(str, sel.tolist())), freed_bits=int(e.bits[sel].sum()),
                      kurt_sel=",".join(f"{ka[i]:.2f}" for i in sel), bits_total=bt, **m)
                key = int(round(bt))
                if key not in done:
                    e2 = jenc(C, key / C.d); done[key] = ev(C, e2, e2.encode(C.X))[0]
                C.row(B=B, arm="code_bits_same_memory", crit=crit, r=r, bits_total=float(key), **done[key])
        del Yh


def greedy_tab(Dt, total, bmax=8):
    """Greedy bit allocation on an arbitrary distortion table Dt (d, bmax+1); exact if convex, a heuristic otherwise."""
    import heapq
    d = len(Dt); b = np.zeros(d, int); h = [(-(Dt[i, 0] - Dt[i, 1]), i) for i in range(d)]; heapq.heapify(h)
    for _ in range(int(min(total, bmax * d))):
        g, i = heapq.heappop(h); b[i] += 1
        if b[i] < bmax: heapq.heappush(h, (-(Dt[i, b[i]] - Dt[i, b[i] + 1]), i))
    return b


@D("W08", "bit allocation from the empirical distortion D_i(b) measured on a sample (b = 0..8, greedy) vs the Gaussian formula")
def w08(C):
    W, _ = joint_basis(C.Sx, C.Sq); Wi = np.linalg.inv(W); s_ = np.maximum(np.diag(W @ C.Sx @ W.T), 1e-30)
    a_ = np.diag(Wi.T @ C.Sq @ Wi); Sxt = W @ C.Sx @ W.T
    R = rsample(C, 50_000); Z = ((C.X[R] - C.mu.astype(F32)) @ W.T.astype(F32)).astype(F32); sg = np.sqrt(s_)
    KS = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
    De = np.zeros((C.d, 9)); Do = np.zeros((C.d, 9)); Ko = np.ones((C.d, 9))
    for i in range(C.d):
        z = Z[:, i]; De[i, 0] = Do[i, 0] = a_[i] * float(np.mean(z.astype(np.float64) ** 2))
        for b in range(1, 9):
            ms = [float(np.mean((uq1(z, b, C.alphas[b] * sg[i] * k) - z).astype(np.float64) ** 2)) for k in KS]
            De[i, b] = a_[i] * ms[1]; j = int(np.argmin(ms)); Do[i, b] = a_[i] * ms[j]; Ko[i, b] = KS[j]
    for B in (1, 2, 4):
        total = int(round(B * C.d)); bg = allocate_bits(a_ * s_, total, C.deltas, 8)
        be = greedy_tab(De, total); bo = greedy_tab(Do, total)
        arms = (("gauss_formula_rot", bg, True, None), ("empirical_D_rot", be, True, None), ("gauss_formula_norot", bg, False, None),
                ("empirical_D_norot", be, False, None), ("empirical_D_optclip_norot", bo, False, Ko))
        for nm, bits, br, ko in arms:
            e = Encoder(W, bits, C.mu, Sxt, C.alphas, block_rotate=br, rng=np.random.default_rng(C.seed))
            Yh = e.encode(C.X) if ko is None else enc_scale(e, C.X, C.alphas[np.minimum(bits, 8)] * sg * ko[np.arange(C.d), np.minimum(bits, 8)])
            m, _ = ev(C, e, Yh)
            C.row(B=B, arm=nm, bits_changed=int(np.abs(bits - bg).sum()), max_bits=int(bits.max()), n_zero_bit=int((bits == 0).sum()),
                  bits_total=float(bits.sum()), **m)


@D("W09", "free decoding gain: predict 0-bit coordinates from the decoded coded ones (ridge, linear / + squares) vs zero")
def w09(C):
    R = rsample(C, 60_000, seed=4); Rh = R[1::6]; Rf = np.sort(np.setdiff1d(R, Rh))   # 5/6 fit, 1/6 held out
    assert len(Rh) > 0 and len(Rf) > 0, (len(Rh), len(Rf))                         # review 2 (Q23)
    for B in (1, 2):
        e = jenc(C, B); zero = np.nonzero(e.bits == 0)[0]; cod = np.nonzero(e.bits > 0)[0]
        if len(zero) == 0 or len(cod) == 0:
            C.row(B=B, note="no 0-bit (or no coded) coordinates: nothing to predict", n_zero_bit=int(len(zero))); continue
        Yh = e.encode(C.X); m0, _ = ev(C, e, Yh); C.row(B=B, arm="zero_fill", n_zero_bit=int(len(zero)), bits_total=bits_of(C, e), **m0)
        topc = cod[np.argsort(-np.asarray(e.scale)[cod])[:64]]
        feats = {"linear": lambda Z: np.c_[Z[:, cod], np.ones(len(Z), F32)],
                 "linear+squares64": lambda Z: np.c_[Z[:, cod], Z[:, topc] ** 2, np.ones(len(Z), F32)]}
        Yf_, Yhf = e.transform(C.X[Rf]), e.encode(C.X[Rf]); Yt_, Yht = e.transform(C.X[Rh]), e.encode(C.X[Rh])
        res = []
        for fn, f in feats.items():
            F = f(Yhf).astype(np.float64); G = F.T @ F; H = F.T @ Yf_[:, zero].astype(np.float64); tr = np.trace(G) / len(G)
            for lam in (1e-4, 1e-2, 1.0):
                M = np.linalg.solve(G + lam * tr * np.eye(len(G)), H).astype(F32)
                r2 = 1 - float(((Yt_[:, zero] - f(Yht) @ M) ** 2).sum() / max((Yt_[:, zero] ** 2).sum(), 1e-30))
                Z = Yh.copy()
                for s, t in chunks(C.n): Z[s:t, zero] = f(Yh[s:t]) @ M
                m, _ = ev(C, e, Z); del Z; res.append(((fn, lam), m))
                C.row(B=B, arm="predict_zero_bits", features=fn, ridge=lam, r2_zero_energy_heldout=r2, bits_total=bits_of(C, e), **m)
        p, m = pick([(("none", 0), m0)] + res)
        C.row(summary=1, B=B, choice=f"{p[0]}:{p[1]}", r10=m["r10"], r10_zero_fill=m0["r10"], r10_val=m["r10_val"])
        del Yh


@D("W10", "joint linear MMSE decoder yhat' = yhat M + c (ridge, learned on a sample; folds into the query map) vs per-coordinate decoding")
def w10(C):
    R = rsample(C, 60_000, seed=5); Rh = R[1::6]; Rf = np.sort(np.setdiff1d(R, Rh))   # 5/6 fit, 1/6 held out
    assert len(Rh) > 0 and len(Rf) > 0, (len(Rh), len(Rf))                         # review 2 (Q23)
    for B in (1, 2, 4):
        e = jenc(C, B); Yh = e.encode(C.X); m0, _ = ev(C, e, Yh); res = [(("none", 0), m0)]
        C.row(B=B, arm="per_coordinate", bits_total=bits_of(C, e), **m0)
        Y1, H1 = e.transform(C.X[Rf]), e.encode(C.X[Rf]); Y2, H2 = e.transform(C.X[Rh]), e.encode(C.X[Rh])
        mse0 = float(((Y2 - H2).astype(np.float64) ** 2).sum(1).mean())
        # per-coordinate affine (diagonal) decoder
        Hc = H1 - H1.mean(0); g = (Hc * (Y1 - Y1.mean(0))).sum(0) / np.maximum((Hc ** 2).sum(0), 1e-30); c = Y1.mean(0) - g * H1.mean(0)
        Z = Yh * g.astype(F32) + c.astype(F32); m, _ = ev(C, e, Z); del Z; res.append((("diag_affine", 0), m))
        C.row(B=B, arm="diag_affine", mse_heldout=float(((Y2 - (H2 * g + c)).astype(np.float64) ** 2).sum(1).mean()), mse_heldout_base=mse0, **m)
        F = np.c_[H1, np.ones(len(H1), F32)].astype(np.float64); G = F.T @ F; Hm = F.T @ Y1.astype(np.float64); tr = np.trace(G) / len(G)
        for lam in (1e-6, 1e-4, 1e-2):
            M = np.linalg.solve(G + lam * tr * np.eye(len(G)), Hm).astype(F32)
            mse = float(((Y2 - (H2 @ M[:-1] + M[-1])).astype(np.float64) ** 2).sum(1).mean())
            Z = np.empty_like(Yh)
            for s, t in chunks(C.n): Z[s:t] = Yh[s:t] @ M[:-1] + M[-1]
            m, _ = ev(C, e, Z); del Z; res.append((("full", lam), m))
            C.row(B=B, arm="joint_linear", ridge=lam, mse_heldout=mse, mse_heldout_base=mse0, offdiag_energy=float(
                (np.abs(M[:-1]) ** 2).sum() - (np.diag(M[:-1]) ** 2).sum()) / max(float((np.diag(M[:-1]) ** 2).sum()), 1e-30), **m)
        p, m = pick(res); C.row(summary=1, B=B, choice=f"{p[0]}:{p[1]}", r10=m["r10"], r10_base=m0["r10"], r10_val=m["r10_val"])
        del Yh


@D("W11", "per-dimension gains (E09) with an extended ridge grid 1e-6..1e-2 (fixes the grid edge), lambda chosen on Q_val")
def w11(C):
    cal = calib_top(C)
    for meth, B in (("joint_qaware", 1), ("joint_qaware", 2), ("joint_qaware", 4), ("rand", 2)):
        e = C.enc(meth, B); Yh = e.encode(C.X); m0, _ = ev(C, e, Yh); res = [("none", m0)]
        C.row(method=meth, B=B, ridge="none", **m0)
        gs = gain_fit(C, e, Yh, LAMS, cal)
        for lam in LAMS:
            g = gs[lam]; m, _ = ev(C, e, Yh * g); res.append((lam, m))
            C.row(method=meth, B=B, ridge=lam, gain_min=float(g[e.bits > 0].min()), gain_max=float(g[e.bits > 0].max()), **m)
        p, m = pick(res)
        C.row(summary=1, method=meth, B=B, ridge_val=str(p), on_grid_edge=bool(p in (LAMS[0], LAMS[-1])), r10=m["r10"],
              r10_none=m0["r10"], gain=m["r10"] - m0["r10"])
        del Yh


_UT = {}


def unif_table(Lmax=256):
    """MSE-optimal clip alpha(L) and normalised MSE delta(L) of the uniform quantiser with L levels on N(0, 1), L = 1..Lmax
    (numerical integration on a fine grid; L = 2^b reproduces the Gaussian clip table)."""
    if Lmax in _UT: return _UT[Lmax]
    z = np.linspace(-9, 9, 9001); w = np.exp(-z * z / 2); w /= w.sum()
    al = np.zeros(Lmax + 1); dl = np.ones(Lmax + 1)

    def mse(c, L):
        st = (2 * c / L)[:, None]; k = np.clip(np.floor(z[None] / st + L / 2), 0, L - 1)
        return (((z[None] - (k - L / 2 + 0.5) * st) ** 2) * w[None]).sum(1)
    for L in range(2, Lmax + 1):
        cg = np.linspace(0.3, 7, 135); v = mse(cg, L); j = int(np.argmin(v))
        cf = np.linspace(cg[max(j - 1, 0)], cg[min(j + 1, len(cg) - 1)], 41); v = mse(cf, L); j = int(np.argmin(v))
        al[L], dl[L] = cf[j], v[j]
    _UT[Lmax] = (al, dl); return al, dl


@D("W12", "fractional rates (C02 mixed-radix L_i levels, numerically exact Gaussian distortion table) in the joint basis vs integer bits")
def w12(C):
    al, dl = unif_table(256)
    W, _ = joint_basis(C.Sx, C.Sq); s_ = np.diag(W @ C.Sx @ W.T); Wi = np.linalg.inv(W); a_ = np.diag(Wi.T @ C.Sq @ Wi); w = a_ * s_
    sg = np.sqrt(np.maximum(s_, 1e-30))
    C.row(diag="table_check", alpha_L2_4_256=f"{al[2]:.3f},{al[4]:.3f},{al[256]:.3f}", gauss_table_1_2_8=f"{C.alphas[1]:.3f},{C.alphas[2]:.3f},{C.alphas[8]:.3f}")
    for B in (1.0, 1.5, 2.0, 2.5, 3.0):
        L = np.ones(C.d, int); used = 0.0; budget = B * C.d
        step = lambda L: np.log2(L + 1) - np.log2(L)
        gain = np.where(L < 256, w * (dl[L] - dl[np.minimum(L + 1, 256)]) / step(L), -np.inf)
        while True:
            i = int(np.argmax(gain))
            if not np.isfinite(gain[i]) or used + step(L[i]) > budget + 1e-9: break
            used += step(L[i]); L[i] += 1
            gain[i] = w[i] * (dl[L[i]] - dl[L[i] + 1]) / step(L[i]) if L[i] < 256 else -np.inf
        e = Encoder(W, np.ones(C.d, int), C.mu, W @ C.Sx @ W.T, C.alphas, block_rotate=False)
        sc = al[L] * sg

        def f(Y):
            st = 2 * sc / L; k = np.floor(np.clip(Y / np.maximum(st, 1e-30) + L / 2, 0, L - 1e-6))
            Z = (k - L / 2 + 0.5) * st; Z[:, L == 1] = 0; return Z.astype(F32)
        m, _ = ev(C, e, transform_chunks(e, C.X, f))
        C.row(B=B, arm="mixed_radix_norot", rate=float(np.log2(L).sum() / C.d), bits_total=float(np.ceil(np.log2(L).sum())), maxL=int(L.max()),
              n_nonpow2=int(((L & (L - 1)) != 0).sum()), **m)
        e2 = joint_enc(C, C.Sx, C.Sq, B, 1.0, C.seed, block_rotate=False); m, _ = ev(C, e2, e2.encode(C.X))
        C.row(B=B, arm="int_bits_norot", bits_total=float(e2.bits.sum()), **m)
        e3 = jenc(C, B); m, _ = ev(C, e3, e3.encode(C.X)); C.row(B=B, arm="int_bits_rot (joint)", bits_total=float(e3.bits.sum()), **m)


@D("W13", "subtractive dither at 1-3 bits (pseudo-random, seeded per 131072-item chunk: regenerable, no storage) vs plain rounding, kappa on Q_val for both")
def w13(C):
    for B in (1, 2, 3):
        e = jenc(C, B); base = np.asarray(e.scale, np.float64); act = e.bits > 0
        Lb = np.where(act, 2.0 ** np.minimum(e.bits, 8), 1.0); ru, rd = [], []
        for kap in (1.0, 1.5, 2.0, 2.5):
            sc = base * kap; Yh = enc_scale(e, C.X, sc); m, _ = ev(C, e, Yh); ru.append((kap, m))
            C.row(B=B, arm="plain", kappa=kap, bits_total=bits_of(C, e), **m)
            st = (2 * sc / Lb).astype(F32)

            def f(Y, s0=[0]):
                rng = np.random.default_rng([C.seed, 77, s0[0]]); s0[0] += 1
                U = ((rng.random(Y.shape, dtype=F32) - 0.5) * st) * act
                return quantize_codes(Y + U, e.bits, sc)[1] - U * act
            Yh = transform_chunks(e, C.X, f); m, _ = ev(C, e, Yh); rd.append((kap, m))
            C.row(B=B, arm="subtractive_dither", kappa=kap, bits_total=bits_of(C, e), **m, **score_err(C, e, Yh))
        for nm, res in (("plain", ru), ("subtractive_dither", rd)):
            k, m = pick(res); C.row(summary=1, B=B, arm=nm, kappa_val=k, r10=m["r10"], r10_val=m["r10_val"], r10_rerank100=m["r10_rerank100"])


@D("W14", "random rotation inside equal-bit blocks after joint (C07) on/off: tails (kurtosis of coded coordinates) and recall, 3 seeds")
def w14(C):
    R = rsample(C, 30_000)
    for B in (1, 2, 3, 4):
        for br in (False, True):
            e = joint_enc(C, C.Sx, C.Sq, B, 1.0, C.seed, block_rotate=br); ks = kurt_summary(e, e.transform(C.X[R]))
            base = np.asarray(e.scale, np.float64); res = []
            for kap in (1.0, 1.5, 2.0):
                Yh = enc_scale(e, C.X, base * kap); m, _ = ev(C, e, Yh); res.append((kap, m))
                C.row(B=B, block_rotate=br, rot_seed=C.seed, kappa=kap, **ks, **m)
            k, m = pick(res); C.row(summary=1, B=B, block_rotate=br, kappa_val=k, r10=m["r10"], r10_val=m["r10_val"], r10_rerank100=m["r10_rerank100"])
        for sd in (C.seed + 1, C.seed + 2):
            e = joint_enc(C, C.Sx, C.Sq, B, 1.0, sd, block_rotate=True); m, _ = ev(C, e, e.encode(C.X))
            C.row(B=B, block_rotate=True, rot_seed=sd, kappa=1.0, **kurt_summary(e, e.transform(C.X[R])), **m)


def ycols(e, X, cols):
    out = np.empty((len(X), len(cols)), F32)
    for s, t in chunks(len(X)): out[s:t] = e.transform(X[s:t])[:, cols]
    return out


@D("W15", "optimal 1-bit thresholds / levels on the joint coordinates that have exactly 1 bit (others unchanged; fixes E08's design)")
def w15(C):
    R = rsample(C, 100_000)
    for B in (1, 2):
        e = jenc(C, B); cols = np.nonzero(e.bits == 1)[0]
        if len(cols) == 0: C.row(B=B, note="no 1-bit coordinates", n_1bit=0); continue
        Ys = e.transform(C.X[R])[:, cols].astype(np.float64); Yh = e.encode(C.X); Yc = ycols(e, C.X, cols)
        m, _ = ev(C, e, Yh); C.row(B=B, arm="default (0 threshold, +-c/2 levels)", n_1bit=int(len(cols)), **m)
        med = np.median(Ys, 0)
        lv0 = np.stack([[y[y < 0].mean() if (y < 0).any() else 0.0, y[y >= 0].mean() if (y >= 0).any() else 0.0] for y in Ys.T])
        lvm = np.stack([[y[y < t].mean() if (y < t).any() else t, y[y >= t].mean()] for y, t in zip(Ys.T, med)])
        ll = np.stack([lloyd(y, 2) for y in Ys.T])
        old = Yh[:, cols].copy()
        for nm, thr, lv in (("zero_thr_condmean", np.zeros(len(cols)), lv0), ("median_thr_condmean", med, lvm),
                            ("lloyd2", ll.mean(1), ll)):
            Yh[:, cols] = np.where(Yc >= thr.astype(F32), lv[:, 1].astype(F32), lv[:, 0].astype(F32))
            m, _ = ev(C, e, Yh); C.row(B=B, arm=nm, n_1bit=int(len(cols)), mean_abs_median_over_sd=float(np.mean(np.abs(med) / Ys.std(0))), **m)
        Yh[:, cols] = old; del Yh, Yc


@D("W16", "joint on L2-normalised items (+ the norm as one float) vs joint on raw items at the same memory")
def w16(C):
    nr = np.linalg.norm(C.X, axis=1).astype(F32); cv = float(nr.std() / max(nr.mean(), 1e-30))
    U = (C.X / np.maximum(nr, 1e-30)[:, None]).astype(F32); muu = U.mean(0).astype(np.float64); Sxu = second_moment(U, muu)
    C.row(diag="norms", norm_cv=cv, norm_min=float(nr.min()), norm_max=float(nr.max()),
          note="normalised data: the split only spends 32 bits" if cv < 1e-3 else "")
    for B in (1, 2, 4):
        e = jenc(C, B); m, _ = ev(C, e, e.encode(C.X)); C.row(B=B, arm="raw", bits_total=bits_of(C, e), **m)
        e2 = jenc(C, (B * C.d + 32) / C.d); m, _ = ev(C, e2, e2.encode(C.X)); C.row(B=B, arm="raw+32bits_of_code", bits_total=bits_of(C, e2), **m)
        eu = build_any("joint_qaware", Sxu, C.Sq, muu, B, C.alphas, C.deltas, np.random.default_rng(C.seed)); Yu = eu.encode(U) * nr[:, None]
        Qm = np.c_[eu.qmap(C.Qall), C.Qall @ eu.muf].astype(F32); I, _ = topk(Qm, np.c_[Yu, nr].astype(F32), 100); del Yu
        C.row(B=B, arm="normalised+norm_float", bits_total=bits_of(C, eu, 32), **C.evaluate(I))


@D("W17", "query-aware centring: centre = E[x] projected on the query subspace (99% energy) vs E[x] vs 0 vs mean of selected items")
def w17(C):
    w, Uq = np.linalg.eigh(C.Sq); o = np.argsort(-w); cum = np.cumsum(w[o]) / w.sum(); r = int(np.searchsorted(cum, 0.99) + 1)
    P = Uq[:, o[:r]]; bnd = sel_items(calib_top(C)[1])
    cents = (("data_mean", C.mu), ("query_proj_mean", P @ (P.T @ C.mu)), ("zero", np.zeros(C.d)),
             ("selected_mean", C.X[bnd].mean(0).astype(np.float64)))
    for B in (1, 2, 4):
        e0 = jenc(C, B)                                                       # default joint: basis, rotation, bits, clip
        for nm, c in cents:
            dm = C.mu - c; Sxc = C.Sx + np.outer(dm, dm)
            e = build_any("joint_qaware", Sxc, C.Sq, c, B, C.alphas, C.deltas, np.random.default_rng(C.seed))
            sh = (dm.astype(F32) @ e.Tf).astype(np.float64); var = np.diag(e.T @ C.Sx @ e.T.T)
            m, _ = ev(C, e, e.encode(C.X))
            C.row(B=B, center=nm, arm="rebuilt (basis, bits, clip follow the centre)", query_rank99=r,
                  frac_bits_changed=float(np.mean(np.sort(e.bits) != np.sort(e0.bits))), bits_l1_change=int(np.abs(np.sort(e.bits) - np.sort(e0.bits)).sum()),
                  shift_energy_ratio=float((sh ** 2).sum() / max(var.sum(), 1e-30)),
                  center_dist_from_mean=float(np.linalg.norm(dm) / max(np.linalg.norm(C.mu), 1e-30)), bits_total=bits_of(C, e), **m)
            if nm == "data_mean": continue
            ec = Encoder(e0.T, e0.bits, c, e0.T @ C.Sx @ e0.T.T, C.alphas, block_rotate=False)   # same W, rotation, bits, clip scales
            assert np.allclose(ec.scale, e0.scale, rtol=1e-4)
            m, _ = ev(C, ec, ec.encode(C.X))
            C.row(B=B, center=nm, arm="centre only (W, bits, clip of the default joint)", bits_total=bits_of(C, ec), **m)


@D("W18", "error-floor decomposition: coordinate MSE and score RMSE split into clip / granular / dropped (0-bit) parts per B, kappa 1 vs 2")
def w18(C):
    R = rsample(C, 50_000); bnd = sel_items(calib_top(C)[1], 50_000)
    Iex, _ = C.ex; Qa = C.Qt[:C.nana]; items, Il = np.unique(Iex[:, :100], return_inverse=True); Il = Il.reshape(len(Qa), 100)
    prev = {}
    for B in (1, 2, 3, 4, 6, 8):
        for kap in (1.0, 2.0):
            e = jenc(C, B, kap); sc = np.asarray(e.scale, np.float64); act = e.bits > 0; a = qweights(e, C.Sq); out = {}
            for nm, idx in (("random", R), ("selected", bnd), ("test_top100", items)):
                Y = e.transform(C.X[idx]); E = e.encode(C.X[idx]) - Y
                clip = (np.abs(Y) > sc) & act; parts = {"clip": np.where(clip, E, 0), "gran": np.where(~clip & act, E, 0), "drop": np.where(~act, E, 0)}
                if nm != "test_top100":
                    tot = float((a * E.astype(np.float64) ** 2).sum(1).mean())
                    out[f"mse_{nm}"] = tot
                    for p, Ep in parts.items(): out[f"share_{p}_{nm}"] = float((a * Ep.astype(np.float64) ** 2).sum(1).mean() / max(tot, 1e-30))
                else:
                    Qm = e.qmap(Qa)
                    for p, Ep in parts.items(): out[f"score_rmse_{p}"] = float(np.sqrt(np.mean(gather_scores(Qm, Ep.astype(F32), Il) ** 2)))
            Yh = e.encode(C.X); m, _ = ev(C, e, Yh); se = score_err(C, e, Yh); del Yh
            ratio = se["rmse_top100"] / prev[kap] if kap in prev else None; prev[kap] = se["rmse_top100"]
            C.row(B=B, method="joint_qaware", kappa=kap, rmse_ratio_vs_prev_B=ratio, **out, **se, **m)
        e = C.enc("iso_identity", B); Yh = e.encode(C.X); m, _ = ev(C, e, Yh)
        C.row(B=B, method="iso_identity", kappa=1.0, **score_err(C, e, Yh), **m); del Yh


@D("W19", "joint+ = joint + clip (kappa* / quantile, on Q_val) + per-dimension gain + 4-bit per-vector factor, memory-equal, vs joint (kappa_val / 1); leave-one-out ablations")
def w19(C):
    cal = calib_top(C); rng = np.random.default_rng(C.seed)
    for B in (1, 2, 4):
        T = int(round(B * C.d)); J = joint_plus(C, T, cal, label="W19"); e = J["e"]; mf = J["final"][0]
        C.row(summary=1, B=B, arm="joint (kappa=1)", bits_total=float(T), **J["joint"][0])
        C.row(summary=1, B=B, arm="joint (kappa on Q_val)", kappa=J["kappa_val"], bits_total=float(T), **J["joint_kval"][0])
        C.row(summary=1, B=B, arm="joint+", clip=f"{J['clip'][0]}={J['clip'][1]}", ridge=str(J["lam"]), factor=str(J["fk"]),
              code_bits=J["code_bits"], bits_total=J["bits_total"], **mf)
        contrast_rows(C, B, (("joint+ - joint(kappa_val) [primary]", J["final"], J["joint_kval"]),
                             ("joint+ - joint(kappa=1) [secondary]", J["final"], J["joint"])), rng)
        Yf, Ys = J["Yf"], J["Ys"]
        for drop in ("clip", "gain", "factor"):
            if (drop == "clip" and J["clip"] == ("kappa", 1.0)) or (drop == "gain" and J["lam"] is None) or (drop == "factor" and J["fk"] is None):
                C.row(B=B, arm=f"joint+ minus {drop}", note="component not chosen on Q_val: same as joint+", bits_total=J["bits_total"], **mf); continue
            if drop == "factor":                                   # = the best T-bit arm without a factor (same memory)
                C.row(B=B, arm="joint+ minus factor", note="T-bit code, clip + gain", bits_total=float(T), **J["nofac"][0]); continue
            clip = ("kappa", 1.0) if drop == "clip" else J["clip"]; lam = None if drop == "gain" else J["lam"]
            m, _ = ev(C, e, plus_variant(C, e, Yf, Ys, clip, lam, J["fk"], cal))
            C.row(B=B, arm=f"joint+ minus {drop}", code_bits=float(np.sum(e.bits)), bits_total=float(T), **m)
        del J, Yf, Ys


class LinMap:
    """Duck-typed encoder for Ctx.scores_fn: score = (q @ Qf) . yhat + q . mu."""
    def __init__(self, Qf, mu):
        self.Qf = np.ascontiguousarray(Qf, F32); self.muf = np.asarray(mu, F32)

    def qmap(self, Q): return np.asarray(Q, F32) @ self.Qf


def padc(Z, dp):
    Z = np.asarray(Z, F32); return Z if Z.shape[1] == dp else np.pad(Z, ((0, 0), (0, dp - Z.shape[1])))


OPQ_MAX_NSUB, AVQ_MAX_NSUB = 384, 64     # cost caps (measured, 2 threads: OPQ fit ~4.4 s per sub-space on 20k items; AVQ encode
                                         # ~1.8e-5 s per item per sub-space): beyond them the arm is skipped and a row says so
AVQ_TUNE_MAX = 25_000_000                # AVQ threshold T tuned on Q_val over {0.1, 0.2, 0.3} only if n * nsub <= this; else T = 0.2


def pq_baselines(C, nbytes, m=20_000):
    """Faithful OPQ (centred) and AVQ-PQ (uncentred) at nbytes bytes per item (8-bit sub-codebooks, dims zero-padded to a
    multiple of the number of sub-spaces), trained on a random sample of m items. AVQ's threshold T is chosen on Q_val when
    affordable. Returns ({name: (metrics, per-query r10, bits_total)}, extra rows, nsub, padded dim)."""
    nb = int(nbytes); dp = -(-C.d // nb) * nb; R = rsample(C, m, seed=3); mu = C.mu.astype(F32); out = {}; rows = []
    if nb > OPQ_MAX_NSUB and nb > AVQ_MAX_NSUB: return out, rows, nb, dp
    Yh = np.empty((C.n, dp), F32)
    if nb <= OPQ_MAX_NSUB:
        o = OPQ(nb, 8, outer=10, inner=4, seed=C.seed).fit(padc(C.X[R] - mu, dp))
        for s, t in chunks(C.n): Yh[s:t] = o.decode(o.encode_rot(padc(C.X[s:t] - mu, dp) @ o.R))
        out["opq"] = ev(C, LinMap(o.R[:C.d], mu), Yh) + (8.0 * nb,)
    if nb <= AVQ_MAX_NSUB:
        Ts = (0.1, 0.2, 0.3) if C.n * nb <= AVQ_TUNE_MAX else (0.2,); res = []
        for T_ in Ts:
            a = AVQPQ(nb, 8, eta=eta_of(T_, C.d), iters=6, seed=C.seed).fit(padc(C.X[R], dp))
            for s, t in chunks(C.n): Yh[s:t] = a.decode(a.encode(padc(C.X[s:t], dp)))
            r = ev(C, LinMap(np.eye(C.d, dp), np.zeros(C.d)), Yh); res.append((T_, r))
            rows.append(dict(arm="avq_pq_T", avq_T=T_, **r[0]))
        tb = res[0]
        for r in res[1:]:
            if r[1][0]["r10_val"] > tb[1][0]["r10_val"] + 1e-12: tb = r
        out["avq_pq"] = tb[1] + (8.0 * nb,)
        rows.append(dict(arm="avq_pq_T_choice", avq_T=tb[0], avq_T_tuned=len(Ts) > 1))
    del Yh
    return out, rows, nb, dp


def paired_ci(a, b, rng, nb=2000):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64); bs = d[rng.integers(0, len(d), (nb, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


@D("W20", "joint+ at 1 / 1.5 / 2 / 3 / 4 bits (total = 8 x floor(B d / 8) bits, memory-equal with PQ) vs joint (kappa_val / 1) and the best matched-byte PQ baseline: paired bootstrap CI")
def w20(C):
    cal = calib_top(C); rng = np.random.default_rng(C.seed)
    for B in (1.0, 1.5, 2.0, 3.0, 4.0):
        nbytes = max(1, int(np.floor(B * C.d / 8 + 1e-9))); T = 8 * nbytes          # every arm has exactly T bits per item
        J = joint_plus(C, T, cal, log=False); del J["Yf"], J["Ys"], J["e"]
        C.row(B=B, arm="joint (kappa=1)", bits_total=float(T), **J["joint"][0])
        C.row(B=B, arm="joint (kappa on Q_val)", kappa=J["kappa_val"], bits_total=float(T), **J["joint_kval"][0])
        C.row(B=B, arm="joint+", clip=f"{J['clip'][0]}={J['clip'][1]}", ridge=str(J["lam"]), factor=str(J["fk"]), code_bits=J["code_bits"],
              bits_total=J["bits_total"], **J["final"][0])
        bl, extra, nb, dp = pq_baselines(C, nbytes)
        for r in extra: C.row(B=B, pq_nsub=nb, bits_total=float(T), **r)
        for k, (m, _, bt) in bl.items():
            C.row(B=B, arm=k, bits_total=bt, codebook_floats=256 * dp, pq_nsub=nb, pq_dim_padded=dp, train_items=min(C.n, 20_000), **m)
        for k, cap in (("opq", OPQ_MAX_NSUB), ("avq_pq", AVQ_MAX_NSUB)):
            if k not in bl: C.row(B=B, arm=k, skipped=f"cost: {nb} sub-spaces > cap {cap}", pq_nsub=nb)
        pairs = [("joint+ - joint(kappa_val) [primary]", J["final"], J["joint_kval"]), ("joint+ - joint(kappa=1) [secondary]", J["final"], J["joint"])]
        if bl:
            bk = max(bl, key=lambda k: (bl[k][0]["r10_val"], k == "opq"))
            pairs += [(f"joint+ - {bk} (best baseline on Q_val)", J["final"], bl[bk]), (f"joint(kappa_val) - {bk}", J["joint_kval"], bl[bk])]
        contrast_rows(C, B, pairs, rng)
        del J
