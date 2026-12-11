"""Family Y (round 3): the boundary-noise law (sigma_b) as a unified theory of recall.

Round 1 (A01/A03/A05) and round 2 (N01-N10) found that recall@10 of scalar codes is ordered by sigma_b, the residual
score noise on each query's exact top-300 after removing the part linear in the true score. Y asks whether ONE law
covers every code family (scalar, iso / RaBitQ-style, PQ, OPQ, anisotropic PQ), every k, n, d, IVF, query precision and
rerank depth, and whether it predicts recall on codes / settings it was NOT fitted on.

Prediction protocol used throughout (no Q_test label ever enters a predictor that is scored on Q_test):
* law inputs are measured on Q_val (exact top-300 of Q_val computed here) or are label-free (GT-free sigma from the
  code's own error statistics + the code's own score profile);
* any fitted law is fitted on (Q_val input, Q_val recall) of TRAINING codes / settings and scored on the Q_test recall of
  HELD-OUT codes / settings (leave-one-family-out = LOFO, leave-one-B-out, leave-one-d-out, smallest-n -> larger n);
* columns ending in `_t` (sb_med_t, z_t, pred0_t, act_t) are measured on the analysis queries test[:nana] with their exact
  ground truth: they describe the law (oracle inputs, labelled oracle=1 where they are used as predictions).
Law forms: zero-parameter closed form P(item j of the true top-k survives) = Phi((s_j - tau) / (sqrt2 sigma)),
tau = midpoint of exact ranks L, L+1 (dirs_n.formula_recall); universal curve r = 1 / (1 + exp(a + b log z)),
z = median_q sigma_b / (s_10 - s_20) (2 parameters, least squares) and its isotonic (decreasing) counterpart.
Cross-dataset: every code of a panel is a row with point=1 (z_v, r10_val, r10, fam). `cross_dataset(rows)` fits on all
datasets but one and predicts the held-out one; inside a job, Y02 / Y18 / Y20 do the same with rows of earlier jobs
found under $Y_PRIOR (a directory with dir_Y*.json of other datasets), if set.
Memory accounting (Q20): bits_total per item includes per-item side floats (iso norm / RaBitQ factor = 32 bits,
IVF list id = log2 nlist); codebooks and rotations are recorded separately in side_fixed_bits (not divided by n)."""
import os, glob, json, time, heapq
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import spearmanr, skew, kurtosis
from scipy.optimize import least_squares
from .directions import D
from .dirs_g import subctx
from .dirs_h import Lin, PQ, ext_rabitq, ytrans, sample, chunks, ivf
from .dirs_n import formula_recall, sample_err, hits_in, iso_dec
from .dirs_e import corrected
from .dirs_c import alpha_L
from .dirs_b import transform_chunks
from .baselines import AVQPQ, OPQ, eta_of
from qvs.core import random_orthogonal, Encoder, allocate_bits, second_moment
from qvs.methods import joint_basis
from qvs.sa import topk, recall_rows, gather_scores, boundary_sigma, build_any

F32 = np.float32
NTRAIN = 20_000          # PQ / OPQ / AVQ codebooks are trained on this many items (recorded as ntrain; cost, rule 9)
OPQ_OUTER = 6            # OPQ: Procrustes rounds (baselines default 10; cost)
AVQ_T, AVQ_ITERS = 0.2, 3  # AVQ: ScaNN threshold T -> eta = eta_of(T, d); alternating rounds (baselines default 6)
SCALAR = {"scalar_rand": "rand", "scalar_pca": "pca_qaware", "scalar_joint": "joint_qaware", "iso": "iso_identity"}
PQFAM = ("pq", "opq", "avq")


def S_(fam, Bs, ks=(1.0,)):
    """Scalar specs; kappa != 1 is dropped where it cannot change the ranking (uniform 1-bit rand = sign code, Q13)."""
    return [(fam, SCALAR[fam], B, k) for B in Bs for k in ks if not (k != 1.0 and B == 1 and fam == "scalar_rand")]


PANEL_FULL = (S_("scalar_rand", (1, 2, 3), (1.0, 1.5)) + S_("scalar_pca", (1, 2), (1.0, 1.5)) + S_("scalar_joint", (1, 2, 3), (1.0, 1.5))
              + S_("iso", (1, 2, 3)) + [("rabitq", "iso_unbiased", B, 1.0) for B in (1, 2, 3)] + [("rabitq", "ext_rabitq", B, 1.0) for B in (2, 3)]
              + [("pq", "pq_rand", B, 1.0) for B in (1, 2)] + [("opq", "opq", B, 1.0) for B in (1, 2)] + [("avq", "avq", B, 1.0) for B in (1, 2)])
PANEL_CORE = [s for s in PANEL_FULL if s[0] not in ("opq", "avq")]
PANEL_MED = [s for s in PANEL_FULL if s[3] == 1.0]


# ---------------------------------------------------------------- small utilities
def _py(v):
    if isinstance(v, np.bool_): return bool(v)
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, np.floating): return float(v)
    return v


def row(C, **kw):
    C.row(**{k: _py(v) for k, v in kw.items() if not k.startswith("_")})


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0: return float("nan")
    return float(spearmanr(x[ok], y[ok])[0])


def summ(err, pre=""):
    e = np.asarray(err, float); e = e[np.isfinite(e)]
    if not len(e): return {f"{pre}n_pts": 0}
    return {f"{pre}mae": float(np.abs(e).mean()), f"{pre}max": float(np.abs(e).max()), f"{pre}bias": float(e.mean()), f"{pre}n_pts": int(len(e))}


_VEX = {}


def vex(C):
    """Exact top-300 (indices, scores) of Q_val, cached per context object."""
    h = _VEX.get(id(C))
    if h is None or h[0] is not C:
        h = (C, topk(C.Qv, C.X, min(300, C.n))); _VEX[id(C)] = h
    return h[1]


def drop(C):
    _VEX.pop(id(C), None)


# ---------------------------------------------------------------- law fits
def fit_curve(x, y, kind="logit"):
    """Monotone recall curve r(x). logit: r = 1/(1+exp(a+b x)) (least squares); iso: decreasing isotonic; lin: a + b x."""
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0: return None
    if kind == "iso":
        # review fix: iso_dec is DECREASING; for an increasing predictor (pred0_v, free_v) it gave a flat, wrong fit
        # (Y02 t2i pred0_v_iso MAE 0.149 vs logit 0.017). Direction from the training points' own Spearman sign.
        sg = -1.0 if rho(x, y) > 0 else 1.0
        f = iso_dec(sg * x, y); return lambda z: np.asarray(f(sg * np.asarray(z, float)), float)
    if kind == "lin":
        c = np.polyfit(x, y, 1); return lambda z: np.clip(np.polyval(c, np.asarray(z, float)), 0, 1)
    yc = np.clip(y, 1e-3, 1 - 1e-3); c0 = np.polyfit(x, np.log((1 - yc) / yc), 1)[::-1]
    sig = lambda p, z: 1.0 / (1.0 + np.exp(np.clip(p[0] + p[1] * z, -50, 50)))
    p = least_squares(lambda p: sig(p, x) - y, c0).x
    return lambda z: sig(p, np.asarray(z, float))


def lofo(pts, grp="fam", xfit="lz_v", yfit="r10_val", xpred=None, kind="logit"):
    """Leave-one-group-out: fit (xfit, yfit) on the other groups, predict each held-out point from xpred."""
    xpred = xpred or xfit; pred = np.full(len(pts), np.nan)
    for g in sorted({str(p[grp]) for p in pts}):
        tr = [p for p in pts if str(p[grp]) != g]; te = [i for i, p in enumerate(pts) if str(p[grp]) == g]
        f = fit_curve([p[xfit] for p in tr], [p[yfit] for p in tr], kind)
        if f is not None: pred[te] = f([pts[i][xpred] for i in te])
    return pred


# ---------------------------------------------------------------- codes
def pq_layout(d, B):
    for nb in (8, 7, 6, 5, 4, 3, 2):
        ds = nb / B
        if ds == int(ds) and d % int(ds) == 0: return nb, int(ds)
    return None


def pq_decode_nearest(Y, cbs, chunk=256):
    """Exact nearest-centroid PQ encode + decode (same argmin as baselines._nearest / dirs_h.assign_pq), batched over
    sub-spaces with one in-place matmul per small chunk (cache-resident; ~5x faster than a loop per sub-space)."""
    Cb = np.stack(cbs).astype(F32); nsub, K, ds = Cb.shape; c2 = (Cb.astype(np.float64) ** 2).sum(2)[:, None, :].astype(F32)
    CbT = np.ascontiguousarray(Cb.transpose(0, 2, 1)); out = np.empty((len(Y), nsub * ds), F32); ar = np.arange(nsub)[:, None]
    for s in range(0, len(Y), chunk):
        Z = np.ascontiguousarray(np.asarray(Y[s:s + chunk], F32).reshape(-1, nsub, ds).transpose(1, 0, 2))
        G = np.matmul(Z, CbT); G *= -2; G += c2
        out[s:s + Z.shape[1]] = Cb[ar, np.argmin(G, 2)].transpose(1, 0, 2).reshape(Z.shape[1], -1)
    return out


def build_code(C, fam, meth, B, kap=1.0):
    """-> (encoder-like with qmap / muf / transform / Tf, decoded codes Yh (n, d) float32, info dict)."""
    d = C.d; rng = np.random.default_rng(C.seed)
    if fam in SCALAR:
        e = C.enc(meth, B, kap); Yh = e.encode(C.X)
        # review fix: side_fixed_bits was 0 for scalar / iso codes but d*d*32 for PQ; record the d x d map + mu + scales
        return e, Yh, dict(bits_total=int(np.sum(e.bits)) + (32 if e.isotropic else 0), side_fixed_bits=d * d * 32 + 2 * d * 32)
    if meth == "iso_unbiased":                     # RaBitQ-style: one float per item (norm x unbiased factor)
        e = C.enc("iso_identity", B); Yh, _ = corrected(e, C.X, e.encode(C.X), "unbiased")
        return e, Yh, dict(bits_total=int(B * d) + 32, side_fixed_bits=d * d * 32 + 2 * d * 32)
    if meth == "ext_rabitq":
        L = Lin(random_orthogonal(d, rng), C.mu); Yh = np.empty((C.n, d), F32)
        for s, t in chunks(C.n): Yh[s:t] = ext_rabitq(L.transform(C.X[s:t]), B)[0]
        return L, Yh, dict(bits_total=int(B * d) + 32, side_fixed_bits=d * d * 32 + d * 32)
    lay = pq_layout(d, B)
    if lay is None: raise ValueError(f"no PQ layout d={d} B={B}")
    nb, ds = lay; nsub = d // ds; idx = sample(C, NTRAIN, C.seed); cb = nsub * 2 ** nb * ds * 32
    info = dict(bits_total=nsub * nb, pq_nb=nb, pq_ds=ds, ntrain=len(idx))
    if fam == "pq":
        L = Lin(random_orthogonal(d, rng), C.mu); Y = ytrans(L, C.X)
        pq = PQ(Y[idx], B, nb=nb, seed=C.seed, iters=10); Yh = pq_decode_nearest(Y, pq.cb); del Y
        return L, Yh, dict(info, side_fixed_bits=cb + d * d * 32)
    if fam == "opq":
        Xs = (C.X[idx] - C.mu.astype(F32)).astype(F32)
        op = OPQ(nsub, nbits=nb, outer=OPQ_OUTER, inner=4, seed=C.seed).fit(Xs); L = Lin(op.R, C.mu); Yh = np.empty((C.n, d), F32)
        for s, t in chunks(C.n): Yh[s:t] = pq_decode_nearest(L.transform(C.X[s:t]), op.cb)
        return L, Yh, dict(info, side_fixed_bits=cb + d * d * 32, opq_outer=OPQ_OUTER)
    if fam == "avq":                               # ScaNN loss: uncentred data, random rotation (as pq_rand)
        L = Lin(random_orthogonal(d, rng), np.zeros(d)); eta = eta_of(AVQ_T, d)
        av = AVQPQ(nsub, nbits=nb, eta=eta, iters=AVQ_ITERS, seed=C.seed).fit(L.transform(C.X[idx]))
        Yh = np.empty((C.n, d), F32)
        for s, t in chunks(C.n): Yh[s:t] = av.decode(av.encode(L.transform(C.X[s:t])))
        return L, Yh, dict(info, side_fixed_bits=cb + d * d * 32, eta=float(eta), avq_iters=AVQ_ITERS)
    raise ValueError(f"{fam}/{meth}")


def decomp(E, V, top=50):
    """Per query OLS on the true top-`top`: e = mean + beta (s - s_bar) + r. Exact split of E[e^2] into common-mode,
    score-proportional and residual (the part that can reorder items)."""
    e = E[:, :top].astype(np.float64); s = V[:, :top].astype(np.float64)
    em, sm = e.mean(1, keepdims=True), s.mean(1, keepdims=True); vs = ((s - sm) ** 2).mean(1)
    b = ((s - sm) * (e - em)).mean(1) / np.maximum(vs, 1e-30); r = (e - em) - b[:, None] * (s - sm)
    cm, sl, rs = em[:, 0] ** 2, b ** 2 * vs, (r ** 2).mean(1); tot = cm + sl + rs
    T = tot.sum() + 1e-300
    return dict(cm_share=cm.sum() / T, slope_share=sl.sum() / T, resid_share=rs.sum() / T, mse_top50=tot.mean()), tot, rs


def measure(C, e, Yh, L=100, Qm=None, gtfree=True):
    """Every law quantity of one code. Returns (scalars, per-query arrays)."""
    nv, na = C.nv, C.nana
    Qm = e.qmap(C.Qall) if Qm is None else Qm
    off = (C.Qall @ e.muf).astype(F32)
    I, V = topk(Qm, Yh, L, off); m = C.evaluate(I)
    Iex, Vex = C.ex; Iv, Vv = vex(C)
    Et = gather_scores(Qm[nv:nv + na], Yh, Iex, off[nv:nv + na]) - Vex
    Ev = gather_scores(Qm[:nv], Yh, Iv, off[:nv]) - Vv
    sb_t, beta_t, _ = boundary_sigma(Vex, Et); sb_v, beta_v, _ = boundary_sigma(Vv, Ev)
    Vt64, Vv64 = Vex.astype(np.float64), Vv.astype(np.float64)
    # review fix (A2): relative gap floor; duplicate items (s_10 == s_20) gave z ~ 1e10 and blew up the geometric mean lz_v_gm
    gfl = 1e-6 * max(float(np.median(Vv64[:, 0] - Vv64[:, 99])), 1e-30)
    gap_t = np.maximum(Vt64[:, 9] - Vt64[:, 19], gfl); gap_v = np.maximum(Vv64[:, 9] - Vv64[:, 19], gfl)
    act_t = recall_rows(I[nv:nv + na], Iex[:, :10], 10) / 10; act_v = recall_rows(I[:nv], Iv[:, :10], 10) / 10
    rt = recall_rows(I[nv:], C.gt, 10) / 10
    pr0_t, pr0_v = formula_recall(Vt64, sb_t), formula_recall(Vv64, sb_v)
    r = np.sort(np.random.default_rng(C.seed + 5).choice(C.n, min(2000, C.n), replace=False))
    Ea = (Qm[:nv] @ Yh[r].T + off[:nv, None]) - C.Qv @ C.X[r].T                     # val queries x random items (no labels)
    dc, _, _ = decomp(Et, Vex)
    zt, zv = sb_t / gap_t, sb_v / gap_v
    sc = dict(m, sb_med_t=np.median(sb_t), sb_med_v=np.median(sb_v), beta_med_t=np.median(beta_t), beta_med_v=np.median(beta_v),
              z_t=np.median(zt), z_v=np.median(zv), lz_v=np.log(max(np.median(zv), 1e-300)), lz_v_gm=np.mean(np.log(np.maximum(zv, 1e-3 * np.median(zv) + 1e-300))),
              lsb_v=np.log(max(np.median(sb_v), 1e-300)), pred0_t=pr0_t.mean(), act_t=act_t.mean(), pred0_v=pr0_v.mean(),
              act_v=act_v.mean(), mse_rand=np.mean(Ea.astype(np.float64) ** 2), mse_top10_t=np.mean(Et[:, :10].astype(np.float64) ** 2),
              **{k: float(v) for k, v in dc.items()})
    ar = dict(I=I, V=V, Et=Et, Ev=Ev, sb_t=sb_t, sb_v=sb_v, beta_t=beta_t, gap_t=gap_t, gap_v=gap_v, act_t=act_t, act_v=act_v,
              rt=rt, pr0_t=pr0_t, pr0_v=pr0_v, Qm=Qm)
    if gtfree:                                     # N02 sigma (per-dim error variance) and its full-covariance version
        Ys, Zs = sample_err(C, e, Yh, 50_000); R = (Ys - Zs).astype(np.float64); Q64 = Qm.astype(np.float64)
        sa = np.sqrt(np.maximum((Q64 ** 2) @ (R ** 2).mean(0), 0)); Rc = R - R.mean(0); Ce = Rc.T @ Rc / len(Rc)
        sac = np.sqrt(np.maximum(((Q64 @ Ce) * Q64).sum(1), 0)); V64 = V.astype(np.float64)
        free, freec = formula_recall(V64, sa), formula_recall(V64, sac)
        sc.update(free_v=free[:nv].mean(), free_t=free[nv:].mean(), freecov_v=freec[:nv].mean(), freecov_t=freec[nv:].mean(),
                  sig_ratio_free=np.median(sa[nv:nv + na] / np.maximum(sb_t, 1e-30)),
                  sig_ratio_freecov=np.median(sac[nv:nv + na] / np.maximum(sb_t, 1e-30)), q_rho_free_t=rho(free[nv:nv + na], act_t))
        ar.update(sa=sa, sac=sac, free=free, freec=freec)
    return sc, ar


def panel(C, specs, L=100, extra=None, keep=("sb_v", "gap_v", "act_v", "rt", "sb_t", "act_t", "pr0_t", "gap_t")):
    """Build, measure and log every code of `specs` (one row per code, point=1); keeps only the arrays listed."""
    pts = []
    for fam, meth, B, kap in specs:
        t0 = time.time()
        try:
            e, Yh, info = build_code(C, fam, meth, B, kap)
        except ValueError as ex:
            row(C, fam=fam, method=meth, B=B, kappa=kap, skipped=str(ex)[:160]); continue
        sc, ar = measure(C, e, Yh, L)
        ex_ = extra(C, e, Yh, sc, ar) if extra else {}
        p = dict(fam=fam, method=meth, B=B, kappa=kap, **info, **sc, **ex_)
        row(C, point=1, secs=time.time() - t0, **p)
        p["_ar"] = {k: ar[k] for k in keep if k in ar}; pts.append(p); del Yh, e
    return pts


def ptype(fam):
    return "pq_like" if fam in PQFAM else "scalar_like"


# ---------------------------------------------------------------- cross-dataset helpers
def load_points(paths):
    """Panel rows (point=1) from dir_Y*.json files, deduplicated on (data, items, fam, method, B, kappa)."""
    seen = {}
    for f in paths:
        try:
            rows = json.load(open(f))
        except Exception:
            continue
        for r in rows:
            if r.get("point") == 1 and all(r.get(k) is not None for k in ("lz_v", "r10_val", "r10")) and np.isfinite(r["lz_v"]):
                seen.setdefault((r["data"], r.get("n"), r["fam"], r["method"], r["B"], r.get("kappa")), r)
    return list(seen.values())


def prior_points(C):
    d = os.environ.get("Y_PRIOR", "")
    if not d or not os.path.isdir(d): return []
    return [p for p in load_points(sorted(glob.glob(os.path.join(d, "**", "dir_Y*.json"), recursive=True))) if p["data"] != C.data]


def cross_dataset(points, held=None, xk="lz_v"):
    """Leave-one-dataset-out: logistic z-curve fitted on (xk, r10_val) of every other dataset, predicts test r10 of the
    held-out dataset. Returns rows per (held dataset, family) and per held dataset ('ALL'). For the aggregator:
    cross_dataset(load_points(glob('.../dir_Y*.json')))."""
    out = []
    for h in sorted({p["data"] for p in points}) if held is None else [held]:
        tr = [p for p in points if p["data"] != h]; te = [p for p in points if p["data"] == h]
        if not te or len({p["data"] for p in tr}) < 1: continue
        res = {}
        for kind in ("logit", "iso"):
            f = fit_curve([p[xk] for p in tr], [p["r10_val"] for p in tr], kind)
            res[kind] = None if f is None else f([p[xk] for p in te]) - np.array([p["r10"] for p in te])
        if res["logit"] is None: continue
        fams = sorted({p["fam"] for p in te})
        for g in fams + ["ALL"]:
            sel = np.array([g == "ALL" or p["fam"] == g for p in te])
            out.append(dict(held_data=h, fam=g, n_train_datasets=len({p["data"] for p in tr}), n_train=len(tr), x=xk,
                            **summ(res["logit"][sel], "logit_"), **summ(res["iso"][sel], "iso_")))
    return out


# ================================================================= directions
@D("Y01", "sigma_b across PQ / OPQ / AVQ / RaBitQ / scalar families at once: Spearman(sigma_b, recall) and cross-family pair concordance")
def y01(C):
    pts = panel(C, PANEL_FULL); y = np.array([p["r10"] for p in pts]); ty = np.array([ptype(p["fam"]) for p in pts])
    noise = ("sb_med_v", "z_v", "sb_med_t", "z_t", "mse_rand", "mse_top10_t", "mse_top50")
    good = ("pred0_v", "pred0_t", "free_t", "freecov_t")
    out = {}
    for k in noise + good:
        x = np.array([p.get(k, np.nan) for p in pts], float); s = -1 if k in noise else 1
        out[f"rho_{k}"] = rho(s * x, y)
        for t in ("scalar_like", "pq_like"):
            out[f"rho_{k}_{t}"] = rho(s * x[ty == t], y[ty == t])
        i, j = np.nonzero(ty[:, None] != ty[None, :])            # pairs (scalar-like, PQ-like): is the order right?
        dy = y[i] - y[j]; dx = s * (x[i] - x[j]); ok = (dy != 0) & np.isfinite(dx)
        out[f"concord_xfam_{k}"] = float(np.mean(np.sign(dx[ok]) == np.sign(dy[ok]))) if ok.any() else float("nan")
    row(C, summary="ALL", n_cfg=len(pts), n_pq_like=int((ty == "pq_like").sum()), **out)


def law_curves(C, pts, prefix=""):
    """LOFO single-curve errors for several x-axes (rows per held family + ALL)."""
    y = np.array([p["r10"] for p in pts]); res = {}
    for xk in ("lz_v", "lz_v_gm", "lsb_v", "pred0_v"):
        for kind in ("logit", "iso"):
            res[(xk, kind)] = lofo(pts, xfit=xk, kind=kind) - y
    fams = sorted({p["fam"] for p in pts})
    for g in fams + ["ALL"]:
        sel = np.array([g == "ALL" or p["fam"] == g for p in pts])
        kw = {}
        for (xk, kind), err in res.items():
            kw.update(summ(err[sel], f"{prefix}{xk}_{kind}_"))
        row(C, held_family=g, n_cfg=int(sel.sum()), **kw)
    return res


@D("Y02", "one z = sigma_b / gap curve over all code families: LOFO (fit on Q_val of other families -> Q_test of the held one) for 4 x-axes; + prior datasets")
def y02(C):
    pts = panel(C, PANEL_FULL); y = np.array([p["r10"] for p in pts])
    res = law_curves(C, pts)
    f = fit_curve([p["lz_v"] for p in pts], [p["r10_val"] for p in pts])
    insample = f([p["lz_v"] for p in pts]) - y if f is not None else np.full(len(y), np.nan)
    e0v = np.array([p["pred0_v"] for p in pts]) - y; e0t = np.array([p["pred0_t"] - p["act_t"] for p in pts])
    # review fix (rule 1): best x-axis / curve was picked by its Q_TEST MAE. Pick it on Q_val (LOFO prediction vs the
    # held family's r10_val), report its test MAE; the test-picked one stays as an oracle column.
    yv = np.array([p["r10_val"] for p in pts])
    vmae = {k: (np.nanmean(np.abs(e + y - yv)) if np.isfinite(e).any() else np.inf) for k, e in res.items()}
    tmae = {k: (np.nanmean(np.abs(e)) if np.isfinite(e).any() else np.inf) for k, e in res.items()}
    best = min(res, key=lambda k: vmae[k]); best_o = min(res, key=lambda k: tmae[k])
    k0 = np.abs(res[("lz_v", "logit")]); k0 = k0[np.isfinite(k0)]
    kw = dict(**summ(insample, "allfam_valfit_"), **summ(e0v, "zero_param_val_"), **summ(e0t, "zero_param_test_oracle_"),
              best_lofo=f"{best[0]}/{best[1]}", best_lofo_sel="Q_val", **summ(res[best], "best_lofo_"),
              best_lofo_testpicked_oracle=f"{best_o[0]}/{best_o[1]}", best_lofo_testpicked_oracle_mae=float(tmae[best_o]),
              keep_lofo=bool(len(k0) > 0 and k0.mean() < 0.02), keep_evaluable=bool(len(k0) >= 3))
    pp = prior_points(C)
    if pp:
        for r in cross_dataset(pp + [dict(p, data=C.data) for p in pts], held=C.data):
            row(C, prior="cross_dataset", **r)
        kw["n_prior_points"] = len(pp)
    row(C, summary="ALL", n_cfg=len(pts), **kw)


@D("Y03", "MSE vs sigma_b for OPQ vs PQ (and AVQ, joint): does sigma_b explain the recall order where reconstruction / score MSE does not?")
def y03(C):
    specs = [(f, m, B, 1.0) for B in (1, 2) for f, m in (("pq", "pq_rand"), ("opq", "opq"), ("avq", "avq"), ("scalar_joint", "joint_qaware"))]

    def recon(C, e, Yh, sc, ar):
        s = np.sort(np.random.default_rng(C.seed + 9).choice(C.n, min(20000, C.n), replace=False))
        Xh = Yh[s].astype(np.float64) @ np.linalg.inv(np.asarray(e.Tf, np.float64)) + np.asarray(e.muf, np.float64)
        return dict(recon_mse=float(np.mean(np.sum((C.X[s].astype(np.float64) - Xh) ** 2, 1))))
    pts = panel(C, specs, extra=recon)
    for B in (1, 2):
        g = {p["fam"]: p for p in pts if p["B"] == B}
        for other in ("opq", "avq", "scalar_joint"):
            if "pq" not in g or other not in g: continue
            a, b = g[other], g["pq"]; dr = a["r10"] - b["r10"]
            kw = {f"d_{k}": a[k] - b[k] for k in ("recon_mse", "mse_rand", "mse_top50", "sb_med_v", "z_v", "r10", "pred0_v", "cm_share", "resid_share", "beta_med_v")}
            row(C, compare=f"{other}-pq", B=B, **kw, bits_total=b["bits_total"], equal_bits=bool(a["bits_total"] == b["bits_total"]),  # A1 (review)
                recall_better=bool(dr > 0), mse_says_better=bool(kw["d_mse_rand"] < 0),
                recon_says_better=bool(kw["d_recon_mse"] < 0), sb_says_better=bool(kw["d_sb_med_v"] < 0),
                law_pred_delta=kw["d_pred0_v"], law_delta_err=kw["d_pred0_v"] - dr)


@D("Y04", "common-mode share of boundary error by code family: exact split of top-50 error into common / score-proportional / residual; MSE-as-noise vs sigma_b as recall predictors")
def y04(C):
    def ex(C, e, Yh, sc, ar):
        Vex = C.ex[1].astype(np.float64); _, tot, rs = decomp(ar["Et"], Vex)
        return dict(pred_mse_noise=float(formula_recall(Vex, np.sqrt(tot)).mean()),        # all MSE treated as ranking noise
                    pred_resid_noise=float(formula_recall(Vex, np.sqrt(rs)).mean()))       # residual only (no 1/(1+beta))
    pts = panel(C, PANEL_MED, extra=ex); y = np.array([p["r10"] for p in pts]); a = np.array([p["act_t"] for p in pts])
    for g in sorted({p["fam"] for p in pts}) + ["ALL"]:
        q = [p for p in pts if g == "ALL" or p["fam"] == g]; sel = np.array([g == "ALL" or p["fam"] == g for p in pts])
        kw = {f"mean_{k}": float(np.mean([p[k] for p in q])) for k in ("cm_share", "slope_share", "resid_share")}
        for k in ("pred_mse_noise", "pred_resid_noise", "pred0_t"):
            kw.update(summ(np.array([p[k] for p in q]) - a[sel], f"{k}_oracle_"))
        if g == "ALL":
            for k in ("mse_top50", "mse_rand", "sb_med_t", "sb_med_v"):
                kw[f"rho_neg_{k}"] = rho(-np.array([p[k] for p in pts]), y)
            kw["rho_neg_resid_mse"] = rho(-np.array([p["mse_top50"] * p["resid_share"] for p in pts]), y)
            kw["rho_neg_cm_mse"] = rho(-np.array([p["mse_top50"] * p["cm_share"] for p in pts]), y)
        row(C, family=g, n_cfg=len(q), **kw)


def spec_sigma(C, e, Q, shrink=False):
    """Spectrum-only per-query noise: Gaussian-table error variance delta[b_i] * s_i per coded dimension (s = diag T Sx T'),
    isotropic codes: delta[B] * tr / d per dimension. No item is encoded.
    shrink=True: MMSE-quantiser model yhat = (1 - delta) y + n, n orthogonal to y, var n = delta (1 - delta) s; the part
    -delta y is score-proportional, so in sigma_b units sigma = sqrt(sum q'^2 delta (1-delta) s) / (1 - delta_bar_q),
    delta_bar_q = sum q'^2 delta s / sum q'^2 s (the beta that sigma_b divides out)."""
    T = np.asarray(e.T, np.float64); s = ((T @ C.Sx) * T).sum(1); dl = np.asarray(C.deltas, np.float64)
    if e.isotropic:
        dt = np.full(len(s), dl[min(int(e.bits[0]), 8)]); s = np.full(len(s), s.sum() / len(s))
    else:
        dt = dl[np.minimum(e.bits, 8)]
    Q2 = e.qmap(Q).astype(np.float64) ** 2
    if not shrink: return np.sqrt(np.maximum(Q2 @ (dt * s), 0))
    db = (Q2 @ (dt * s)) / np.maximum(Q2 @ s, 1e-300)
    return np.sqrt(np.maximum(Q2 @ (dt * (1 - dt) * s), 0)) / np.maximum(1 - db, 1e-3)


def gauss_profile(C, Q, K=300):
    """Fully spectral score profile: scores ~ N(q.mu, q' Sx q), r-th largest of n at the normal quantile 1 - (r - .5)/n."""
    Q64 = np.asarray(Q, np.float64); m = Q64 @ C.mu; s = np.sqrt(np.maximum(((Q64 @ C.Sx) * Q64).sum(1), 0))
    z = ndtri(1 - (np.arange(1, K + 1) - 0.5) / C.n); return m[:, None] + s[:, None] * z[None]


@D("Y05", "recall vs B from the spectrum only (Gaussian table noise, no item encoded): val profile vs Gaussian profile; c fitted on B = 1, 2 -> B = 3, 4")
def y05(C):
    Iv, Vv = vex(C); Vv = Vv.astype(np.float64); Vg = gauss_profile(C, C.Qv); res = []
    for meth in ("rand", "pca_qaware", "joint_qaware", "iso_identity"):
        rs = []
        for B in (1, 2, 3, 4):
            e = C.enc(meth, B); ss = spec_sigma(C, e, C.Qv); sh = spec_sigma(C, e, C.Qv, shrink=True)
            p = dict(method=meth, B=B, pred_spec_valprofile=formula_recall(Vv, ss).mean(), pred_spec_gaussprofile=formula_recall(Vg, ss).mean(),
                     pred_spec_shrink_valprofile=formula_recall(Vv, sh).mean())
            Yh = e.encode(C.X); sc, ar = measure(C, e, Yh, gtfree=False); del Yh
            p.update(r10=sc["r10"], r10_val=sc["r10_val"], pred_meas_sb_v=sc["pred0_v"], sig_ratio_spec_over_sb=np.median(ss / np.maximum(ar["sb_v"], 1e-30)),
                     sig_ratio_shrink_over_sb=np.median(sh / np.maximum(ar["sb_v"], 1e-30)),
                     _ss=ss, _sb=ar["sb_v"]); rs.append(p)
        c = np.median(np.concatenate([p["_sb"] / np.maximum(p["_ss"], 1e-30) for p in rs if p["B"] in (1, 2)]))
        for p in rs:
            p["pred_spec_cal12"] = formula_recall(Vv, c * p["_ss"]).mean(); p["cal_c"] = c
            row(C, **p); res.append(p)
    for k in ("pred_spec_valprofile", "pred_spec_shrink_valprofile", "pred_spec_gaussprofile", "pred_meas_sb_v", "pred_spec_cal12"):
        for sub, sel in (("all", lambda p: True), ("B34", lambda p: p["B"] in (3, 4))):
            q = [p for p in res if sel(p)]; row(C, summary=k, subset=sub, **summ([p[k] - p["r10"] for p in q]))


def dl_frac(C, b):
    lg = np.log(np.asarray(C.deltas[:9], np.float64)); return np.exp(np.interp(b, np.arange(9), lg))


def shannon(w, budget):
    """Reverse water-filling: D(theta) = sum min(w, theta) at rate sum max(0, .5 log2(w / theta)) = budget."""
    lo, hi = np.log(w.min() * 1e-12 + 1e-300), np.log(w.max())
    for _ in range(200):
        th = np.exp((lo + hi) / 2); r = np.maximum(0, 0.5 * np.log2(w / th)).sum()
        lo, hi = ((lo + hi) / 2, hi) if r > budget else (lo, (lo + hi) / 2)
    th = np.exp(hi); return float(np.minimum(w, th).sum()), np.maximum(0, 0.5 * np.log2(w / th))


def cont_alloc(C, w, budget, G=129):
    """Continuous scalar allocation with the interpolated Gaussian table: Lagrangian on a 1/16-bit grid."""
    grid = np.linspace(0, 8, G); Dg = dl_frac(C, grid); lo, hi = np.log(w.max() * 1e-14 + 1e-300), np.log(w.max() * 10)
    for _ in range(100):
        lam = np.exp((lo + hi) / 2); b = grid[np.argmin(w[:, None] * Dg[None] + lam * grid[None], 1)]
        lo, hi = ((lo + hi) / 2, hi) if b.sum() > budget else (lo, (lo + hi) / 2)
    b = grid[np.argmin(w[:, None] * Dg[None] + np.exp(hi) * grid[None], 1)]; return float((w * dl_frac(C, b)).sum()), b


def mixed_radix(C, w, budget, Lmax=256):
    """Greedy on level counts L_i (any integer), cost log2 L, distortion from the interpolated table (C02 used 1/L^2)."""
    L = np.ones(len(w), int); used = 0.0; dL = lambda l: dl_frac(C, np.log2(l))
    while True:
        gain = w * (dL(L) - dL(L + 1)) / (np.log2(L + 1) - np.log2(L)); gain[L >= Lmax] = -np.inf; i = int(np.argmax(gain))
        if not np.isfinite(gain[i]) or used + np.log2(L[i] + 1) - np.log2(L[i]) > budget + 1e-9: break
        used += np.log2(L[i] + 1) - np.log2(L[i]); L[i] += 1
    return float((w * dL(L)).sum()), L


def levels_code(C, W, L):
    """Joint basis, per-dimension uniform quantiser with L_i levels (L = 1: dropped), clip alpha_L * sigma_i, no rotation."""
    e = Encoder(W, np.ones(C.d, int), C.mu, W @ C.Sx @ W.T, C.alphas, block_rotate=False)
    s_ = np.diag(W @ C.Sx @ W.T); sc = np.array([alpha_L(C, l) for l in L]) * np.sqrt(np.maximum(s_, 1e-30)); Lf = L.astype(np.float64)

    def f(Y):
        st = 2 * sc / np.maximum(Lf, 1); k = np.floor(np.clip(Y / np.maximum(st, 1e-30) + Lf / 2, 0, Lf - 1e-6))
        Z = (k - Lf / 2 + 0.5) * st; Z[:, L == 1] = 0; return Z.astype(F32)
    return e, transform_chunks(e, C.X, f)


@D("Y06", "allocation theory in the joint basis: Shannon reverse water-filling vs continuous scalar vs integer greedy vs mixed-radix: predicted distortion gap (bits) and law-predicted recall headroom")
def y06(C):
    W, _ = joint_basis(C.Sx, C.Sq); Wi = np.linalg.inv(W)
    w = np.maximum(np.diag(W @ C.Sx @ W.T) * np.diag(Wi.T @ C.Sq @ Wi), 1e-30); Vv = vex(C)[1].astype(np.float64)

    def eq_rate(Dx):
        lo, hi = 0.0, 16.0
        for _ in range(60):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if shannon(w, mid * C.d)[0] > Dx else (lo, mid)
        return hi
    for B in (1.0, 1.5, 2.0, 3.0):
        bud = B * C.d; Dsh, _ = shannon(w, bud); Dc, bc = cont_alloc(C, w, bud)
        bi = allocate_bits(w, int(round(bud)), C.deltas, 8); Di = float((w * np.asarray(C.deltas)[bi]).sum())
        Dm, Lm = mixed_radix(C, w, bud); Lf = np.maximum(1, np.floor(2.0 ** bc + 1e-9)).astype(int); Df = float((w * dl_frac(C, np.log2(Lf))).sum())
        arms = dict(int_greedy=(Di, (2 ** bi).astype(int)), mixed_radix=(Dm, Lm), cont_floor=(Df, Lf))
        sb_int = None
        for name in ("int_greedy", "mixed_radix", "cont_floor"):
            Dx, L = arms[name]; e, Yh = levels_code(C, W, L); sc, ar = measure(C, e, Yh, gtfree=False); del Yh
            if name == "int_greedy": sb_int = ar["sb_v"]
            row(C, B=B, alloc=name, D_pred=Dx, D_over_int=Dx / Di, gap_bits_vs_shannon=B - eq_rate(Dx), rate=float(np.log2(L).sum() / C.d),
                maxL=int(L.max()), sig2_meas_over_int=float(np.median(ar["sb_v"] ** 2 / np.maximum(sb_int ** 2, 1e-60))),
                law_pred_from_int=float(formula_recall(Vv, sb_int * np.sqrt(Dx / Di)).mean()), **{k: sc[k] for k in ("r10", "r10_val", "sb_med_v", "pred0_v")})
        for name, Dx in (("shannon_rwf", Dsh), ("cont_scalar", Dc)):
            row(C, B=B, alloc=name, D_pred=Dx, D_over_int=Dx / Di, gap_bits_vs_shannon=B - eq_rate(Dx), code="none (bound)",
                law_pred_from_int=float(formula_recall(Vv, sb_int * np.sqrt(Dx / Di)).mean()))


Y07_SPECS = (S_("scalar_rand", (1, 2)) + S_("scalar_pca", (2,)) + S_("scalar_joint", (1, 2)) + S_("iso", (1, 2))
             + [("rabitq", "iso_unbiased", 1, 1.0), ("pq", "pq_rand", 1, 1.0)])


@D("Y07", "GT-free sigma (N02: code error statistics x mapped query, code's own score profile) as a label-free recall predictor; raw and LOFO-calibrated (linear, fit on Q_val)")
def y07(C):
    pts = panel(C, Y07_SPECS); y = np.array([p["r10"] for p in pts])
    kw = {}
    for k in ("free", "freecov"):
        kw.update(summ(np.array([p[f"{k}_t"] for p in pts]) - y, f"{k}_raw_"))
        kw.update(summ(lofo(pts, xfit=f"{k}_v", xpred=f"{k}_t", kind="lin") - y, f"{k}_lofo_lin_"))
        kw[f"rho_{k}_t"] = rho([p[f"{k}_t"] for p in pts], y)
    kw["median_sig_ratio_free"] = float(np.median([p["sig_ratio_free"] for p in pts]))
    kw["median_q_rho_free"] = float(np.nanmedian([p["q_rho_free_t"] for p in pts]))
    row(C, summary="ALL", n_cfg=len(pts), **kw)


def c_grid():
    return np.exp(np.linspace(np.log(0.3), np.log(3.0), 41))


Y08_SPECS = (S_("scalar_rand", (2,)) + S_("scalar_joint", (1, 2)) + S_("iso", (1, 2)) + S_("scalar_pca", (2,)) + [("pq", "pq_rand", 1, 1.0)])
LS8 = (10, 20, 50, 100, 200)


@D("Y08", "recall@10 after exact rerank of the top-L (L = 10..200) from the law (tau at rank L): zero-parameter, GT-free, and sigma-scale c fitted on Q_val of other families")
def y08(C):
    nv, na = C.nv, C.nana; Iex, Vex = C.ex; Iv, Vv = vex(C); Vt64, Vv64 = Vex.astype(np.float64), Vv.astype(np.float64)
    pts = panel(C, Y08_SPECS, L=256, keep=("I", "V", "sb_t", "sb_v", "sa"))
    for p in pts:
        a = p["_ar"]; I, V = a["I"], a["V"].astype(np.float64); p["_L"] = {}
        for L in LS8:
            p["_L"][L] = dict(act_test=hits_in(I[nv:, :L], C.gt[:, :10]).mean() / 10, act_v=hits_in(I[:nv, :L], Iv[:, :10]).mean() / 10,
                              act_t=hits_in(I[nv:nv + na, :L], Iex[:, :10]).mean() / 10, pred0_t=formula_recall(Vt64, a["sb_t"], 10, L).mean(),
                              pred0_v=formula_recall(Vv64, a["sb_v"], 10, L).mean(), free_t=formula_recall(V[nv:], a["sa"][nv:], 10, L).mean())
    fams = sorted({p["fam"] for p in pts})
    for g in fams:                                  # sigma scale c from Q_val of the OTHER families, all L
        tr = [p for p in pts if p["fam"] != g]
        if not tr: continue
        cs = min(c_grid(), key=lambda c: sum((formula_recall(Vv64, c * p["_ar"]["sb_v"], 10, L).mean() - p["_L"][L]["act_v"]) ** 2
                                              for p in tr for L in LS8))
        cf = min(c_grid(), key=lambda c: sum((formula_recall(p["_ar"]["V"][:nv].astype(np.float64), c * p["_ar"]["sa"][:nv], 10, L).mean()
                                              - p["_L"][L]["act_v"]) ** 2 for p in tr for L in LS8))
        for p in pts:
            if p["fam"] != g: continue
            for L in LS8:
                q = p["_L"][L]; q["pred_cal_v"] = formula_recall(Vv64, cs * p["_ar"]["sb_v"], 10, L).mean(); q["c_sb"] = cs
                q["free_cal_t"] = formula_recall(p["_ar"]["V"][nv:].astype(np.float64), cf * p["_ar"]["sa"][nv:], 10, L).mean(); q["c_free"] = cf
    for p in pts:
        for L in LS8:
            row(C, fam=p["fam"], method=p["method"], B=p["B"], L=L, **p["_L"][L])
    for k, tk in (("pred0_t", "act_t"), ("pred0_v", "act_test"), ("free_t", "act_test"), ("pred_cal_v", "act_test"), ("free_cal_t", "act_test")):
        for L in LS8 + ("all",):
            e = [p["_L"][l].get(k, np.nan) - p["_L"][l][tk] for p in pts for l in (LS8 if L == "all" else (L,))]
            row(C, summary=k, target=tk, L=L, oracle=int(k == "pred0_t"), **summ(e))


@D("Y09", "per-query rerank depth from the GT-free law (N08 fixed: hits inside the top-L), sigma scale calibrated on Q_val, vs fixed L at the same mean depth")
def y09(C):
    nv = C.nv; Ls = np.array([10, 20, 30, 50, 75, 100, 150, 200, 300, 400])
    for fam, meth, B, kap in (("scalar_joint", "joint_qaware", 1, 1.0), ("iso", "iso_identity", 2, 1.0), ("scalar_rand", "rand", 2, 1.0)):
        e, Yh, info = build_code(C, fam, meth, B, kap); sc, ar = measure(C, e, Yh, L=401); del Yh
        I, V = ar["I"], ar["V"].astype(np.float64)
        G = np.concatenate([C.gv[:, :10], C.gt[:, :10]]); cum = (I[:, :, None] == G[:, None, :]).any(2).cumsum(1)   # hits within top-L
        for sk in ("sa", "sac"):
            sg = ar[sk]
            for cal in ("raw", "val"):
                c = 1.0
                if cal == "val":
                    c = min(c_grid(), key=lambda c: sum((formula_recall(V[:nv], c * sg[:nv], 10, L).mean() - cum[:nv, L - 1].mean() / 10) ** 2 for L in Ls))
                pred = np.stack([formula_recall(V[nv:], c * sg[nv:], 10, L) for L in Ls], 1); ct = cum[nv:]
                for t in (0.9, 0.95, 0.98, 0.99):
                    Lq = Ls[np.argmax(np.c_[pred >= t, np.ones(len(pred), bool)], 1).clip(max=len(Ls) - 1)]
                    act = ct[np.arange(len(ct)), Lq - 1] / 10; Lf = int(np.clip(round(Lq.mean()), 10, 400))
                    # review fix: round(mean L) can be up to 0.5 deeper / shallower than the adaptive mean while gains are
                    # ~1e-3; compare with a fixed depth of EXACTLY the same mean (mix of floor / ceil, linear in recall)
                    mL = float(np.clip(Lq.mean(), 10, 400)); l0 = int(np.floor(mL)); l1 = min(l0 + 1, 400); wt = mL - l0
                    fix = ((1 - wt) * ct[:, l0 - 1] + wt * ct[:, l1 - 1]) / 10
                    row(C, method=meth, B=B, sigma=sk, cal=cal, c=c, target=t, mean_L=float(Lq.mean()), fixed_L=Lf, r10_adaptive=act.mean(),
                        r10_fixed_same_mean_L=fix.mean(), gain=act.mean() - fix.mean(), cvar10_adaptive=np.sort(act)[: max(1, len(act) // 10)].mean(),
                        cvar10_fixed=np.sort(fix)[: max(1, len(fix) // 10)].mean())


Y10_SPECS = (S_("scalar_rand", (1, 2, 3), (1.0, 1.25, 1.5)) + S_("scalar_pca", (1, 2, 3), (1.0, 1.5))
             + S_("scalar_joint", (1, 2, 3), (1.0, 1.25, 1.5)) + S_("iso", (1, 2, 3))
             + [("rabitq", "iso_unbiased", B, 1.0) for B in (1, 2, 3)] + [("pq", "pq_rand", B, 1.0) for B in (1, 2)])


@D("Y10", "label-free configuration choice (family, B, kappa) under a memory budget: GT-free law vs z on Q_val vs Q_val recall vs MSE; regret vs the test-best (oracle) config")
def y10(C):
    pts = panel(C, Y10_SPECS)
    sel = dict(val_recall=lambda p: p["r10_val"], law_gtfree=lambda p: p["free_v"], law_gtfree_cov=lambda p: p["freecov_v"],
               law_val=lambda p: p["pred0_v"], neg_z_val=lambda p: -p["z_v"], neg_mse_val=lambda p: -p["mse_rand"])
    for Bb in (1, 2, 3):
        cand = [p for p in pts if p["bits_total"] <= Bb * C.d + 32]
        if not cand: continue
        best = max(p["r10"] for p in cand)
        for name, f in sel.items():
            pk = max(cand, key=f)
            row(C, budget_bits=Bb * C.d + 32, selector=name, labels=("none" if name.startswith(("law_gt", "neg_mse")) else "Q_val"),
                chosen=f"{pk['method']}@B{pk['B']}k{pk['kappa']}", r10_test=pk["r10"], regret=best - pk["r10"], oracle_best=1, n_cand=len(cand))


Y11_SPECS = (S_("scalar_rand", (1, 2, 3)) + S_("scalar_rand", (2,), (1.5,)) + S_("scalar_joint", (1, 2)) + S_("scalar_joint", (2,), (1.5,))
             + S_("iso", (1, 2)) + S_("scalar_pca", (2,)) + [("pq", "pq_rand", B, 1.0) for B in (1, 2)])


@D("Y11", "law across k: recall@1 / @10 / @100 from one sigma_b (zero-parameter, tau at rank k) and per-k z-curves (gap_k = s_k - s_2k), LOFO")
def y11(C):
    nv, na = C.nv, C.nana; Iex, Vex = C.ex; Iv, Vv = vex(C); Vt64, Vv64 = Vex.astype(np.float64), Vv.astype(np.float64)
    pts = panel(C, Y11_SPECS, keep=("I", "sb_t", "sb_v"))
    for p in pts:
        I = p["_ar"]["I"]
        for k in (1, 10, 100):
            g_v = np.maximum(Vv64[:, k - 1] - Vv64[:, 2 * k - 1], 1e-12)
            p[f"act_t{k}"] = recall_rows(I[nv:nv + na], Iex[:, :k], k).mean() / k; p[f"act_v{k}"] = recall_rows(I[:nv], Iv[:, :k], k).mean() / k
            p[f"pred0_t{k}"] = formula_recall(Vt64, p["_ar"]["sb_t"], k).mean(); p[f"pred0_v{k}"] = formula_recall(Vv64, p["_ar"]["sb_v"], k).mean()
            p[f"lz_v{k}"] = np.log(max(np.median(p["_ar"]["sb_v"] / g_v), 1e-300))
        row(C, fam=p["fam"], method=p["method"], B=p["B"], kappa=p["kappa"], r1=p["r1"], r10=p["r10"], r100=p["r100"],
            **{f"{a}{k}": p[f"{a}{k}"] for a in ("act_t", "pred0_t", "pred0_v", "lz_v") for k in (1, 10, 100)})
    for k, tk in ((1, "r1"), (10, "r10"), (100, "r100")):
        y = np.array([p[tk] for p in pts])
        row(C, summary=f"k{k}", rho_lz_v=rho(-np.array([p[f"lz_v{k}"] for p in pts]), y),
            **summ(np.array([p[f"pred0_t{k}"] - p[f"act_t{k}"] for p in pts]), "zero_test_oracle_"),
            **summ(np.array([p[f"pred0_v{k}"] for p in pts]) - y, "zero_val_"),
            **summ(lofo(pts, xfit=f"lz_v{k}", yfit=f"act_v{k}") - y, "lofo_logit_"))


@D("Y12", "law vs n: codes fixed (moments of the full set), items subsampled to 10% / 30% / 100%; sigma_b measured at 10% + the larger set's val profile predicts its recall")
def y12(C):
    rng = np.random.default_rng(C.seed); codes = (("rand", 2), ("joint_qaware", 1), ("joint_qaware", 2), ("iso_identity", 2))
    encs = {c: C.enc(*c) for c in codes}; res = {}
    for f in (0.1, 0.3, 1.0):
        nf = int(round(f * C.n))
        if nf < 400: continue
        S = C if f == 1.0 else subctx(C, C.X[np.sort(rng.choice(C.n, nf, replace=False))], C.Qc, C.Qv, C.Qt)
        for c, e in encs.items():
            Yh = e.encode(S.X); sc, ar = measure(S, e, Yh, gtfree=False); del Yh
            res[(f, c)] = dict(sc, _sb=ar["sb_v"], _Vv=vex(S)[1].astype(np.float64), _gap=ar["gap_v"])
        if S is not C: drop(S); del S
    fs = sorted({k[0] for k in res})
    if len(fs) < 2: row(C, skipped="n too small"); return
    f0 = fs[0]; cur = fit_curve([res[(f0, c)]["lz_v"] for c in codes], [res[(f0, c)]["r10_val"] for c in codes])
    errs = {"sigma_transfer": [], "curve_f0": [], "naive_same_recall": []}
    for f in fs:
        for c in codes:
            p, p0 = res[(f, c)], res[(f0, c)]
            st = formula_recall(p["_Vv"], p0["_sb"]).mean(); lz = np.log(max(np.median(p0["_sb"] / p["_gap"]), 1e-300))
            cv = float(cur([lz])[0]) if cur is not None else np.nan
            if f != f0:
                errs["sigma_transfer"].append(st - p["r10"]); errs["curve_f0"].append(cv - p["r10"]); errs["naive_same_recall"].append(p0["r10"] - p["r10"])
            row(C, n_items=int(round(f * C.n)), frac=f, method=c[0], B=c[1], r10=p["r10"], r10_val=p["r10_val"], sb_med_v=p["sb_med_v"],
                sb_ratio_vs_f0=float(np.median(p["_sb"] / np.maximum(p0["_sb"], 1e-30))), z_v=p["z_v"], pred_sigma_transfer=st, pred_curve_f0=cv)
    for k, e in errs.items():
        row(C, summary=k, fit_on_frac=f0, **summ(e))


@D("Y13", "law vs d: PCA-truncated problems (d' = 16 .. d): spectral sigma + val profile (zero-parameter) and leave-one-d-out z-curve predict recall")
def y13(C):
    w, U = np.linalg.eigh(C.Sx); U = U[:, ::-1]; res = []
    for r in [r for r in (16, 32, 64, 128, 256) if r < C.d] + [C.d]:
        if r < C.d:
            P = U[:, :r].astype(F32); mu = C.mu.astype(F32); S = subctx(C, (C.X - mu) @ P, C.Qc @ P, C.Qv @ P, C.Qt @ P)
        else:
            S = C
        Vv = vex(S)[1].astype(np.float64)
        for meth, B in (("rand", 2), ("joint_qaware", 1), ("joint_qaware", 2), ("iso_identity", 2)):
            e = S.enc(meth, B); ss = spec_sigma(S, e, S.Qv); sh = spec_sigma(S, e, S.Qv, shrink=True)
            Yh = e.encode(S.X); sc, ar = measure(S, e, Yh, gtfree=False); del Yh
            p = dict(dim=r, method=meth, B=B, r10=sc["r10"], r10_val=sc["r10_val"], lz_v=sc["lz_v"], pred0_v=sc["pred0_v"],
                     pred_spec=formula_recall(Vv, ss).mean(), pred_spec_shrink=formula_recall(Vv, sh).mean(),
                     sig_ratio_spec=float(np.median(ss / np.maximum(ar["sb_v"], 1e-30))))
            res.append(p)
        if S is not C: drop(S); del S
    lodo = lofo(res, grp="dim")
    for p, q in zip(res, lodo):
        p["pred_curve_lodo"] = q; row(C, **p)
    for k in ("pred0_v", "pred_spec", "pred_spec_shrink", "pred_curve_lodo"):
        row(C, summary=k, **summ([p[k] - p["r10"] for p in res]))


def ivf_topk(Qm, cs, Ys, st, rank, P, K=100):
    """IVF search over cells sorted by item: per cell, every query that probes it (rank < P) scores the cell's codes."""
    m = len(Qm); bv = np.full((m, K), -np.inf, F32); bi = np.full((m, K), -1, np.int64)
    for j in range(len(st) - 1):
        a, b = st[j], st[j + 1]
        if a == b: continue
        qs = np.nonzero(rank[:, j] < P)[0]
        if not len(qs): continue
        S = Qm[qs] @ Ys[a:b].T + cs[qs, j][:, None]
        Vc = np.concatenate([bv[qs], S], 1); Ic = np.concatenate([bi[qs], np.broadcast_to(np.arange(a, b), S.shape)], 1)
        p = np.argpartition(-Vc, K - 1, 1)[:, :K]; bv[qs] = np.take_along_axis(Vc, p, 1); bi[qs] = np.take_along_axis(Ic, p, 1)
    o = np.argsort(-bv, 1, kind="stable"); return np.take_along_axis(bi, o, 1)       # -1 = empty slot (< K candidates)


def ivf_metrics(C, I):
    """Standard metrics for candidate lists that may hold empty slots (-1). Empty slots get unique negative ids so they
    never match (C.evaluate / recall_rows assume unique ids and would over-count a repeated placeholder)."""
    nv = C.nv; bad = I < 0; J = np.where(bad, -(np.arange(I.shape[1]) + 1)[None, :], I); It, Jt, bt = I[nv:], J[nv:], bad[nv:]
    ex = gather_scores(C.Qt, C.X, np.where(bt[:, :100], 0, It[:, :100])); ex[bt[:, :100]] = -np.inf
    rr = np.take_along_axis(Jt[:, :100], np.argsort(-ex, 1, kind="stable"), 1)
    return dict(r10_val=hits_in(J[:nv, :10], C.gv[:, :10]).mean() / 10, r10=hits_in(Jt[:, :10], C.gt[:, :10]).mean() / 10,
                r100=hits_in(Jt[:, :100], C.gt[:, :100]).mean() / 100, r1=float((Jt[:, 0] == C.gt[:, 0]).mean()),
                r10_rerank100=hits_in(rr[:, :10], C.gt[:, :10]).mean() / 10, empty_slot_frac=float(bad[:, :100].mean())), J


@D("Y14", "law under IVF: residual codes (x - centroid), recall at nprobe predicted by P(cell probed) x Phi((s - tau_probed)/(sqrt2 sigma_b of the residual code))")
def y14(C):
    nl = int(max(16, min(1024, C.n // 200))); Cn, a = ivf(C, nl, C.seed); Rres = (C.X - Cn[a]).astype(F32); z = np.zeros(C.d)
    Sr = second_moment(Rres, z); order = np.argsort(a, kind="stable"); st = np.searchsorted(a[order], np.arange(nl + 1))
    cs = (C.Qall @ Cn.T).astype(F32); rank = np.argsort(np.argsort(-cs, 1, kind="stable"), 1)
    nv, na = C.nv, C.nana; Iex, Vex = C.ex; Vt64 = Vex.astype(np.float64); cell = a[Iex]; rk = np.take_along_axis(rank[nv:nv + na], cell, 1)
    Ps = sorted({max(1, nl // 64), max(1, nl // 16), max(1, nl // 4), nl})
    for meth in ("rand", "joint_qaware", "iso_identity"):
        for B in (1, 2):
            e = build_any(meth, Sr, C.Sq, z, B, C.alphas, C.deltas, np.random.default_rng(C.seed)); Yh = e.encode(Rres); Ys = Yh[order]
            Qm = e.qmap(C.Qall)
            Et = gather_scores(Qm[nv:nv + na], Yh, Iex) + np.take_along_axis(cs[nv:nv + na], cell, 1) - Vex
            sb, _, _ = boundary_sigma(Vex, Et); del Yh
            for P in Ps:
                bi = ivf_topk(Qm, cs, Ys, st, rank, P); m, J = ivf_metrics(C, np.where(bi >= 0, order[np.maximum(bi, 0)], -1))
                probed = rk < P; act = hits_in(J[nv:nv + na, :10], Iex[:, :10]) / 10
                Vp = np.where(probed, Vt64, -np.inf); Vs = -np.sort(-Vp, 1)                 # exact scores of probed items, desc
                tau = np.where(np.isfinite(Vs[:, 10]), (Vs[:, 9] + Vs[:, 10]) / 2, -np.inf)
                pj = probed[:, :10] * ndtr((Vt64[:, :10] - tau[:, None]) / (np.sqrt(2) * np.maximum(sb[:, None], 1e-12)))
                row(C, method=meth, B=B, nlist=nl, nprobe=P, bits_total=int(B * C.d) + (32 if meth.startswith("iso") else 0) + int(np.ceil(np.log2(nl))),
                    sb_med_t=np.median(sb), probe_ceiling=probed[:, :10].mean(), act_t=act.mean(), pred_law=pj.mean(1).mean(),
                    pred_err=pj.mean(1).mean() - act.mean(), pred_noprobe=formula_recall(Vt64, sb).mean(), oracle=1, **m)
            del Ys


def quant_factor(f, fb):
    lf = np.log(np.maximum(f, 1e-6)); lo, hi = np.quantile(lf, [0.001, 0.999]); L = 2 ** fb
    q = np.clip(np.round((lf - lo) / max(hi - lo, 1e-12) * (L - 1)), 0, L - 1); return np.exp(lo + q / (L - 1) * (hi - lo))


@D("Y15", "predict the per-vector factor's gain from the law: (none / 4-bit / float unbiased factor) x (iso, rand, joint): predicted vs measured gain, LOFO z-curve and zero-parameter")
def y15(C):
    pts = []
    for meth, Bs in (("iso_identity", (1, 2, 3)), ("rand", (1, 2)), ("joint_qaware", (1, 2))):
        for B in Bs:
            e = C.enc(meth, B); Y0 = e.encode(C.X); Yc, f = corrected(e, C.X, Y0, "unbiased"); base = int(np.sum(e.bits)) + (32 if e.isotropic else 0)
            for arm, Yh, extra in (("none", Y0, 0), ("f4", Y0 * quant_factor(f, 4)[:, None].astype(F32), 4), ("f32", Yc, 0 if e.isotropic else 32)):
                sc, _ = measure(C, e, Yh, gtfree=False)
                p = dict(method=meth, B=B, arm=arm, bits_total=base + extra, **{k: sc[k] for k in ("r10", "r10_val", "lz_v", "pred0_v", "pred0_t", "act_t", "sb_med_v")})
                row(C, **p); pts.append(p)
            del Y0, Yc
    cur = lofo(pts, grp="method")
    for p, q in zip(pts, cur): p["pred_curve"] = q
    E = {k: [] for k in ("zero_val", "curve_lofo", "zero_test_oracle")}; sgn = {k: [] for k in E}
    for p in pts:
        if p["arm"] == "none": continue
        b = next(q for q in pts if q["method"] == p["method"] and q["B"] == p["B"] and q["arm"] == "none"); g = p["r10"] - b["r10"]
        pr = dict(zero_val=p["pred0_v"] - b["pred0_v"], curve_lofo=p["pred_curve"] - b["pred_curve"], zero_test_oracle=p["pred0_t"] - b["pred0_t"])
        for k, v in pr.items():
            E[k].append(v - g); sgn[k].append(np.sign(v) == np.sign(g))
        row(C, method=p["method"], B=p["B"], arm=p["arm"], gain_act=g, extra_bits=p["bits_total"] - b["bits_total"],  # unequal memory by design
            **{f"gain_pred_{k}": v for k, v in pr.items()})
    for k in E:
        row(C, summary=f"gain_{k}", sign_agree=float(np.mean(sgn[k])) if sgn[k] else np.nan, **summ(E[k]))


@D("Y16", "bootstrap CI of the law's predictions: resample Q_val (fit), Q_test (truth), analysis queries; LOFO MAE CI per family, prediction-interval coverage")
def y16(C):
    pts = panel(C, PANEL_CORE); rng = np.random.default_rng(C.seed + 16); nb = 200
    nv, ntst, na = C.nv, len(C.Qt), C.nana; fams = sorted({p["fam"] for p in pts}); y = np.array([p["r10"] for p in pts])
    P = np.full((nb, len(pts)), np.nan); A = np.full((nb, len(pts)), np.nan); Z0 = np.full((nb, len(pts)), np.nan)
    for b in range(nb):
        iv, it, ia = rng.integers(0, nv, nv), rng.integers(0, ntst, ntst), rng.integers(0, na, na)
        bp = [dict(fam=p["fam"], lz_v=np.log(max(np.median(p["_ar"]["sb_v"][iv] / p["_ar"]["gap_v"][iv]), 1e-300)),
                   r10_val=p["_ar"]["act_v"][iv].mean()) for p in pts]
        P[b] = lofo(bp); A[b] = [p["_ar"]["rt"][it].mean() for p in pts]
        Z0[b] = [p["_ar"]["pr0_t"][ia].mean() - p["_ar"]["act_t"][ia].mean() for p in pts]
    pt = lofo(pts); lo, hi = np.nanpercentile(P, [2.5, 97.5], 0); alo, ahi = np.nanpercentile(A, [2.5, 97.5], 0)
    for i, p in enumerate(pts):
        row(C, fam=p["fam"], method=p["method"], B=p["B"], kappa=p["kappa"], pred=pt[i], pred_lo=lo[i], pred_hi=hi[i], r10=y[i], r10_lo=alo[i],
            r10_hi=ahi[i], inside=bool(lo[i] <= y[i] <= hi[i]), zero_err_lo=np.nanpercentile(Z0[:, i], 2.5), zero_err_hi=np.nanpercentile(Z0[:, i], 97.5))
    for g in fams + ["ALL"]:
        sel = np.array([g == "ALL" or p["fam"] == g for p in pts]); M = np.nanmean(np.abs(P[:, sel] - A[:, sel]), 1)
        row(C, family=g, lofo_mae=float(np.nanmean(np.abs(pt[sel] - y[sel]))), lofo_mae_lo=np.nanpercentile(M, 2.5), lofo_mae_hi=np.nanpercentile(M, 97.5),
            coverage=float(np.mean([(lo[i] <= y[i] <= hi[i]) for i in np.nonzero(sel)[0]])),
            zero_mae_lo=np.nanpercentile(np.nanmean(np.abs(Z0[:, sel]), 1), 2.5), zero_mae_hi=np.nanpercentile(np.nanmean(np.abs(Z0[:, sel]), 1), 97.5), n_boot=nb)


def qquant(Qm, qb):
    # review fix: max/(2^(qb-1) - 0.5) rounds the extremes to +-2^(qb-1), i.e. 2^qb + 1 levels (3-bit had 9 levels);
    # symmetric grid with 2^qb - 1 levels fits in qb bits
    sc = np.maximum(np.abs(Qm).max(1, keepdims=True), 1e-30) / (2 ** (qb - 1) - 1); return (np.round(Qm / sc) * sc).astype(F32), sc[:, 0].astype(np.float64)


@D("Y17", "law with quantised queries (8 / 4 / 3 bit): measured sigma_b, additive analytic sigma^2 = sigma_code^2 + step^2/12 |yhat_j - ybar|^2 (Q_val), and the float-query curve on quantised arms")
def y17(C):
    nv = C.nv; Iv, Vv = vex(C); Vv64 = Vv.astype(np.float64); pts = []
    for meth, B in (("iso_identity", 2), ("joint_qaware", 2), ("rand", 2), ("joint_qaware", 1)):
        e = C.enc(meth, B); Yh = e.encode(C.X); Qm0 = e.qmap(C.Qall); sb0 = None
        Yb = Yh[Iv[:, :50]].astype(np.float64); spread = ((Yb - Yb.mean(1, keepdims=True)) ** 2).sum(2).mean(1)   # per val query, top-50 items
        for qb in (0, 8, 4, 3):
            Qm, step = (Qm0, np.zeros(len(Qm0))) if qb == 0 else qquant(Qm0, qb)
            sc, ar = measure(C, e, Yh, Qm=Qm, gtfree=False)
            if qb == 0: sb0 = ar["sb_v"]
            sadd = np.sqrt(sb0 ** 2 + step[:nv] ** 2 / 12 * spread)
            p = dict(method=meth, B=B, query_bits=qb, pred_additive=formula_recall(Vv64, sadd).mean(),
                     sig_ratio_add_over_meas=float(np.median(sadd / np.maximum(ar["sb_v"], 1e-30))),
                     **{k: sc[k] for k in ("r10", "r10_val", "lz_v", "pred0_v", "pred0_t", "act_t", "sb_med_v")})
            pts.append(p)
        del Yh
    f = fit_curve([p["lz_v"] for p in pts if p["query_bits"] == 0], [p["r10_val"] for p in pts if p["query_bits"] == 0])
    for p in pts:
        p["pred_curve_float"] = float(f([p["lz_v"]])[0]) if f is not None else np.nan; row(C, **p)
    q = [p for p in pts if p["query_bits"] > 0]
    for k in ("pred0_v", "pred_additive", "pred_curve_float"):
        row(C, summary=k, **summ([p[k] - p["r10"] for p in q]))
    row(C, summary="pred0_t", oracle=1, **summ([p["pred0_t"] - p["act_t"] for p in q]))


Y18_GRID = ([s for f in ("scalar_rand", "scalar_pca", "scalar_joint") for s in S_(f, (1, 2, 3), (0.75, 1.0, 1.25, 1.5, 2.0))]
            + S_("iso", (1, 2, 3)) + [("pq", "pq_rand", B, 1.0) for B in (1, 2)])


@D("Y18", "Spearman sigma_b -> recall within the dataset (proxy 50 val queries x 5% items and full Q_val) and pooled over datasets ($Y_PRIOR): raw sigma vs gap-normalised z")
def y18(C):
    rng = np.random.default_rng(11); sub = np.sort(rng.choice(C.n, max(400, int(0.05 * C.n)), replace=False)); Xs = C.X[sub]; Qs = C.Qv[:50]
    Ie, Ve = topk(Qs, Xs, min(300, len(sub))); gs = np.maximum(Ve[:, 9].astype(np.float64) - Ve[:, 19], 1e-12)

    def proxy(C, e, Yh, sc, ar):
        Y = np.ascontiguousarray(Yh[sub]); E = gather_scores(e.qmap(Qs), Y, Ie, Qs @ e.muf) - Ve; sbp, _, _ = boundary_sigma(Ve, E)
        I, _ = topk(e.qmap(Qs), Y, 10, Qs @ e.muf)
        return dict(sb_proxy=float(np.median(sbp)), z_proxy=float(np.median(sbp / gs)), mse_proxy=float(np.mean(E.astype(np.float64) ** 2)),
                    r10_proxy=float(recall_rows(I, Ie[:, :10], 10).mean() / 10))
    pts = panel(C, Y18_GRID, extra=proxy, keep=()); y = np.array([p["r10"] for p in pts])
    kw = {f"rho_neg_{k}": rho(-np.array([p[k] for p in pts]), y) for k in ("sb_proxy", "z_proxy", "mse_proxy", "sb_med_v", "z_v", "mse_rand")}
    kw["rho_r10_proxy"] = rho([p["r10_proxy"] for p in pts], y)
    row(C, summary="within_dataset", n_cfg=len(pts), **kw)
    pp = prior_points(C)
    if pp:
        allp = pp + [dict(p, data=C.data) for p in pts]; ya = np.array([p["r10"] for p in allp])
        row(C, summary="pooled_datasets", n_datasets=len({p["data"] for p in allp}), n_cfg=len(allp),
            rho_neg_z_v=rho(-np.array([p["z_v"] for p in allp]), ya), rho_neg_lsb_v=rho(-np.array([p["lsb_v"] for p in allp]), ya),
            rho_pred0_v=rho([p["pred0_v"] for p in allp], ya))


def sim_recall_noise(C, noise, qmax=500, qchunk=25, seed=0):
    """Recall@10 of exact scores + simulated noise on EVERY item; noise(qidx, shape, rng) -> float32 (m, n)."""
    Qa = C.Qt[:min(C.nana, qmax)]; Iex = C.ex[0]; out = np.zeros(len(Qa)); rng = np.random.default_rng(seed)
    for a in range(0, len(Qa), qchunk):
        S = Qa[a:a + qchunk] @ C.X.T; M = S + noise(np.arange(a, a + len(S)), S.shape, rng)
        p = np.argpartition(-M, 9, 1)[:, :10]; out[a:a + len(S)] = recall_rows(p, Iex[a:a + len(S), :10], 10) / 10
    return out


@D("Y19", "1-bit codes: Gaussian law (closed form, simulation) vs simulation with the empirical residual shape measured on Q_val (skew / kurtosis correction)")
def y19(C):
    Iv, Vv = vex(C); Vv64 = Vv.astype(np.float64)
    for fam, meth, B in (("iso", "iso_identity", 1), ("scalar_rand", "rand", 1), ("scalar_joint", "joint_qaware", 1),
                         ("scalar_pca", "pca_qaware", 1), ("scalar_rand", "rand", 2)):
        e, Yh, info = build_code(C, fam, meth, B); sc, ar = measure(C, e, Yh, gtfree=False); del Yh
        s = Vv64[:, :200]; ev = ar["Ev"][:, :200].astype(np.float64); sm, em = s.mean(1, keepdims=True), ev.mean(1, keepdims=True)
        bt = ((s - sm) * (ev - em)).sum(1) / np.maximum(((s - sm) ** 2).sum(1), 1e-30); res = ((ev - em) - bt[:, None] * (s - sm))[:, :50]
        R = (res / np.maximum(res.std(1, keepdims=True), 1e-30)).ravel().astype(F32)
        sb = ar["sb_t"].astype(F32); nq = min(C.nana, 500)
        g = sim_recall_noise(C, lambda qi, sh, rng: sb[qi, None] * rng.standard_normal(sh, dtype=F32), seed=C.seed)
        emp_ = sim_recall_noise(C, lambda qi, sh, rng: sb[qi, None] * R[rng.integers(0, len(R), sh)], seed=C.seed)
        act = ar["act_t"][:nq]; pr = ar["pr0_t"][:nq]
        row(C, fam=fam, method=meth, B=B, uniform_bits=int(len(set(np.asarray(getattr(e, "bits", [B])).tolist())) == 1), resid_skew=float(skew(R)),
            resid_ex_kurt=float(kurtosis(R)), frac_beyond_3sd=float(np.mean(np.abs(R) > 3)), act_t=act.mean(), pred_closed_gauss=pr.mean(),
            pred_sim_gauss=g.mean(), pred_sim_empirical=emp_.mean(), err_closed=pr.mean() - act.mean(), err_sim_gauss=g.mean() - act.mean(),
            err_sim_emp=emp_.mean() - act.mean(), q_mae_sim_gauss=np.abs(g - act).mean(), q_mae_sim_emp=np.abs(emp_ - act).mean(), n_q=nq, oracle=1, r10=sc["r10"])


@D("Y20", "theory summary: MAE table family x predictor (zero-parameter test/val, GT-free, LOFO logit / iso, prior datasets) and keep flag (MAE < 0.02)")
def y20(C):
    pts = panel(C, PANEL_FULL); y = np.array([p["r10"] for p in pts]); pp = prior_points(C)
    preds = dict(zero_test_oracle=np.array([p["pred0_t"] - p["act_t"] for p in pts]), zero_val=np.array([p["pred0_v"] for p in pts]) - y,
                 gtfree=np.array([p["free_t"] for p in pts]) - y, gtfree_cov=np.array([p["freecov_t"] for p in pts]) - y,
                 lofo_logit=lofo(pts) - y, lofo_iso=lofo(pts, kind="iso") - y, gtfree_lofo_lin=lofo(pts, xfit="free_v", xpred="free_t", kind="lin") - y)
    if pp:
        f = fit_curve([p["lz_v"] for p in pp], [p["r10_val"] for p in pp])   # review fix: f is None for < 3 prior points
        if f is not None: preds["prior_datasets_logit"] = f([p["lz_v"] for p in pts]) - y
    for g in sorted({p["fam"] for p in pts}) + ["ALL"]:
        sel = np.array([g == "ALL" or p["fam"] == g for p in pts]); kw = {}
        for k, e in preds.items():
            kw[f"mae_{k}"] = float(np.nanmean(np.abs(e[sel]))); kw[f"max_{k}"] = float(np.nanmax(np.abs(e[sel])))
        key = "prior_datasets_logit" if "prior_datasets_logit" in preds else "lofo_logit"
        ev = int(np.isfinite(preds[key][sel]).sum())                          # Q22: no 'keep' without a measurable MAE
        row(C, family=g, n_cfg=int(sel.sum()), keep_predictor=key, keep=bool(ev > 0 and kw[f"mae_{key}"] < 0.02), keep_evaluable=bool(ev >= 3),
            n_prior_points=len(pp), **kw)
