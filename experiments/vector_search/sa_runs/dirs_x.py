"""Family X (round 3): robustness of the query-aware joint basis under query-distribution shift.

The joint basis (joint_qaware: W = U^T Sq^1/2, reverse water-filling on mu_i = eig(Sq^1/2 Sx Sq^1/2)) is learned from the
query log (C.Sq from C.Qc[:90000]). X asks when that dependence hurts: small logs, unseen query clusters, length / norm
covariate shift, adversarial directions, mixtures with in-modal queries, stale logs, noise, low-rank / mean-only query
statistics, quantised logs, and whether a label-free statistic predicts the gain.

Protocol (fixed for the whole family):
* Every knob (shrinkage lambda, rank r, rho, routing threshold) is chosen on a validation set drawn from the distribution
  the method is allowed to see (e.g. val queries of the SEEN clusters under drift). Test queries only report.
* Arms built from statistics of the shifted / test distribution (full log incl. held-out clusters, shifted-query moments,
  later log) are labelled oracle=1. They are upper bounds, never candidates.
* kappa = 1 for every arm (equal calibration freedom; round 1: kappa* = 1 for iso codes, <= +0.005 for joint).
* bits_total = bits per item including side info: B*d, +32 for iso_identity (one stored norm per vector).
* Shrinkage (pre-declared): Sq_lam = (1 - lam) Sq + lam T, T = tr(Sq)/d * I ("I") or the item second moment
  Sx + mu mu^T rescaled to tr(Sq) ("Sx"); lam in LAMS. Rules: "argmax" (best val r10) and "safe" (largest lam whose
  val r10 is within TOL of the best). lam = 1 with T = I is the PCA basis of Sx (= pca_recon up to block rotations).
* Keep criterion (DIRECTIONS_R3 X): joint+shrink loses <= 0.005 r10 to iso on every shifted part and keeps >= 70 % of
  the joint-over-iso gain on in-distribution parts. keep rows report both with paired bootstrap CIs.
Recall here is recall@10 of the code's own top-10 (no rerank)."""
import numpy as np
from scipy.stats import spearmanr, rankdata
from .directions import D
from .data import SETS, _find, NVAL
from .dirs_h import kmeans_w, assign_pq
from qvs.core import second_moment
from qvs.methods import joint_basis, predicted_mse
from qvs.sa import topk, recall_rows, scaled, build_any, inv_floor

F32 = np.float32
NC = 90_000                                   # calibration log = C.Qc[:90000]
BS = (1, 2)
LAMS = (0.0, 0.05, 0.1, 0.2, 0.4, 0.7)
TOL = 0.003                                   # "safe" rule tolerance on val r10 (below the 1000-query noise level)
KEEP_LOSS, KEEP_RET = 0.005, 0.7
REFS = (("iso", "iso_identity"), ("rand", "rand"), ("pca_recon", "pca_recon"))   # query-free references


# ------------------------------------------------------------------ small utilities
def f32(A):
    return np.ascontiguousarray(A, F32)


def mn(a):
    return float(np.mean(a)) if len(a) else None


def bt(method, B, d):
    return int(round(B * d)) + (32 if method.startswith("iso") else 0)


def pci(a, b, nb=1000, seed=0):
    """Paired bootstrap mean difference a - b with 95 % CI (None if empty)."""
    x = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    if len(x) == 0: return None, None, None
    rng = np.random.default_rng(seed); bm = np.empty(nb)
    for s in range(0, nb, 100):
        bm[s:s + 100] = x[rng.integers(0, len(x), (min(100, nb - s), len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def auroc(score, label):
    """Mann-Whitney AUROC of score for label == 1 (None if one class is empty)."""
    label = np.asarray(label, bool); n1 = int(label.sum()); n0 = len(label) - n1
    if n1 == 0 or n0 == 0: return None
    r = rankdata(score); return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sxu(C):
    """Item second moment (items-as-queries prior), cached on the context."""
    c = C.__dict__.setdefault("_x_cache", {})
    if "sxu" not in c: c["sxu"] = C.Sx + np.outer(C.mu, C.mu)
    return c["sxu"]


def shrink(C, Sq, lam, kind="I"):
    if lam == 0: return Sq
    if kind == "I": T = np.eye(C.d) * (np.trace(Sq) / C.d)
    else: T = sxu(C); T = T * (np.trace(Sq) / np.trace(T))
    return (1.0 - lam) * Sq + lam * T


def lw_lambda(Q, S, chunk=20000):
    """Ledoit-Wolf shrinkage intensity toward tr(S)/d * I for the (uncentred) second-moment estimator S = Q^T Q / m."""
    m, d = Q.shape; mu = np.trace(S) / d; delta2 = float(((S - mu * np.eye(d)) ** 2).sum())
    fro2 = float((S ** 2).sum()); tot = 0.0
    for s in range(0, m, chunk):
        Z = np.asarray(Q[s:s + chunk], np.float64); n2 = (Z ** 2).sum(1)
        tot += float((n2 ** 2).sum() - 2 * ((Z @ S) * Z).sum() + len(Z) * fro2)
    beta2 = min(tot / m ** 2, delta2)
    return float(beta2 / delta2) if delta2 > 0 else 1.0


def oas_lambda(S, m):
    """Oracle-approximating shrinkage intensity (Chen et al. 2010) toward tr(S)/d * I."""
    d = S.shape[0]; tr = np.trace(S); tr2 = float((S ** 2).sum())
    den = (m + 1 - 2 / d) * (tr2 - tr ** 2 / d)
    return float(min(1.0, ((1 - 2 / d) * tr2 + tr ** 2) / den)) if den > 0 else 1.0


def choose(vals, knobs, tol=TOL, larger_safer=True):
    """Index of the val-argmax and of the 'safe' choice (most conservative knob within tol of the best)."""
    v = np.array([-np.inf if x is None else x for x in vals]); ia = int(np.argmax(v))
    ok = np.nonzero(v >= v[ia] - tol)[0]; kk = np.asarray(knobs, np.float64)[ok]
    return ia, int(ok[np.argmax(kk) if larger_safer else np.argmin(kk)])


def subspace(A, B_):
    """Principal-angle summary between span(A) and span(B_) (columns): mean cos^2 and the largest angle (degrees)."""
    qa, _ = np.linalg.qr(np.asarray(A, np.float64)); qb, _ = np.linalg.qr(np.asarray(B_, np.float64))
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0, 1)
    return float((s ** 2).mean()), float(np.degrees(np.arccos(s.min())))


def spectrum_stats(mu):
    mu = np.asarray(mu, np.float64); mu = np.maximum(mu, 1e-12 * mu.max())
    return dict(am_gm=float(mu.mean() / np.exp(np.log(mu).mean())), eff_rank=float(mu.sum() ** 2 / (mu ** 2).sum()),
                eff_rank_frac=float(mu.sum() ** 2 / (mu ** 2).sum() / len(mu)))


# ------------------------------------------------------------------ query sets + evaluation
class QS:
    """Named query sets with exact top-10 ground truth; one top-k pass per encoder over the requested sets."""
    def __init__(self, C, std=True):
        self.C, self.sets = C, {}
        if std:
            self.add("val", C.Qv, C.gv); self.add("test", C.Qt, C.gt)

    def add(self, name, Q, G=None):
        Q = f32(Q); G = topk(Q, self.C.X, 10)[0] if G is None else np.asarray(G)[:, :10]
        self.sets[name] = (Q, G)

    def rec(self, e, Yh, names=None):
        names = list(self.sets) if names is None else list(names)
        Q = np.concatenate([self.sets[k][0] for k in names]); G = np.concatenate([self.sets[k][1] for k in names])
        I, _ = topk(e.qmap(Q), Yh, 10)                       # the per-query offset <q, mu> does not change the ranking
        r = recall_rows(I, G, 10).astype(F32) / 10; out, s = {}, 0
        for k in names:
            m = len(self.sets[k][0]); out[k] = r[s:s + m]; s += m
        return out


def enc(C, method, B, Sq=None, kappa=1.0):
    return scaled(build_any(method, C.Sx, C.Sq if Sq is None else Sq, C.mu, B, C.alphas, C.deltas,
                            np.random.default_rng(C.seed)), kappa)


def run(C, S, method, B, Sq=None, names=None):
    e = enc(C, method, B, Sq); Yh = e.encode(C.X); r = S.rec(e, Yh, names); del Yh
    return r, e


def part(rec, p):
    s, m = p; a = rec[s]
    return a if m is None else a[m]


def summ(rec, spl):
    return {f"r10_{k}": mn(part(rec, p)) for k, p in spl.items()}


# ------------------------------------------------------------------ query clusters / drift splits
def qclusters(C, k=16):
    c = C.__dict__.setdefault("_x_cache", {})
    if ("clu", k) not in c:
        Cn = kmeans_w(C.Qc[:30000], k, iters=10, seed=C.seed)
        c[("clu", k)] = (Cn, assign_pq(f32(C.Qc[:NC]), Cn), assign_pq(C.Qv, Cn), assign_pq(C.Qt, Cn))
    return c[("clu", k)]


def drift_masks(C, kind="random", k=16, hold=4):
    """Seen masks of (calibration, val, test) queries when `hold` of k query clusters are never logged.
    random: held clusters drawn with the job seed; far: the clusters whose centroid is farthest from the log mean."""
    Cn, lc, lv, lt = qclusters(C, k)
    if kind == "random": held = np.sort(np.random.default_rng(C.seed + 101).choice(k, hold, replace=False))
    else: held = np.sort(np.argsort(-np.linalg.norm(Cn - C.Qc[:NC].mean(0), axis=1))[:hold])
    seen = ~np.isin(np.arange(k), held)
    return seen[lc], seen[lv], seen[lt], held


# ------------------------------------------------------------------ shrinkage selection and keep statistics
def shrink_select(C, S, B, Sq, vpart, kind="I", lams=LAMS, known=None):
    """Joint at Sq_lam for every lam, scored on the allowed val part only; the chosen lam (argmax / safe) is then
    evaluated on every set of S. Returns {rule: (lam, rec)} and the val curve."""
    known = dict(known or {}); vals = []
    for lam in lams:
        r = known[lam] if lam in known else run(C, S, "joint_qaware", B, shrink(C, Sq, lam, kind), [vpart[0]])[0]
        vals.append(mn(part(r, vpart)))
    ia, isafe = choose(vals, lams); out = {}
    for rule, i in (("argmax", ia), ("safe", isafe)):
        lam = lams[i]
        if lam not in known: known[lam] = run(C, S, "joint_qaware", B, shrink(C, Sq, lam, kind))[0]
        out[rule] = (lam, known[lam])
    return out, vals


def keep_row(C, res, a, ind, sh, B, **kw):
    """Keep criterion for arm a: loss vs iso on shifted parts (<= KEEP_LOSS) and retention of the joint gain on
    in-distribution parts (>= KEEP_RET). Returns the stats dict (also recorded)."""
    out = {}
    for pn, p in ind.items():
        gj = mn(part(res["joint_seen"], p) - part(res["iso"], p)); ga = mn(part(res[a], p) - part(res["iso"], p))
        out[f"gain_joint_{pn}"] = gj; out[f"gain_arm_{pn}"] = ga
        # retention only when joint really gains in-distribution; otherwise judge the part by the loss rule (review fix:
        # a negative gj inverted the ratio, so arms losing MORE than joint passed)
        pos = gj is not None and gj > 1e-4
        out[f"joint_gain_positive_{pn}"] = int(pos)
        out[f"retention_{pn}"] = (ga / gj) if pos else None
        if not pos and ga is not None: out[f"loss_vs_iso_ind_{pn}"] = -ga
    for pn, p in sh.items():
        dm, lo, hi = pci(part(res["iso"], p), part(res[a], p))
        out[f"loss_vs_iso_{pn}"] = dm; out[f"loss_ci_lo_{pn}"] = lo; out[f"loss_ci_hi_{pn}"] = hi
    losses = [out[f"loss_vs_iso_{pn}"] for pn in sh if out[f"loss_vs_iso_{pn}"] is not None]
    losses += [out[f"loss_vs_iso_ind_{pn}"] for pn in ind if f"loss_vs_iso_ind_{pn}" in out]
    rets = [out[f"retention_{pn}"] for pn in ind if out[f"retention_{pn}"] is not None]
    out["max_loss_shifted"] = max(losses) if losses else None
    out["min_retention"] = min(rets) if rets else None
    out["keep_evaluable"] = int(bool(losses) and (bool(rets) or any(f"loss_vs_iso_ind_{pn}" in out for pn in ind)))
    out["keep_pass"] = int(out["keep_evaluable"] and (not losses or max(losses) <= KEEP_LOSS) and (not rets or min(rets) >= KEEP_RET))
    C.row(**kw, B=B, keep_arm=a, **out)
    return out


def shift_block(C, S, B, Sq, vpart, ind, sh, refs, shrink_arms=True, qaware=True, extra=(), **kw):
    """Standard shift experiment for one bit budget: query-free references (iso, rand, pca_recon; cached in refs),
    joint and pca_qaware from the allowed log Sq, joint + identity shrinkage chosen on vpart, and extra arms
    (name, method, Sq, oracle). Rows: one per arm, paired CIs vs iso per part, keep criterion per shrink arm."""
    spl = {"val_seen": vpart, **ind, **sh}; res, meta = {}, {}
    for name, meth in REFS:
        if (name, B) not in refs: refs[(name, B)] = run(C, S, meth, B)[0]
        res[name] = refs[(name, B)]; meta[name] = dict(method=meth, oracle=0)
    jobs = [("joint_seen", "joint_qaware", Sq, 0)] + ([("pca_qaware_seen", "pca_qaware", Sq, 0)] if qaware else []) + list(extra)
    for name, meth, Sqa, orc in jobs:
        res[name] = run(C, S, meth, B, Sqa)[0]; meta[name] = dict(method=meth, oracle=orc)
    if shrink_arms:
        sel, vals = shrink_select(C, S, B, Sq, vpart, known={0.0: res["joint_seen"]})
        C.row(**kw, B=B, arm="shrink_val_curve", lams=list(LAMS), val_curve=[None if v is None else round(v, 6) for v in vals])
        for rule, (lam, rec) in sel.items():
            res[f"shrink_{rule}"] = rec; meta[f"shrink_{rule}"] = dict(method="joint_qaware", oracle=0, lam=lam, rule=rule, target="I")
    for name, rec in res.items():
        C.row(**kw, B=B, arm=name, **meta[name], bits_total=bt(meta[name]["method"], B, C.d), **summ(rec, spl))
    parts = {**ind, **sh}
    for a in ["joint_seen"] + [k for k in res if k.startswith("shrink_")]:
        for b in ("iso", "pca_recon") + (("pca_qaware_seen",) if a == "joint_seen" and qaware else ()):
            for pn, p in parts.items():
                dm, lo, hi = pci(part(res[a], p), part(res[b], p))
                C.row(**kw, B=B, compare=f"{a}-{b}", part=pn, shifted=int(pn in sh), diff=dm, ci_lo=lo, ci_hi=hi, nq=len(part(res[b], p)))
    for name, _, _, orc in extra:
        for pn, p in parts.items():
            dm, lo, hi = pci(part(res["joint_seen"], p), part(res[name], p))
            C.row(**kw, B=B, compare=f"joint_seen-{name}", part=pn, shifted=int(pn in sh), diff=dm, ci_lo=lo, ci_hi=hi, oracle=orc)
    keep = {a: keep_row(C, res, a, ind, sh, B, **kw) for a in res if a.startswith("shrink_")} if shrink_arms else {}
    return res, keep


# ------------------------------------------------------------------ shifted query generators
def noisy(C, Q, s, seed):
    rng = np.random.default_rng(seed); Q = np.asarray(Q, F32)
    return f32(Q + s * rng.standard_normal(Q.shape).astype(F32) * np.linalg.norm(Q, axis=1, keepdims=True) / np.sqrt(C.d))


def items_as_queries(C, m, seed):
    """Random items + 0.01 relative noise (T03 convention: avoids exact self-matches)."""
    rng = np.random.default_rng(seed); X = C.X[rng.choice(C.n, min(m, C.n), replace=False)]
    return f32(X + 0.01 * rng.standard_normal(X.shape).astype(F32) * np.linalg.norm(X, axis=1, keepdims=True) / np.sqrt(C.d))


def steer(Q, U, t, seed):
    """q + t |q| g, g a random unit vector in span(U) (U orthonormal columns)."""
    rng = np.random.default_rng(seed); g = rng.standard_normal((len(Q), U.shape[1])) @ U.T
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)
    return f32(Q + t * np.linalg.norm(Q, axis=1, keepdims=True) * g)


def low_dirs(C, Sq, kind):
    """Orthonormal basis (d x r) of the directions the joint code serves worst: bottom-r eigenvectors of Sq ('sq_low')
    or the span of the r joint-basis rows with the smallest mu (fewest bits; 'joint_low'). r = max(2, d // 8)."""
    r = max(2, C.d // 8)
    if kind == "sq_low":
        w, U = np.linalg.eigh((Sq + Sq.T) / 2); return U[:, :r]
    W, _ = joint_basis(C.Sx, Sq); q, _ = np.linalg.qr(W[-r:].T); return q


# ================================================================== directions
@D("X01", "log size (100 .. 90k) x Ledoit-Wolf / val-chosen identity shrinkage of Sq for the joint basis")
def x01(C):
    S = QS(C); spl = {"val": ("val", None), "test": ("test", None)}
    MS = [m for m in (90000, 10000, 3000, 1000, 300, 100) if m <= len(C.Qc)]
    for B in BS:
        iso = run(C, S, "iso_identity", B)[0]; C.row(B=B, arm="iso", method="iso_identity", bits_total=bt("iso", B, C.d), **summ(iso, spl))
        full = None
        for m in MS:
            Q = C.Qc[:m]; Sq = second_moment(Q); lw = lw_lambda(Q, Sq); oas = oas_lambda(Sq, m); curve = []
            for lam in LAMS:
                r = run(C, S, "joint_qaware", B, shrink(C, Sq, lam))[0]; curve.append(r)
                C.row(B=B, log_size=m, arm="grid", lam=lam, bits_total=bt("joint", B, C.d), **summ(r, spl))
            if full is None: full = curve[0]
            ia, isafe = choose([mn(r["val"]) for r in curve], LAMS)
            rl = run(C, S, "joint_qaware", B, shrink(C, Sq, lw))[0]
            arms = {"none": (0.0, curve[0]), "val_argmax": (LAMS[ia], curve[ia]), "val_safe": (LAMS[isafe], curve[isafe]), "ledoit_wolf": (lw, rl)}
            for rule, (lam, r) in arms.items():
                d_iso = pci(r["test"], iso["test"]); d_full = pci(r["test"], full["test"])
                gfull = mn(full["test"] - iso["test"])
                C.row(B=B, log_size=m, arm=rule, lam=lam, oas_lambda_info=oas, bits_total=bt("joint", B, C.d), **summ(r, spl),
                      diff_vs_iso=d_iso[0], ci_lo_vs_iso=d_iso[1], ci_hi_vs_iso=d_iso[2],
                      diff_vs_full_log=d_full[0], ci_lo_vs_full=d_full[1], ci_hi_vs_full=d_full[2],
                      retention_of_full_gain=(d_iso[0] / gfull) if gfull > 1e-4 else None)


@D("X02", "query drift: Sq from 12 of 16 query k-means clusters, test on held-out clusters; joint vs iso vs pca (random / far split)")
def x02(C):
    S = QS(C); refs = {}
    for kind in ("random", "far"):
        mc, mv, mt, held = drift_masks(C, kind); Sq_s = second_moment(C.Qc[:NC][mc]); Sq_u = second_moment(C.Qc[:NC][~mc])
        C.row(split=kind, held=[int(h) for h in held], n_log_seen=int(mc.sum()), nq_val_seen=int(mv.sum()),
              nq_test_seen=int(mt.sum()), nq_test_unseen=int((~mt).sum()))
        for B in BS:
            shift_block(C, S, B, Sq_s, ("val", mv), {"test_seen": ("test", mt)}, {"test_unseen": ("test", ~mt)}, refs,
                        shrink_arms=False, extra=(("joint_full_log", "joint_qaware", C.Sq, 1), ("joint_unseen_log", "joint_qaware", Sq_u, 1)),
                        split=kind)


@D("X03", "shrink Sq toward the item prior (Sx) and toward I, lambda chosen on Q_val: in distribution and under the X02 drift")
def x03(C):
    S = QS(C); mc, mv, mt, held = drift_masks(C, "random"); Qs = C.Qc[:NC][mc]
    scen = (("in_dist", C.Sq, C.Qc[:NC], ("val", None), {"test": ("test", None)}, {}),
            ("drift_random", second_moment(Qs), Qs, ("val", mv), {"test_seen": ("test", mt)}, {"test_unseen": ("test", ~mt)}))
    for B in BS:
        iso = run(C, S, "iso_identity", B)[0]
        for sc, Sq, Qlog, vp, ind, sh in scen:
            spl = {"val_seen": vp, **ind, **sh}
            C.row(scenario=sc, B=B, arm="iso", method="iso_identity", bits_total=bt("iso", B, C.d), **summ(iso, spl))
            j0 = run(C, S, "joint_qaware", B, Sq)[0]
            res = {"iso": iso, "joint_seen": j0}
            for kind in ("I", "Sx"):
                curve = [j0] + [run(C, S, "joint_qaware", B, shrink(C, Sq, lam, kind))[0] for lam in LAMS[1:]]
                for lam, r in zip(LAMS, curve):
                    C.row(scenario=sc, B=B, arm="grid", target=kind, lam=lam, bits_total=bt("joint", B, C.d), **summ(r, spl))
                ia, isafe = choose([mn(part(r, vp)) for r in curve], LAMS)
                for rule, i in (("argmax", ia), ("safe", isafe)):
                    a = f"shrink{kind}_{rule}"; res[a] = curve[i]
                    C.row(scenario=sc, B=B, arm=a, target=kind, rule=rule, lam=LAMS[i], bits_total=bt("joint", B, C.d), **summ(curve[i], spl))
            lw = lw_lambda(Qlog, Sq); res["shrinkI_lw"] = run(C, S, "joint_qaware", B, shrink(C, Sq, lw))[0]
            C.row(scenario=sc, B=B, arm="shrinkI_lw", target="I", rule="ledoit_wolf", lam=lw, bits_total=bt("joint", B, C.d), **summ(res["shrinkI_lw"], spl))
            for a in [k for k in res if k.startswith("shrink")]:
                keep_row(C, res, a, ind, sh, B, scenario=sc)


@D("X04", "length shift: Sq from short queries, test on long ones (token-length metadata if shipped, else a labelled norm / typicality proxy)")
def x04(C):
    stat, by = None, None
    try:
        c = SETS[C.data]
        import os
        from .data import DATA
        # this dataset's own files only (a session mounts every job's datasets; np.load raises FileNotFoundError)
        Ll = np.load(os.path.join(DATA, c["slug"], "query.learn.len.npy")); Lt = np.load(os.path.join(DATA, c["slug"], "query.test.len.npy"))
        assert len(Ll) >= NC + NVAL and len(Lt) >= len(C.Qt)
        stat = (np.asarray(Ll[:NC], np.float64)[:len(C.Qc[:NC])], np.asarray(Ll[NC:NC + NVAL], np.float64), np.asarray(Lt[:len(C.Qt)], np.float64))
        by = "token_length"
    except (KeyError, FileNotFoundError):
        nr = lambda Q: np.linalg.norm(np.asarray(Q, np.float64), axis=1)
        n_c = nr(C.Qc[:NC])
        if n_c.std() / max(n_c.mean(), 1e-30) > 0.01:
            stat, by = (n_c, nr(C.Qv), nr(C.Qt)), "proxy_query_norm"
        else:
            m = C.Qc[:NC].mean(0).astype(np.float64); m /= np.linalg.norm(m) + 1e-30
            cs = lambda Q: (np.asarray(Q, np.float64) @ m) / np.maximum(nr(Q), 1e-30)
            stat, by = (cs(C.Qc[:NC]), cs(C.Qv), cs(C.Qt)), "proxy_cos_to_query_mean"
    sc, sv, st = stat; thr = float(np.median(sc)); mc, mv, mt = sc <= thr, sv <= thr, st <= thr
    S = QS(C); refs = {}; Sq_s = second_moment(C.Qc[:NC][mc])
    C.row(split_by=by, length_metadata=int(by == "token_length"), threshold=thr, n_log_short=int(mc.sum()),
          nq_val_short=int(mv.sum()), nq_test_short=int(mt.sum()), nq_test_long=int((~mt).sum()))
    if mv.sum() == 0 or (~mt).sum() == 0:
        C.row(split_by=by, status="skipped_empty_split"); return
    for B in BS:
        shift_block(C, S, B, Sq_s, ("val", mv), {"test_short": ("test", mt)}, {"test_long": ("test", ~mt)}, refs,
                    extra=(("joint_full_log", "joint_qaware", C.Sq, 1),), split_by=by)


@D("X05", "stress test: test queries steered toward the smallest-eigenvalue directions of Sq / the fewest-bit joint rows")
def x05(C):
    S = QS(C); refs = {}; Qt = C.Qt[:1000]; sh, extra = {}, []
    for kind in ("sq_low", "joint_low"):
        U = low_dirs(C, C.Sq, kind)
        for t in (0.5, 1.0):
            nm = f"{kind}_t{t}"; S.add(nm, steer(Qt, U, t, C.seed + 5)); sh[nm] = (nm, None)
            extra.append((f"oracle_{nm}", "joint_qaware", C.Sq + (t * t * np.trace(C.Sq) / U.shape[1]) * (U @ U.T), 1))
    C.row(r_dirs=max(2, C.d // 8), nq_shifted=len(Qt))
    for B in BS:
        shift_block(C, S, B, C.Sq, ("val", None), {"test": ("test", None)}, sh, refs, extra=extra)


@D("X06", "query mixture p * real test + (1 - p) * items-as-queries, p in {0, .25, .5, .75, 1}; fixed basis vs mixture oracle")
def x06(C):
    S = QS(C); refs = {}; S.add("items", items_as_queries(C, 1000, C.seed + 6)); PS = (0.0, 0.25, 0.5, 0.75, 1.0)
    extra = tuple((f"oracle_mix_p{p}", "joint_qaware", p * C.Sq + (1 - p) * sxu(C), 1) for p in PS[:-1])
    for B in BS:
        res, _ = shift_block(C, S, B, C.Sq, ("val", None), {"test": ("test", None)}, {"items": ("items", None)}, refs, extra=extra)
        for a, r in res.items():
            for p in PS:
                mix = p * mn(r["test"]) + (1 - p) * mn(r["items"])
                dr, di = pci(r["test"], res["iso"]["test"]), pci(r["items"], res["iso"]["items"])
                # CI of the mixture difference: the two groups are independent, combine their bootstrap half-widths
                hw = np.sqrt((p * (dr[2] - dr[1]) / 2) ** 2 + ((1 - p) * (di[2] - di[1]) / 2) ** 2)
                dm = p * dr[0] + (1 - p) * di[0]
                C.row(B=B, arm=a, p_real=p, r10_mixture=mix, diff_vs_iso=dm, ci_lo=dm - hw, ci_hi=dm + hw,
                      oracle=int(a.startswith("oracle")), oracle_matches_p=int(a == f"oracle_mix_p{p}"))


@D("X07", "stale basis: Sq from the first 10% of the log vs the full log; code not re-encoded while queries drift (PC1-ordered and file order)")
def x07(C):
    S = QS(C); refs = {}; Q = C.Qc[:NC]; mq = Q.mean(0).astype(np.float64)
    w, U = np.linalg.eigh(second_moment(Q, mq)); u = U[:, -1]
    pc = (np.asarray(Q, np.float64) - mq) @ u; edges = np.quantile(pc, np.linspace(0, 1, 11)[1:-1])
    dv = np.searchsorted(edges, (np.asarray(C.Qv, np.float64) - mq) @ u); dt = np.searchsorted(edges, (np.asarray(C.Qt, np.float64) - mq) @ u)
    early, late = pc <= edges[0], pc > edges[-1]
    ind = {"test_dec0": ("test", dt == 0)}; sh = {f"test_dec{i}": ("test", dt == i) for i in range(1, 10)}
    C.row(order="pc1", nq_val_early=int((dv == 0).sum()), nq_test_per_decile=[int((dt == i).sum()) for i in range(10)])
    for B in BS:
        shift_block(C, S, B, second_moment(Q[early]), ("val", dv == 0), ind, sh, refs, qaware=False, order="pc1",
                    extra=(("joint_full_log", "joint_qaware", C.Sq, 1), ("joint_recent10", "joint_qaware", second_moment(Q[late]), 1)))
        # file order: the log's first 10 % (time order of the learn file) vs the whole log, on the same deciles
        r10 = run(C, S, "joint_qaware", B, second_moment(Q[:NC // 10]))[0]
        C.row(order="file", B=B, arm="joint_first10pct_file", bits_total=bt("joint", B, C.d), **summ(r10, {"val": ("val", None), "test": ("test", None), **ind, **sh}))


@D("X08", "query noise (T04 for the joint basis): test queries + relative Gaussian noise 0.1 / 0.3 / 0.5, GT recomputed")
def x08(C):
    S = QS(C); refs = {}; Qt = C.Qt[:1000]; sh, extra = {}, []
    for s in (0.1, 0.3, 0.5):
        nm = f"noise_{s}"; S.add(nm, noisy(C, Qt, s, C.seed + 8)); sh[nm] = (nm, None)
        # noisy-query second moment = Sq + s^2 tr(Sq)/d I exactly in expectation: identity shrinkage, lam = s^2 / (1 + s^2)
        extra.append((f"oracle_{nm}", "joint_qaware", C.Sq + s * s * np.trace(C.Sq) / C.d * np.eye(C.d), 1))
    C.row(oracle_lam_equiv={f"{s}": round(s * s / (1 + s * s), 4) for s in (0.1, 0.3, 0.5)}, nq_shifted=len(Qt))
    for B in BS:
        shift_block(C, S, B, C.Sq, ("val", None), {"test": ("test", None)}, sh, refs, extra=extra)


def lowrank(Sq, r):
    """Top-r eigenpairs of Sq + isotropic floor on the complement (trace preserved)."""
    w, U = np.linalg.eigh((Sq + Sq.T) / 2); o = np.argsort(-w); w, U = w[o], U[:, o]; d = len(w)
    if r >= d: return Sq
    fl = max((w.sum() - w[:r].sum()) / (d - r), 1e-12 * w[0])
    return (U[:, :r] * w[:r]) @ U[:, :r].T + fl * (np.eye(d) - U[:, :r] @ U[:, :r].T)


@D("X09", "low-rank Sq: top-r eigenvalues + isotropic floor, r = 1, 4, 16, 64, full; in distribution and under drift (r chosen on val)")
def x09(C):
    S = QS(C); mc, mv, mt, _ = drift_masks(C, "random"); RS = [r for r in (1, 4, 16, 64) if r < C.d] + [C.d]
    scen = (("in_dist", C.Sq, ("val", None), {"test": ("test", None)}),
            ("drift_random", second_moment(C.Qc[:NC][mc]), ("val", mv), {"test_seen": ("test", mt), "test_unseen": ("test", ~mt)}))
    for B in BS:
        iso = run(C, S, "iso_identity", B)[0]
        for sc, Sq, vp, tp in scen:
            spl = {"val_seen": vp, **tp}; recs = []
            C.row(scenario=sc, B=B, arm="iso", bits_total=bt("iso", B, C.d), **summ(iso, spl))
            for r in RS:
                rr = run(C, S, "joint_qaware", B, lowrank(Sq, r))[0]; recs.append(rr)
                C.row(scenario=sc, B=B, arm="lowrank", rank=r, full_rank=int(r >= C.d), bits_total=bt("joint", B, C.d), **summ(rr, spl))
            ia, isafe = choose([mn(part(x, vp)) for x in recs], RS, larger_safer=False)   # safe = smallest rank within TOL
            for rule, i in (("argmax", ia), ("safe_small_rank", isafe)):
                C.row(scenario=sc, B=B, arm=f"rank_{rule}", rank=RS[i], bits_total=bt("joint", B, C.d), **summ(recs[i], spl),
                      **{f"diff_vs_iso_{k}": mn(part(recs[i], p) - part(iso, p)) for k, p in tp.items()},
                      **{f"diff_vs_full_{k}": mn(part(recs[i], p) - part(recs[-1], p)) for k, p in tp.items()})


@D("X10", "query mean only: Sq = m m^T + isotropic (or item-prior) floor, m from 100 / 1k / 90k queries -- a log-free 'cheap joint'")
def x10(C):
    S = QS(C); spl = {"val": ("val", None), "test": ("test", None)}
    for B in BS:
        res = {}
        for name, meth, Sq in (("iso", "iso_identity", None), ("pca_recon", "pca_recon", None), ("joint_full", "joint_qaware", C.Sq)):
            res[name] = run(C, S, meth, B, Sq)[0]; C.row(B=B, arm=name, bits_total=bt(meth, B, C.d), **summ(res[name], spl))
        for M in [m for m in (100, 1000, 90000) if m <= len(C.Qc)]:
            Q = np.asarray(C.Qc[:M], np.float64); m = Q.mean(0); e2 = float((Q ** 2).sum(1).mean()); res_ = max(e2 - m @ m, 1e-12 * e2)
            for floor in ("I", "Sx"):
                F = np.eye(C.d) / C.d if floor == "I" else sxu(C) / np.trace(sxu(C))
                r = run(C, S, "joint_qaware", B, np.outer(m, m) + res_ * F)[0]
                C.row(B=B, arm="mean_only", floor=floor, log_size=M, stats_floats=C.d + 1, bits_total=bt("joint", B, C.d), **summ(r, spl),
                      diff_vs_iso=pci(r["test"], res["iso"]["test"]), diff_vs_joint_full=pci(r["test"], res["joint_full"]["test"]),
                      diff_vs_pca_recon=pci(r["test"], res["pca_recon"]["test"]))


@D("X11", "joint from 1k queries (3 disjoint logs) + shrinkage: none / Ledoit-Wolf / OAS / val-chosen to I or to the item prior")
def x11(C):
    S = QS(C); spl = {"val": ("val", None), "test": ("test", None)}; m = 1000
    for B in BS:
        iso = run(C, S, "iso_identity", B)[0]; full = run(C, S, "joint_qaware", B, C.Sq)[0]; gfull = mn(full["test"] - iso["test"])
        C.row(B=B, arm="iso", bits_total=bt("iso", B, C.d), **summ(iso, spl)); C.row(B=B, arm="joint_full_log", bits_total=bt("joint", B, C.d), **summ(full, spl))
        for j in range(min(3, len(C.Qc) // m)):
            Q = C.Qc[j * m:(j + 1) * m]; Sq = second_moment(Q); none = run(C, S, "joint_qaware", B, Sq)[0]
            arms = {"none": (0.0, none), "ledoit_wolf": (lw_lambda(Q, Sq), None), "oas": (oas_lambda(Sq, m), None)}
            for kind in ("I", "Sx"):
                sel, vals = shrink_select(C, S, B, Sq, ("val", None), kind=kind, known={0.0: none})
                C.row(B=B, log_id=j, arm=f"val_curve_{kind}", lams=list(LAMS), val_curve=[round(v, 6) for v in vals])
                for rule, (lam, r) in sel.items(): arms[f"val_{rule}_{kind}"] = (lam, r)
            for name, (lam, r) in arms.items():
                if r is None: r = run(C, S, "joint_qaware", B, shrink(C, Sq, lam))[0]
                C.row(B=B, log_id=j, log_size=m, arm=name, lam=lam, bits_total=bt("joint", B, C.d), **summ(r, spl),
                      diff_vs_iso=pci(r["test"], iso["test"]), diff_vs_full_log=pci(r["test"], full["test"]),
                      retention_of_full_gain=(mn(r["test"] - iso["test"]) / gfull) if gfull > 1e-4 else None)


@D("X12", "queries ~ items (Deep: the log is the item distribution): does joint collapse to pca? alignment diagnostics + methods at B = 1, 2, 3")
def x12(C):
    S = QS(C); spl = {"val": ("val", None), "test": ("test", None)}; Su = sxu(C)
    mq = C.Qc[:NC].mean(0).astype(np.float64)
    W, mu_ = joint_basis(C.Sx, C.Sq); wx, Ux = np.linalg.eigh(C.Sx); Ux = Ux[:, np.argsort(-wx)]
    diag = dict(cosF_Sq_Sxu=float((C.Sq * Su).sum() / (np.linalg.norm(C.Sq) * np.linalg.norm(Su))),
                cos_mean_q_mean_x=float(mq @ C.mu / (np.linalg.norm(mq) * np.linalg.norm(C.mu) + 1e-30)),
                trace_ratio_Sq_Sxu=float(np.trace(C.Sq) / np.trace(Su)), **spectrum_stats(mu_))
    for k in sorted({max(1, C.d // 8), max(1, C.d // 4)}):
        diag[f"overlap_joint_pca_top{k}"], diag[f"maxangle_joint_pca_top{k}"] = subspace(W[:k].T, Ux[:, :k])
        diag[f"random_overlap_top{k}"] = k / C.d
    C.row(arm="diagnostics", **diag)
    for B in (1, 2, 3):
        res = {}
        for name, meth, Sq in (("iso", "iso_identity", None), ("rand", "rand", None), ("pca_recon", "pca_recon", None),
                               ("pca_qaware", "pca_qaware", None), ("joint", "joint_qaware", None), ("joint_itemsq", "joint_qaware", Su)):
            res[name] = run(C, S, meth, B, Sq)[0]; C.row(B=B, arm=name, method=meth, bits_total=bt(meth, B, C.d), **summ(res[name], spl))
        for a, b in (("joint", "pca_qaware"), ("joint", "pca_recon"), ("joint", "iso"), ("joint_itemsq", "joint"), ("pca_qaware", "pca_recon")):
            dm, lo, hi = pci(res[a]["test"], res[b]["test"]); C.row(B=B, compare=f"{a}-{b}", diff=dm, ci_lo=lo, ci_hi=hi)


@D("X13", "label-free prediction of the joint gain from the spectrum of Sx^1/2 Sq Sx^1/2 (anisotropy, predicted MSE) vs measured gain")
def x13(C):
    S = QS(C); spl = {"val": ("val", None), "test": ("test", None)}; KS = (0.0, 0.25, 0.5, 0.75, 1.0)
    _, mu0 = joint_basis(C.Sx, C.Sq); C.row(arm="dataset_spectrum", **spectrum_stats(mu0))
    pts = []
    for B in (1, 2, 3):
        ref = {}
        for name, meth in (("iso", "iso_identity"), ("rand", "rand")):
            r, e = run(C, S, meth, B); ref[name] = mn(r["test"])
            pm = predicted_mse(e, C.Sx, C.Sq, C.deltas) if name == "rand" else None
            if name == "rand": ref["pred_rand"] = pm
            C.row(B=B, arm=name, pred_mse=pm, bits_total=bt(meth, B, C.d), **summ(r, spl))
        for lam in KS:                                       # anisotropy dial: joint built from Sq shrunk toward I
            Sl = shrink(C, C.Sq, lam); _, mu_ = joint_basis(C.Sx, Sl)
            r, e = run(C, S, "joint_qaware", B, Sl); pm = predicted_mse(e, C.Sx, C.Sq, C.deltas)   # error under the TRUE Sq
            st = spectrum_stats(mu_); g_rand = mn(r["test"]) - ref["rand"]; g_iso = mn(r["test"]) - ref["iso"]
            pg = float(np.log(ref["pred_rand"] / max(pm, 1e-300)))
            C.row(B=B, arm="joint", lam=lam, pred_mse=pm, pred_log_gain_vs_rand=pg, **st, gain_vs_rand=g_rand, gain_vs_iso=g_iso,
                  bits_total=bt("joint", B, C.d), **summ(r, spl))
            pts.append((B, pg, st["am_gm"], g_rand, g_iso))
    P = np.array(pts)
    for B in (1, 2, 3):
        q = P[P[:, 0] == B]
        C.row(B=B, arm="spearman_within_B", rho_predgain_vs_gain_rand=float(spearmanr(q[:, 1], q[:, 3])[0]),
              rho_amgm_vs_gain_rand=float(spearmanr(q[:, 2], q[:, 3])[0]), rho_predgain_vs_gain_iso=float(spearmanr(q[:, 1], q[:, 4])[0]))


@D("X14", "joint gain vs modality gap: queries moved toward items q_t = (1-t) q + t x (K04 for the basis), cos(mean q, mean x) per t")
def x14(C):
    rng = np.random.default_rng(C.seed + 14); xn = float(np.linalg.norm(C.X[:10000], axis=1).mean())
    for t in (0.0, 0.25, 0.5, 0.75):
        def mix(Q):
            Q = np.asarray(Q, F32)
            if t == 0: return f32(Q)
            R = C.X[rng.integers(0, C.n, len(Q))] * (np.linalg.norm(Q, axis=1, keepdims=True) / max(xn, 1e-30))
            return f32((1 - t) * Q + t * R)
        Qc = mix(C.Qc[:30000]); Sq = second_moment(Qc); S = QS(C, std=False)
        if t == 0: S.add("val", C.Qv, C.gv); S.add("test", C.Qt, C.gt)
        else: S.add("val", mix(C.Qv)); S.add("test", mix(C.Qt))
        mq = Qc.mean(0).astype(np.float64); _, mu_ = joint_basis(C.Sx, Sq)
        gap = float(mq @ C.mu / (np.linalg.norm(mq) * np.linalg.norm(C.mu) + 1e-30))
        for B in BS:
            res = {}
            for name, meth in (("iso", "iso_identity"), ("rand", "rand"), ("pca_qaware", "pca_qaware"), ("joint", "joint_qaware")):
                res[name] = run(C, S, meth, B, Sq)[0]
                C.row(t=t, B=B, arm=name, cos_mean_q_mean_x=gap, bits_total=bt(meth, B, C.d), **summ(res[name], {"val": ("val", None), "test": ("test", None)}))
            C.row(t=t, B=B, arm="gains", cos_mean_q_mean_x=gap, **spectrum_stats(mu_),
                  gain_vs_iso=pci(res["joint"]["test"], res["iso"]["test"]), gain_vs_rand=pci(res["joint"]["test"], res["rand"]["test"]),
                  gain_vs_pca_qaware=pci(res["joint"]["test"], res["pca_qaware"]["test"]))


@D("X15", "leave-one-cluster-out (16 query clusters): joint without cluster c tested on c; distribution of the change, #clusters with CI < 0")
def x15(C):
    k = 16; Cn, lc, lv, lt = qclusters(C, k); Q = C.Qc[:NC]; N = len(Q); S = QS(C)
    Sc = np.zeros((k, C.d, C.d)); nc = np.bincount(lc, minlength=k)
    for c in range(k):
        Z = np.asarray(Q[lc == c], np.float64)
        for s in range(0, len(Z), 50000): Sc[c] += Z[s:s + 50000].T @ Z[s:s + 50000]
    Stot = Sc.sum(0)
    for c in range(k):
        if (lt == c).sum(): S.add(f"test_c{c}", C.Qt[lt == c], C.gt[lt == c])
    for B in BS:
        iso = run(C, S, "iso_identity", B, names=["test"])[0]["test"]; full = run(C, S, "joint_qaware", B, C.Sq, names=["test"])[0]["test"]
        lams = (0.0, 0.1, 0.3) if B == 2 else (0.0,); summ_d, summ_i, sig_neg_full, sig_neg_iso, sig_neg_iso_sh = [], [], 0, 0, 0
        for c in range(k):
            mt = lt == c
            if not mt.any(): continue
            Sq_c = (Stot - Sc[c]) / max(N - nc[c], 1); vm = lv != c; recs = []
            for lam in lams:
                recs.append(run(C, S, "joint_qaware", B, shrink(C, Sq_c, lam), names=["val", f"test_c{c}"])[0])
            ia, isafe = choose([mn(r["val"][vm]) for r in recs], lams)
            loo = recs[0][f"test_c{c}"]; dfull = pci(loo, full[mt]); diso = pci(loo, iso[mt]); dsafe = pci(recs[isafe][f"test_c{c}"], iso[mt])
            summ_d.append(dfull[0]); summ_i.append(diso[0])
            sig_neg_full += int(dfull[2] < 0); sig_neg_iso += int(diso[2] < 0); sig_neg_iso_sh += int(dsafe[2] < 0)
            C.row(B=B, cluster=c, nq_test=int(mt.sum()), n_log_cluster=int(nc[c]), r10_iso=mn(iso[mt]), r10_full=mn(full[mt]), r10_loo=mn(loo),
                  r10_loo_shrink_argmax=mn(recs[ia][f"test_c{c}"]), r10_loo_shrink_safe=mn(recs[isafe][f"test_c{c}"]),
                  lam_argmax=lams[ia], lam_safe=lams[isafe], loo_minus_full=dfull, loo_minus_iso=diso, loo_safe_minus_iso=dsafe)
        a = np.array(summ_d); b = np.array(summ_i)
        C.row(B=B, arm="summary", n_clusters=len(a), loo_minus_full_q=[float(x) for x in np.quantile(a, (0, .25, .5, .75, 1))],
              loo_minus_iso_q=[float(x) for x in np.quantile(b, (0, .25, .5, .75, 1))], n_ci_below0_vs_full=sig_neg_full,
              n_ci_below0_vs_iso=sig_neg_iso, n_ci_below0_safe_shrink_vs_iso=sig_neg_iso_sh, r10_iso_all=mn(iso), r10_full_all=mn(full))


@D("X16", "OOD routing: flag drifted queries by Mahalanobis distance under the seen-log moments; AUROC, and iso fallback (2x memory) vs joint at 2B")
def x16(C):
    S = QS(C); mc, mv, mt, held = drift_masks(C, "random"); Qs = np.asarray(C.Qc[:NC][mc], np.float64)
    Sq_s = second_moment(Qs); m = Qs.mean(0); Sigma = Sq_s - np.outer(m, m)
    Pc = inv_floor(Sigma, 1e-6); Pu = inv_floor(Sq_s, 1e-6)
    maha = lambda Q, P, c: (((np.asarray(Q, np.float64) - c) @ P) * (np.asarray(Q, np.float64) - c)).sum(1)
    sv, st = maha(C.Qv, Pc, m), maha(C.Qt, Pc, m); uv, ut = maha(C.Qv, Pu, 0.0), maha(C.Qt, Pu, 0.0)
    C.row(arm="detection", auroc_unseen_centred=auroc(st, ~mt), auroc_unseen_uncentred=auroc(ut, ~mt), nq_test_unseen=int((~mt).sum()))
    for B in BS:
        r = {}
        for name, meth, b, Sq in (("iso", "iso_identity", B, None), ("joint_seen", "joint_qaware", B, Sq_s),
                                  ("iso_2B", "iso_identity", 2 * B, None), ("joint_seen_2B", "joint_qaware", 2 * B, Sq_s)):
            r[name] = run(C, S, meth, b, Sq)[0]
            C.row(B=B, arm=name, bits_total=bt(meth, b, C.d), r10_val_seen=mn(r[name]["val"][mv]), r10_test_seen=mn(r[name]["test"][mt]),
                  r10_test_unseen=mn(r[name]["test"][~mt]), r10_test=mn(r[name]["test"]))
        loses = r["joint_seen"]["test"] < r["iso"]["test"]
        C.row(B=B, arm="detection_of_losers", oracle=1, frac_losers_seen=mn(loses[mt]), frac_losers_unseen=mn(loses[~mt]),
              auroc_losers_centred=auroc(st, loses), auroc_losers_uncentred=auroc(ut, loses))
        for qq in (0.9, 0.95, 0.99):
            thr = float(np.quantile(sv[mv], qq)); fl = st > thr
            routed = np.where(fl, r["iso"]["test"], r["joint_seen"]["test"])
            C.row(B=B, arm="routed_iso_fallback", val_quantile=qq, threshold=thr, bits_total=2 * bt("joint", B, C.d) + 32,
                  memory="both codes stored", frac_flag_seen=mn(fl[mt]), frac_flag_unseen=mn(fl[~mt]), r10_test_seen=mn(routed[mt]),
                  r10_test_unseen=mn(routed[~mt]), r10_test=mn(routed), routed_minus_joint_2B=pci(routed, r["joint_seen_2B"]["test"]), joint_2B_bits_total=2 * bt("joint", B, C.d),
                  routed_minus_iso_2B_memory_equal=pci(routed, r["iso_2B"]["test"]) if "iso_2B" in r else None,
                  routed_minus_joint_unseen=pci(routed[~mt], r["joint_seen"]["test"][~mt]))


def worst_group(a, labels, minc=20):
    g = [mn(a[labels == c]) for c in np.unique(labels) if (labels == c).sum() >= minc]
    if not g: g = [mn(a[labels == c]) for c in np.unique(labels) if (labels == c).sum() >= min(5, len(a))]
    return min(g) if g else None


@D("X17", "minimax basis: Sq + rho * tr(Sq)/d * I, rho chosen to maximise the worst val-cluster recall (vs mean-val choice)")
def x17(C):
    S = QS(C); Cn, lc, lv, lt = qclusters(C, 16); mc, mv, mt, _ = drift_masks(C, "random"); RH = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0)
    for sc, Sq, vm, tm in (("in_dist", C.Sq, np.ones(len(lv), bool), np.ones(len(lt), bool)), ("drift_random", second_moment(C.Qc[:NC][mc]), mv, mt)):
        for B in BS:
            iso = run(C, S, "iso_identity", B)[0]; rows = []
            for rho in RH:
                r = run(C, S, "joint_qaware", B, Sq + rho * np.trace(Sq) / C.d * np.eye(C.d))[0]
                v = r["val"][vm]; tv = r["test"]
                x = dict(rho=rho, val_mean=mn(v), val_worst_cluster=worst_group(v, lv[vm]), r10_test=mn(tv), r10_test_seen=mn(tv[tm]),
                         test_worst_cluster=worst_group(tv, lt), r10_test_unseen=mn(tv[~tm]) if (~tm).any() else None,
                         test_worst_unseen_cluster=worst_group(tv[~tm], lt[~tm]) if (~tm).any() else None)
                rows.append((x, r)); C.row(scenario=sc, B=B, arm="grid", bits_total=bt("joint", B, C.d), **x)
            C.row(scenario=sc, B=B, arm="iso", bits_total=bt("iso", B, C.d), r10_test=mn(iso["test"]), test_worst_cluster=worst_group(iso["test"], lt),
                  r10_test_unseen=mn(iso["test"][~tm]) if (~tm).any() else None)
            for crit in ("val_worst_cluster", "val_mean"):
                i = int(np.argmax([-np.inf if x[crit] is None else x[crit] for x, _ in rows])); x, r = rows[i]
                C.row(scenario=sc, B=B, arm=f"chosen_by_{crit}", **x, bits_total=bt("joint", B, C.d),
                      diff_vs_iso_test=pci(r["test"], iso["test"]), diff_vs_rho0_test=pci(r["test"], rows[0][1]["test"]),
                      diff_vs_iso_unseen=pci(r["test"][~tm], iso["test"][~tm]) if (~tm).any() else None)


def qdecode(C, Q, bq):
    """Queries stored as iso codes of bq bits/dim (random rotation, per-vector norm) and decoded back."""
    Q = np.asarray(Q, F32); mq = Q.mean(0).astype(np.float64); Sc = second_moment(Q, mq)
    e = build_any("iso_identity", Sc, Sc, mq, bq, C.alphas, C.deltas, np.random.default_rng(C.seed + 18))
    return f32(e.encode(Q) @ e.Ainv.T.astype(F32) + e.muf)


@D("X18", "query log kept only as 8 / 4 / 2 / 1-bit codes: joint basis from decoded queries vs from float queries")
def x18(C):
    S = QS(C); spl = {"val": ("val", None), "test": ("test", None)}; Q = C.Qc[:NC]; m = len(Q)
    wq, Uq = np.linalg.eigh(C.Sq); top = Uq[:, np.argsort(-wq)[:min(16, C.d)]]
    for B in BS:
        iso = run(C, S, "iso_identity", B)[0]; C.row(B=B, arm="iso", bits_total=bt("iso", B, C.d), **summ(iso, spl)); full = None
        for bq in (32, 8, 4, 2, 1):
            Sq = C.Sq if bq == 32 else second_moment(qdecode(C, Q, bq))
            w2, U2 = np.linalg.eigh(Sq); ov, ang = subspace(top, U2[:, np.argsort(-w2)[:top.shape[1]]])
            r = run(C, S, "joint_qaware", B, Sq)[0]
            if bq == 32: full = r
            C.row(B=B, arm="joint_from_log", log_bits=bq, log_bytes=m * (bq * C.d + (32 if bq < 32 else 0)) / 8,
                  rel_fro_err_Sq=float(np.linalg.norm(Sq - C.Sq) / np.linalg.norm(C.Sq)), trace_ratio=float(np.trace(Sq) / np.trace(C.Sq)),
                  top16_overlap=ov, top16_maxangle=ang, bits_total=bt("joint", B, C.d), **summ(r, spl),
                  diff_vs_float_log=pci(r["test"], full["test"]), diff_vs_iso=pci(r["test"], iso["test"]))


@D("X19", "basis stability: principal angles between top-k joint rows learned from two disjoint halves of the log (1k / 10k / 45k each)")
def x19(C):
    S = QS(C); spl = {"val": ("val", None), "test": ("test", None)}
    KS = sorted({k for k in (1, 4, 16, 64, C.d // 4) if 1 <= k < C.d})
    for m in [m for m in (2000, 20000, 90000) if m <= len(C.Qc)]:
        h = m // 2; Sa, Sb = second_moment(C.Qc[:h]), second_moment(C.Qc[h:m])
        Wa, ma = joint_basis(C.Sx, Sa); Wb, mb = joint_basis(C.Sx, Sb)
        wa, Ua = np.linalg.eigh(Sa); wb, Ub = np.linalg.eigh(Sb); Ua, Ub = Ua[:, np.argsort(-wa)], Ub[:, np.argsort(-wb)]
        for k in KS:
            ov, ang = subspace(Wa[:k].T, Wb[:k].T); ovq, angq = subspace(Ua[:, :k], Ub[:, :k])
            C.row(half_size=h, top_k=k, overlap_joint=ov, maxangle_joint=ang, overlap_sq_eig=ovq, maxangle_sq_eig=angq, random_overlap=k / C.d,
                  mu_rel_diff=float(np.abs(ma[:k] - mb[:k]).sum() / max(np.abs(ma[:k]).sum(), 1e-300)))
        for B in BS:
            ra, ea = run(C, S, "joint_qaware", B, Sa); rb, eb = run(C, S, "joint_qaware", B, Sb)
            cc = np.corrcoef(ra["test"], rb["test"])[0, 1] if ra["test"].std() > 0 and rb["test"].std() > 0 else None
            C.row(half_size=h, B=B, arm="halves", bits_same_frac=float((ea.bits == eb.bits).mean()), r10_half_a=mn(ra["test"]),
                  r10_half_b=mn(rb["test"]), r10_val_half_a=mn(ra["val"]), r10_val_half_b=mn(rb["val"]),
                  diff_a_minus_b=pci(ra["test"], rb["test"]), perquery_corr=None if cc is None else float(cc))


@D("X20", "robustness table (X01-X17 in one pre-registered protocol): iso / joint / joint+shrink on in-dist, drift, noise, items, stress")
def x20(C):
    """One protocol across shifts (no reading of other jobs' outputs: each Kaggle job is isolated). Groups share the
    allowed log: full log -> {test, noise 0.3, items-as-queries, Sq-low stress t=0.5}; seen clusters (random / far)."""
    refs = {}; table = {B: {r: [] for r in ("argmax", "safe")} for B in BS}
    S = QS(C); Qt = C.Qt[:1000]
    S.add("noise_0.3", noisy(C, Qt, 0.3, C.seed + 8)); S.add("items", items_as_queries(C, 1000, C.seed + 6))
    S.add("stress_sq_low_t0.5", steer(Qt, low_dirs(C, C.Sq, "sq_low"), 0.5, C.seed + 5))
    groups = [("full_log", C.Sq, ("val", None), {"test": ("test", None)},
               {k: (k, None) for k in ("noise_0.3", "items", "stress_sq_low_t0.5")})]
    for kind in ("random", "far"):
        mc, mv, mt, _ = drift_masks(C, kind)
        groups.append((f"drift_{kind}", second_moment(C.Qc[:NC][mc]), ("val", mv), {f"test_seen_{kind}": ("test", mt)}, {f"test_unseen_{kind}": ("test", ~mt)}))
    for g, Sq, vp, ind, sh in groups:
        names = ["val", "test"] + [p[0] for p in sh.values() if p[0] not in ("val", "test")]
        Sg = QS(C, std=False); Sg.sets = {k: S.sets[k] for k in names}       # only the sets this group reports
        for B in BS:   # refs are first filled by the full_log group, whose sets are a superset of the drift groups' sets
            _, keep = shift_block(C, Sg, B, Sq, vp, ind, sh, refs, qaware=False, group=g)
            for a, st in keep.items():
                table[B][a.split("_", 1)[1]].append((g, st))
    for B in BS:
        for rule, lst in table[B].items():
            losses = {g: st["max_loss_shifted"] for g, st in lst}; rets = {g: st["min_retention"] for g, st in lst}
            ml = [v for v in losses.values() if v is not None]; mr = [v for v in rets.values() if v is not None]
            C.row(B=B, arm="verdict", rule=rule, max_loss_by_group=losses, min_retention_by_group=rets,
                  worst_loss=max(ml) if ml else None, worst_retention=min(mr) if mr else None,
                  keep_pass=int(all(st["keep_pass"] and st["keep_evaluable"] for _, st in lst)))
