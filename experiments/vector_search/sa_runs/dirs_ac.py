"""Family AC (round 4): theory of the boundary-noise (sigma_b) recall law and of the joint allocation.

Purpose. Turn "sigma_b ranks codes well" (rounds 1-3, families A / N / Y) into a checked theory: test the assumptions of
the law (A1: independent Gaussian coordinate errors, A2: the boundary items carry the recall loss), the error model
sigma^2 ~ sum_i a_i s_i delta(b_i) behind reverse water-filling, provable bounds (Cantelli / Markov union), out-of-sample
prediction (leave-one-family / B / d / dataset / problem out), and the optimality of the joint basis and allocation
(theory vs recall-greedy, random rotations of the basis, Shannon rate-distortion gap).

Notation (research_plan/HANDOFF_RESEARCH.md 1.3-1.5). Joint basis W = U^T Sq^1/2 (U eigvecs of Sq^1/2 Sx Sq^1/2),
s_i = (W Sx W^T)_ii, a_i = (W^-T Sq W^-1)_ii (= 1), mu_i = a_i s_i. delta(b) = Gaussian-table MSE of a b-bit uniform
quantiser at the optimal clip. sigma_b = residual score noise on the exact top-300 after removing the part linear in
the true score, divided by (1 + beta) (qvs.sa.boundary_sigma). z = sigma_b / (s_10 - s_20). Law forms are reused from
dirs_y / dirs_n: zero-parameter closed form formula_recall (Phi((s_j - tau) / (sqrt2 sigma))), the logistic z-curve
fit_curve / lofo, and code panels build_code / measure.

Protocol. Every fitted quantity is fitted on Q_val (r10_val, sigma_b measured with the exact top-300 of Q_val) of the
TRAINING folds only (other families / B / d / problems / datasets) and scored on Q_test recall of the held-out fold.
Columns or rows that use test[:nana] errors (exact top-300 of test queries) describe the law and are labelled oracle=1.
"Label-free" (labels=none) means no ground truth of any query set: only the code, the items and (AC13) exact rescoring
of the code's own candidates.

Cross-dataset (AC07). One job sees one dataset, so AC07 (and AC20) write per-config feature rows (xdata=1, point=1:
sigma_b, gap, z, lz_v, B, method, fam, r10_val, r10) and the leave-one-dataset-out fit is done at aggregation time with
ac_cross_dataset(paths) (or inside a job when $AC_PRIOR points to a directory holding other datasets' dir_AC07 / dir_AC20
json files).

Memory accounting (Q20). bits_total = bits per item including per-item side info (32 bits per stored float: iso norm /
RaBitQ factor); codebooks, rotations, the d x d map, means and clip tables are constants recorded separately
(side_fixed_bits) and not divided by n. Every equal-memory contrast goes through dirs_w.contrast_rows (asserts equal
bits_total). Rows comparing joint with iso (which stores one float) say unequal_memory=1 and are theory checks only."""
import os, glob, json, time
import numpy as np
from scipy.stats import kurtosis, skew
from .directions import D
from .dirs_g import subctx
from .dirs_n import formula_recall, hits_in, auroc, sample_err
from .dirs_w import (ev, rsample, contrast_rows, greedy_tab, uq1, calib_top, sel_items)
from .dirs_x import shrink, lw_lambda
from .dirs_y import (_py, rho, summ, vex, drop, fit_curve, lofo, build_code, measure, spec_sigma, shannon,
                     load_points, cross_dataset, PANEL_FULL, PANEL_MED, S_, NTRAIN, OPQ_OUTER, AVQ_ITERS, AVQ_T)
from qvs.core import Encoder, allocate_bits, second_moment, random_orthogonal, eig_desc
from qvs.methods import joint_basis, psd_sqrt, predicted_mse
from qvs.sa import topk, recall_rows, gather_scores, boundary_sigma, union_bounds, scaled, build_any

F32 = np.float32
OPT = {"q_rho_free_t"}            # panel columns that may be undefined (degenerate Spearman): reported as None
KEEP_MAE, ALLOC_TOL = 0.02, 0.005  # keep criteria of DIRECTIONS_R4 AC
PQ_BUDGET = dict(summary="budget", what=f"PQ / OPQ / AVQ codebooks trained on {NTRAIN} sampled items (encode: all items); "
                 f"OPQ {OPQ_OUTER} Procrustes rounds; AVQ {AVQ_ITERS} alternating rounds, T = {AVQ_T} fixed (not tuned on Q_val)")


# ---------------------------------------------------------------- rows (no NaN), panels
def _clean(kw):
    out = {}
    for k, v in kw.items():
        if k.startswith("_"): continue
        v = _py(v)
        if isinstance(v, float) and not np.isfinite(v):
            assert k in OPT, f"non-finite metric {k}"
            v = None
        out[k] = v
    return out


def R(C, **kw):
    """C.row with numpy scalars converted and every float asserted finite (undefined values must be passed as None)."""
    C.row(**_clean(kw))


def opt(x):
    x = float(x); return x if np.isfinite(x) else None


def S2(x):
    """summ() with None for empty."""
    return {k: (opt(v) if isinstance(v, float) else v) for k, v in x.items()}


def ac_panel(C, specs, L=100, keep=("sb_v", "gap_v", "act_v", "rt"), gtfree=True, extra=None, **tags):
    """dirs_y.panel with finite-checked rows: build + measure every (fam, method, B, kappa); one row per code (point=1)."""
    pts = []
    for fam, meth, B, kap in specs:
        t0 = time.time()
        try:
            e, Yh, info = build_code(C, fam, meth, B, kap)
        except ValueError as ex:
            R(C, fam=fam, method=meth, B=B, kappa=kap, skipped=str(ex)[:160], **tags); continue
        sc, ar = measure(C, e, Yh, L, gtfree=gtfree)
        ex_ = extra(C, e, Yh, sc, ar) if extra else {}
        p = dict(fam=fam, method=meth, B=B, kappa=kap, **info, **sc, **ex_, **tags)
        R(C, point=1, secs=time.time() - t0, **p)
        p["_ar"] = {k: ar[k] for k in keep if k in ar}; pts.append(p); del Yh, e
    return pts


def wjoint(C):
    """Joint basis W, its data covariance W Sx W^T and mu_i = a_i s_i (floored)."""
    W, _ = joint_basis(C.Sx, C.Sq); Wi = np.linalg.inv(W); Sxt = W @ C.Sx @ W.T
    a_ = np.diag(Wi.T @ C.Sq @ Wi); s_ = np.diag(Sxt)
    return W, Sxt, np.maximum(a_ * s_, 1e-300 + 1e-12 * float(np.max(a_ * s_)))


def enc_bits(C, W, Sxt, bits, kappa=1.0):
    return scaled(Encoder(W, np.asarray(bits, int), C.mu, Sxt, C.alphas, block_rotate=True, rng=np.random.default_rng(C.seed)), kappa)


def dpred(C, w, bits):
    return float((w * np.asarray(C.deltas)[np.minimum(np.asarray(bits, int), 8)]).sum())


def cgrid():
    """Noise-scale grid 0.1..30 (dirs_y.c_grid stops at 0.3..3; the Gaussian-table sigma is ~3x below sigma_b, AC03)."""
    return np.exp(np.linspace(np.log(0.1), np.log(30.0), 81))


def cfit_scale(Vv, sigs, targets):
    """One noise scale c (grid) minimising sum_j (mean formula_recall(Vv, c sigma_j) - target_j)^2 over training codes."""
    if not sigs: return None
    return float(min(cgrid(), key=lambda c: sum((formula_recall(Vv, c * s).mean() - t) ** 2 for s, t in zip(sigs, targets))))


def qcode_metric(e):
    """Qf^T so that the score error of a code-coordinate error r is q @ Qf . r (Encoder and Lin both carry Qf)."""
    return np.asarray(e.Qf, np.float64)


def score_distortion(C, e, Yh, R_):
    """E_q E_x (q . (x - xhat))^2 with q-moment C.Sq: mean over sampled items of r^T (Qf^T Sq Qf) r, r = y - yhat."""
    Qf = qcode_metric(e); M = Qf.T @ C.Sq @ Qf; Rr = (e.transform(C.X[R_]) - Yh[R_]).astype(np.float64)
    return float(np.mean(((Rr @ M) * Rr).sum(1)))


def eq_rate(w, Dx):
    """Rate (bits / dim) at which Gaussian reverse water-filling on w reaches distortion Dx (0 if Dx >= sum w)."""
    d = len(w)
    if Dx >= w.sum(): return 0.0
    lo, hi = 0.0, 16.0
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if shannon(w, mid * d)[0] > Dx else (lo, mid)
    return hi


def keepflags(err):
    e = np.asarray(err, float); e = e[np.isfinite(e)]
    return dict(keep=bool(len(e) >= 3 and np.abs(e).mean() < KEEP_MAE), keep_evaluable=bool(len(e) >= 3),
                refute=bool(len(e) >= 3 and np.abs(e).mean() >= KEEP_MAE))


# ---------------------------------------------------------------- aggregation helpers (cross-dataset, family verdicts)
def ac_points(paths):
    """Per-config feature rows (point=1) of AC07 / AC20 jobs (dirs_y.load_points: dedup, finite lz_v)."""
    return load_points(paths)


def ac_cross_dataset(paths, held=None):
    """Leave-one-dataset-out z-curve (fit on (lz_v, r10_val) of the other datasets -> test r10 of the held one).
    Aggregator: ac_cross_dataset(glob('<root>/**/dir_AC07_*.json', recursive=True))."""
    return cross_dataset(ac_points(paths), held=held)


def aggregate_ac(root):
    """Family verdicts over datasets from finished jobs under root: LOFO keep (AC05, MAE < 0.02 on >= 4/5 datasets,
    refuted if >= 2 datasets with MAE >= 0.02), allocation keep (AC08: theory >= greedy - 0.005 at every B) and the
    cross-dataset LODO table (AC07 / AC20 feature rows)."""
    f05 = glob.glob(os.path.join(root, "**", "dir_AC05_*.json"), recursive=True)
    f08 = glob.glob(os.path.join(root, "**", "dir_AC08_*.json"), recursive=True)
    fx = glob.glob(os.path.join(root, "**", "dir_AC07_*.json"), recursive=True) + glob.glob(os.path.join(root, "**", "dir_AC20_*.json"), recursive=True)
    lofo_ds = {}
    for f in f05:
        for r in json.load(open(f)):
            if r.get("held_family") == "ALL" and r.get("predictor") == "lofo_logit_lz_v" and r.get("mae") is not None:
                lofo_ds.setdefault(r["data"], []).append(r["mae"])
    alloc_ds = {}
    for f in f08:
        for r in json.load(open(f)):
            if r.get("summary") == "alloc_keep": alloc_ds.setdefault(r["data"], []).append(bool(r["keep_alloc"]))
    m = {k: float(np.mean(v)) for k, v in lofo_ds.items()}
    return dict(lofo_mae_by_dataset=m, n_lofo_pass=sum(v < KEEP_MAE for v in m.values()), n_lofo_fail=sum(v >= KEEP_MAE for v in m.values()),
                keep_lofo=sum(v < KEEP_MAE for v in m.values()) >= 4, refute_lofo=sum(v >= KEEP_MAE for v in m.values()) >= 2,
                alloc_keep_by_dataset={k: all(v) for k, v in alloc_ds.items()}, cross_dataset=ac_cross_dataset(fx) if fx else [])


def prior_ac(C):
    d = os.environ.get("AC_PRIOR", "")
    if not d or not os.path.isdir(d): return []
    fs = sorted(glob.glob(os.path.join(d, "**", "dir_AC07_*.json"), recursive=True) + glob.glob(os.path.join(d, "**", "dir_AC20_*.json"), recursive=True))
    return [p for p in ac_points(fs) if p["data"] != C.data]


# ================================================================= AC01-AC20
@D("AC01", "assumption A1 (independent Gaussian coordinate errors) in the joint basis vs rand / pca: per-coordinate kurtosis, cross-correlation, error-signal correlation, score-error Gaussianity")
def ac01(C):
    R_ = rsample(C, 50_000, seed=C.seed + 101); Rs = R_[np.random.default_rng(C.seed + 102).permutation(len(R_))[:min(20_000, len(R_))]]
    Iv, Vv = vex(C)
    for meth in ("joint_qaware", "rand", "pca_qaware"):
        for B in (1, 2, 3):
            e = C.enc(meth, B); m, Yh = C.eval_enc(e)
            Y = e.transform(C.X[R_]).astype(np.float64); Er = Y - Yh[R_].astype(np.float64); c = np.asarray(e.bits) > 0
            Qm = e.qmap(C.Qv).astype(np.float64)
            k_ = kurtosis(Er[:, c], axis=0) if c.any() else np.zeros(1); k_ = np.nan_to_num(k_, nan=0.0)
            sk = np.nan_to_num(skew(Er[:, c], axis=0), nan=0.0) if c.any() else np.zeros(1)
            Ec = Er - Er.mean(0); Ce = Ec.T @ Ec / len(Ec); vd = np.maximum(np.diag(Ce), 1e-300)
            Co = Ce / np.sqrt(np.outer(vd, vd)); cc = Co[np.ix_(c, c)]; off = np.abs(cc[~np.eye(len(cc), dtype=bool)]) if cc.shape[0] > 1 else np.zeros(1)
            full = ((Qm @ Ce) * Qm).sum(1); diag = (Qm ** 2) @ vd; ratio = full / np.maximum(diag, 1e-300)
            Yc = Y - Y.mean(0); cs = (Yc * Ec).mean(0) / np.sqrt(np.maximum(Yc.var(0) * Ec.var(0), 1e-300))
            wq = (Qm ** 2).mean(0)
            S = Qm[:200] @ (Er[np.isin(R_, Rs)]).T                       # score errors: 200 val queries x <= 20k items
            Z = ((S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-300)).ravel()
            clipf = (np.abs(Y[:, c]) > np.asarray(e.scale)[c]).mean(0) if c.any() else np.zeros(1)
            Ev = gather_scores(e.qmap(C.Qv), Yh, Iv, C.Qv @ e.muf) - Vv; sbv, betav, _ = boundary_sigma(Vv, Ev)
            ev_ = Ev[:, :200].astype(np.float64); s_ = Vv[:, :200].astype(np.float64)
            sm, em = s_.mean(1, keepdims=True), ev_.mean(1, keepdims=True)
            res = ((ev_ - em) - betav[:, None] * (s_ - sm))[:, :50]; res = (res / np.maximum(res.std(1, keepdims=True), 1e-300)).ravel()
            R(C, method=meth, B=B, bits_total=int(np.sum(e.bits)), n_coded=int(c.sum()), coord_exkurt_med=float(np.median(k_)),
              coord_exkurt_max=float(np.max(k_)), coord_frac_exkurt_gt1=float(np.mean(k_ > 1)), coord_abs_skew_med=float(np.median(np.abs(sk))),
              xcorr_abs_mean=float(off.mean()), xcorr_abs_p99=float(np.quantile(off, 0.99)), indep_ratio_med=float(np.median(ratio)),
              indep_ratio_p10=float(np.quantile(ratio, 0.1)), indep_ratio_p90=float(np.quantile(ratio, 0.9)),
              err_signal_corr_abs_med=float(np.median(np.abs(cs[c]))) if c.any() else 0.0,
              err_signal_corr_qweighted=float((np.abs(cs) * wq).sum() / max(wq.sum(), 1e-300)), clip_frac_med=float(np.median(clipf)),
              score_err_exkurt=float(kurtosis(Z)), score_err_skew=float(skew(Z)), score_err_frac_3sd=float(np.mean(np.abs(Z) > 3)),
              bnd_resid_exkurt=float(kurtosis(res)), bnd_resid_skew=float(skew(res)), sb_med_v=float(np.median(sbv)),
              a1_indep_ok=bool(0.9 <= np.median(ratio) <= 1.1), a1_gauss_ok=bool(abs(kurtosis(res)) < 1.0), labels="Q_val (no Q_test)", **m)
            del Yh, Y, Er


BANDS = ((10, 20), (20, 50), (50, 100), (100, 300), (300, 10 ** 9))   # 0-based true ranks; last = beyond the exact top-K


def band_stats(I10, Itop, S, E):
    """Intruders (code top-10 items outside the true top-10) by true rank band, lost true items by rank, residual
    variance of the boundary fit by rank band, local density ratio. Itop / S / E: exact top-300 ids / scores / errors."""
    K = Itop.shape[1]; M = I10[:, :, None] == Itop[:, None, :]; r = np.where(M.any(2), M.argmax(2), K)   # K = beyond the exact top-K
    intr = r[r >= 10]; ni = max(len(intr), 1); out = dict(n_intruders=int(len(intr)))
    for a, b in BANDS:
        if b >= 10 ** 9: out[f"intr_rank_gt{K}"] = float((intr >= K).sum() / ni)
        elif a < K: out[f"intr_rank_{a + 1}_{min(b, K)}"] = float(((intr >= a) & (intr < min(b, K))).sum() / ni)
    out["a2_local_share_le50"] = float((intr < 50).sum() / ni) if len(intr) else 1.0
    lost = ~(Itop[:, :10, None] == I10[:, None, :]).any(2); lr = np.nonzero(lost)[1]; nl = max(len(lr), 1)
    out.update(lost_rank_1_3=float((lr < 3).sum() / nl), lost_rank_4_7=float(((lr >= 3) & (lr < 7)).sum() / nl), lost_rank_8_10=float((lr >= 7).sum() / nl))
    s = S[:, :200].astype(np.float64); e = E[:, :200].astype(np.float64); sm, em = s.mean(1, keepdims=True), e.mean(1, keepdims=True)
    bt = ((s - sm) * (e - em)).sum(1) / np.maximum(((s - sm) ** 2).sum(1), 1e-300); res = (e - em) - bt[:, None] * (s - sm)
    ref = np.maximum(res[:, 10:50].var(1), 1e-300)
    out.update(resvar_1_10_over_11_50=float(np.median(res[:, :10].var(1) / ref)), resvar_51_200_over_11_50=float(np.median(res[:, 50:200].var(1) / ref)))
    g1 = S[:, 9] - S[:, 19]; g2 = S[:, 19] - S[:, 29]
    out["density_ratio_gap10_20_over_20_30"] = float(np.median(g1 / np.maximum(g2, 1e-12 * np.median(np.abs(g2)) + 1e-30)))
    return out


@D("AC02", "assumption A2 (local boundary): true-rank bands of the intruders and of the lost items, residual variance by rank band, local score density (Q_val; test[:nana] oracle)")
def ac02(C):
    specs = S_("scalar_joint", (1, 2)) + S_("scalar_rand", (1, 2)) + S_("iso", (2,)) + [("pq", "pq_rand", 1, 1.0)]
    pts = ac_panel(C, specs, keep=("I", "Ev", "Et"), gtfree=False)
    Iv, Vv = vex(C); Iex, Vex = C.ex; nv, na = C.nv, C.nana; agg = {"val": [], "test_oracle": []}
    for p in pts:
        I = p["_ar"]["I"]
        for split, I10, It, S, E in (("val", I[:nv, :10], Iv, Vv, p["_ar"]["Ev"]), ("test_oracle", I[nv:nv + na, :10], Iex, Vex, p["_ar"]["Et"])):
            b = band_stats(I10, It, S, E); agg[split].append(b)
            R(C, fam=p["fam"], method=p["method"], B=p["B"], bits_total=p["bits_total"], split=split, oracle=int(split != "val"),
              r10_val=p["r10_val"], r10=p["r10"], **b)
    for split, bs in agg.items():
        if not bs: continue
        R(C, summary="A2", split=split, n_cfg=len(bs), a2_local_share_le50_min=min(b["a2_local_share_le50"] for b in bs),
          a2_local_share_le50_med=float(np.median([b["a2_local_share_le50"] for b in bs])),
          resvar_1_10_over_11_50_med=float(np.median([b["resvar_1_10_over_11_50"] for b in bs])),
          a2_ok=bool(min(b["a2_local_share_le50"] for b in bs) >= 0.9))


@D("AC03", "error model: measured sigma_b^2 vs predicted sum_i a_i s_i delta(b_i) (Gaussian table / shrink / empirical coordinate MSE) for uniform, water-filling and empirical-greedy allocations")
def ac03(C):
    W, Sxt, w = wjoint(C); sg = np.sqrt(np.maximum(np.diag(Sxt), 1e-300))
    R_ = rsample(C, 50_000, seed=C.seed + 103); Z = ((C.X[R_] - C.mu.astype(F32)) @ W.T.astype(F32)).astype(F32)
    Wi = np.linalg.inv(W); a_ = np.diag(Wi.T @ C.Sq @ Wi); De = np.zeros((C.d, 9))
    for i in range(C.d):
        z = Z[:, i]; De[i, 0] = a_[i] * float(np.mean(z.astype(np.float64) ** 2))
        for b in range(1, 9): De[i, b] = a_[i] * float(np.mean((uq1(z, b, C.alphas[b] * sg[i]) - z).astype(np.float64) ** 2))
    del Z
    allp = []
    for B in (1, 2, 3):
        tot = int(round(B * C.d))
        allocs = dict(uniform=np.full(C.d, B, int), water_filling=allocate_bits(w, tot, C.deltas, 8), greedy_empirical=greedy_tab(De, tot))
        res = []
        for nm, bits in allocs.items():
            e = enc_bits(C, W, Sxt, bits); Yh = e.encode(C.X); sc, ar = measure(C, e, Yh, gtfree=False)
            sb = ar["sb_v"]; ss = spec_sigma(C, e, C.Qv); sh = spec_sigma(C, e, C.Qv, shrink=True)
            Ys = e.transform(C.X[R_]); Dc = ((Ys - Yh[R_]).astype(np.float64) ** 2).mean(0)
            se = np.sqrt(np.maximum((e.qmap(C.Qv).astype(np.float64) ** 2) @ Dc, 0))
            p = dict(alloc=nm, B=B, bits_total=int(bits.sum()), D_pred_table=dpred(C, w, bits), sb_med_v=float(np.median(sb)),
                     pred_gauss_med=float(np.median(ss)), pred_shrink_med=float(np.median(sh)), pred_emp_med=float(np.median(se)),
                     n_zero_bit=int((bits == 0).sum()), max_bits=int(bits.max()), r10=sc["r10"], r10_val=sc["r10_val"])
            for k, s in (("gauss", ss), ("shrink", sh), ("emp", se)):
                rt = sb ** 2 / np.maximum(s ** 2, 1e-300)
                p[f"ratio2_{k}_med"] = float(np.median(rt)); p[f"ratio2_{k}_iqr"] = float(np.subtract(*np.quantile(rt, [0.75, 0.25])))
                p[f"q_rho_{k}"] = opt(rho(s, sb))
            R(C, method="joint_qaware", **p); res.append(p); allp.append(p); del Yh
        for k in ("gauss", "shrink", "emp"):
            pr = np.array([q[f"pred_{k}_med"] for q in res]); ms = np.array([q["sb_med_v"] for q in res]); r10 = np.array([q["r10"] for q in res])
            R(C, summary="order", B=B, predictor=k, order_pred_matches_sigma=bool((np.argsort(pr) == np.argsort(ms)).all()),
              order_pred_matches_r10=bool((np.argsort(pr) == np.argsort(-r10)).all()),
              ratio_cv=float(np.std([q[f"ratio2_{k}_med"] for q in res]) / max(np.mean([q[f"ratio2_{k}_med"] for q in res]), 1e-300)))
    for k in ("gauss", "shrink", "emp"):
        R(C, summary="all_configs", predictor=k, n_cfg=len(allp), rho_pred_vs_sigma=opt(rho([q[f"pred_{k}_med"] for q in allp], [q["sb_med_v"] for q in allp])),
          ratio2_med=float(np.median([q[f"ratio2_{k}_med"] for q in allp])),
          ratio2_cv=float(np.std([q[f"ratio2_{k}_med"] for q in allp]) / max(np.mean([q[f"ratio2_{k}_med"] for q in allp]), 1e-300)))


@D("AC04", "Cantelli / Markov union bounds on 1 - recall@10: tightness (bound / actual miss) and validity over B, Q_val and test[:nana] (oracle), truncated at rank 10+L (L = 100, 290)")
def ac04(C):
    specs = S_("scalar_rand", (1, 2, 3, 4)) + S_("scalar_joint", (1, 2, 3, 4)) + S_("iso", (1, 2, 3, 4)) + [("pq", "pq_rand", B, 1.0) for B in (1, 2)]
    pts = ac_panel(C, specs, keep=("Ev", "Et", "act_v", "act_t"), gtfree=False)
    Iv, Vv = vex(C); Vex = C.ex[1]; tg = {}
    for p in pts:
        for split, S, E, act in (("val", Vv, p["_ar"]["Ev"], p["_ar"]["act_v"]), ("test_oracle", Vex, p["_ar"]["Et"], p["_ar"]["act_t"])):
            miss = float(1 - act.mean())
            for L in sorted({min(100, S.shape[1] - 10), S.shape[1] - 10}):
                if L < 1: continue
                ub = union_bounds(S, E, k=10, L=L); kw = {}
                for k in ("cantelli", "markov"):
                    kw[f"{k}"] = ub[k]; kw[f"{k}_valid"] = bool(ub[k] >= miss - 1e-9); kw[f"{k}_vacuous"] = bool(ub[k] >= 1 - 1e-9)
                    kw[f"{k}_tightness"] = opt(ub[k] / miss) if miss > 1e-6 else None
                    if miss > 1e-6: tg.setdefault((split, L, k), []).append(ub[k] / miss)
                R(C, fam=p["fam"], method=p["method"], B=p["B"], bits_total=p["bits_total"], split=split, oracle=int(split != "val"),
                  truncated_at_rank=10 + L, miss_actual=miss, inversions_per_k=ub["inversions_per_k"],
                  law_miss_zero_param=float(1 - (p["pred0_v"] if split == "val" else p["pred0_t"])), r10_val=p["r10_val"], r10=p["r10"], **kw)
    for (split, L, k), v in sorted(tg.items()):
        R(C, summary="tightness", split=split, truncated_at_rank=10 + L, bound=k, n_cfg=len(v), tightness_med=float(np.median(v)),
          tightness_min=float(np.min(v)), tightness_max=float(np.max(v)))


@D("AC05", "LOFO calibration of z = sigma_b / gap: curve fitted on Q_val of the other code families predicts the held family's test recall (rand, iso, pca, joint, RaBitQ, PQ, OPQ, AVQ); + one-scale zero-param law")
def ac05(C):
    R(C, **PQ_BUDGET)
    pts = ac_panel(C, PANEL_FULL); y = np.array([p["r10"] for p in pts]); Vv = vex(C)[1].astype(np.float64)
    preds = {"lofo_logit_lz_v": lofo(pts, xfit="lz_v", kind="logit"), "lofo_iso_lz_v": lofo(pts, xfit="lz_v", kind="iso"),
             "lofo_logit_lz_v_gm": lofo(pts, xfit="lz_v_gm", kind="logit"), "zero_param_val": np.array([p["pred0_v"] for p in pts])}
    pc = np.full(len(pts), np.nan); cs = {}
    for g in sorted({p["fam"] for p in pts}):
        tr = [p for p in pts if p["fam"] != g]; c = cfit_scale(Vv, [p["_ar"]["sb_v"] for p in tr], [p["r10_val"] for p in tr]); cs[g] = c
        for i, p in enumerate(pts):
            if p["fam"] == g and c is not None: pc[i] = formula_recall(Vv, c * p["_ar"]["sb_v"]).mean()
    preds["lofo_scale_formula"] = pc
    for g in sorted({p["fam"] for p in pts}) + ["ALL"]:
        sel = np.array([g == "ALL" or p["fam"] == g for p in pts])
        for k, pr in preds.items():
            err = pr[sel] - y[sel]
            R(C, held_family=g, predictor=k, n_cfg=int(sel.sum()), c_scale=cs.get(g), fit_on="Q_val of other families" if k != "zero_param_val" else "none",
              **S2(summ(err)), **({"keep_lofo": keepflags(err)["keep"], "keep_evaluable": keepflags(err)["keep_evaluable"]} if k == "lofo_logit_lz_v" else {}))
    e = preds["lofo_logit_lz_v"] - y
    R(C, summary="AC05", n_cfg=len(pts), rho_neg_z_v=opt(rho(-np.array([p["z_v"] for p in pts]), y)), **keepflags(e),
      lofo_mae_all=opt(np.nanmean(np.abs(e))), worst_family=max(sorted({p["fam"] for p in pts}), key=lambda g: np.nanmean(np.abs(e[[p["fam"] == g for p in pts]]))))


def lodo_dims(C):
    w, U = np.linalg.eigh(C.Sx); U = U[:, ::-1]
    return [r for r in (16, 32, 64, 128, 256) if r < C.d] + [C.d], U


@D("AC06", "out-of-sample in B and in d: leave-one-B-out z-curve (B = 1..4, scalar + PQ) and leave-one-d-out on PCA-truncated problems (d' = 16..d)")
def ac06(C):
    specs = (S_("scalar_rand", (1, 2, 3, 4)) + S_("scalar_joint", (1, 2, 3, 4)) + S_("scalar_pca", (1, 2, 3, 4)) + S_("iso", (1, 2, 3, 4))
             + [("pq", "pq_rand", B, 1.0) for B in (1, 2)])
    pts = ac_panel(C, specs, gtfree=False, part="leave_one_B"); y = np.array([p["r10"] for p in pts])
    pl, pi = lofo(pts, grp="B", kind="logit"), lofo(pts, grp="B", kind="iso"); p0 = np.array([p["pred0_v"] for p in pts])
    for B in sorted({p["B"] for p in pts}) + ["ALL"]:
        sel = np.array([B == "ALL" or p["B"] == B for p in pts])
        R(C, part="leave_one_B", held_B=str(B), n_cfg=int(sel.sum()), **S2(summ(pl[sel] - y[sel], "logit_")), **S2(summ(pi[sel] - y[sel], "iso_")),
          **S2(summ(p0[sel] - y[sel], "zero_param_val_")), **keepflags(pl[sel] - y[sel]))
    dims, U = lodo_dims(C); res = []
    for r in dims:
        if r < C.d:
            P = U[:, :r].astype(F32); mu = C.mu.astype(F32); S = subctx(C, (C.X - mu) @ P, C.Qc @ P, C.Qv @ P, C.Qt @ P)
        else:
            S = C
        sp = S_("scalar_rand", (2,)) + S_("scalar_joint", (1, 2)) + S_("iso", (2,))
        res += ac_panel(S, sp, gtfree=False, part="leave_one_d", dim=r)
        if S is not C: drop(S); del S
    y = np.array([p["r10"] for p in res]); pl = lofo(res, grp="dim"); p0 = np.array([p["pred0_v"] for p in res])
    for r in dims + ["ALL"]:
        sel = np.array([r == "ALL" or p["dim"] == r for p in res])
        R(C, part="leave_one_d", held_dim=str(r), n_cfg=int(sel.sum()), **S2(summ(pl[sel] - y[sel], "logit_")),
          **S2(summ(p0[sel] - y[sel], "zero_param_val_")), **keepflags(pl[sel] - y[sel]))


def xdata_extra(C, e, Yh, sc, ar):
    Vv = vex(C)[1].astype(np.float64)
    return dict(gap_med_v=float(np.median(ar["gap_v"])), score_std_top300_med_v=float(np.median(Vv.std(1))),
                sb_over_std_v=float(np.median(ar["sb_v"] / np.maximum(Vv.std(1), 1e-300))), xdata=1,
                cross_dataset_fit="deferred to aggregation: dirs_ac.ac_cross_dataset(paths of dir_AC07_*.json)")


@D("AC07", "cross-dataset law: writes per-config feature rows (sigma_b, gap, z, B, method, r10_val, r10) for the leave-one-dataset-out fit done at aggregation (ac_cross_dataset); in-job LODO only with $AC_PRIOR")
def ac07(C):
    """A job sees one dataset, so the cross-dataset fit cannot run here: every code of PANEL_MED becomes a feature row
    (point=1, xdata=1) and dirs_ac.ac_cross_dataset(glob('<root>/**/dir_AC07_*.json')) fits the z-curve on 4 datasets and
    predicts the 5th. If $AC_PRIOR holds other datasets' AC07 / AC20 outputs, the same fit is also done in the job."""
    R(C, **PQ_BUDGET)
    pts = ac_panel(C, PANEL_MED, extra=xdata_extra); y = np.array([p["r10"] for p in pts])
    e = lofo(pts) - y
    R(C, summary="within_dataset", n_cfg=len(pts), rho_neg_z_v=opt(rho(-np.array([p["z_v"] for p in pts]), y)),
      rho_neg_lsb_v=opt(rho(-np.array([p["lsb_v"] for p in pts]), y)), **S2(summ(e, "lofo_logit_")),
      cross_dataset_fit="deferred to aggregation (ac_cross_dataset)")
    pp = prior_ac(C)
    if pp:
        for r in cross_dataset(pp + [dict(p, data=C.data) for p in pts], held=C.data):
            R(C, prior="AC_PRIOR", **{k: (opt(v) if isinstance(v, float) else v) for k, v in r.items()})


@D("AC08", "allocation optimality: reverse water-filling on mu_i (theory) vs greedy search of per-group bit budgets on Q_val recall, + uniform / mu^gamma; gap on test with paired CI; predicted-D order vs recall order")
def ac08(C):
    W, Sxt, w = wjoint(C); G = min(8, C.d); groups = np.array_split(np.arange(C.d), G); cap = [8 * len(g) for g in groups]
    rng = np.random.default_rng(C.seed); MAXE = 60

    def bits_from(bud):
        b = np.zeros(C.d, int)
        for g, idx in enumerate(groups):
            if bud[g] > 0: b[idx] = allocate_bits(w[idx], int(bud[g]), C.deltas, 8)
        return b
    for B in (1, 2):
        tot = int(round(B * C.d)); bth = allocate_bits(w, tot, C.deltas, 8); cache = {}

        def vr(bud):
            k = tuple(int(x) for x in bud)
            if k not in cache:
                e = enc_bits(C, W, Sxt, bits_from(bud)); Yh = e.encode(C.X)
                I, _ = topk(e.qmap(C.Qv), Yh, 10, C.Qv @ e.muf); cache[k] = float(recall_rows(I, C.gv, 10).mean() / 10); del Yh
            return cache[k]
        bud = [int(bth[idx].sum()) for idx in groups]; cur = vr(bud); start = cur; s0 = max(1, int(round(0.25 * tot / G)))
        hit = False
        for step in sorted({s0, max(1, s0 // 2)}, reverse=True):
            for _ in range(3):
                best = None
                for g in range(G - 1):
                    for a, b in ((g, g + 1), (g + 1, g)):
                        nb = list(bud); nb[a] -= step; nb[b] += step
                        if nb[a] < 0 or nb[b] > cap[b]: continue
                        if len(cache) >= MAXE and tuple(nb) not in cache: hit = True; continue
                        v = vr(nb)
                        if best is None or v > best[0] + 1e-12: best = (v, nb)
                if best is not None and best[0] > cur + 1e-12: cur, bud = best
                else: break
        if hit: R(C, summary="budget", B=B, what=f"greedy search stopped at {MAXE} Q_val evaluations")
        R(C, B=B, stage="greedy_search", n_evals=len(cache), r10_val_theory=start, r10_val_greedy=cur, budgets_theory=str([int(bth[i].sum()) for i in groups]),
          budgets_greedy=str(bud), bits_total=tot)
        bud_th = [int(bth[idx].sum()) for idx in groups]
        arms = dict(theory=bth, greedy_r10val=bth if bud == bud_th else bits_from(bud), uniform=np.full(C.d, B, int),
                    wf_mu_gamma0p5=allocate_bits(w ** 0.5, tot, C.deltas, 8), wf_mu_gamma1p5=allocate_bits(w ** 1.5, tot, C.deltas, 8))
        out = {}
        for nm, bits in arms.items():
            assert int(bits.sum()) == tot, (nm, int(bits.sum()), tot)
            e = enc_bits(C, W, Sxt, bits); m, rt = ev(C, e, e.encode(C.X)); out[nm] = (m, rt, float(tot))
            R(C, B=B, arm=nm, method="joint_qaware", alloc=nm, bits_total=tot, D_pred=dpred(C, w, bits), n_zero_bit=int((bits == 0).sum()), **m)
        contrast_rows(C, B, [("theory - greedy_r10val", out["theory"], out["greedy_r10val"]), ("theory - uniform", out["theory"], out["uniform"])], rng)
        Dp = np.array([dpred(C, w, b) for b in arms.values()]); r10 = np.array([out[k][0]["r10"] for k in arms])
        i, j = np.triu_indices(len(Dp), 1); ok = (r10[i] != r10[j]) & (Dp[i] != Dp[j])
        conc = float(np.mean(np.sign(Dp[j[ok]] - Dp[i[ok]]) == np.sign(r10[i[ok]] - r10[j[ok]]))) if ok.any() else None
        gap = out["greedy_r10val"][0]["r10"] - out["theory"][0]["r10"]
        R(C, summary="alloc_keep", B=B, greedy_minus_theory_r10=gap, keep_alloc=bool(gap <= ALLOC_TOL), rho_negD_r10=opt(rho(-Dp, r10)),
          pair_concordance_D_r10=conc, order_wrong=bool(conc is not None and conc < 0.5))


def gauss_D_table(C, kaps, nsamp=400_000):
    z = np.random.default_rng(C.seed + 9).standard_normal(nsamp).astype(np.float64)
    return {(b, k): (1.0 if b == 0 else float(np.mean((uq1(z, b, C.alphas[b] * k) - z) ** 2))) for b in range(9) for k in kaps}


@D("AC09", "clip term in the error model: sigma predicted from the Gaussian table (with kappa) vs empirical coordinate MSE on all items / on calibration-selected items (clip share), zero-param and leave-one-config-out scale")
def ac09(C):
    KS = (1.0, 1.5, 2.0); cfg = [("joint_qaware", B, k) for B in (1, 2, 3) for k in KS] + [("rand", B, k) for B in (2, 3) for k in (1.0, 2.0)]
    Gt = gauss_D_table(C, KS); R_ = rsample(C, 50_000, seed=C.seed + 109); Ic = calib_top(C)[1]; Sel = sel_items(Ic, 50_000)
    Vv = vex(C)[1].astype(np.float64); pts = []
    for meth, B, k in cfg:
        e = C.enc(meth, B, k); Yh = e.encode(C.X); sc, ar = measure(C, e, Yh, gtfree=False)
        T = np.asarray(e.T, np.float64); s = ((T @ C.Sx) * T).sum(1); bits = np.minimum(np.asarray(e.bits), 8); sca = np.asarray(e.scale)
        Dg = s * np.array([Gt[(int(b), k)] for b in bits]); Q2 = e.qmap(C.Qv).astype(np.float64) ** 2; p = dict(method=meth, B=B, kappa=k)
        for nm, idx in (("emp_all", R_), ("emp_selected", Sel)):
            Y = e.transform(C.X[idx]); Er = (Y - Yh[idx]).astype(np.float64) ** 2; cl = np.abs(Y) > sca[None, :]
            Dm = Er.mean(0); cd = bits > 0; p[f"clip_share_{nm}"] = float((Er * cl)[:, cd].sum() / max(Er[:, cd].sum(), 1e-300))
            p[f"_s_{nm}"] = np.sqrt(np.maximum(Q2 @ Dm, 0))
        p["_s_gauss"] = np.sqrt(np.maximum(Q2 @ Dg, 0)); p["_sb"] = ar["sb_v"]
        for m in ("gauss", "emp_all", "emp_selected"):
            p[f"pred0_{m}"] = float(formula_recall(Vv, p[f"_s_{m}"]).mean()); p[f"sig_ratio_{m}"] = float(np.median(p[f"_s_{m}"] / np.maximum(ar["sb_v"], 1e-300)))
        p.update(r10=sc["r10"], r10_val=sc["r10_val"], pred0_sb_v=sc["pred0_v"], bits_total=int(np.sum(e.bits)), sb_med_v=sc["sb_med_v"])
        R(C, **p); pts.append(p); del Yh
    y = np.array([p["r10"] for p in pts])
    for m in ("gauss", "emp_all", "emp_selected"):
        loco = np.full(len(pts), np.nan)
        for i in range(len(pts)):
            tr = [p for j, p in enumerate(pts) if j != i]; c = cfit_scale(Vv, [p[f"_s_{m}"] for p in tr], [p["r10_val"] for p in tr])
            loco[i] = formula_recall(Vv, c * pts[i][f"_s_{m}"]).mean()
        z0 = np.array([p[f"pred0_{m}"] for p in pts]); hk = np.array([p["kappa"] == 1.0 and p["B"] >= 2 for p in pts])
        R(C, summary=m, n_cfg=len(pts), **S2(summ(z0 - y, "zero_param_")), **S2(summ(loco - y, "loco_scale_")),
          **S2(summ((loco - y)[hk], "loco_scale_kappa1_B2plus_")), rho_pred_sigma_vs_sb=opt(rho([np.median(p[f"_s_{m}"]) for p in pts], [p["sb_med_v"] for p in pts])))


@D("AC10", "sigma_b for PQ / OPQ / AVQ (errors not independent per coordinate): measured directly, placed on the z-curve fitted on scalar-like codes only (Q_val) and vice versa")
def ac10(C):
    R(C, **PQ_BUDGET)
    pts = ac_panel(C, PANEL_MED); y = np.array([p["r10"] for p in pts]); pq = np.array([p["fam"] in ("pq", "opq", "avq") for p in pts])
    for src, dst, nm in ((~pq, pq, "scalar_to_pq"), (pq, ~pq, "pq_to_scalar")):
        tr = [p for p, s in zip(pts, src) if s]
        for kind in ("logit", "iso"):
            f = fit_curve([p["lz_v"] for p in tr], [p["r10_val"] for p in tr], kind)
            if f is None: R(C, transfer=nm, kind=kind, skipped="< 3 training codes"); continue
            pr = f([p["lz_v"] for p in pts]); pv = pr - np.array([p["r10_val"] for p in pts])
            for fam in sorted({p["fam"] for p, s in zip(pts, dst) if s}) + ["ALL"]:
                sel = dst & np.array([fam == "ALL" or p["fam"] == fam for p in pts])
                R(C, transfer=nm, kind=kind, held_family=fam, n_cfg=int(sel.sum()), **S2(summ(pr[sel] - y[sel])), **S2(summ(pv[sel], "val_resid_")),
                  **keepflags(pr[sel] - y[sel]))
    for p in pts:
        if p["fam"] in ("pq", "opq", "avq"):
            R(C, fam=p["fam"], method=p["method"], B=p["B"], bits_total=p["bits_total"], r10=p["r10"], r10_val=p["r10_val"],
              sig_ratio_diag_over_sb=p["sig_ratio_free"], sig_ratio_fullcov_over_sb=p["sig_ratio_freecov"],
              indep_violation=float(p["sig_ratio_freecov"] / max(p["sig_ratio_free"], 1e-300)))
    R(C, summary="ALL", n_cfg=len(pts), rho_neg_z_v_all=opt(rho(-np.array([p["z_v"] for p in pts]), y)),
      rho_neg_z_v_pq=opt(rho(-np.array([p["z_v"] for p in pts])[pq], y[pq])), rho_neg_z_v_scalar=opt(rho(-np.array([p["z_v"] for p in pts])[~pq], y[~pq])))


@D("AC11", "per-query law: recall of each query from sigma_b(q)/gap(q) (oracle) and from the GT-free sigma / code-score gap (curve fitted on other codes' Q_val queries); AUROC for hard queries (r10 < 0.7)")
def ac11(C):
    specs = S_("scalar_joint", (1, 2)) + S_("scalar_rand", (2,)) + S_("iso", (2,)) + [("pq", "pq_rand", 1, 1.0)]
    pts = ac_panel(C, specs, keep=("sb_v", "gap_v", "act_v", "sb_t", "gap_t", "act_t", "rt", "sa", "V", "pr0_t"))
    nv = C.nv; qn = np.linalg.norm(C.Qt, axis=1)
    for p in pts:
        a = p["_ar"]; V = a["V"].astype(np.float64); cg = V[:, 9] - V[:, 19]; cg = np.maximum(cg, 1e-6 * max(float(np.median(cg)), 1e-30))
        p["_lzf"] = np.log(np.maximum(a["sa"] / cg, 1e-300)); p["_lzo_v"] = np.log(np.maximum(a["sb_v"] / a["gap_v"], 1e-300))
        p["_lzo_t"] = np.log(np.maximum(a["sb_t"] / a["gap_t"], 1e-300)); p["_cg"] = cg
    res = []
    for i, p in enumerate(pts):
        tr = [q for j, q in enumerate(pts) if j != i]; a = p["_ar"]
        ff = fit_curve(np.concatenate([q["_lzf"][:nv] for q in tr]), np.concatenate([q["_ar"]["act_v"] for q in tr]))
        fo = fit_curve(np.concatenate([q["_lzo_v"] for q in tr]), np.concatenate([q["_ar"]["act_v"] for q in tr]))
        kw = {}
        hard = a["rt"] < 0.7; hard_a = a["act_t"] < 0.7
        if ff is not None:
            pf = ff(p["_lzf"][nv:]); kw.update(gtfree_q_mae=float(np.abs(pf - a["rt"]).mean()), gtfree_q_rho=opt(rho(pf, a["rt"])), gtfree_cfg_err=float(pf.mean() - a["rt"].mean()))
        if fo is not None:
            po = fo(p["_lzo_t"]); kw.update(oracle_q_mae=float(np.abs(po - a["act_t"]).mean()), oracle_q_rho=opt(rho(po, a["act_t"])))
        kw.update(zero_param_q_mae_oracle=float(np.abs(a["pr0_t"] - a["act_t"]).mean()), zero_param_q_rho_oracle=opt(rho(a["pr0_t"], a["act_t"])))
        both = bool(hard.any() and (~hard).any()); both_a = bool(hard_a.any() and (~hard_a).any())
        kw.update(frac_hard=float(hard.mean()), auroc_gtfree_z=auroc(hard, p["_lzf"][nv:]) if both else None,
                  auroc_code_gap=auroc(hard, -p["_cg"][nv:]) if both else None, auroc_qnorm=auroc(hard, qn) if both else None,
                  auroc_oracle_z=auroc(hard_a, p["_lzo_t"]) if both_a else None)
        R(C, fam=p["fam"], method=p["method"], B=p["B"], bits_total=p["bits_total"], r10=p["r10"], r10_val=p["r10_val"], fit="other codes' Q_val queries", **kw)
        res.append(kw)
    for k in ("gtfree_q_mae", "oracle_q_mae", "zero_param_q_mae_oracle", "auroc_gtfree_z", "auroc_oracle_z", "auroc_code_gap"):
        v = [r[k] for r in res if r.get(k) is not None]
        R(C, summary=k, n_cfg=len(v), mean=float(np.mean(v)) if v else None, oracle=int("oracle" in k))


def min_B(Bs, vals, t):
    ok = [B for B, v in zip(Bs, vals) if v >= t]
    return min(ok) if ok else None


@D("AC12", "minimum bit budget for a recall target (0.9 / 0.95; plain r10 and after rerank-100) chosen by the law without ground truth (GT-free sigma + code profile), Q_val-calibrated scale, and Q_val recall: B error vs the test oracle")
def ac12(C):
    nv = C.nv; Iv = C.gv
    for meth, fam, Bs in (("joint_qaware", "scalar_joint", (1, 1.5, 2, 2.5, 3, 4)), ("rand", "scalar_rand", (1, 2, 3, 4)), ("iso_identity", "iso", (1, 2, 3, 4))):
        pts = ac_panel(C, S_(fam, Bs), L=128, keep=("sa", "V", "I", "rt"))
        for p in pts:
            a = p["_ar"]; V = a["V"].astype(np.float64); I = a["I"]
            p["act_val"] = {"r10": p["r10_val"], "rerank100": hits_in(I[:nv, :100], Iv[:, :10]).mean() / 10}
            p["act_test"] = {"r10": p["r10"], "rerank100": p["r10_rerank100"]}
            p["free"] = {"r10": formula_recall(V[nv:], a["sa"][nv:]).mean(), "rerank100": formula_recall(V[nv:], a["sa"][nv:], 10, 100).mean()}
        for met, L in (("r10", None), ("rerank100", 100)):
            cal = []
            for p in pts:                                       # scale c fitted on Q_val of the OTHER budgets (leave-one-B-out)
                tr = [q for q in pts if q["B"] != p["B"]]
                c = min(cgrid(), key=lambda c: sum((formula_recall(q["_ar"]["V"][:nv].astype(np.float64), c * q["_ar"]["sa"][:nv], 10, L).mean()
                                                     - q["act_val"][met]) ** 2 for q in tr)) if tr else 1.0
                cal.append(float(formula_recall(p["_ar"]["V"][nv:].astype(np.float64), c * p["_ar"]["sa"][nv:], 10, L).mean()))
            Bl = [p["B"] for p in pts]; act = [p["act_test"][met] for p in pts]
            sels = dict(gtfree=([p["free"][met] for p in pts], "none"), gtfree_scale_val=(cal, "Q_val (other B)"), val_recall=([p["act_val"][met] for p in pts], "Q_val"))
            for t in (0.9, 0.95):
                Bo = min_B(Bl, act, t)
                for nm, (pv, lab) in sels.items():
                    Bp = min_B(Bl, pv, t); ach = act[Bl.index(Bp)] if Bp is not None else None
                    R(C, method=meth, metric=met, target=t, selector=nm, labels=lab, B_pred=Bp, B_oracle=Bo, oracle=1,
                      B_err=(Bp - Bo) if (Bp is not None and Bo is not None) else None, achieved=ach,
                      shortfall=(t - ach) if ach is not None else None, reachable=Bo is not None)
            for p, c in zip(pts, cal):
                R(C, method=meth, metric=met, B=p["B"], bits_total=p["bits_total"], r10=p["r10"], r10_val=p["r10_val"], act_test=p["act_test"][met],
                  act_val=p["act_val"][met], pred_gtfree=p["free"][met], pred_gtfree_scale_val=c)


def proxy_pred(C, e, Yh, K=300):
    """Label-free sigma_b on Q_val: exact rescoring of the code's own top-K (no exact search, no ground truth)."""
    K = min(K, C.n); Qm = e.qmap(C.Qv); I, Vc = topk(Qm, Yh, K, C.Qv @ e.muf)
    Ex = gather_scores(C.Qv, C.X, I); o = np.argsort(-Ex, 1, kind="stable")
    S = np.take_along_axis(Ex, o, 1).astype(np.float64); E = (np.take_along_axis(Vc, o, 1) - np.take_along_axis(Ex, o, 1)).astype(np.float64)
    sb, _, _ = boundary_sigma(S, E, nfit=min(200, K), nres=min(50, K)); return float(formula_recall(S, sb).mean()), float(np.median(sb))


@D("AC13", "label-free kappa choice: law with proxy sigma_b (exact rescoring of the code's own top-300 on Q_val, no GT) and GT-free sigma vs kappa chosen by r10_val; test regret vs the oracle kappa")
def ac13(C):
    KG = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
    for meth, B in (("joint_qaware", 1), ("joint_qaware", 2), ("joint_qaware", 3), ("rand", 2), ("rand", 3)):
        res = []
        for k in KG:
            e = C.enc(meth, B, k); Yh = e.encode(C.X); m, _ = C.eval_enc(e, Yh); pp, sbp = proxy_pred(C, e, Yh)
            I, V = topk(e.qmap(C.Qv), Yh, 11, C.Qv @ e.muf); Ys, Zs = sample_err(C, e, Yh, 50_000)
            sa = np.sqrt(np.maximum((e.qmap(C.Qv).astype(np.float64) ** 2) @ ((Ys - Zs).astype(np.float64) ** 2).mean(0), 0))
            pf = float(formula_recall(V.astype(np.float64), sa).mean())
            r = dict(method=meth, B=B, kappa=k, bits_total=int(np.sum(e.bits)), pred_proxy=pp, sb_proxy_med=sbp, pred_gtfree=pf, **m)
            R(C, **r); res.append(r); del Yh
        best = max(r["r10"] for r in res)
        for nm, key, lab in (("proxy_sigma", "pred_proxy", "none (exact rescoring of the code's own top-300)"), ("gtfree_sigma", "pred_gtfree", "none"),
                             ("val_recall", "r10_val", "Q_val"), ("oracle_test", "r10", "Q_test (oracle)")):
            ch = res[0]
            for r in res[1:]:
                if r[key] > ch[key] + 1e-12: ch = r
            R(C, method=meth, B=B, selector=nm, labels=lab, oracle=int(nm == "oracle_test"), kappa_chosen=ch["kappa"], bits_total=ch["bits_total"],
              r10=ch["r10"], r10_val=ch["r10_val"], regret=best - ch["r10"])


def skew_rot(d, rng):
    """Eigen-decomposition of a random skew-symmetric K (unit-ish spectral scale): expm(t K) = Z diag(exp(-i t w)) Z^H."""
    G = rng.standard_normal((d, d)); K = (G - G.T) / np.sqrt(2 * d); w, Z = np.linalg.eigh(1j * K)
    return lambda t: np.real((Z * np.exp(-1j * t * w)) @ Z.conj().T)


@D("AC14", "basis optimality: in query-whitened coordinates (A = V Sq^1/2, V orthogonal) the joint basis (V = U) should minimise E_q (q.e)^2; random rotations exp(tK) around it, Haar V, PCA and rand references")
def ac14(C):
    H = psd_sqrt(C.Sq); mu_, U = eig_desc(H @ C.Sx @ H); rng = np.random.default_rng(C.seed + 14)
    rots = [skew_rot(C.d, rng) for _ in range(2)]; R_ = rsample(C, 20_000, seed=C.seed + 114)
    TS = (0.01, 0.03, 0.1, 0.3, 1.0)
    for B in (1, 2, 4):
        tot = int(round(B * C.d)); cand = [("joint (t=0)", "t0", 0.0, U)]
        cand += [(f"exp(tK) dir{j}", f"dir{j}", t, U @ f(t).T) for j, f in enumerate(rots) for t in TS]
        cand += [(f"haar{j}", "haar", 1e9, random_orthogonal(C.d, rng)) for j in range(2)]
        res = []
        for nm, grp, t, V in cand:
            A = V @ H; Sxt = A @ C.Sx @ A.T; Ai = np.linalg.inv(A); a_ = np.diag(Ai.T @ C.Sq @ Ai); s_ = np.diag(Sxt)
            bits = allocate_bits(np.maximum(a_ * s_, 1e-300), tot, C.deltas, 8)
            e = Encoder(A, bits, C.mu, Sxt, C.alphas, block_rotate=True, rng=np.random.default_rng(C.seed)); Yh = e.encode(C.X)
            Dm = score_distortion(C, e, Yh, R_); m, _ = ev(C, e, Yh)
            r = dict(basis=nm, group=grp, t=float(t), B=B, method="sphered_basis", bits_total=tot, D_pred=predicted_mse(e, C.Sx, C.Sq, C.deltas),
                     D_meas=Dm, log_gm_s=float(np.mean(np.log(np.maximum(s_, 1e-300)))), a_dev_max=float(np.max(np.abs(a_ - 1))), **m)
            res.append(r); del Yh
        for meth in ("pca_qaware", "rand"):
            e = C.enc(meth, B); Yh = e.encode(C.X); m, _ = ev(C, e, Yh)
            res.append(dict(basis=meth, group="reference", t=None, B=B, method=meth, bits_total=int(np.sum(e.bits)),
                            D_pred=predicted_mse(e, C.Sx, C.Sq, C.deltas), D_meas=score_distortion(C, e, Yh, R_), **m)); del Yh
        j0 = res[0]
        for r in res:
            R(C, **r, D_meas_over_joint=r["D_meas"] / max(j0["D_meas"], 1e-300), D_pred_over_joint=r["D_pred"] / max(j0["D_pred"], 1e-300),
              dr10_vs_joint=r["r10"] - j0["r10"])
        oth = res[1:]
        R(C, summary="optimality", B=B, n_alt=len(oth), frac_lower_D_meas=float(np.mean([r["D_meas"] < j0["D_meas"] for r in oth])),
          frac_lower_D_pred=float(np.mean([r["D_pred"] < j0["D_pred"] - 1e-12 * j0["D_pred"] for r in oth])),
          min_D_meas_ratio=float(min(r["D_meas"] for r in oth) / max(j0["D_meas"], 1e-300)),
          frac_higher_r10_val=float(np.mean([r["r10_val"] > j0["r10_val"] for r in oth])), joint_is_argmin_D_meas=bool(all(r["D_meas"] >= j0["D_meas"] for r in oth)))


@D("AC15", "sensitivity of the bound to Sigma_q from small logs (m = 100 .. 90k, raw / Ledoit-Wolf to I / 0.2 toward Sx): believed vs true distortion and law-predicted vs actual recall")
def ac15(C):
    perm = np.random.default_rng(C.seed + 15).permutation(len(C.Qc)); Vv = vex(C)[1].astype(np.float64)
    ms = sorted({m for m in (100, 300, 1000, 10_000, len(C.Qc)) if m <= len(C.Qc)})
    for B in (1, 2):
        ref = None
        for m in sorted(ms, reverse=True):                          # full log first: it is the reference
            Qs = C.Qc[perm[:m]]; Sm = second_moment(Qs)
            lw = lw_lambda(Qs, Sm); arms = dict(raw=Sm, lw_to_I=shrink(C, Sm, lw, "I"), lam0p2_to_Sx=shrink(C, Sm, 0.2, "Sx"))
            for nm, Sq in arms.items():
                e = scaled(build_any("joint_qaware", C.Sx, Sq, C.mu, B, C.alphas, C.deltas, np.random.default_rng(C.seed)), 1.0)
                Yh = e.encode(C.X); sc, ar = measure(C, e, Yh, gtfree=False); del Yh
                Db, Dt = predicted_mse(e, C.Sx, Sq, C.deltas), predicted_mse(e, C.Sx, C.Sq, C.deltas)
                if ref is None: ref = dict(sb=ar["sb_v"], D=Dt)
                pb = float(formula_recall(Vv, ref["sb"] * np.sqrt(Db / ref["D"])).mean()); pt = float(formula_recall(Vv, ref["sb"] * np.sqrt(Dt / ref["D"])).mean())
                R(C, method="joint_qaware", B=B, log_size=m, shrink=nm, lw_lambda=lw if nm == "lw_to_I" else None, bits_total=int(np.sum(e.bits)),
                  D_believed=Db, D_true=Dt, optimism=Dt / max(Db, 1e-300), pred_r10_believed=pb, pred_r10_true=pt, err_believed=pb - sc["r10"],
                  err_true=pt - sc["r10"], sb_med_v=sc["sb_med_v"], r10=sc["r10"], r10_val=sc["r10_val"], ref="full log raw (scale anchor)")


@D("AC16", "rate-distortion: measured score distortion E_q (q.(x - xhat))^2 of joint / rand / iso / PQ vs the Gaussian Shannon bound (reverse water-filling on mu_i) at the same rate: gap in bits")
def ac16(C):
    _, _, w = wjoint(C); R_ = rsample(C, 50_000, seed=C.seed + 116)
    specs = (S_("scalar_joint", (0.5, 1, 1.5, 2, 3, 4)) + S_("scalar_rand", (1, 2, 3, 4)) + S_("iso", (1, 2, 3, 4)) + [("pq", "pq_rand", B, 1.0) for B in (1, 2)])
    for fam, meth, B, k in specs:
        try:
            e, Yh, info = build_code(C, fam, meth, B, k)
        except ValueError as ex:
            R(C, fam=fam, method=meth, B=B, skipped=str(ex)[:160]); continue
        rate = info["bits_total"] / C.d; Dm = score_distortion(C, e, Yh, R_); Dsh = shannon(w, rate * C.d)[0]; m, _ = ev(C, e, Yh)
        Dp = predicted_mse(e, C.Sx, C.Sq, C.deltas) if isinstance(e, Encoder) else None
        R(C, fam=fam, method=meth, B=B, bits_total=info["bits_total"], rate_bits_per_dim=rate, D_meas=Dm, D_shannon_gauss=Dsh, D_meas_over_shannon=Dm / max(Dsh, 1e-300),
          gap_bits_meas=rate - eq_rate(w, Dm), D_pred_table=Dp, gap_bits_table=(rate - eq_rate(w, Dp)) if Dp is not None else None,
          scalar_highrate_gap_bits=0.5 * np.log2(np.pi * np.e / 6), D_zero_code=float(w.sum()),
          note="Shannon bound is for a Gaussian source with these moments (non-Gaussian data can do better)", **m)
        del Yh


@D("AC17", "predicted joint-over-rand / iso gain from the spectrum (Gaussian table sigma, high-rate AM/GM bits, val profile; scale fitted on the reference code only) vs measured gain, B = 1..4")
def ac17(C):
    Iv, Vv = vex(C); Vv = Vv.astype(np.float64); _, _, w = wjoint(C); Bs = (1, 2, 3, 4); codes = {}
    for meth in ("joint_qaware", "rand", "iso_identity"):
        for B in Bs:
            e = C.enc(meth, B); m, Yh = C.eval_enc(e); ss = spec_sigma(C, e, C.Qv); del Yh
            T = np.asarray(e.T, np.float64); Ti = np.linalg.inv(T); aS = np.diag(Ti.T @ C.Sq @ Ti) * np.diag(T @ C.Sx @ T.T)
            codes[(meth, B)] = dict(m=m, ss=ss, D=predicted_mse(e, C.Sx, C.Sq, C.deltas), aS=aS, bits_total=int(np.sum(e.bits)) + (32 if e.isotropic else 0))
    for ref in ("rand", "iso_identity"):
        c = cfit_scale(Vv, [codes[(ref, B)]["ss"] for B in Bs], [codes[(ref, B)]["m"]["r10_val"] for B in Bs]); E0, Ec = [], []
        for B in Bs:
            j, r = codes[("joint_qaware", B)], codes[(ref, B)]
            p0 = formula_recall(Vv, j["ss"]).mean() - formula_recall(Vv, r["ss"]).mean()
            pc = formula_recall(Vv, c * j["ss"]).mean() - formula_recall(Vv, c * r["ss"]).mean(); act = j["m"]["r10"] - r["m"]["r10"]
            E0.append(p0 - act); Ec.append(pc - act)
            R(C, method="joint_qaware", ref=ref, B=B, bits_total=j["bits_total"], bits_total_ref=r["bits_total"], unequal_memory=int(j["bits_total"] != r["bits_total"]),
              gain_bits_highrate=0.5 * np.log2(max(r["aS"].mean(), 1e-300) / max(np.exp(np.mean(np.log(w))), 1e-300)),
              D_ratio_table=r["D"] / max(j["D"], 1e-300), gain_pred_zero_param=p0, gain_pred_scale_ref=pc, c_scale_ref=c, c_at_grid_edge=bool(c <= 0.1001 or c >= 29.99), gain_act=act,
              r10=j["m"]["r10"], r10_val=j["m"]["r10_val"], r10_ref=r["m"]["r10"], sign_agree=bool(np.sign(pc) == np.sign(act)))
        R(C, summary="gain_prediction", ref=ref, **S2(summ(E0, "zero_param_")), **S2(summ(Ec, "scale_ref_")))


@D("AC18", "rerank depth from the law: smallest L with predicted recall@10-after-rerank >= target (0.9 / 0.95 / 0.99) from sigma_b on Q_val, GT-free sigma, and Q_val-scaled GT-free sigma; achieved test recall vs the oracle L")
def ac18(C):
    K = int(min(1001, C.n)); Ls = [L for L in (10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000) if L < K]
    nv = C.nv; Iv, Vv = topk(C.Qv, C.X, K); Vv = Vv.astype(np.float64)
    specs = S_("scalar_joint", (1, 2)) + S_("scalar_rand", (2,)) + S_("iso", (1, 2)) + [("pq", "pq_rand", 1, 1.0)]
    pts = ac_panel(C, specs, L=K, keep=("I", "V", "sa", "sb_v"))
    G = np.concatenate([C.gv[:, :10], C.gt[:, :10]])
    for p in pts:
        a = p["_ar"]; I, V = a["I"], a["V"].astype(np.float64); cum = np.zeros((len(I), K), np.int16)
        for s in range(0, len(I), 256):
            cum[s:s + 256] = (I[s:s + 256, :, None] == G[s:s + 256, None, :]).any(2).cumsum(1)
        av = {L: cum[:nv, L - 1].mean() / 10 for L in Ls}; at = {L: cum[nv:, L - 1].mean() / 10 for L in Ls}
        c = float(min(cgrid(), key=lambda c: sum((formula_recall(V[:nv], c * a["sa"][:nv], 10, L).mean() - av[L]) ** 2 for L in Ls)))
        pr = dict(sigma_b_val=({L: formula_recall(Vv, a["sb_v"], 10, L).mean() for L in Ls}, "Q_val"),
                  gtfree=({L: formula_recall(V[nv:], a["sa"][nv:], 10, L).mean() for L in Ls}, "none"),
                  gtfree_scale_val=({L: formula_recall(V[nv:], c * a["sa"][nv:], 10, L).mean() for L in Ls}, "Q_val"))
        for t in (0.9, 0.95, 0.99):
            Lo = next((L for L in Ls if at[L] >= t), None)
            for nm, (pv, lab) in pr.items():
                Lp = next((L for L in Ls if pv[L] >= t), None)
                R(C, fam=p["fam"], method=p["method"], B=p["B"], bits_total=p["bits_total"], r10=p["r10"], r10_val=p["r10_val"], target=t, selector=nm,
                  labels=lab, L_pred=Lp, L_oracle=Lo, oracle=1, achieved=at[Lp] if Lp else None, shortfall=(t - at[Lp]) if Lp else None,
                  L_ratio=(Lp / Lo) if (Lp and Lo) else None, c_scale=c if nm == "gtfree_scale_val" else None)
        R(C, fam=p["fam"], method=p["method"], B=p["B"], bits_total=p["bits_total"], r10=p["r10"], r10_val=p["r10_val"],
          curve_L=str(Ls), act_test_by_L=str([round(float(at[L]), 4) for L in Ls]),
          pred_sigma_b_val_by_L=str([round(float(pr["sigma_b_val"][0][L]), 4) for L in Ls]), pred_gtfree_by_L=str([round(float(pr["gtfree"][0][L]), 4) for L in Ls]))


def spec_true(e, Sx, deltas, Q):
    """Gaussian-table per-query sigma from a GIVEN (true) item covariance (iso codes: mean per-dimension variance)."""
    T = np.asarray(e.T, np.float64); s = ((T @ Sx) * T).sum(1); dl = np.asarray(deltas, np.float64)
    if e.isotropic: dt = np.full(len(s), dl[min(int(e.bits[0]), 8)]); s = np.full(len(s), s.sum() / len(s))
    else: dt = dl[np.minimum(e.bits, 8)]
    return np.sqrt(np.maximum((e.qmap(Q).astype(np.float64) ** 2) @ (dt * s), 0))


def syn_problem(C, t, tail, nsyn, rng, ncal=20_000):
    """Known distribution with the dataset's own moments: items mu + Sx^1/2 z (z Gaussian or multivariate Student-t
    scaled to unit variance), queries N(m_t, C_t) with C_t = (1-t) Cq + t c Sx, m_t = (1-t) m_q + t sqrt(c) mu,
    c = tr Cq / tr Sx (t = 1: queries distributed like items). Returns arrays and the true moments."""
    wx, Ux = np.linalg.eigh(C.Sx); Lx = Ux * np.sqrt(np.maximum(wx, 0)); mq = C.Qc.mean(0).astype(np.float64)
    Cq = C.Sq - np.outer(mq, mq); wq, Uq = np.linalg.eigh((Cq + Cq.T) / 2); Cq = (Uq * np.maximum(wq, 0)) @ Uq.T
    c = np.trace(Cq) / max(np.trace(C.Sx), 1e-300); Ct = (1 - t) * Cq + t * c * C.Sx; mt = (1 - t) * mq + t * np.sqrt(c) * C.mu
    wt, Ut = np.linalg.eigh((Ct + Ct.T) / 2); Lq = Ut * np.sqrt(np.maximum(wt, 0)); X = np.empty((nsyn, C.d), F32)
    for s in range(0, nsyn, 65536):
        m = min(65536, nsyn - s); Z = rng.standard_normal((m, C.d))
        if tail != "gauss":
            nu = float(tail[1:]); Z *= np.sqrt((nu - 2) / rng.chisquare(nu, (m, 1)))
        X[s:s + m] = (C.mu + Z @ Lx.T).astype(F32)
    Q = lambda m: (mt + rng.standard_normal((m, C.d)) @ Lq.T).astype(F32)
    return X, Q(ncal), Q(len(C.Qv)), Q(len(C.Qt)), C.Sx, Ct + np.outer(mt, mt)


@D("AC19", "the law on synthetic data with exactly known distribution (dataset moments; query shift t = 0 / 0.5 / 1; Gaussian / Student-t 5 / 3): true-spectrum zero-param, measured sigma_b, LOFO and leave-one-problem-out curves")
def ac19(C):
    nsyn = int(min(200_000, C.n)); rng = np.random.default_rng(C.seed + 19)
    R(C, summary="budget", what=f"synthetic problems use n = {nsyn} items and 20k calibration queries (not the dataset's n) so 9 problems fit in one job")
    specs = S_("scalar_rand", (1, 2)) + S_("scalar_joint", (1, 2)) + S_("iso", (2,)) + [("pq", "pq_rand", 1, 1.0)]; allp = []
    for tail in ("gauss", "t5", "t3"):
        for t in (0.0, 0.5, 1.0):
            X, Qc, Qv, Qt, Sx_true, Sq_true = syn_problem(C, t, tail, nsyn, rng)
            S = subctx(C, X, Qc, Qv, Qt); del X; Vv = vex(S)[1].astype(np.float64); prob = f"{tail}_t{t}"

            def ex_(S_, e, Yh, sc, ar):
                if not hasattr(e, "bits"): return {}
                return dict(pred_spec_true=float(formula_recall(Vv, spec_true(e, Sx_true, S_.deltas, S_.Qv)).mean()))
            pts = ac_panel(S, specs, gtfree=False, extra=ex_, problem=prob, tail=tail, shift_t=t)
            y = np.array([p["r10"] for p in pts]); pl = lofo(pts)
            for p, q in zip(pts, pl): p["pred_lofo"] = q
            sp = np.array([p.get("pred_spec_true", np.nan) for p in pts])
            R(C, problem=prob, tail=tail, shift_t=t, n_cfg=len(pts), **S2(summ(sp - y, "spec_true_zero_")), **S2(summ(np.array([p["pred0_v"] for p in pts]) - y, "sb_zero_val_")),
              **S2(summ(pl - y, "lofo_logit_")))
            allp += pts; drop(S); del S
    y = np.array([p["r10"] for p in allp]); lp = lofo(allp, grp="problem")
    for tail in ("gauss", "t5", "t3", "ALL"):
        sel = np.array([tail == "ALL" or p["tail"] == tail for p in allp])
        R(C, summary="leave_one_problem_out", tail=tail, n_cfg=int(sel.sum()), **S2(summ(lp[sel] - y[sel], "lopo_logit_")),
          **S2(summ(np.array([p["pred_lofo"] for p in allp])[sel] - y[sel], "lofo_logit_")), **keepflags(lp[sel] - y[sel]))


@D("AC20", "theory summary (per data, seed): LOFO / zero-param MAE per family, Spearman(z, recall), union-bound tightness, theory vs uniform allocation (equal bits, CI), keep flags; feature rows for the cross-dataset fit")
def ac20(C):
    R(C, **PQ_BUDGET)
    pts = ac_panel(C, PANEL_MED, keep=("sb_v", "gap_v", "act_v", "rt", "Et", "act_t"), extra=xdata_extra); y = np.array([p["r10"] for p in pts])
    pl, pi = lofo(pts), lofo(pts, kind="iso"); p0 = np.array([p["pred0_v"] for p in pts]); Vex = C.ex[1]
    for g in sorted({p["fam"] for p in pts}) + ["ALL"]:
        sel = np.array([g == "ALL" or p["fam"] == g for p in pts])
        R(C, table="law", family=g, n_cfg=int(sel.sum()), mae_lofo_logit=opt(np.nanmean(np.abs(pl[sel] - y[sel]))), mae_lofo_iso=opt(np.nanmean(np.abs(pi[sel] - y[sel]))),
          mae_zero_param_val=float(np.mean(np.abs(p0[sel] - y[sel]))), **keepflags(pl[sel] - y[sel]))
    tight = []
    for p in pts:
        miss = 1 - p["_ar"]["act_t"].mean()
        if miss > 1e-6: tight.append(union_bounds(Vex, p["_ar"]["Et"], 10, min(100, Vex.shape[1] - 10))["cantelli"] / miss)
    R(C, table="bounds", n_cfg=len(tight), cantelli_tightness_med=float(np.median(tight)) if tight else None, oracle=1,
      rho_neg_z_v=opt(rho(-np.array([p["z_v"] for p in pts]), y)), rho_neg_lsb_v=opt(rho(-np.array([p["lsb_v"] for p in pts]), y)))
    W, Sxt, w = wjoint(C); rng = np.random.default_rng(C.seed)
    for B in (1, 2):
        tot = int(round(B * C.d)); out = {}
        for nm, bits in (("theory", allocate_bits(w, tot, C.deltas, 8)), ("uniform", np.full(C.d, B, int))):
            e = enc_bits(C, W, Sxt, bits); m, rt = ev(C, e, e.encode(C.X)); out[nm] = (m, rt, float(bits.sum()))
            R(C, table="alloc", B=B, arm=nm, method="joint_qaware", bits_total=int(bits.sum()), D_pred=dpred(C, w, bits), **m)
        contrast_rows(C, B, [("joint basis: theory - uniform allocation", out["theory"], out["uniform"])], rng)
    e = pl - y
    R(C, summary="AC20", n_cfg=len(pts), **keepflags(e), lofo_mae_all=opt(np.nanmean(np.abs(e))),
      note="dataset-level verdicts (>= 4/5 datasets, allocation vs greedy from AC08, cross-dataset) via dirs_ac.aggregate_ac(root)")
    pp = prior_ac(C)
    if pp:
        for r in cross_dataset(pp + [dict(p, data=C.data) for p in pts], held=C.data):
            R(C, prior="AC_PRIOR", **{k: (opt(v) if isinstance(v, float) else v) for k, v in r.items()})
