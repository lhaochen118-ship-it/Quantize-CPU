"""Family N (round 2): using the boundary-sigma law (wave 1: Spearman 0.998-0.999 with 1 - recall across ~500 configs).
N turns the law into tools: a closed-form recall formula, a GT-free per-query noise estimate from the code itself,
bit-budget extrapolation, prediction for item tiers (noise + per-tier bias) and for recall after rerank."""
import numpy as np
from scipy.special import ndtr
from scipy.stats import spearmanr
from .directions import D
from .dirs_a import GRID
from .dirs_d import emp
from .dirs_m import CTiers
from qvs.sa import topk, recall_rows, gather_scores, boundary_sigma, tier_assign

def auroc(y, s):
    """Rank-based AUROC (Mann-Whitney), ties averaged."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def iso_dec(x, y):
    """Decreasing isotonic fit (pool-adjacent-violators); returns a predictor with flat extrapolation."""
    o = np.argsort(x); xs = np.asarray(x, float)[o]; ys = -np.asarray(y, float)[o]; blocks = []
    for v in ys:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            a = blocks.pop(); blocks[-1][0] += a[0]; blocks[-1][1] += a[1]
    fit = np.concatenate([[-b[0] / b[1]] * b[1] for b in blocks])
    return lambda z: np.interp(z, xs, fit)


GRID2 = [g for g in GRID if g[0] in ("rand", "pca_qaware", "joint_qaware", "iso_identity")]


def formula_recall(V, sig, k=10, L=None, bias=None):
    """Closed form: item j of the exact top-k survives if its noisy score beats the noisy (L+1)-th, approximated by
    P = Phi((s_j - tau) / (sqrt(2) sig)), tau = (s_L + s_{L+1}) / 2 (L = k: plain recall@k; L > k: recall after rerank of L).
    V: exact scores sorted desc (m, >= L+1); sig: (m,) or (m, 1); bias: optional (m, L+1) additive bias of each item."""
    L = L or k; sig = np.asarray(sig, np.float64).reshape(-1, 1)
    tau = (V[:, L - 1] + V[:, L]) / 2
    s = V[:, :k] + (0 if bias is None else bias[:, :k])
    return ndtr((s - tau[:, None]) / (np.sqrt(2) * np.maximum(sig, 1e-12))).mean(1)


def analytic_sigma(e, Yh, Y, Qm):
    """GT-free per-query noise: sigma_q^2 = sum_i q'_i^2 v_i, v_i = per-dimension variance of the code error y - yhat
    (measured on the items themselves, no queries)."""
    v = ((Y - Yh) ** 2).mean(0); return np.sqrt((np.asarray(Qm, np.float64) ** 2) @ v)


def sample_err(C, e, Yh, m=100000):
    rng = np.random.default_rng(C.seed); s = rng.choice(C.n, min(m, C.n), replace=False)
    return e.transform(C.X[s]), Yh[s]



def hits_in(I, G):
    """Per query: how many of G's items (the true top-k) are anywhere in the candidate list I (any length).
    recall_rows(found, gt, k) cuts found to its first k columns, so it cannot measure recall after a depth-L rerank."""
    return np.array([np.intersect1d(a, b).size for a, b in zip(I, G)], np.int32)

@D("N01", "closed-form recall formula Phi((s_j - tau)/(sqrt2 sigma_b)) vs simulation-free actual recall@10, per config and per query")
def n01(C):
    Iex, Vex = C.ex; Qa = C.Qt[:C.nana]; P, A = [], []
    for m, B in GRID2:
        for kap in (1.0, 1.5):
            if m.startswith("iso") and kap != 1.0: continue
            e = C.enc(m, B, kap); Yh = e.encode(C.X); sb, _, _ = C.sigma_b(e, Yh)
            I, _ = topk(e.qmap(Qa), Yh, 10, Qa @ e.muf); act = recall_rows(I, Iex[:, :10], 10) / 10
            pr = formula_recall(Vex.astype(np.float64), sb); P.append(pr.mean()); A.append(act.mean())
            C.row(method=m, B=B, kappa=kap, pred=float(pr.mean()), act=float(act.mean()), per_query_spearman=float(spearmanr(pr, act)[0]))
            del Yh
    C.row(summary=1, spearman_cfg=float(spearmanr(P, A)[0]), mae_cfg=float(np.mean(np.abs(np.array(P) - np.array(A)))))


@D("N02", "GT-free per-query noise from the code (per-dim error variance x mapped query): vs measured sigma_b, and as recall predictor")
def n02(C):
    Iex, Vex = C.ex; Qa = C.Qt[:C.nana]
    for m, B in GRID2:
        e = C.enc(m, B); Yh = e.encode(C.X); sb, _, _ = C.sigma_b(e, Yh); Y, Z = sample_err(C, e, Yh)
        sa = analytic_sigma(e, Z, Y, e.qmap(Qa))
        I, V = topk(e.qmap(Qa), Yh, 30, Qa @ e.muf); act = recall_rows(I[:, :10], Iex[:, :10], 10) / 10
        pr_exact = formula_recall(Vex.astype(np.float64), sa)                       # analytic sigma + exact profile
        pr_free = formula_recall(V.astype(np.float64), sa)                          # analytic sigma + code profile (no GT at all)
        C.row(method=m, B=B, sigma_ratio_med=float(np.median(sa / np.maximum(sb, 1e-12))), spearman_sa_sb=float(spearmanr(sa, sb)[0]),
              act=float(act.mean()), pred_analytic_exactprofile=float(pr_exact.mean()), pred_gt_free=float(pr_free.mean()),
              q_spearman_gt_free=float(spearmanr(pr_free, act)[0]))
        del Yh


@D("N03", "bit-budget extrapolation: fit sigma_b(B) = c 2^{-gB} on B = 1, 2; predict sigma_b and recall at B = 3, 4")
def n03(C):
    Vex = C.ex[1].astype(np.float64)
    for m in ("rand", "pca_qaware", "joint_qaware", "iso_identity"):
        sbs, acts = {}, {}
        for B in (1, 2, 3, 4):
            e = C.enc(m, B); Yh = e.encode(C.X); sb, _, _ = C.sigma_b(e, Yh); sbs[B] = sb
            mm, _ = C.eval_enc(e, Yh); acts[B] = mm["r10"]; del Yh
        g = np.log2(np.median(sbs[1]) / np.median(sbs[2]))
        for B in (3, 4):
            pred_sb = sbs[2] * 2.0 ** (-g * (B - 2))
            C.row(method=m, B=B, slope_bits=float(g), sb_med_pred=float(np.median(pred_sb)), sb_med_act=float(np.median(sbs[B])),
                  r10_pred=float(formula_recall(Vex, pred_sb).mean()), r10_formula_actual_sb=float(formula_recall(Vex, sbs[B]).mean()),
                  r10_act=acts[B])


@D("N04", "tiers in the law: per-item noise + per-tier bias (measured) predicts uncalibrated vs calibrated tier recall")
def n04(C):
    Iex, Vex = C.ex; Qa = C.Qt[:C.nana]; p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); rows = np.arange(C.nv, C.nv + C.nana)
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(C, base, (1, 3))
        for cal in ("none", "item_unbiased"):
            est = np.empty(Iex.shape, np.float32)
            for b in (1, 3):
                msk = bits[Iex] == b; f = np.ones(C.n, np.float32); idx = np.nonzero(bits == b)[0]; f[idx] = T.factor(b, cal, idx)
                E = gather_scores(T.Qm[b][rows], T.Yh[b].astype(np.float32) * f[:, None], Iex, T.off[b][rows])
                est[msk] = E[msk]
            err = est - Vex; sb, _, _ = boundary_sigma(Vex, err)
            bias = np.zeros_like(err)
            for b in (1, 3):
                msk = bits[Iex] == b; bias[msk] = np.nanmean(np.where(msk, err, np.nan), 1, keepdims=True).repeat(err.shape[1], 1)[msk]
            act = recall_rows(T.topk(bits, cal, rows=rows), Iex[:, :10], 10) / 10
            C.row(base=base, cal=cal, act=float(act.mean()), pred_noise_only=float(formula_recall(Vex, sb).mean()),
                  pred_noise_plus_tier_bias=float(formula_recall(Vex, sb, bias=bias - bias.mean(1, keepdims=True)).mean()),
                  bias_lo_minus_hi=float(np.nanmean(np.where(bits[Iex] == 1, err, np.nan)) - np.nanmean(np.where(bits[Iex] == 3, err, np.nan))))


@D("N05", "recall after exact rerank of the top-L predicted by the law (tau at rank L) across configs, L = 20 / 50 / 100")
def n05(C):
    Iex, Vex = C.ex; Qa = C.Qt[:C.nana]; P, A = [], []
    for m, B in GRID2:
        e = C.enc(m, B); Yh = e.encode(C.X); sb, _, _ = C.sigma_b(e, Yh); I, _ = topk(e.qmap(Qa), Yh, 100, Qa @ e.muf)
        for L in (20, 50, 100):
            act = hits_in(I[:, :L], Iex[:, :10]) / 10; pr = formula_recall(Vex.astype(np.float64), sb, 10, L)
            P.append(pr.mean()); A.append(act.mean()); C.row(method=m, B=B, L=L, pred=float(pr.mean()), act=float(act.mean()))
        del Yh
    C.row(summary=1, spearman=float(spearmanr(P, A)[0]), mae=float(np.mean(np.abs(np.array(P) - np.array(A)))))


@D("N06", "leave-method-out: z = sigma_b / gap -> recall curve fitted on 3 methods predicts the 4th (isotonic fit)")
def n06(C):
    Vex = C.ex[1].astype(np.float64); g = Vex[:, 9] - Vex[:, 19]; pts = []
    for m, B in GRID2:
        for kap in (1.0, 1.25, 1.5, 2.0):
            if m.startswith("iso") and kap != 1.0: continue
            e = C.enc(m, B, kap); Yh = e.encode(C.X); sb, _, _ = C.sigma_b(e, Yh); mm, _ = C.eval_enc(e, Yh)
            pts.append((m, float(np.median(sb / np.maximum(g, 1e-12))), mm["r10"])); del Yh
    for held in sorted({p[0] for p in pts}):
        tr = [p for p in pts if p[0] != held]; te = [p for p in pts if p[0] == held]
        f = iso_dec([p[1] for p in tr], [p[2] for p in tr])
        pr = f([p[1] for p in te]); C.row(held_out=held, n_cfg=len(te), mae=float(np.mean(np.abs(pr - [p[2] for p in te]))),
                                                  max_err=float(np.max(np.abs(pr - [p[2] for p in te]))))


@D("N07", "hard-query detection without labels: AUROC for recall@10 < 0.7 from GT-free sigma/gap vs code-score gap vs query norm")
def n07(C):
    Iex = C.ex[0]; Qa = C.Qt[:C.nana]
    for m, B in (("joint_qaware", 1), ("iso_identity", 2), ("rand", 2)):
        e = C.enc(m, B); Yh = e.encode(C.X); Y, Z = sample_err(C, e, Yh); sa = analytic_sigma(e, Z, Y, e.qmap(Qa))
        I, V = topk(e.qmap(Qa), Yh, 30, Qa @ e.muf); act = recall_rows(I[:, :10], Iex[:, :10], 10) / 10; hard = act < 0.7
        if hard.all() or not hard.any(): C.row(method=m, B=B, skipped="one class", hard_frac=float(hard.mean())); continue
        gap = V[:, 9] - V[:, 19]; feats = dict(sigma_over_gap=sa / np.maximum(gap, 1e-12), neg_code_gap=-gap,
                                               formula=-formula_recall(V.astype(np.float64), sa), qnorm=np.linalg.norm(Qa, axis=1))
        C.row(method=m, B=B, hard_frac=float(hard.mean()), **{f"auroc_{k}": auroc(hard, v) for k, v in feats.items()})
        del Yh


@D("N08", "per-query adaptive rerank depth from the GT-free formula (smallest L with predicted recall >= t) vs fixed L, same mean L")
def n08(C):
    Iex = C.ex[0]; Qa = C.Qt[:C.nana]; e = C.enc("joint_qaware", 1); Yh = e.encode(C.X); Y, Z = sample_err(C, e, Yh)
    sa = analytic_sigma(e, Z, Y, e.qmap(Qa)); I, V = topk(e.qmap(Qa), Yh, 401, Qa @ e.muf); V = V.astype(np.float64)
    Ls = np.array([10, 20, 30, 50, 75, 100, 150, 200, 300, 400])
    pred = np.stack([formula_recall(V, sa, 10, L) for L in Ls], 1)
    for t in (0.9, 0.95, 0.98):
        Lq = Ls[np.argmax(np.c_[pred >= t, np.ones(len(V), bool)], 1).clip(max=len(Ls) - 1)]
        act = np.array([hits_in(I[i:i + 1, :Lq[i]], Iex[i:i + 1, :10])[0] / 10 for i in range(len(I))])
        Lf = int(round(Lq.mean())); fixed = hits_in(I[:, :Lf], Iex[:, :10]) / 10
        C.row(target=t, mean_L=float(Lq.mean()), r10_adaptive=float(act.mean()), r10_fixed_same_mean_L=float(fixed.mean()),
              cvar10_adaptive=float(np.sort(act)[: len(act) // 10].mean()), cvar10_fixed=float(np.sort(fixed)[: len(fixed) // 10].mean()))


@D("N09", "sample efficiency of the law-based selector: sigma_b from 25 / 50 / 100 / 200 calibration queries (exact top-300 computed)")
def n09(C):
    Qs = C.Qc[-1000:]; Iex, Vex = topk(Qs, C.X, 300); cfgs = []
    for m, B in GRID2:
        for kap in (1.0, 1.25, 1.5):
            if m.startswith("iso") and kap != 1.0: continue
            e = C.enc(m, B, kap); Yh = e.encode(C.X); E = gather_scores(e.qmap(Qs), Yh, Iex, Qs @ e.muf) - Vex
            sb, _, _ = boundary_sigma(Vex, E); mm, _ = C.eval_enc(e, Yh); cfgs.append((m, B, kap, sb, mm["r10"])); del Yh
    rng = np.random.default_rng(C.seed)
    for nq in (25, 50, 100, 200, 1000):
        reg = []
        for _ in range(20):
            s = rng.choice(len(Qs), nq, replace=False)
            for B in sorted({c[1] for c in cfgs}):
                cc = [c for c in cfgs if c[1] == B]; pick = min(cc, key=lambda c: np.median(c[3][s])); reg.append(max(c[4] for c in cc) - pick[4])
        C.row(nq=nq, mean_regret=float(np.mean(reg)), p90_regret=float(np.quantile(reg, 0.9)))


@D("N10", "law-predicted kappa*: kappa minimising the GT-free formula (analytic sigma, code profile) vs val-chosen kappa, regret on test")
def n10(C):
    Qv = C.Qv
    for m, B in (("rand", 2), ("pca_qaware", 2), ("joint_qaware", 1), ("joint_qaware", 2), ("rand", 3)):
        res = []
        for kap in (0.75, 1.0, 1.25, 1.5, 2.0, 2.5):
            e = C.enc(m, B, kap); Yh = e.encode(C.X); Y, Z = sample_err(C, e, Yh); sa = analytic_sigma(e, Z, Y, e.qmap(Qv))
            _, V = topk(e.qmap(Qv), Yh, 30, Qv @ e.muf); mm, _ = C.eval_enc(e, Yh)
            res.append((kap, float(formula_recall(V.astype(np.float64), sa).mean()), mm)); del Yh
        best = max(r[2]["r10"] for r in res)
        for nm, pick in (("formula", max(res, key=lambda r: r[1])), ("val", max(res, key=lambda r: (round(r[2]["r10_val"], 6), r[0] == 1.0))),
                         ("kappa1", next(r for r in res if r[0] == 1.0))):
            C.row(method=m, B=B, selector=nm, kappa=pick[0], r10=pick[2]["r10"], regret=best - pick[2]["r10"])
