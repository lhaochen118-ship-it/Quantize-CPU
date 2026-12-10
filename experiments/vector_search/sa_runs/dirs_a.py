"""Family A: recall theory and prediction (does boundary noise explain recall, per query, across k, cheaply?)."""
import numpy as np
from scipy.stats import spearmanr, kurtosis, skew
from .directions import D
from qvs.sa import topk, recall_rows

GRID = [("rand", 2), ("rand", 3), ("pca_qaware", 2), ("pca_qaware", 3), ("joint_qaware", 2), ("joint_qaware", 3),
        ("iso_identity", 2), ("iso_identity", 3), ("iso_geomean_ridge", 2), ("pca_recon", 2)]


def sim_recall(C, sig_fn, ks=(10,), draws=1, qchunk=50):
    """Per-query recall@k of exact scores + N(0, sig^2) noise on every item; sig_fn(qidx, S) -> (m, n) or (m, 1) std."""
    Qa = C.Qt[:C.nana]; out = {k: np.zeros(len(Qa)) for k in ks}; rng = np.random.default_rng(C.seed + 7)
    for a in range(0, len(Qa), qchunk):
        S = Qa[a:a + qchunk] @ C.X.T; sg = np.asarray(sig_fn(np.arange(a, a + len(S)), S), np.float32)
        gts = {k: np.argpartition(-S, k - 1, 1)[:, :k] for k in ks}
        for _ in range(draws):
            M = S + sg * rng.standard_normal(S.shape, dtype=np.float32)
            for k in ks:
                p = np.argpartition(-M, k - 1, 1)[:, :k]
                out[k][a:a + len(S)] += recall_rows(p, gts[k], k) / k / draws
    return out


def grid_eval(C, grid=GRID, kappas=(1.0,), ks=(10,)):
    """For each config: per-query sigma_b, actual per-query recall@k on the analysis queries, global numbers."""
    res = []
    Qa = C.Qt[:C.nana]
    for m, B in grid:
        for kap in kappas:
            e = C.enc(m, B, kap); Yh = e.encode(C.X)
            sb, beta, E = C.sigma_b(e, Yh)
            I, _ = topk(e.qmap(Qa), Yh, max(ks) if max(ks) >= 10 else 10, Qa @ e.muf)
            Iex = C.ex[0]
            act = {k: recall_rows(I[:, :k], Iex[:, :k], k) / k for k in ks}
            res.append(dict(method=m, B=B, kappa=kap, sb=sb, beta=beta, E=E, act=act,
                            mse_top=float(np.mean(E[:, :10] ** 2))))
            del Yh
    return res


@D("A01", "per-query recall predicted from per-query sigma_b (Gaussian noise on all items)")
def a01(C):
    for r in grid_eval(C):
        pred = sim_recall(C, lambda qi, S: r["sb"][qi, None])[10]; act = r["act"][10]
        C.row(method=r["method"], B=r["B"], recall_act=float(act.mean()), recall_pred=float(pred.mean()),
              mae_q=float(np.abs(pred - act).mean()), corr_q=float(np.corrcoef(pred, act)[0, 1]),
              spearman_q=float(spearmanr(pred, act)[0]))


@D("A02", "heteroscedastic boundary noise: var(e) linear in score")
def a02(C):
    Vex = C.ex[1].astype(np.float64)
    for r in grid_eval(C):
        E = r["E"].astype(np.float64); res = []
        # per query: e = a + beta s + r, var(r) = v0 + v1 * (s - s_k) fitted on the true top-300
        coef = []
        for q in range(len(E)):
            s, e = Vex[q], E[q]; A = np.c_[np.ones_like(s), s]; c, *_ = np.linalg.lstsq(A, e, rcond=None)
            rr = (e - A @ c) ** 2; B2 = np.c_[np.ones_like(s), s - s[9]]; v, *_ = np.linalg.lstsq(B2, rr, rcond=None)
            coef.append((c[1], v[0], v[1]))
        coef = np.array(coef)

        def sig(qi, S):
            b, v0, v1 = coef[qi, 0, None], coef[qi, 1, None], coef[qi, 2, None]
            var = np.maximum(v0 + v1 * (S - Vex[qi, 9, None]), 1e-12)
            return np.sqrt(var) / np.maximum(1 + b, 1e-3)
        pred = sim_recall(C, sig)[10]; act = r["act"][10]
        homo = sim_recall(C, lambda qi, S: r["sb"][qi, None])[10]
        C.row(method=r["method"], B=r["B"], recall_act=float(act.mean()), pred_hetero=float(pred.mean()),
              pred_homo=float(homo.mean()), mae_hetero=float(np.abs(pred - act).mean()), mae_homo=float(np.abs(homo - act).mean()),
              v1_over_v0_med=float(np.median(coef[:, 2] / np.maximum(coef[:, 1], 1e-30))))


@D("A03", "universal curve: recall vs sigma_b / local score gap (collapse across methods)")
def a03(C):
    Vex = C.ex[1].astype(np.float64)
    g = Vex[:, 9] - Vex[:, 19]                       # local gap between rank 10 and 20 (per query)
    pts = []
    for r in grid_eval(C, kappas=(1.0, 1.5)):
        z = r["sb"] / np.maximum(g, 1e-12); act = r["act"][10]
        pts.append((float(np.median(z)), float(act.mean())))
        C.row(method=r["method"], B=r["B"], kappa=r["kappa"], z_med=float(np.median(z)), recall=float(act.mean()),
              sigma_b_med=float(np.median(r["sb"])), corr_q_z=float(spearmanr(z, act)[0]),
              corr_q_sb=float(spearmanr(r["sb"], act)[0]))
    z, y = np.array(pts).T
    C.row(method="ALL", spearman_z=float(spearmanr(z, y)[0]), n_cfg=len(pts))


@D("A04", "one sigma_b predicts recall@1, @10 and @100")
def a04(C):
    ks = (1, 10, 100)
    for r in grid_eval(C, ks=ks):
        pred = sim_recall(C, lambda qi, S: r["sb"][qi, None], ks=ks)
        C.row(method=r["method"], B=r["B"], **{f"act{k}": float(r["act"][k].mean()) for k in ks},
              **{f"pred{k}": float(pred[k].mean()) for k in ks})


def proxy_grid(C, nq=50, frac=0.05):
    """sigma_b and recall measured on a tiny calibration problem (nq val queries x frac of the items)."""
    rng = np.random.default_rng(11); sub = np.sort(rng.choice(C.n, int(frac * C.n), replace=False))
    Xs = C.X[sub]; Qs = C.Qv[:nq]; Iex, Vex = topk(Qs, Xs, 300)
    out = []
    for m, B in GRID:
        for kap in (0.75, 1.0, 1.25, 1.5, 2.0):
            if m.startswith("iso") and kap != 1.0 and B == 1: continue
            e = C.enc(m, B, kap); Yh = e.encode(Xs)
            from qvs.sa import gather_scores, boundary_sigma
            E = gather_scores(e.qmap(Qs), Yh, Iex, Qs @ e.muf) - Vex
            sb, _, _ = boundary_sigma(Vex, E)
            I, _ = topk(e.qmap(Qs), Yh, 10, Qs @ e.muf)
            mse = float(np.mean(E ** 2))
            out.append(dict(method=m, B=B, kappa=kap, sb_proxy=float(np.median(sb)), mse_proxy=mse,
                            r10_proxy=float(recall_rows(I, Iex[:, :10], 10).mean() / 10)))
    return out


@D("A05", "cheap sigma_b proxy (50 queries x 5% items) ranks configurations like full test recall")
def a05(C):
    P = proxy_grid(C)
    full = []
    for p in P:
        m, _ = C.eval_enc(C.enc(p["method"], p["B"], p["kappa"])); full.append(m["r10"]); p["r10_test"] = m["r10"]
        C.row(**p)
    y = -np.array(full)
    C.row(method="ALL", rho_sb_proxy=float(spearmanr([p["sb_proxy"] for p in P], y)[0]),
          rho_mse_proxy=float(spearmanr([p["mse_proxy"] for p in P], y)[0]),
          rho_r10_proxy=float(spearmanr([-p["r10_proxy"] for p in P], y)[0]))


@D("A06", "model-selection regret: pick (method, kappa) per B by sigma_b proxy vs MSE vs val recall")
def a06(C):
    P = proxy_grid(C)
    for p in P:
        m, _ = C.eval_enc(C.enc(p["method"], p["B"], p["kappa"])); p["r10_test"] = m["r10"]; p["r10_val"] = m["r10_val"]
    for B in sorted({p["B"] for p in P}):
        c = [p for p in P if p["B"] == B]; best = max(x["r10_test"] for x in c)
        pick = {"sb_proxy": min(c, key=lambda x: x["sb_proxy"]), "mse_proxy": min(c, key=lambda x: x["mse_proxy"]),
                "r10_proxy": max(c, key=lambda x: x["r10_proxy"]), "val_recall": max(c, key=lambda x: x["r10_val"])}
        for k, v in pick.items():
            C.row(B=B, selector=k, chosen=f"{v['method']}@{v['kappa']}", r10_test=v["r10_test"], regret=best - v["r10_test"])


@D("A07", "shape of boundary errors: skew / excess kurtosis; Gaussian vs empirical resampling")
def a07(C):
    for r in grid_eval(C):
        E = r["E"][:, :50].astype(np.float64); Rz = (E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-30)
        emp = Rz.ravel(); rng = np.random.default_rng(3)
        pred_g = sim_recall(C, lambda qi, S: r["sb"][qi, None])[10]
        C.row(method=r["method"], B=r["B"], skew=float(skew(emp)), ex_kurtosis=float(kurtosis(emp)),
              frac_beyond_3sd=float(np.mean(np.abs(emp) > 3)), recall_act=float(r["act"][10].mean()),
              recall_gauss=float(pred_g.mean()))


@D("A08", "common-mode error: share of boundary error variance that cannot change the ranking")
def a08(C):
    for r in grid_eval(C):
        E = r["E"][:, :50].astype(np.float64)
        tot = float(np.mean(E ** 2)); cm = float(np.mean(E.mean(1) ** 2))
        C.row(method=r["method"], B=r["B"], mse_top50=tot, common_mode=cm, common_share=cm / max(tot, 1e-30))


@D("A09", "near-ties: recall loss caused by items within eps of the k-th score (tie-aware recall)")
def a09(C):
    Vex = C.ex[1]
    for r in grid_eval(C):
        e = C.enc(r["method"], r["B"]); Yh = e.encode(C.X); Qa = C.Qt[:C.nana]
        I, _ = topk(e.qmap(Qa), Yh, 10, Qa @ e.muf)
        from qvs.sa import gather_scores
        s_true = gather_scores(Qa, C.X, I)
        for eps_rel in (0.0, 0.1, 0.5):
            eps = eps_rel * r["sb"][:, None]
            tol = 1e-5 * np.abs(Vex[:, 9, None]) + 1e-6           # matmul vs einsum rounding: an exact neighbour must count at eps = 0
            ok = (s_true >= Vex[:, 9, None] - eps - tol).sum(1)
            C.row(method=r["method"], B=r["B"], eps_over_sigma_b=eps_rel, tie_aware_recall=float(np.mean(np.minimum(ok, 10) / 10)),
                  strict_recall=float(r["act"][10].mean()))


@D("A10", "query difficulty: recall per quintile of the local gap, per method")
def a10(C):
    Vex = C.ex[1]; g = Vex[:, 9] - Vex[:, 19]; qs = np.quantile(g, [0.2, 0.4, 0.6, 0.8]); bin_ = np.searchsorted(qs, g)
    for r in grid_eval(C):
        act = r["act"][10]
        C.row(method=r["method"], B=r["B"], **{f"recall_q{b + 1}": float(act[bin_ == b].mean()) for b in range(5)})
