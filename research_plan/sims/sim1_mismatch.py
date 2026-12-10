"""Sim1: does average inner-product MSE predict recall? Decompose recall loss into
(i) MSE level (homoscedastic Gaussian surrogate), (ii) error-distribution shape (errors permuted across items),
(iii) error-score dependence (actual)."""
import json, time, numpy as np
from common import *
X, Ql, Qt = make_data(seed=0)
n, d = X.shape; k = 10
mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Ql)
alphas, deltas = gaussian_clip_table(8, nsamp=400_000)
gt, S = exact_topk(Qt, X, k)
rng0 = np.random.default_rng(7)
rows = []
for B in [1, 2, 3]:
    for meth in ["rand", "pca_recon", "pca_qaware", "joint_qaware", "iso_identity", "iso_geomean"]:
        t = time.time()
        enc = build(meth, Sx, Sq, mu, B, alphas, deltas, np.random.default_rng(0))
        Yh = enc.encode(X)
        Sh = enc.scores(Qt, Yh)
        E = Sh - S
        mse = float(np.mean(E ** 2))
        r_act = recall_at(est_topk(Sh, k), gt, k)
        # (ii) permute errors across items within each query
        Ep = np.take_along_axis(E, rng0.permuted(np.tile(np.arange(n), (E.shape[0], 1)), axis=1), 1)
        r_perm = recall_at(est_topk(S + Ep, k), gt, k)
        # (i) homoscedastic Gaussian with same per-query MSE
        sd = np.sqrt(np.mean(E ** 2, axis=1, keepdims=True))
        r_gau = recall_at(est_topk(S + sd * rng0.standard_normal(E.shape).astype(np.float32), k), gt, k)
        top = np.take_along_axis(E, gt, 1)
        kurt = float(np.mean(E ** 4) / np.mean(E ** 2) ** 2)
        # error-score correlation and conditional bias on the true top-k
        corr = float(np.mean([np.corrcoef(S[i], E[i])[0, 1] for i in range(0, 1000, 10)]))
        r = dict(B=B, method=meth, mse=mse, mse_top=float(np.mean(top ** 2)), bias_top=float(np.mean(top)),
                 kurt=kurt, corr_se=corr, r_gauss=r_gau, r_perm=r_perm, r_act=r_act,
                 nzero=int((enc.bits == 0).sum()), sec=round(time.time() - t, 1))
        rows.append(r); print(json.dumps({k_: (round(v, 5) if isinstance(v, float) else v) for k_, v in r.items()}), flush=True)
json.dump(rows, open("sim1.json", "w"), indent=1)
