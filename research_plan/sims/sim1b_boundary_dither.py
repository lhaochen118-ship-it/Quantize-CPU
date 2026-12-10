"""Sim1b: (a) boundary-sigma law on real quantizers: sigma_b = std of local residual (after removing the local linear
trend e ~ a + beta*s among the true top-200) over the true top-50, divided by (1+beta); predicted recall = recall of
S + sigma_b * N(0,1). Compared with an MSE-based prediction (S + sqrt(mse) * N).
(b) subtractive dither: same rotation + bits as 'rand', per-(item,dim) pseudo-random dither u~U(-step/2,step/2)
added before and subtracted after quantization; clip range c = kappa * alpha_b * sigma_i (kappa=1: MSE-opt clip; kappa>1 wider)."""
import json, time, numpy as np
from common import *
X, Ql, Qt = make_data(seed=0)
n, d = X.shape; k = 10
mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Ql)
alphas, deltas = gaussian_clip_table(8, nsamp=400_000)
gt, S = exact_topk(Qt, X, k)
rng0 = np.random.default_rng(11)
order = np.argsort(-S, axis=1)[:, :200]
def boundary_sigma(E):
    sb = []
    for i in range(S.shape[0]):
        idx = order[i]; s = S[i, idx]; e = E[i, idx]
        A = np.vstack([np.ones_like(s), s]).T; coef, *_ = np.linalg.lstsq(A, e, rcond=None)
        res = e - A @ coef
        sb.append(np.std(res[:50]) / max(1 + coef[1], 1e-3))
    return np.array(sb)[:, None]
def evaluate(name, B, Sh, extra=None):
    E = Sh - S
    r_act = recall_at(est_topk(Sh, k), gt, k)
    sb = boundary_sigma(E)
    Z = rng0.standard_normal(S.shape).astype(np.float32)
    r_b = recall_at(est_topk(S + sb * Z, k), gt, k)
    r_m = recall_at(est_topk(S + np.sqrt(np.mean(E ** 2)) * Z, k), gt, k)
    r = dict(B=B, method=name, mse=float(np.mean(E ** 2)), sigma_b=float(np.median(sb)), r_act=r_act, pred_boundary=r_b, pred_mse=r_m)
    if extra: r.update(extra)
    print(json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()}), flush=True); return r
rows = []
for B in [1, 2, 3, 4]:
    for meth in ["rand", "pca_recon", "joint_qaware", "iso_identity", "iso_geomean"]:
        enc = build(meth, Sx, Sq, mu, B, alphas, deltas, np.random.default_rng(0))
        rows.append(evaluate(meth, B, enc.scores(Qt, enc.encode(X))))
    # dithered variants of 'rand'
    enc = build("rand", Sx, Sq, mu, B, alphas, deltas, np.random.default_rng(0))
    Y = enc.transform(X); sig = np.sqrt(np.maximum(np.diag(enc.T @ Sx @ enc.T.T), 1e-30)).astype(np.float32)
    L = 1 << B
    for kappa in [1.0, 1.5, 2.0, 3.0]:
        c = (kappa * alphas[B] * sig).astype(np.float32); step = 2 * c / L
        U = (np.random.default_rng(99).random(Y.shape, dtype=np.float32) - 0.5) * step
        kq = np.clip(np.floor((Y + U) / step) + L // 2, 0, L - 1)
        Yh = (kq - L // 2 + 0.5) * step - U
        clipfrac = float(np.mean((Y + U < -c) | (Y + U > c)))
        rows.append(evaluate(f"rand_dither_k{kappa}", B, enc.scores(Qt, Yh.astype(np.float32)), dict(clipfrac=clipfrac)))
        # same clip range, no dither (to isolate dither vs range)
        kq0 = np.clip(np.floor(Y / step) + L // 2, 0, L - 1); Yh0 = (kq0 - L // 2 + 0.5) * step
        rows.append(evaluate(f"rand_nodither_k{kappa}", B, enc.scores(Qt, Yh0.astype(np.float32))))
json.dump(rows, open("sim1b.json", "w"), indent=1)
print("DONE")
