"""X2-core = X2.1 (RC-Clip kappa sweep) + X2.2 (permutation decomposition) + X2.3 (sigma_b vs MSE) + X7.2 (union bounds)
+ X2.13 (clip fraction top vs random) + X6.2 (kappa = 1 reproduces E1) + X7.4 (iso_geomean_ridge) + X7.1 dim axis (joint_bnd).
One job = (data, B, seed, method), looping over kappa. Writes <tag>.json (scalars) and <tag>.npz (per-query arrays).
python -m experiments.vector_search.sa_runs.core_sweep --data t2i --B 3 --seed 0 --method rand"""
import argparse, time, numpy as np
from .data import load, log, out_dir, dump, clip_table
from qvs.core import second_moment
from qvs.sa import (topk, recall_rows, gather_scores, scaled, build_any, boundary_dim_weights, boundary_sigma,
                    union_bounds, decomposition, clip_fraction)

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--B", type=int, required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--method", required=True)
ap.add_argument("--kappas", default="0.75,1,1.25,1.5,2,2.5,3"); ap.add_argument("--ntest", type=int, default=2000)
ap.add_argument("--nana", type=int, default=1000); ap.add_argument("--nsub", type=int, default=200_000)
ap.add_argument("--ndec", type=int, default=500); ap.add_argument("--nitems", type=int, default=0)
ap.add_argument("--tag", default=None)
a = ap.parse_args()
METHODS = a.method.split(",")
tag = a.tag or f"core_{a.data.replace(':', '_').replace(',', '_').replace('=', '')}_b{a.B}_s{a.seed}_{a.method.replace(',', '+')}"
T0 = time.time(); k = 10
X, Qc, Qv, Qt, gt, _ = load(a.data, a.ntest, a.seed, a.nitems)
n, d = X.shape
mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Qc)
alphas, deltas = clip_table()
log("moments", f"{time.time() - T0:.0f}s")
# exact ground truth: test top-100 (file or exact), val top-100, analysis queries exact top-300 with scores
if gt is None:
    gt, _ = topk(Qt, X, 100)
gv, _ = topk(Qv, X, 100)
Qa = Qt[:a.nana]; Iex, Vex = topk(Qa, X, 300)
rs = np.random.default_rng(777); xs = np.sort(rs.choice(n, min(20_000, n), replace=False))
sub = np.sort(rs.choice(n, min(a.nsub, n), replace=False)); Qd = Qt[:a.ndec]
S_rand = Qa @ X[xs].T; S_sub = Qd @ X[sub].T
top_items = np.unique(Iex[:, :k].ravel())
log("ground truth", f"{time.time() - T0:.0f}s")
extra = {}
if "joint_bnd" in METHODS:
    extra["joint_bnd_weights"] = boundary_dim_weights(Qc[:2000], X[sub], mu)
Qall = np.concatenate([Qv, Qt]); nv = len(Qv)
rows, arrs = [], {}
for method, kappa in [(m, float(x)) for m in METHODS for x in a.kappas.split(",")]:
    t = time.time()
    enc = scaled(build_any(method, Sx, Sq, mu, a.B, alphas, deltas, np.random.default_rng(a.seed), extra), kappa)
    Yh = enc.encode(X)
    Qm = enc.qmap(Qall); off = Qall @ enc.muf
    I, _ = topk(Qm, Yh, 100, off)
    rv = recall_rows(I[:nv], gv, 10); rt = recall_rows(I[nv:], gt, 10); rt100 = recall_rows(I[nv:], gt, 100)
    ex = gather_scores(Qt, X, I[nv:])                              # exact rerank of the estimated top-100
    rr = np.take_along_axis(I[nv:], np.argsort(-ex, 1), 1); rtr = recall_rows(rr, gt, 10)
    Qma, offa = Qm[nv:nv + a.nana], off[nv:nv + a.nana]
    Eex = gather_scores(Qma, Yh, Iex, offa) - Vex                  # errors on each query's exact top-300
    sb, beta, rsd = boundary_sigma(Vex, Eex)
    ub = union_bounds(Vex, Eex)
    mse = float(np.mean(((Qma @ Yh[xs].T + offa[:, None]) - S_rand) ** 2))
    mse_top = float(np.mean(Eex[:, :k] ** 2)); bias_top = float(np.mean(Eex[:, :k]))
    Sh_sub = Qm[nv:nv + a.ndec] @ Yh[sub].T + off[nv:nv + a.ndec, None]
    dec = decomposition(S_sub, Sh_sub, k, np.random.default_rng(a.seed + 99)); del Sh_sub
    r = dict(tag=tag, data=a.data, B=a.B, seed=a.seed, method=method, kappa=kappa, n=n, d=d,
             r10_val=float(rv.mean() / k), r10=float(rt.mean() / k), r100=float(rt100.mean() / 100), r10_rerank100=float(rtr.mean() / k),
             mse=mse, mse_top=mse_top, bias_top=bias_top, sigma_b_med=float(np.median(sb)), sigma_b_mean=float(np.mean(sb)),
             beta_med=float(np.median(beta)), resid_med=float(np.median(rsd)),
             clipfrac_top=clip_fraction(enc, X[top_items]), clipfrac_rand=clip_fraction(enc, X[xs]),
             nzero_dims=int((enc.bits == 0).sum()), maxbits=int(enc.bits.max()), sec=round(time.time() - t, 1), **ub, **dec)
    rows.append(r); log({x: (round(y, 4) if isinstance(y, float) else y) for x, y in r.items() if x not in ("tag",)})
    key = f"{method}|k{kappa:g}"
    arrs.update({f"{key}_rv": rv.astype(np.int8), f"{key}_rt": rt.astype(np.int8), f"{key}_rtr": rtr.astype(np.int8),
                 f"{key}_sb": sb.astype(np.float32), f"{key}_beta": beta.astype(np.float32)})
    dump(f"{out_dir()}/{tag}.json", rows); np.savez_compressed(f"{out_dir()}/{tag}.npz", **arrs)
    del Yh
log("DONE", tag, f"{(time.time() - T0) / 60:.1f} min")
