"""BTQ-item (X3.1-X3.5, X3.13-X3.14, X1.13, X3.4 with joint base): item-level bit tiers chosen by selection propensity
at an equal average bit budget. One job = (data, base quantizer, kappa, seed). Every tier level b uses its own encoder
(same seed -> same rotation for rand / iso_*); scores of each tier are ranked separately and merged (generic, exact).
python -m experiments.vector_search.sa_runs.btq --data t2i --base iso_identity --kappa 1 --seed 0"""
import argparse, time, numpy as np
from .data import load, log, out_dir, dump, clip_table
from qvs.core import second_moment
from qvs.sa import topk, recall_rows, gather_scores, scaled, build_any, propensities, empirical_propensity, tier_assign

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--base", default="iso_identity")
ap.add_argument("--kappa", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ntest", type=int, default=2000); ap.add_argument("--nitems", type=int, default=0)
ap.add_argument("--budgets", default="1.5,2,3"); ap.add_argument("--tag", default=None)
a = ap.parse_args()
tag = a.tag or f"btq_{a.data.replace(':', '_').replace(',', '_').replace('=', '')}_{a.base}_k{a.kappa:g}_s{a.seed}"
T0 = time.time(); k = 10
X, Qc, Qv, Qt, gt, _ = load(a.data, a.ntest, a.seed, a.nitems)
n, d = X.shape
mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Qc)
alphas, deltas = clip_table()
if gt is None:
    gt, _ = topk(Qt, X, 100)
gv, _ = topk(Qv, X, 100)
LEVELS = [1, 2, 3, 4, 5, 6]
Qall = np.concatenate([Qv, Qt]); nv = len(Qv)
enc, Yh, Qm, off = {}, {}, {}, {}
for b in LEVELS:
    enc[b] = scaled(build_any(a.base, Sx, Sq, mu, b, alphas, deltas, np.random.default_rng(a.seed)), a.kappa)
    Yh[b] = enc[b].encode(X).astype(np.float16)
    Qm[b] = enc[b].qmap(Qall); off[b] = Qall @ enc[b].muf
log("encoded levels", f"{time.time() - T0:.0f}s")

# ---- propensities (Q_cal only; 'oracle_test' uses the test queries and is reported as a leak-labelled upper bound)
props = {}
qbar = Qc.mean(0).astype(np.float64)
for m in (100, 1000, 10_000, 90_000):
    Qs = Qc[:m]
    pi, w, tau = propensities(X, Qs)
    props[f"an_pi_{m}"] = pi
    if m == 90_000:
        props["an_w_90000"] = w                                # boundary density (items near tau)
        C = np.cov(np.asarray(Qs, np.float64).T); Lc = np.linalg.cholesky(C + 1e-6 * np.trace(C) / d * np.eye(d))
        r2 = np.concatenate([((np.asarray(X[s:s + 262144], np.float64) @ Lc) ** 2).sum(1) for s in range(0, n, 262144)])
        props["an_nu_90000"] = w * r2                          # nu_j = w_j * r_j^2 (§18.4)
        props["an_meanonly"] = np.asarray(X, np.float64) @ qbar  # A8: Sigma_q dropped (only the mean direction)
for m in (1000, 5000, 20_000, 90_000):
    props[f"emp_{m}"] = empirical_propensity(X, Qc[:m]) + 1e-6 * props["an_pi_90000"]
props["norm"] = np.linalg.norm(X - mu.astype(np.float32), axis=1).astype(np.float64)
props["random"] = np.random.default_rng(5).random(n)
props["oracle_test"] = empirical_propensity(X, Qt) + 1e-6 * props["an_pi_90000"]
log("propensities", f"{time.time() - T0:.0f}s")
PLANS = {1.5: [(1, 2, 0.5), (1, 3, 0.25), (1, 4, 1 / 6), (1, 6, 0.1)],
         2.0: [(1, 3, 0.5), (1, 4, 1 / 3), (1, 5, 0.25), (1, 6, 0.2), (2, 6, 0.0)],
         3.0: [(2, 4, 0.5), (2, 5, 1 / 3), (2, 6, 0.25), (1, 4, 2 / 3), (1, 6, 0.4)]}


def evaluate(bits):
    """Merged top-100 over tiers for val+test queries."""
    Is, Vs = [], []
    for b in np.unique(bits):
        idx = np.nonzero(bits == b)[0]
        I, V = topk(Qm[b], Yh[b][idx], 100, off[b]); Is.append(idx[I]); Vs.append(V)
    I = np.concatenate(Is, 1); V = np.concatenate(Vs, 1)
    o = np.argsort(-V, 1)[:, :100]
    return np.take_along_axis(I, o, 1)


rows, arrs = [], {}
def record(name, plan, prop, bits):
    t = time.time(); I = evaluate(bits)
    rv = recall_rows(I[:nv], gv, 10); rt = recall_rows(I[nv:], gt, 10); rt100 = recall_rows(I[nv:], gt, 100)
    ex = gather_scores(Qt, X, I[nv:]); rr = np.take_along_axis(I[nv:], np.argsort(-ex, 1), 1); rtr = recall_rows(rr, gt, 10)
    r = dict(tag=tag, data=a.data, base=a.base, kappa=a.kappa, seed=a.seed, n=n, d=d, plan=name, lo=plan[0], hi=plan[1],
             frac=plan[2], prop=prop, avgbits=float(bits.mean()), r10_val=float(rv.mean() / k), r10=float(rt.mean() / k),
             r100=float(rt100.mean() / 100), r10_rerank100=float(rtr.mean() / k), r10_p10=float(np.percentile(rt, 10) / k),
             sec=round(time.time() - t, 1))
    rows.append(r); log({x: (round(y, 4) if isinstance(y, float) else y) for x, y in r.items() if x != "tag"})
    arrs[f"{name}|{prop}_rt"] = rt.astype(np.int8); arrs[f"{name}|{prop}_rv"] = rv.astype(np.int8)
    dump(f"{out_dir()}/{tag}.json", rows); np.savez_compressed(f"{out_dir()}/{tag}.npz", **arrs)


for b in LEVELS:                                               # uniform references
    record(f"uniform{b}", (b, b, 0.0), "-", np.full(n, b, np.int8))
for B in [float(x) for x in a.budgets.split(",")]:
    for plan in PLANS[B]:
        if plan[2] == 0.0: continue
        name = f"{plan[0]}/{plan[1]}@{plan[2]:.3f}"
        for p, sc in props.items():
            record(name, plan, p, tier_assign(sc, n, plan))
log("DONE", tag, f"{(time.time() - T0) / 60:.1f} min")
