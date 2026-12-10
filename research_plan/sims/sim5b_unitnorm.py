"""Sim5: item-level bit allocation by selection propensity at equal average bits.
Quantizer: Haar rotation + isotropic per-vector-norm scalar quantizer (RaBitQ/TurboQuant-like, = iso_identity),
with bits chosen per ITEM class. Propensity: analytic z_j = (tau - qbar.x_j)/sqrt(x_j^T Sq x_j) (low z = likely selected),
empirical top-100 frequency on learn queries, norm-only, and a random control."""
import json, numpy as np
from common import *
from scipy.stats import norm as N
X, Ql, Qt = make_data(seed=0, lognorm=0.0, overlap=0.1, a_q=2.0)
X = (X - X.mean(0)) / np.linalg.norm(X - X.mean(0), axis=1, keepdims=True); X = X.astype(np.float32)
n, d = X.shape; k = 10
mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Ql)
alphas, deltas = gaussian_clip_table(8, nsamp=400_000)
gt, S = exact_topk(Qt, X, k)
encs = {b: build("iso_identity", Sx, Sq, mu, b, alphas, deltas, np.random.default_rng(0)) for b in range(1, 7)}
Yh = {b: encs[b].encode(X) for b in encs}
# all encoders share the same rotation (same rng seed) -> per-item mix is a valid variable-rate code
Sh = {b: encs[b].scores(Qt, Yh[b]) for b in encs}
qbar = Ql.mean(0); Sqc = np.cov(Ql.T)
# analytic tail propensity: score of item j over random query ~ N(qbar.x, x^T Sqc x); tau = typical top-100 threshold
_, Sl = exact_topk(Ql[:2000], X, 100)
tau = float(np.median(np.sort(Sl, 1)[:, -100]))
m_j = X @ qbar; r_j = np.sqrt(np.einsum("nd,de,ne->n", X, Sqc, X))
prop_an = N.sf((tau - m_j) / r_j)
freq = np.bincount(np.argpartition(-Sl, 99, 1)[:, :100].ravel(), minlength=n).astype(float)
props = dict(analytic=prop_an, empirical=freq + 1e-3 * prop_an, norm=np.linalg.norm(X, axis=1),
             random=np.random.default_rng(5).random(n))
rows = []
def run(B, plan):
    for b0 in [B]:
        r = recall_at(est_topk(Sh[b0], k), gt, k); rows.append(dict(B=B, plan="uniform", prop="-", r10=r))
    for (lo, hi, f) in plan:
        for pname, p in props.items():
            hi_set = np.argsort(-p)[: int(f * n)]
            bits = np.full(n, lo); bits[hi_set] = hi
            Smix = Sh[lo].copy(); Smix[:, hi_set] = Sh[hi][:, hi_set]
            mse = float(np.mean((Smix - S) ** 2))
            r = recall_at(est_topk(Smix, k), gt, k)
            rows.append(dict(B=B, plan=f"{lo}/{hi}@{f:.3f}", prop=pname, avgbits=float(bits.mean()), mse=mse, r10=r))
run(2, [(1, 3, 0.5), (1, 4, 1/3), (1, 6, 0.2)])
run(3, [(2, 4, 0.5), (2, 5, 1/3), (1, 4, 2/3), (2, 6, 0.25)])
for r in rows: print(json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()}))
# uniform MSE for reference
for b in [2, 3]: print("uniform B=%d mse=%.3e" % (b, float(np.mean((Sh[b] - S) ** 2))))
json.dump(rows, open("sim5b.json", "w"), indent=1)
