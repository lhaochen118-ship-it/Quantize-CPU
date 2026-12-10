"""R_hom table (X2.3 / X7.2 prediction step): per query, recall@k of exact scores + iid N(0, sigma^2) noise on EVERY item,
on a log grid of sigma, 3 draws. Queries = test[:nana] (the same queries core_sweep reports sigma_b for, row by row),
so recall_pred(q) = R_hom_q(sigma_b(q)) can be compared with the measured recall per query.
python -m experiments.vector_search.sa_runs.rhom --data t2i"""
import argparse, time, numpy as np
from .data import load, log, out_dir, dump

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--nana", type=int, default=1000)
ap.add_argument("--k", type=int, default=10); ap.add_argument("--draws", type=int, default=3)
ap.add_argument("--nitems", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default=None)
a = ap.parse_args()
tag = a.tag or f"rhom_{a.data.replace(':', '_').replace(',', '_').replace('=', '')}"
T0 = time.time()
X, _, _, Qt, _, _ = load(a.data, a.nana, a.seed, a.nitems)
Qa = Qt[:a.nana]; n = X.shape[0]; k = a.k
# sigma grid relative to the median gap between the 1st and 100th score (scale-free across datasets)
S0 = Qa[:200] @ X.T; srt = -np.sort(-np.partition(-S0, 100, 1)[:, :101], 1)
gap = float(np.median(srt[:, 0] - srt[:, 100])); del S0
sig = gap * np.logspace(-3, 0.5, 22)
R = np.zeros((len(sig), a.draws, len(Qa)), np.int8)
rng = np.random.default_rng(a.seed + 31)
for s in range(0, len(Qa), 64):
    S = Qa[s:s + 64] @ X.T
    gt = np.argpartition(-S, k - 1, 1)[:, :k]
    for i, sg in enumerate(sig):
        for r in range(a.draws):
            M = S + np.float32(sg) * rng.standard_normal(S.shape, dtype=np.float32)
            p = np.argpartition(-M, k - 1, 1)[:, :k]
            R[i, r, s:s + 64] = [np.intersect1d(x, y).size for x, y in zip(p, gt)]
    log(s, f"{time.time() - T0:.0f}s")
np.savez_compressed(f"{out_dir()}/{tag}.npz", sigma=sig, gap=gap, R=R)
dump(f"{out_dir()}/{tag}.json", [dict(tag=tag, data=a.data, n=n, k=k, gap=gap, sigma=sig.tolist(),
                                       recall=(R.mean((1, 2)) / k).tolist())])
log("DONE", tag, f"{(time.time() - T0) / 60:.1f} min")
