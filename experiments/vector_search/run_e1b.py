import sys, time, json, numpy as np
sys.path.insert(0, "/home/user/qvs")
from qvs.core import *
from qvs.methods import build, predicted_mse
D = "/home/user/data/t2i"; OUT = "/home/user/qvs/results"
import os, faiss; faiss.omp_set_num_threads(4); os.makedirs(OUT, exist_ok=True)
X = np.ascontiguousarray(read_fbin(f"{D}/base.1M.raw", 1_000_000))
Qtest = np.ascontiguousarray(read_fbin(f"{D}/query.100K.fbin", 10_000))
Qlearn = np.ascontiguousarray(read_fbin(f"{D}/learnq.raw", 100_000))
print("shapes", X.shape, Qtest.shape, Qlearn.shape, "norms x/q", np.linalg.norm(X[:1000],axis=1).mean(), np.linalg.norm(Qtest[:1000],axis=1).mean(), flush=True)
t = time.time()
gt_path = f"{OUT}/t2i_gt100.npy"
if os.path.exists(gt_path): gt = np.load(gt_path)
else: gt = topk_ip(Qtest, X, 100); np.save(gt_path, gt)
print("gt", round(time.time() - t, 1), flush=True)
mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Qlearn)
Sx_in = second_moment(X)  # uncentered data moment, for an in-distribution reference
alphas, deltas = gaussian_clip_table(8)
rng_s = np.random.default_rng(123); xs = rng_s.choice(X.shape[0], 20000, replace=False); qs = np.arange(1000)
true_s = Qtest[qs] @ X[xs].T
rows = []
for B in [1, 2, 3, 4]:
    for meth in ["joint_qaware", "iso_identity", "iso_whiten", "iso_geomean", "rand", "pca_recon", "pca_qaware"]:
        for seed in [0, 1]:
            if meth != "rand" and seed > 0 and False: pass
            t = time.time()
            enc = build(meth, Sx, Sq, mu, B, alphas, deltas, np.random.default_rng(seed))
            Yh = enc.encode(X)
            mse = float(np.mean((enc.scores(Qtest[qs], Yh[xs]) - true_s) ** 2))
            pred = predicted_mse(enc, Sx, Sq, deltas)
            g10 = gt[qs, :10]
            est_top = np.einsum("md,mkd->mk", enc.qmap(Qtest[qs]), Yh[g10.reshape(-1)].reshape(len(qs), 10, -1)) + (Qtest[qs] @ enc.muf)[:, None]
            true_top = np.einsum("md,mkd->mk", Qtest[qs], X[g10.reshape(-1)].reshape(len(qs), 10, -1))
            mse_top = float(np.mean((est_top - true_top) ** 2))
            # ranking by <Tq, y_hat> (the <q,mu> term is constant per query) -> exact faiss flat IP search
            ix = faiss.IndexFlatIP(Yh.shape[1]); ix.add(Yh)
            _, top = ix.search(np.ascontiguousarray(enc.qmap(Qtest)), 100)
            # rerank top-100 candidates with exact IP
            cand = top
            ex = np.einsum("md,mkd->mk", Qtest, X[cand.reshape(-1)].reshape(cand.shape[0], 100, -1))
            rer = np.take_along_axis(cand, np.argsort(-ex, 1), 1)
            r = dict(B=B, method=meth, seed=seed, mse=mse, mse_top=mse_top, pred=pred, ratio=mse / pred,
                     r10=recall_at(top, gt, 10), r100=recall_at(top, gt, 100), r10_rerank100=recall_at(rer, gt, 10),
                     nzero_dims=int((enc.bits == 0).sum()), maxbits=int(enc.bits.max()), sec=round(time.time() - t, 1))
            rows.append(r); print(json.dumps(r), flush=True)
            json.dump(rows, open(f"{OUT}/e1b_t2i.json", "w"), indent=1)
