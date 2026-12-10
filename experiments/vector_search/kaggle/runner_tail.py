
# ======================= E2 runner =======================
import os, sys, json, time, glob
import subprocess
try:
    import faiss
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'faiss-cpu'], check=True)
    import faiss
faiss.omp_set_num_threads(os.cpu_count())
CFG = json.loads('__CFG__')
def find(pat):
    h = glob.glob(f"/kaggle/input/**/{pat}", recursive=True)
    if not h: raise FileNotFoundError(pat)
    return h[0]
X = np.ascontiguousarray(read_fbin(find(CFG["base"])))
Qtest = np.ascontiguousarray(read_fbin(find(CFG["test"]), CFG.get("ntest", 10_000)))
Qlearn = np.ascontiguousarray(read_fbin(find(CFG["learn"]), CFG.get("nlearn", 100_000)))
gt = np.load(find(CFG["gt"]))[: Qtest.shape[0]]
print("data", X.shape, Qtest.shape, Qlearn.shape, gt.shape, flush=True)
mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Qlearn)
alphas, deltas = gaussian_clip_table(8)
rs = np.random.default_rng(123); xs = np.sort(rs.choice(X.shape[0], 20000, replace=False)); qs = np.arange(1000)
true_s = Qtest[qs] @ X[xs].T
g10 = gt[qs, :10]
true_top = np.einsum("md,mkd->mk", Qtest[qs], X[g10.reshape(-1)].reshape(len(qs), 10, -1))
rows = []; out = f"/kaggle/working/{CFG['tag']}.json"
for B in CFG["bits"]:
    for meth in CFG["methods"]:
        for seed in CFG["seeds"]:
            t = time.time()
            enc = build(meth, Sx, Sq, mu, B, alphas, deltas, np.random.default_rng(seed))
            Yh = enc.encode(X)
            Qm = enc.qmap(Qtest[qs]); off = (Qtest[qs] @ enc.muf)[:, None]
            mse = float(np.mean((Qm @ Yh[xs].T + off - true_s) ** 2))
            est_top = np.einsum("md,mkd->mk", Qm, Yh[g10.reshape(-1)].reshape(len(qs), 10, -1)) + off
            mse_top = float(np.mean((est_top - true_top) ** 2))
            pred = predicted_mse(enc, Sx, Sq, deltas)
            ix = faiss.IndexFlatIP(Yh.shape[1]); ix.add(Yh); del Yh
            _, top = ix.search(np.ascontiguousarray(enc.qmap(Qtest)), 100); del ix
            ex = np.einsum("md,mkd->mk", Qtest, X[top.reshape(-1)].reshape(top.shape[0], 100, -1))
            rer = np.take_along_axis(top, np.argsort(-ex, 1), 1)
            r = dict(data=CFG["tag"], B=B, method=meth, seed=seed, mse=mse, mse_top=mse_top, pred=pred, ratio=mse / pred,
                     r10=recall_at(top, gt, 10), r100=recall_at(top, gt, 100), r10_rerank100=recall_at(rer, gt, 10),
                     nzero_dims=int((enc.bits == 0).sum()), maxbits=int(enc.bits.max()), sec=round(time.time() - t, 1))
            rows.append(r); print(json.dumps(r), flush=True)
            json.dump(rows, open(out, "w"), indent=1)
print("ALL_DONE", flush=True)
