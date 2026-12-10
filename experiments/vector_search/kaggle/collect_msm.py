import numpy as np, sys, os, faiss, time
faiss.omp_set_num_threads(4)
src = "/home/user/kk/msm_out"; dst = "/home/user/kup/msm"
C = np.concatenate([np.load(f"{src}/msm_corpus_{s}.npy") for s in range(5)])
ids = sum([open(f"{src}/msm_corpus_{s}_ids.txt").read().split("\n") for s in range(5)], [])
Qa = np.load(f"{src}/msm_queries_0.npy"); qids = open(f"{src}/msm_queries_0_ids.txt").read().split("\n")
assert C.shape == (1_000_000, 384) and len(ids) == 1_000_000 and len(qids) == Qa.shape[0]
assert np.isfinite(C).all() and np.isfinite(Qa).all() and np.allclose(np.linalg.norm(C[:1000], axis=1), 1, atol=1e-4)
perm = np.random.default_rng(2026).permutation(Qa.shape[0])
te, le = perm[:10_000], perm[10_000:110_000]
def wr(fn, M):
    with open(fn, "wb") as f: np.array(M.shape, dtype=np.int32).tofile(f); np.ascontiguousarray(M, dtype=np.float32).tofile(f)
wr(f"{dst}/base.1M.fbin", C); wr(f"{dst}/query.test.10K.fbin", Qa[te]); wr(f"{dst}/query.learn.100K.fbin", Qa[le])
open(f"{dst}/base_ids.txt", "w").write("\n".join(ids))
open(f"{dst}/query_test_ids.txt", "w").write("\n".join(qids[i] for i in te))
open(f"{dst}/query_learn_ids.txt", "w").write("\n".join(qids[i] for i in le))
t = time.time(); ix = faiss.IndexFlatIP(384); ix.add(C); _, I = ix.search(np.ascontiguousarray(Qa[te]), 100)
np.save(f"{dst}/gt.ip.top100.query10K.npy", I.astype(np.int32)); print("gt", time.time() - t)
# how OOD are queries? compare mean directions / spectra
mq, mx = Qa.mean(0), C.mean(0)
print("cos(mean_q, mean_x)", float(mq @ mx / np.linalg.norm(mq) / np.linalg.norm(mx)))
