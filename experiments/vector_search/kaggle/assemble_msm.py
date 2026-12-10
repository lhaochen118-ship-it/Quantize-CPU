"""usage: python assemble_msm.py <pulled_kernel_outputs_dir> <dataset_dir>
Assemble MSMARCO (e5-small, 384-d) shards into fbin files + exact inner-product GT (same layout as T2I / DBpedia)."""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qvs.sa import topk
src, dst = sys.argv[1], sys.argv[2]      # src: folder holding the pulled kernel outputs; dst: dataset folder
os.makedirs(dst, exist_ok=True)
sh = {0: "qvs-msm-enc-corpus-0b", 1: "qvs-msm-enc-corpus-1", 2: "qvs-msm-enc-corpus-2", 3: "qvs-msm-enc-corpus-3", 4: "qvs-msm-enc-corpus-4"}
C = np.concatenate([np.load(f"{src}/{sh[s]}/msm_corpus_{s}.npy") for s in range(5)])
ids = sum([open(f"{src}/{sh[s]}/msm_corpus_{s}_ids.txt").read().split("\n") for s in range(5)], [])
Qa = np.load(f"{src}/qvs-msm-enc-queries-0/msm_queries_0.npy"); qids = open(f"{src}/qvs-msm-enc-queries-0/msm_queries_0_ids.txt").read().split("\n")
print("corpus", C.shape, len(ids), "queries", Qa.shape, len(qids), flush=True)
assert C.shape == (1_000_000, 384) and len(ids) == 1_000_000 and len(qids) == Qa.shape[0] and Qa.shape[0] >= 110_000
assert np.isfinite(C).all() and np.isfinite(Qa).all() and np.allclose(np.linalg.norm(C[:1000], axis=1), 1, atol=1e-4)
assert len(set(ids)) == len(ids), "duplicate corpus ids across shards"
perm = np.random.default_rng(2026).permutation(Qa.shape[0]); te, le = perm[:10_000], perm[10_000:110_000]
def wr(fn, M):
    with open(fn, "wb") as f: np.array(M.shape, dtype=np.int32).tofile(f); np.ascontiguousarray(M, dtype=np.float32).tofile(f)
wr(f"{dst}/base.1M.fbin", C); wr(f"{dst}/query.test.10K.fbin", Qa[te]); wr(f"{dst}/query.learn.100K.fbin", Qa[le])
open(f"{dst}/base_ids.txt", "w").write("\n".join(ids))
open(f"{dst}/query_test_ids.txt", "w").write("\n".join(qids[i] for i in te)); open(f"{dst}/query_learn_ids.txt", "w").write("\n".join(qids[i] for i in le))
t = time.time(); I, V = topk(np.ascontiguousarray(Qa[te], np.float32), np.ascontiguousarray(C, np.float32), 100)
np.save(f"{dst}/gt.ip.top100.query10K.npy", I.astype(np.int32)); print("gt", round(time.time() - t), "s", flush=True)
mq, mx = Qa.mean(0), C.mean(0); print("cos(mean_q, mean_x)", float(mq @ mx / np.linalg.norm(mq) / np.linalg.norm(mx)))
open(f"{dst}/README.md", "w").write("""# MSMARCO passages, e5-small-v2 embeddings (384-d), 1M passages + queries

- base.1M.fbin: 1,000,000 passage embeddings (unit norm), ids in base_ids.txt (5 encoding shards concatenated in order).
- query.learn.100K.fbin / query.test.10K.fbin: disjoint random split (numpy default_rng(2026) permutation) of the encoded queries.
- gt.ip.top100.query10K.npy: exact inner-product top-100 of every test query over the 1M base (int32).
- fbin layout: int32 n, int32 d, then n*d float32 (big-ann-benchmarks format).
Built by the Quantize-CPU project for selection-aware quantization experiments.
""")
print("DONE")
