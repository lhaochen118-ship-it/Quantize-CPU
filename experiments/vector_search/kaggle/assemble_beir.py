"""usage: python assemble_beir.py <ds> <shard_dir> <queries.npy> <dataset_dir> [--nshards 5]
Assemble BeIR corpus shards (encode_beir.py outputs <ds>_corpus_<i>.npy + _ids.txt, found anywhere under shard_dir) and the
encoded query set into the common layout: base.1M.fbin, query.learn.fbin (91,000 queries: 90k calibration + 1k validation),
query.test.fbin (the remaining queries), exact inner-product top-100 GT for the test queries. Query split: permutation seed 2026."""
import numpy as np, sys, os, glob, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qvs.sa import topk

ds, shard_dir, qpath, dst = sys.argv[1:5]
ns = int(sys.argv[sys.argv.index("--nshards") + 1]) if "--nshards" in sys.argv else 5
os.makedirs(dst, exist_ok=True)
find = lambda name: sorted(glob.glob(os.path.join(shard_dir, "**", name), recursive=True))[0]
C = np.concatenate([np.load(find(f"{ds}_corpus_{i}.npy")) for i in range(ns)])
ids = sum([open(find(f"{ds}_corpus_{i}_ids.txt")).read().split("\n") for i in range(ns)], [])
Qa = np.load(qpath); qids = open(qpath.replace(".npy", "_ids.txt")).read().split("\n")
print("corpus", C.shape, len(ids), "queries", Qa.shape, len(qids), flush=True)
assert len(ids) == len(C) and len(qids) == len(Qa) and len(set(ids)) == len(ids), "ids mismatch / duplicates"
assert np.isfinite(C).all() and np.isfinite(Qa).all() and np.allclose(np.linalg.norm(C[:1000], axis=1), 1, atol=1e-4)
perm = np.random.default_rng(2026).permutation(len(Qa)); le, te = perm[:91_000], perm[91_000:]


def wr(fn, M):
    with open(fn, "wb") as f: np.array(M.shape, dtype=np.int32).tofile(f); np.ascontiguousarray(M, dtype=np.float32).tofile(f)


wr(f"{dst}/base.1M.fbin", C); wr(f"{dst}/query.learn.fbin", Qa[le]); wr(f"{dst}/query.test.fbin", Qa[te])
open(f"{dst}/base_ids.txt", "w").write("\n".join(ids))
open(f"{dst}/query_learn_ids.txt", "w").write("\n".join(qids[i] for i in le)); open(f"{dst}/query_test_ids.txt", "w").write("\n".join(qids[i] for i in te))
t = time.time(); I, V = topk(np.ascontiguousarray(Qa[te], np.float32), np.ascontiguousarray(C, np.float32), 100)
np.save(f"{dst}/gt.ip.top100.npy", I.astype(np.int32)); print("gt", round(time.time() - t), "s", flush=True)
mq, mx = Qa.mean(0), C.mean(0); print("cos(mean_q, mean_x)", float(mq @ mx / np.linalg.norm(mq) / np.linalg.norm(mx)))
open(f"{dst}/README.md", "w").write(f"""# BeIR/{ds}: first {len(C):,} corpus passages + all {len(Qa):,} queries, bge-small-en-v1.5 (384-d, L2-normalised)
- base.1M.fbin: corpus rows 0..{len(C) - 1} (title + ". " + text), CLS pooling; base_ids.txt
- query.learn.fbin: {len(le):,} queries (query instruction prefix), query.test.fbin: {len(te):,} queries (permutation seed 2026)
- gt.ip.top100.npy: exact top-100 by inner product for the test queries (int32)
Encoder job: experiments/vector_search/kaggle/encode_beir.py; assembly: assemble_beir.py. fbin = int32 n, int32 d, float32 data.
""")
