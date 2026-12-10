"""usage: python assemble_deep.py <raw_dir> <dataset_dir>
Deep-1M (96-d image descriptors, Yandex DEEP1B): first 1M base vectors, first 100K learn vectors (learn set = same
distribution as the base, used as the calibration "query log"), 10K public queries; exact inner-product top-100 GT.
raw_dir holds base_1M.raw / learn_100K.raw (headerless float32 ranges of base.1B.fbin / learn.350M.fbin) and
query.public.10K.fbin, downloaded with HTTP range requests from storage.yandexcloud.net/yandex-research/ann-datasets/DEEP."""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qvs.sa import topk
src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
X = np.fromfile(f"{src}/base_1M.raw", np.float32).reshape(-1, 96); L = np.fromfile(f"{src}/learn_100K.raw", np.float32).reshape(-1, 96)
h = np.fromfile(f"{src}/query.public.10K.fbin", np.int32, 2); Q = np.fromfile(f"{src}/query.public.10K.fbin", np.float32, offset=8).reshape(h)
assert X.shape == (1_000_000, 96) and L.shape == (100_000, 96) and Q.shape == (10_000, 96)
assert np.isfinite(X).all() and np.isfinite(L).all() and np.isfinite(Q).all()
print("norms base/learn/query", [float(np.linalg.norm(M[:1000], axis=1).mean()) for M in (X, L, Q)], flush=True)
def wr(fn, M):
    with open(fn, "wb") as f: np.array(M.shape, dtype=np.int32).tofile(f); np.ascontiguousarray(M, dtype=np.float32).tofile(f)
wr(f"{dst}/base.1M.fbin", X); wr(f"{dst}/query.learn.100K.fbin", L); wr(f"{dst}/query.test.10K.fbin", Q)
t = time.time(); I, V = topk(np.ascontiguousarray(Q), np.ascontiguousarray(X), 100)
np.save(f"{dst}/gt.ip.top100.query10K.npy", I.astype(np.int32)); print("gt", round(time.time() - t), "s", flush=True)
mq, mx = Q.mean(0), X.mean(0); print("cos(mean_q, mean_x)", float(mq @ mx / np.linalg.norm(mq) / np.linalg.norm(mx)))
open(f"{dst}/README.md", "w").write("""# Deep-1M (Yandex DEEP1B subset), 96-d, + exact inner-product GT
- base.1M.fbin: first 1,000,000 vectors of DEEP base.1B.fbin
- query.learn.100K.fbin: first 100,000 vectors of learn.350M.fbin (same distribution as the base; used as calibration log)
- query.test.10K.fbin: query.public.10K.fbin
- gt.ip.top100.query10K.npy: exact top-100 by inner product for the 10K test queries (int32)
Source: https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/ (big-ann-benchmarks). fbin = int32 n, int32 d, float32 data.
""")
