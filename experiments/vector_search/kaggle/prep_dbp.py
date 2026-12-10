import sys, os, numpy as np, pyarrow.parquet as pq, subprocess
base = "https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M/resolve/main/data/"
col = "text-embedding-3-large-1536-embedding"
out = open("all.f32", "wb"); n = 0
for i in range(26):
    fn = f"p{i}.parquet"
    if not os.path.exists(fn):
        subprocess.run(["curl", "-sL", "--retry", "4", "-o", fn, f"{base}train-{i:05d}-of-00026.parquet"], check=True)
    t = pq.read_table(fn, columns=[col])
    arr = t.column(col).combine_chunks()
    E = np.asarray(arr.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(-1, 1536)
    assert E.shape[0] == t.num_rows and np.isfinite(E).all()
    E.tofile(out); n += E.shape[0]; os.remove(fn); print(i, n, flush=True)
out.close(); print("rows", n)
