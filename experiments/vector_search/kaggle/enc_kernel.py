# Encode a shard of BeIR/msmarco with intfloat/e5-small-v2 (mean pooling + L2 norm), CPU only.
import os, sys, time, subprocess, numpy as np, torch
SHARD = int(os.environ.get("SHARD", "__SHARD__")); KIND = "__KIND__"   # KIND in {corpus, queries}
N_PER = 200_000
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.40", "pyarrow"], check=False)
import pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(os.cpu_count())
url = ("https://huggingface.co/datasets/BeIR/msmarco/resolve/main/corpus/corpus-00000-of-00001.parquet" if KIND == "corpus"
       else "https://huggingface.co/datasets/BeIR/msmarco/resolve/main/queries/queries-00000-of-00001.parquet")
subprocess.run(["curl", "-sL", "--retry", "5", "-o", "/tmp/d.parquet", url], check=True)
T = pq.read_table("/tmp/d.parquet", columns=["_id", "text"])
if KIND == "corpus":
    T = T.slice(SHARD * N_PER, N_PER); prefix = "passage: "; maxlen = 192
else:
    prefix = "query: "; maxlen = 64
ids = T.column("_id").to_pylist(); texts = [prefix + s for s in T.column("text").to_pylist()]
m = "intfloat/e5-small-v2"; tok = AutoTokenizer.from_pretrained(m); mod = AutoModel.from_pretrained(m).eval()
order = np.argsort([len(s) for s in texts])          # length bucketing: far less padding
out = np.empty((len(texts), 384), dtype=np.float32); bs = 256; t0 = time.time()
with torch.inference_mode():
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
        h = mod(**b).last_hidden_state
        msk = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        e = (h * msk).sum(1) / msk.sum(1)
        out[idx] = torch.nn.functional.normalize(e, dim=-1).numpy()
        if (i // bs) % 100 == 0: print(i, round(time.time() - t0), flush=True)
np.save(f"/kaggle/working/msm_{KIND}_{SHARD}.npy", out)
with open(f"/kaggle/working/msm_{KIND}_{SHARD}_ids.txt", "w") as f: f.write("\n".join(ids))
print("done", out.shape, round(time.time() - t0), flush=True)
