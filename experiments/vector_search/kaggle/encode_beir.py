"""Encode a BeIR corpus shard or the query set with a small sentence encoder, CPU only (orchestrator job; needs a
session with internet=True). Output: $JOB_OUT/<ds>_<kind>_<shard>.npy (float32, L2-normalised) + _ids.txt.
usage: python -m experiments.vector_search.kaggle.encode_beir --ds hotpotqa --kind corpus --shard 0 [--nper 200000]
       [--model bge-small]
Models: bge-small = BAAI/bge-small-en-v1.5 (CLS pooling, query instruction), e5-small = intfloat/e5-small-v2 (mean pooling,
"query: " / "passage: ")."""
import os, sys, time, argparse, subprocess
import numpy as np

MODELS = {"bge-small": dict(name="BAAI/bge-small-en-v1.5", pool="cls", q="Represent this sentence for searching relevant passages: ", p=""),
          "e5-small": dict(name="intfloat/e5-small-v2", pool="mean", q="query: ", p="passage: ")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True); ap.add_argument("--kind", choices=("corpus", "queries"), required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nper", type=int, default=200_000)
    ap.add_argument("--model", default="bge-small"); ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args(); M = MODELS[a.model]; out_dir = os.environ.get("JOB_OUT", "."); os.makedirs(out_dir, exist_ok=True)
    try:
        import torch, pyarrow.parquet as pq
        from transformers import AutoTokenizer, AutoModel
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.40", "pyarrow"], check=False)
        import torch, pyarrow.parquet as pq
        from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(os.cpu_count())
    url = f"https://huggingface.co/datasets/BeIR/{a.ds}/resolve/main/{a.kind}/{a.kind}-00000-of-00001.parquet"
    tmp = f"/tmp/{a.ds}_{a.kind}.parquet"
    subprocess.run(["curl", "-sL", "--retry", "5", "-o", tmp, url], check=True)
    T = pq.read_table(tmp, columns=["_id", "title", "text"] if a.kind == "corpus" else ["_id", "text"])
    if a.kind == "corpus":
        T = T.slice(a.shard * a.nper, a.nper); maxlen = 192
        texts = [M["p"] + (t + ". " + s if t else s) for t, s in zip(T.column("title").to_pylist(), T.column("text").to_pylist())]
    else:
        maxlen = 64; texts = [M["q"] + s for s in T.column("text").to_pylist()]
    ids = T.column("_id").to_pylist(); print(a.ds, a.kind, a.shard, len(texts), "texts", flush=True)
    tok = AutoTokenizer.from_pretrained(M["name"]); mod = AutoModel.from_pretrained(M["name"]).eval()
    order = np.argsort([len(s) for s in texts])          # length bucketing: far less padding
    dim = mod.config.hidden_size; out = np.empty((len(texts), dim), dtype=np.float32); t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), a.bs):
            idx = order[i:i + a.bs]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
            h = mod(**b).last_hidden_state
            if M["pool"] == "cls":
                e = h[:, 0]
            else:
                msk = b["attention_mask"].unsqueeze(-1).to(h.dtype); e = (h * msk).sum(1) / msk.sum(1)
            out[idx] = torch.nn.functional.normalize(e, dim=-1).numpy()
            if (i // a.bs) % 100 == 0: print(i, round(time.time() - t0), flush=True)
    assert np.isfinite(out).all()
    stem = os.path.join(out_dir, f"{a.ds}_{a.kind}_{a.shard}")
    np.save(stem + ".npy", out); open(stem + "_ids.txt", "w").write("\n".join(ids))
    print("done", out.shape, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
