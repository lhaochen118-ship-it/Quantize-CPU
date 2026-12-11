"""Datasets for the selection-aware runs. Same code locally and on Kaggle (kaggle_ops/cpu_runner mounts every source
as $KAGGLE_OPS_DATA/<slug>). Splits (research_plan §53): Q_cal = learn[:90k] (moments, propensities),
Q_val = learn[90k:91k] (selection of kappa / plans, exact GT computed here), Q_test = test[:ntest] (reporting)."""
import os, sys, glob, json, time, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); VS = os.path.dirname(HERE)
sys.path.insert(0, VS)
from qvs.core import read_fbin, random_orthogonal  # noqa: E402

DATA = os.environ.get("KAGGLE_OPS_DATA", os.environ.get("SA_DATA", "/kaggle/working/data"))
SETS = {
    "t2i": dict(slug="yandex-t2i-1m-subset-gt", base="base.1M.fbin", learn="query.learn.100K.fbin",
                test="query.public.100K.fbin", gt="gt.ip.top100.query10K.npy"),
    "dbp": dict(slug="dbpedia-openai1536-split-gt", base="base.890K.fbin", learn="query.learn.100K.fbin",
                test="query.test.10K.fbin", gt="gt.ip.top100.query10K.npy"),
    "msm": dict(slug="msmarco-e5small-1m", base="base.1M.fbin", learn="query.learn.100K.fbin",
                test="query.test.10K.fbin", gt="gt.ip.top100.query10K.npy"),   # kaggle/assemble_msm.py (exact IP)
    "deep": dict(slug="deep1m-ip-gt", base="base.1M.fbin", learn="query.learn.100K.fbin",
                 test="query.test.10K.fbin", gt="gt.ip.top100.query10K.npy"),  # kaggle/assemble_deep.py (learn = base distribution)
    "hpq": dict(slug="hotpotqa-bge-1m", base="base.1M.fbin", learn="query.learn.fbin", test="query.test.fbin", gt="gt.ip.top100.npy"),  # kaggle/assemble_beir.py (BeIR HotpotQA, bge-small)
}
NCAL, NVAL = 90_000, 1_000


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _find(slug, name):
    for root in (os.path.join(DATA, slug), DATA, "/kaggle/input"):
        h = glob.glob(os.path.join(root, "**", name), recursive=True)
        if h: return h[0]
    raise FileNotFoundError(f"{slug}/{name} under {DATA}")


def synth(spec, seed=0):
    """spec 'synth:d=64,n=100000,aq=1.5,ov=0.3,ln=0.25,rq=0,unit=0' (rq = effective query rank, 0 = full)."""
    p = dict(d=64, n=100_000, ax=1.0, aq=1.5, ov=0.3, ln=0.25, rq=0, unit=0, mtest=2000)
    for kv in spec.split(":", 1)[1].split(","):
        if kv: k, v = kv.split("="); p[k] = float(v)
    d, n = int(p["d"]), int(p["n"]); rng = np.random.default_rng(int(seed) + 1000)
    Ux = random_orthogonal(d, rng); Uq = random_orthogonal(d, rng)
    Qb, _ = np.linalg.qr((p["ov"] * Ux + (1 - p["ov"]) * Uq).T); Uq = Qb.T
    lx = np.arange(1, d + 1.0) ** (-p["ax"]); lq = np.arange(1, d + 1.0) ** (-p["aq"])
    if p["rq"] > 0: lq[int(p["rq"]):] *= 1e-3
    X = (rng.standard_normal((n, d)) * np.sqrt(lx)) @ Ux
    X *= np.exp(p["ln"] * rng.standard_normal((n, 1)))
    X += 0.3 * np.sqrt(lx.sum() / d) * rng.standard_normal(d)
    if p["unit"]:
        X -= X.mean(0); X /= np.linalg.norm(X, axis=1, keepdims=True)
    qm = 0.5 * np.sqrt(lq.sum() / d) * rng.standard_normal(d) @ Uq     # non-zero query mean
    Q = lambda m: (rng.standard_normal((m, d)) * np.sqrt(lq)) @ Uq + qm
    return X.astype(np.float32), Q(NCAL + NVAL).astype(np.float32), Q(int(p["mtest"])).astype(np.float32), None


def load(name, ntest=2000, seed=0, nitems=0):
    """Returns X (n,d) float32 in RAM, Qcal, Qval, Qtest, gt_test (top-100 or None), subset index (or None)."""
    t = time.time()
    if name.startswith("synth"):
        X, L, T, gt = synth(name, seed)
    else:
        c = SETS[name]
        X = np.ascontiguousarray(read_fbin(_find(c["slug"], c["base"])))
        L = np.ascontiguousarray(read_fbin(_find(c["slug"], c["learn"]), NCAL + NVAL))
        T = np.ascontiguousarray(read_fbin(_find(c["slug"], c["test"]), ntest))
        gt = np.load(_find(c["slug"], c["gt"]))[:ntest] if c["gt"] else None
    sub = None
    if nitems and nitems < X.shape[0]:
        sub = np.sort(np.random.default_rng(12345).choice(X.shape[0], nitems, replace=False))
        X = np.ascontiguousarray(X[sub]); gt = None
    log("data", name, X.shape, L.shape, T.shape, None if gt is None else gt.shape, f"{time.time() - t:.0f}s")
    return X, L[:NCAL], L[NCAL:NCAL + NVAL], T[:ntest], gt, sub


def out_dir():
    d = os.environ.get("JOB_OUT", os.path.join(os.getcwd(), "sa_out")); os.makedirs(d, exist_ok=True); return d


def dump(path, rows):
    tmp = path + ".tmp"; json.dump(rows, open(tmp, "w")); os.replace(tmp, path)


def clip_table():
    """qvs.core.gaussian_clip_table(8) with its default seed, cached in clip_table.json (saves ~35 s per job)."""
    c = json.load(open(os.path.join(HERE, "clip_table.json")))
    return np.asarray(c["alphas"]), np.asarray(c["deltas"])
