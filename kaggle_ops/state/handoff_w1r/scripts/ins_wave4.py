"""Append round-4 full-wave sessions (5 datasets, given seeds) for the given families, with cost estimates from the
Kaggle smoke wall times (observed.jsonl, 50k items of deep / dbp). Stop the orchestrator first (rule G3)."""
import argparse, json, os, shutil, sys
sys.path.insert(0, ".")
from experiments.vector_search.sa_runs import make_jobs as mj

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--state", required=True); ap.add_argument("--observed", required=True)
ap.add_argument("--fams", nargs="+", required=True); ap.add_argument("--seeds", nargs="+", type=int, default=[0])
a = ap.parse_args()
wall = {}
for ln in open(a.observed):
    o = json.loads(ln); k = o.get("key", "")
    if "--nitems 50000" in k and " --dir A" in k and o.get("rc") == 0:
        did = k.split("--dir ")[1].split()[0]; data = k.split("--data ")[1].split()[0]; wall[(did, data)] = o["wall_min"]
SCALE = {"deep": ("deep", 20), "t2i": ("deep", 30), "msm": ("deep", 40), "hpq": ("deep", 40), "dbp": ("dbp", 6)}
shutil.copy(a.state, a.state + ".bak_wave4_" + "".join(a.fams))
s = json.load(open(a.state)); have = {jb["key"] for x in s["sessions"] for jb in x.get("jobs", [])}
sid = max(x["sid"] for x in s["sessions"]) + 1; n = 0; miss = []
for seed in a.seeds:
    for did in mj.direction_ids(4):
        if did.rstrip("0123456789") not in a.fams: continue
        for data in mj.R3_DATA:
            src, f = SCALE[data]; w = wall.get((did, src))
            if w is None: miss.append((did, src)); w = 20.0
            est = round(min(540, max(15, 1.3 * w * f + 5)), 1)
            sub = " --nitems 300000" if data == "dbp" else ""
            key = f"directions --data {data} --dir {did} --seed {seed}{sub}"
            if key in have: continue
            s["sessions"].append(dict(sources=mj.DS[data], pin=None, lanes=1,
                jobs=[dict(cmd=mj.M + key, ipar=4, est_min=est, key=key, par_fraction=0.8)],
                est_min=est + 3, account=None, acc=None, sid=sid, status="planned", attempts=0, note=f"d4{did[:2].lower()}{seed}"))
            sid += 1; n += 1
json.dump(s, open(a.state + ".tmp", "w")); os.replace(a.state + ".tmp", a.state)
print(n, "jobs inserted;", len(set(miss)), "without smoke timing (est 20 min base):", sorted(set(miss))[:12])
