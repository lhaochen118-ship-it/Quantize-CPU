"""Append seed-N copies of a round-3 family to the orchestrator state (stop the orchestrator first, rule G3)."""
import argparse, json, os, shutil, sys
sys.path.insert(0, ".")
from experiments.vector_search.sa_runs import make_jobs as mj

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--state", required=True)
ap.add_argument("--fam", required=True, help="one letter, e.g. Y")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--smoke", default="research_plan/results_data/r3smoke.json")
a = ap.parse_args()
shutil.copy(a.state, f"{a.state}.bak_{a.fam}{a.seed}")
sm = json.load(open(a.smoke))
def smoke_min(did, data):
    return sum(r.get("secs", 0) or 0 for r in sm.get(f"{did}|{data}_n50000|0") or []) / 60
SCALE = {"t2i": 20, "dbp": 6, "msm": 20, "deep": 20, "hpq": 20}
est = {}
for i in range(1, 21):
    did = f"{a.fam}{i:02d}"
    for data in SCALE:
        base = smoke_min(did, "dbp" if data == "dbp" else "t2i") or (smoke_min(did, "t2i") * 2 if data == "dbp" else 0)
        est[(did, data)] = (round(min(600, max(15, 1.3 * base * SCALE[data] + 5)), 1), 14 if data == "dbp" else 10)
jobs = [dict(j, cmd=j["cmd"].replace("--seed 0", f"--seed {a.seed}"), key=j["key"].replace("--seed 0", f"--seed {a.seed}"))
        for j in mj.directions_wave3(est) if f" --dir {a.fam}" in j["key"]]
assert len(jobs) == 100, len(jobs)
s = json.load(open(a.state))
have = {jb["key"] for x in s["sessions"] for jb in x.get("jobs", [])}
jobs = [j for j in jobs if j["key"] not in have]
sid = max(x["sid"] for x in s["sessions"]) + 1
for j in jobs:
    s["sessions"].append(dict(sources=j["sources"], pin=None, lanes=1,
        jobs=[dict(cmd=j["cmd"], ipar=4, est_min=j["est_min"], key=j["key"], par_fraction=0.8)],
        est_min=j["est_min"] + 3, account=None, acc=None, sid=sid, status="planned", attempts=0,
        note=f"d3{a.fam.lower()}{a.seed}")); sid += 1
json.dump(s, open(a.state + ".tmp", "w")); os.replace(a.state + ".tmp", a.state)
print(len(jobs), f"{a.fam} seed-{a.seed} jobs inserted")
