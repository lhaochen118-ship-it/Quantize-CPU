"""Append round-4 smoke sessions (one direction per session, 50k items, deep + dbp) for the given families.
Stop the orchestrator first (rule G3)."""
import argparse, json, os, shutil, sys
sys.path.insert(0, ".")
from experiments.vector_search.sa_runs import make_jobs as mj

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--state", required=True); ap.add_argument("--fams", nargs="+", required=True)
a = ap.parse_args()
shutil.copy(a.state, a.state + ".bak_smoke4_" + "".join(a.fams))
s = json.load(open(a.state)); have = {jb["key"] for x in s["sessions"] for jb in x.get("jobs", [])}
jobs = [j for j in mj.directions_smoke4(tuple(a.fams)) if j["key"] not in have]
sid = max(x["sid"] for x in s["sessions"]) + 1
for j in jobs:
    est = 15.0 if " deep " in j["key"] + " " or "--data deep" in j["key"] else 25.0
    s["sessions"].append(dict(sources=j["sources"], pin=None, lanes=1,
        jobs=[dict(cmd=j["cmd"], ipar=4, est_min=est, key=j["key"], par_fraction=0.8)],
        est_min=est + 3, account=None, acc=None, sid=sid, status="planned", attempts=0, note="d4smoke")); sid += 1
json.dump(s, open(a.state + ".tmp", "w")); os.replace(a.state + ".tmp", a.state)
print(len(jobs), "smoke jobs inserted for", a.fams)
