import json, sys, shutil, os
sys.path.insert(0, "."); from experiments.vector_search.sa_runs import make_jobs as mj
SP = "/tmp/claude-0/s/186534442298/scratchpad"; st = f"{SP}/w1/orch/state_w1r.json"
shutil.copy(st, f"{SP}/d3/state_backup_before_d3w1.json")
sm = json.load(open("research_plan/results_data/r3smoke.json"))
def smoke_min(did, data):
    rows = sm.get(f"{did}|{data}_n50000|0") or []
    return sum(r.get("secs", 0) or 0 for r in rows) / 60
SCALE = {"t2i": 20, "dbp": 6, "msm": 20, "deep": 20, "hpq": 20}   # full n / 50k smoke
est = {}
for i in range(1, 21):
    did = f"W{i:02d}"
    for data in ("t2i", "dbp", "msm", "deep", "hpq"):
        base = smoke_min(did, "dbp" if data == "dbp" else "t2i") or (smoke_min(did, "t2i") * 2 if data == "dbp" else 0)
        est[(did, data)] = (round(min(600, max(15, 1.3 * base * SCALE[data] + 5)), 1), 14 if data == "dbp" else 10)
jobs = [dict(j, cmd=j["cmd"].replace("--seed 0", "--seed 1"), key=j["key"].replace("--seed 0", "--seed 1")) for j in mj.directions_wave3(est) if " --dir W" in j["key"]]
assert len(jobs) == 100, len(jobs)
s = json.load(open(st)); sid = max(x["sid"] for x in s["sessions"]) + 1
for j in jobs:
    s["sessions"].append(dict(sources=j["sources"], pin=None, lanes=1,
        jobs=[dict(cmd=j["cmd"], ipar=4, est_min=j["est_min"], key=j["key"], par_fraction=0.8)],
        est_min=j["est_min"] + 3, account=None, acc=None, sid=sid, status="planned", attempts=0, note="d3w1")); sid += 1
json.dump(s, open(st + ".tmp", "w")); os.replace(st + ".tmp", st)
print(len(jobs), "W seed-1 jobs inserted, sids up to", sid - 1, "total est", round(sum(j["est_min"] for j in jobs)), "max", max(j["est_min"] for j in jobs))
