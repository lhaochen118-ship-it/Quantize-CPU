import json, sys, shutil, collections
sys.path.insert(0, "."); from experiments.vector_search.sa_runs import make_jobs as mj
SP = "/tmp/claude-0/s/186534442298/scratchpad"; st = f"{SP}/w1/orch/state_w1r.json"
shutil.copy(st, f"{SP}/d3/state_backup_before_d3smoke.json")
s = json.load(open(st)); sid = max(x["sid"] for x in s["sessions"]) + 1
jobs = mj.directions_smoke3()
groups = collections.defaultdict(list)
for j in jobs:
    did = j["key"].split("--dir ")[1].split()[0]; data = j["key"].split("--data ")[1].split()[0]
    groups[(did[0], data, (int(did[1:]) - 1) // 5)].append(j)
n = 0
for (fam, data, g), js in sorted(groups.items(), key=lambda kv: (kv[0][1] != "dbp", kv[0])):
    est = 6.0 * len(js) if data == "t2i" else 12.0 * len(js)
    s["sessions"].append(dict(sources=js[0]["sources"], pin=None, lanes=1,
        jobs=[dict(cmd=j["cmd"], ipar=4, est_min=est / len(js), key=j["key"], par_fraction=0.8) for j in js],
        est_min=est + 3, account=None, acc=None, sid=sid, status="planned", attempts=0, note="d3smoke"))
    sid += 1; n += 1
json.dump(s, open(st + ".tmp", "w")); import os; os.replace(st + ".tmp", st)
print(len(jobs), "jobs in", n, "sessions; sids up to", sid - 1)
