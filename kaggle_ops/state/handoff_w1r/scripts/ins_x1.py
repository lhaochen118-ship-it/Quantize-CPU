import json, sys, shutil, os
sys.path.insert(0, "."); from experiments.vector_search.sa_runs import make_jobs as mj
SP = "/tmp/claude-0/s/186534442298/scratchpad"; st = f"{SP}/w1/orch/state_w1r.json"
shutil.copy(st, f"{SP}/d3/state_backup_before_d3x1.json")
# X helper's count-based estimates (single-thread minutes) for t2i/dbp/msm/deep; hpq ~ msm
E = {"X01":(49,117,80,52),"X02":(13,30,21,13),"X03":(29,68,47,30),"X04":(9,26,16,10),"X05":(26,51,41,29),"X06":(17,40,27,17),
     "X07":(11,30,19,11),"X08":(21,43,33,23),"X09":(10,25,17,11),"X10":(10,25,17,11),"X11":(30,96,54,30),"X12":(10,25,17,11),
     "X13":(12,29,20,13),"X14":(20,45,32,21),"X15":(19,69,36,18),"X16":(5,11,7,5),"X17":(16,38,26,17),"X18":(7,16,11,7),
     "X19":(7,16,11,7),"X20":(21,56,35,22)}
est = {}
for did, (a, b, c, d) in E.items():
    for data, m, g in (("t2i", a, 8), ("dbp", b, 14), ("msm", c, 10), ("deep", d, 6), ("hpq", c, 10)):
        est[(did, data)] = (round(1.3 * m + 5, 1), g)
jobs = [dict(j, cmd=j["cmd"].replace("--seed 0", "--seed 1"), key=j["key"].replace("--seed 0", "--seed 1")) for j in mj.directions_wave3(est) if " --dir X" in j["key"]]
assert all("--seed 1" in j["cmd"] for j in jobs)
s = json.load(open(st)); sid = max(x["sid"] for x in s["sessions"]) + 1
for j in jobs:
    s["sessions"].append(dict(sources=j["sources"], pin=None, lanes=1,
        jobs=[dict(cmd=j["cmd"], ipar=4, est_min=j["est_min"], key=j["key"], par_fraction=0.8)],
        est_min=j["est_min"] + 3, account=None, acc=None, sid=sid, status="planned", attempts=0, note="d3x1")); sid += 1
json.dump(s, open(st + ".tmp", "w")); os.replace(st + ".tmp", st)
print(len(jobs), "X seed-1 jobs inserted, sids up to", sid - 1, "total est", round(sum(j["est_min"] for j in jobs)))
