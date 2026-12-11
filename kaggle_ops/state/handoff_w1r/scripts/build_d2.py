"""Full round-2 jobs with estimates from the Kaggle smoke (50k items). Rules fitted on round 1 (t2i full vs 50k smoke:
wall <= max(10+6s, 0.5+20(s-0.3)), peak <= 2.8*g+2.6+4.7) plus 20% margin; dbp = 6x items; msm ~ 2x t2i."""
import json, sys
sys.path.insert(0, "."); from experiments.vector_search.sa_runs import make_jobs as mj
SP = "/tmp/claude-0/s/186534442298/scratchpad"
m = {tuple(k.split("|")): v for k, v in json.load(open(f"{SP}/d2/smoke2_meas.json")).items()}
est = {}
for did in mj.direction_ids(2):
    s, g = m.get((did, "t2i"), (3.0, 3.0))[:2]
    t = 1.2 * max(10 + 6 * s, 0.5 + 20 * (s - 0.3)); tm = min(28, max(6, 1.5 * g + 5))
    est[(did, "t2i")] = (round(t, 1), round(tm, 1))
    if (did, "dbp") in m:
        s2, g2 = m[(did, "dbp")][:2]; est[(did, "dbp")] = (round(1.2 * (6 * s2 + 10), 1), round(min(28, max(8, 1.6 * g2 + 6)), 1))
    else:
        est[(did, "dbp")] = (round(3 * t, 1), 18.0)
    est[(did, "msm")] = (round(2 * t, 1), round(min(28, max(8, 2 * g + 6)), 1))
jobs = mj.directions_wave2(est)
with open(f"{SP}/d2/jobs_d2.jsonl", "w") as f:
    for j in jobs: f.write(json.dumps(j) + "\n")
tot = sum(j["est_min"] for j in jobs); print(len(jobs), "jobs, est total", round(tot), "min; max", max(j["est_min"] for j in jobs),
      "max mem", max(j["mem_gb"] for j in jobs))
for d in ("t2i", "dbp", "msm"): print(d, round(sum(v[0] for k, v in est.items() if k[1] == d)))
