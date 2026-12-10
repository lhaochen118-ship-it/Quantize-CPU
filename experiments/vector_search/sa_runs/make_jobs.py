"""Write the jobs of one wave (kaggle_ops/plan.py JSONL format). Estimates are single-thread minutes / peak GB; the cost
model replaces them with measured values (kaggle_ops/state/observed.jsonl) after the first sessions.
python experiments/vector_search/sa_runs/make_jobs.py w1 > jobs_w1.jsonl"""
import sys, json, itertools

M = "experiments.vector_search.sa_runs."
DS = {"t2i": "ds:nhatlong1103/yandex-t2i-1m-subset-gt", "dbp": "ds:nhatlong1103/dbpedia-openai1536-split-gt"}
REAL_METHODS = ["rand", "pca_recon", "pca_qaware", "joint_qaware", "iso_identity", "iso_whiten", "iso_geomean",
                "iso_geomean_ridge", "joint_bnd"]
SYN_METHODS = "rand,pca_qaware,joint_qaware,joint_bnd,iso_identity,iso_whiten,iso_geomean_ridge"
COST = {("core", "t2i"): (30, 6), ("core", "dbp"): (150, 20), ("btq", "t2i"): (90, 7), ("btq", "dbp"): (240, 11),
        ("rhom", "t2i"): (15, 6), ("rhom", "dbp"): (25, 15)}


def job(cmd, src, est, mem, par=0.8):
    return dict(cmd=M + cmd, sources=src, pin=None, key=cmd, est_min=est, mem_gb=mem, par_fraction=par, after=[])


def wave1():
    out = []
    for data in ("t2i", "dbp"):
        e, m = COST[("rhom", data)]; out.append(job(f"rhom --data {data}", DS[data], e, m))
        for B, seed, meth in itertools.product((1, 2, 3, 4), (0, 1), REAL_METHODS):
            e, m = COST[("core", data)]
            out.append(job(f"core_sweep --data {data} --B {B} --seed {seed} --method {meth}", DS[data], e, m))
        for base, kappa, seed in itertools.product(("iso_identity", "rand", "joint_qaware"), (1, 2), (0, 1)):
            e, m = COST[("btq", data)]; sub = " --nitems 300000" if data == "dbp" else ""
            out.append(job(f"btq --data {data} --base {base} --kappa {kappa} --seed {seed}{sub}", DS[data], e, m, 0.85))
    # synthetic sweeps: X1.7 (overlap / anisotropy), X1.8 (log-normal norms), X7.3 (low query rank), X7.1 (joint_bnd)
    for ov, aq, ln, rq in itertools.product((0.0, 0.3, 0.7, 1.0), (0.5, 1.5), (0.0, 0.5), (0, 8)):
        spec = f"synth:d=64,n=100000,ov={ov},aq={aq},ln={ln},rq={rq}"
        for B, seed in itertools.product((2, 3), (0, 1)):
            out.append(job(f"core_sweep --data {spec} --B {B} --seed {seed} --method {SYN_METHODS} --kappas 1,2 "
                           f"--nsub 100000", "", 6, 2.5))
    return out


if __name__ == "__main__":
    for j in {"w1": wave1}[sys.argv[1]]():
        print(json.dumps(j))
