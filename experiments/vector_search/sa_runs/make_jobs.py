"""Write the jobs of one wave (kaggle_ops/plan.py JSONL format). Estimates are single-thread minutes / peak GB; the cost
model replaces them with measured values (kaggle_ops/state/observed.jsonl) after the first sessions.
python experiments/vector_search/sa_runs/make_jobs.py w1 > jobs_w1.jsonl"""
import sys, json, itertools

M = "experiments.vector_search.sa_runs."
DS = {"t2i": "ds:nhatlong1103/yandex-t2i-1m-subset-gt", "dbp": "ds:nhatlong1103/dbpedia-openai1536-split-gt",
      "msm": "ds:nhatlong1103/msmarco-e5small-1m", "deep": "ds:nhatlong1103/deep1m-ip-gt",
      "hpq": "ds:nhatlong1103/hotpotqa-bge-1m"}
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


SYNTH_ONLY = {"G04", "G05", "G06"}          # build their own synthetic problems: the job's dataset is only a placeholder
TINY = "synth:d=32,n=20000,mtest=500"


ROUNDS = {1: set("ABCDEFGHIJ"), 2: set("KLMNPQRSTU"), 3: set("VWXYZ"), 4: {"AA", "AB", "AC", "AD", "AE"}}   # sets: "AB" must not match round 1


def direction_ids(rnd=1):
    """Direction ids of one round (family letters in ROUNDS)."""
    import subprocess
    out = subprocess.run([sys.executable, "-m", M + "directions", "--data", "x", "--dir", "x", "--list"],
                         capture_output=True, text=True, check=True).stdout
    return [d for d in (ln.split()[0] for ln in out.splitlines() if ln.strip()) if d.rstrip("0123456789") in ROUNDS[rnd]]


def directions_smoke():
    """Kaggle smoke on real data, small: T2I with 50k items (exact GT recomputed). Measures time / RAM per direction."""
    out = []
    for did in direction_ids():
        data = TINY if did in SYNTH_ONLY else "t2i --nitems 50000"
        out.append(job(f"directions --data {data} --dir {did} --seed 0", "" if did in SYNTH_ONLY else DS["t2i"], 4, 3))
    return out


def directions_wave(est=None):
    """Round 1: every direction on T2I-1M and DBpedia (300k items; J10 needs the full GT file)."""
    est = est or {}
    out = []
    for did in direction_ids():
        if did in SYNTH_ONLY:
            for seed in (0, 1, 2):
                out.append(job(f"directions --data {TINY} --dir {did} --seed {seed}", "", *est.get((did, "synth"), (20, 6))))
            continue
        out.append(job(f"directions --data t2i --dir {did} --seed 0", DS["t2i"], *est.get((did, "t2i"), (40, 9))))
        sub = "" if did == "J10" else " --nitems 300000"
        out.append(job(f"directions --data dbp --dir {did} --seed 0{sub}", DS["dbp"], *est.get((did, "dbp"), (60, 12))))
    return out


def directions_smoke2():
    """Round-2 Kaggle smoke: T2I with 50k items (real d), measures time / RAM per direction."""
    return [job(f"directions --data t2i --nitems 50000 --dir {did} --seed 0", DS["t2i"], 4, 3) for did in direction_ids(2)]


def directions_wave2(est=None):
    """Round 2: every direction on T2I-1M, DBpedia (300k items) and MSMARCO-e5small-1M (third real dataset)."""
    est = est or {}; out = []
    for did in direction_ids(2):
        out.append(job(f"directions --data t2i --dir {did} --seed 0", DS["t2i"], *est.get((did, "t2i"), (40, 9))))
        out.append(job(f"directions --data dbp --dir {did} --seed 0 --nitems 300000", DS["dbp"], *est.get((did, "dbp"), (60, 14))))
        out.append(job(f"directions --data msm --dir {did} --seed 0", DS["msm"], *est.get((did, "msm"), (50, 10))))
    return out


R3_DATA = ("t2i", "dbp", "msm", "deep", "hpq")


def directions_smoke3():
    """Round-3 Kaggle smoke: 50k items of T2I (d=200) and DBpedia (d=1536, the largest d; rule Q16)."""
    return [job(f"directions --data {data} --nitems 50000 --dir {did} --seed 0", DS[data], 4, 4)
            for did in direction_ids(3) for data in ("t2i", "dbp")]


def directions_smoke4(fams=("AA", "AB", "AC", "AD", "AE")):
    """Round-4 Kaggle smoke: 50k items of Deep (d=96, the dataset joint+ loses on) and DBpedia (largest d; rule Q16)."""
    return [job(f"directions --data {data} --nitems 50000 --dir {did} --seed 0", DS[data], 6, 4)
            for did in direction_ids(4) if did.rstrip("0123456789") in fams for data in ("deep", "dbp")]


def directions_wave3(est=None, datasets=R3_DATA):
    """Round 3: every direction on each real dataset (DBpedia at 300k items, as in rounds 1-2)."""
    est = est or {}; out = []
    for did in direction_ids(3):
        for data in datasets:
            sub = " --nitems 300000" if data == "dbp" else ""
            out.append(job(f"directions --data {data} --dir {did} --seed 0{sub}", DS[data], *est.get((did, data), (50, 12))))
    return out


if __name__ == "__main__":
    import argparse
    W = {"w1": wave1, "d1smoke": directions_smoke, "d1": directions_wave, "d2smoke": directions_smoke2,
         "d2": directions_wave2, "d3smoke": directions_smoke3}
    ap = argparse.ArgumentParser(description="Print the job list of one wave as JSON lines. Round-3 full waves "
                                 "(directions_wave3(est, datasets)) need cost estimates: call them from Python.")
    ap.add_argument("wave", choices=sorted(W))
    for j in W[ap.parse_args().wave]():
        print(json.dumps(j))
