"""Round-5 sessions (research_plan/PIPELINE_R5.md) in the orchestrator's plan format, grouped by stage.

Each stage returns sessions with: sources, lanes, jobs [{cmd, ipar, est_min, key, par_fraction, env}], est_min, note
(the gate hook groups feeding sessions by the FIRST word of note), optional gate (released by gates.json), internet.
Estimates come from local smoke op-count scaling (helper reports, 13/12) until Kaggle smoke times exist (rule E1):
they are refreshed from observed.jsonl by --observed.

New plan:      python3 -m experiments.vector_search.sa_runs.plan_r5 --out $SP/r5/plan.json --stages ck bf0 bf1 th_smoke
Append (orchestrator STOPPED first, rule G3/C4):  ... --append $SP/r5/orch/state_r5.json --stages ms0 ..."""
import argparse, json, os, shutil

M = "experiments.vector_search.sa_runs."
DS = {"t2i": "ds:nhatlong1103/yandex-t2i-1m-subset-gt", "dbp": "ds:nhatlong1103/dbpedia-openai1536-split-gt",
      "msm": "ds:nhatlong1103/msmarco-e5small-1m", "deep": "ds:nhatlong1103/deep1m-ip-gt",
      "hpq": "ds:nhatlong1103/hotpotqa-bge-1m"}
DATA5 = ("deep", "t2i", "msm", "hpq", "dbp")
SUB = {"dbp": " --nitems 300000"}                      # rounds 1-4 convention (dbp at 300k items)
SYN = "synth:d=64,n=20000"                            # placeholder spec for families that build their own problems
OBS = {}                                              # key -> measured wall minutes (rc 0), filled by --observed


def J(args, est, env=None, ipar=4, par=0.8):
    key = args + "".join(f" [{k}={v}]" for k, v in sorted((env or {}).items()))
    est = OBS.get(key, est)
    return dict(cmd=M + args, ipar=ipar, est_min=round(float(est), 1), key=key, par_fraction=par, **({"env": env} if env else {}))


def S(src, jobs, note, lanes=1, gate=None, internet=False, margin=1.3):
    w = sum(j["est_min"] for j in jobs) if lanes == 1 else max(max(j["est_min"] for j in jobs), sum(j["est_min"] for j in jobs) / lanes)
    s = dict(sources=src, pin=None, lanes=lanes, jobs=jobs, est_min=round(margin * w + 4, 1), note=note)
    if gate: s["gate"] = gate
    if internet: s["internet"] = True
    if lanes > 1:
        for j in jobs: j["ipar"] = 1
    return s


def pack(src, jobs, note, lanes=4, cap=150.0, **kw):
    """Longest-first packing of short jobs into sessions of `lanes` lanes, each lane <= cap minutes."""
    jobs = sorted(jobs, key=lambda j: -j["est_min"]); out = []
    while jobs:
        lane = [0.0] * lanes; cur = []
        for j in list(jobs):
            i = min(range(lanes), key=lane.__getitem__)
            if lane[i] + j["est_min"] <= cap or not cur:
                lane[i] += j["est_min"]; cur.append(j); jobs.remove(j)
        out.append(S(src, cur, note, lanes=lanes, **kw))
    return out


# ---------------------------------------------------------------- stages
CK_EST = {"deep": (8, 12, 8), "t2i": (15, 20, 12), "msm": (30, 30, 18), "hpq": (30, 30, 18), "dbp": (40, 30, 20)}


def ck():
    """W1-04 + W2-03 (CK): gated only by G-PK (unit tests, local). One SOLO session per dataset (timing: lanes 1)."""
    return [S(DS[d], [J(f"directions --data {d} --dir {did} --seed 0{SUB.get(d, '')}", e)
                      for did, e in zip(("CK01", "CK02", "CK03"), CK_EST[d])], "r5w1ck", gate="G-PK") for d in DATA5]


def bf0():
    """W0-04 pilot (canary of the official libraries): t2i 100k; dbp 50k split OPQ / rest (helper estimate 280 min)."""
    return [S(DS["t2i"], [J("directions --data t2i --nitems 100000 --dir BF01 --seed 0", 35)], "r5w0bf", internet=True),
            S(DS["dbp"], [J("directions --data dbp --nitems 50000 --dir BF01 --seed 0", 210, {"BF_BASE": "faiss_opq"})], "r5w0bf", internet=True),
            S(DS["dbp"], [J("directions --data dbp --nitems 50000 --dir BF01 --seed 0", 80,
                            {"BF_BASE": "faiss_pq,faiss_pq_fastscan,faiss_sq,faiss_rabitq,scann_ah,faiss_tq,faiss_tqmse,faiss_eden"})], "r5w0bf", internet=True)]


BF_GROUPS = ("faiss_opq,faiss_pq", "faiss_rabitq,scann_ah", "faiss_tq,faiss_tqmse,faiss_eden,faiss_sq,faiss_pq_fastscan")
BF2_EST = {"deep": 68, "t2i": 143, "msm": 280, "hpq": 280, "dbp": 500}       # per B, all baselines (helper upper bounds)


def bf1():
    """W1-03 fair table (gate G-BF): one job per (dataset, B); big datasets split by baseline group."""
    out = []
    for d in DATA5:
        groups = BF_GROUPS if d in ("dbp", "msm", "hpq") else (None,)
        for B in (1, 2, 3, 4):
            for g in groups:
                env = {"BF_B": str(B), **({"BF_BASE": g} if g else {})}
                out.append(S(DS[d], [J(f"directions --data {d} --dir BF02 --seed 0{SUB.get(d, '')}", BF2_EST[d] / len(groups), env)],
                             "r5w1bf", gate="G-BF", internet=True))
    return out


TH_EST = {"TH01": (5, 6, 8, 8, 12), "TH02": (5, 6, 8, 8, 12), "TH03": (12, 15, 20, 20, 30), "TH04": (15, 20, 25, 25, 40),
          "TH05": (15, 20, 25, 25, 40)}


def th_smoke():
    """Kaggle smoke of TH on deep / dbp 50k (runs while TH is under review; full only after review)."""
    out = []
    for d in ("deep", "dbp"):
        out += pack(DS[d], [J(f"directions --data {d} --nitems 50000 --dir {t} --seed 0", 6, ipar=1) for t in TH_EST], "r5smth")
    return out


def th_full():
    """TH01-TH05 on the 5 datasets, seed 0 (diagnostics; deterministic given the encoder seed)."""
    out = []
    for i, d in enumerate(DATA5):
        out += pack(DS[d], [J(f"directions --data {d} --dir {t} --seed 0{SUB.get(d, '')}", TH_EST[t][i], ipar=1) for t in TH_EST],
                    "r5w1th", cap=90)
    return out


def dr_smoke():
    """Kaggle smoke of DR (runs while DR is under review): synthetic DR01/DR02 one B; DR11/DR12 one cell on deep / dbp 50k."""
    jobs = [J(f"directions --data {SYN} --dir {d} --seed 0", 15, {"DR_BS": "2"}, ipar=1) for d in ("DR01", "DR02")]
    out = pack("", jobs, "r5smdr", lanes=2)
    for d in ("deep", "dbp"):
        out += pack(DS[d], [J(f"directions --data {d} --nitems 50000 --dir {x} --seed 0", 15 if d == "deep" else 40,
                              {"DR_BS": "2", "DR_MS": "1000"}, ipar=1) for x in ("DR11", "DR12")], "r5smdr", lanes=2)
    return out


STAGES = {"ck": ck, "bf0": bf0, "bf1": bf1, "th_smoke": th_smoke, "dr_smoke": dr_smoke, "th_full": th_full}


def load_observed(path):
    for ln in open(path):
        o = json.loads(ln)
        if o.get("rc") == 0 and o.get("key"): OBS[o["key"]] = 1.15 * float(o["wall_min"]) * max(1, o.get("ipar", 1)) / 4 + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stages", nargs="+", required=True, choices=sorted(STAGES))
    ap.add_argument("--out"); ap.add_argument("--append"); ap.add_argument("--observed")
    ap.add_argument("--accounts", default="")
    a = ap.parse_args()
    if a.observed and os.path.exists(a.observed): load_observed(a.observed)
    ses = [s for st in a.stages for s in STAGES[st]()]
    keys = [j["key"] for s in ses for j in s["jobs"]]; assert len(keys) == len(set(keys)), "duplicate job keys"
    if a.append:
        st = json.load(open(a.append)); have = {j["key"] for s in st["sessions"] for j in s["jobs"]}
        new = [s for s in ses if not any(j["key"] in have for j in s["jobs"])]
        shutil.copy(a.append, a.append + f".bak_{int(__import__('time').time())}")
        sid = max(s["sid"] for s in st["sessions"]) + 1
        for s in new:
            st["sessions"].append(dict(s, account=None, acc=None, sid=sid, status="planned", attempts=0)); sid += 1
        tmp = a.append + ".tmp"; json.dump(st, open(tmp, "w")); os.replace(tmp, a.append)
        print(f"appended {len(new)} sessions ({len(ses) - len(new)} already present)")
    else:
        acc = [x for x in a.accounts.split(",") if x]
        json.dump({"sessions": ses, **({"accounts_used": acc} if acc else {})}, open(a.out, "w"), indent=1)
        print(f"{len(ses)} sessions, {len(keys)} jobs, {sum(s['est_min'] for s in ses):.0f} session-min")


if __name__ == "__main__":
    main()
