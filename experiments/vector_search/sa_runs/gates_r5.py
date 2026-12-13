"""Round-5 result gates (research_plan/PIPELINE_R5.md §3), evaluated automatically after every collect.

Used as the orchestrator merge hook:  --merge-cmd "python3 -m experiments.vector_search.sa_runs.gates_r5 --state <state.json> --scan <glob>"
(the orchestrator appends <out_dir> <kid>; they are ignored: the hook rescans everything, so it is idempotent).

A gate is decided only when every session feeding it (sessions whose "note" is in its `src` notes) is terminal
(collected / failed / dropped): until then it stays "pending" and the gated sessions wait (orchestrate.py step 0b).
Decision = the family's gate_<fam>(rows) -> {passed, evaluable, details}; not evaluable -> "fail" (rule A2: what cannot
be measured cannot pass). Duplicate result files of the same tag: the NEWEST file wins (rule B5).
Writes <state dir>/gates.json atomically and appends every decision to research_plan/results_data/r5/gates_log.jsonl."""
import argparse, glob, importlib, json, os, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TERMINAL = ("collected", "failed", "dropped")

# name -> family module, gate function, direction ids whose rows feed it, session notes that produce them
GATES = {
    "G1-MA": dict(mod="dirs_ma", fn="gate_ma", dirs=("MA",), src=("r5w0ma",)),
    "G1-MS": dict(mod="dirs_ms", fn="gate_ms", dirs=("MS01",), src=("r5w0ms",)),
    "G1-DR": dict(mod="dirs_dr", fn="gate_dr", dirs=("DR0",), src=("r5w0dr",)),
    "G-BF": dict(mod="dirs_bf", fn="gate_bf", dirs=("BF01",), src=("r5w0bf",)),
    "G-PK": dict(mod=None, fn=None, dirs=(), src=()),                     # local unit tests: set by the coordinator
    "G2-MS": dict(mod="dirs_ms", fn="gate_ms_multi", dirs=("MS02",), src=("r5w1ms",)),
    "G2-DR": dict(mod="dirs_dr", fn="gate_dr", dirs=("DR1",), src=("r5w1dr",)),
    "G3": dict(mod="dirs_ck", fn="gate_ck", dirs=("CK",), src=("r5w1ck",)),
}


def atomic(path, obj):
    tmp = path + ".tmp"; json.dump(obj, open(tmp, "w"), indent=1); os.replace(tmp, path)


def job_env(f):
    """Env knobs of the job that wrote f (<scratch>/cpu/out_<slug>/jobs/<NN>/out/<file>; the orchestrator keeps the job list
    in <scratch>/cpu/<slug>.jobs.json). Split jobs pushed before tags carried the split suffix share a basename."""
    parts = f.split(os.sep)
    try:
        i = len(parts) - 1 - parts[::-1].index("jobs"); slug = parts[i - 1][4:]; nn = int(parts[i + 1])
        jobs = json.load(open(os.sep.join(parts[:i - 1] + [slug + ".jobs.json"])))
        env = jobs[nn].get("env") or {}
        return "|".join(f"{k}={v}" for k, v in sorted(env.items()))
    except (ValueError, IndexError, OSError, KeyError):
        return ""


def result_files(pattern):
    """Newest file per (basename, job env knobs) among all collected outputs (B5: a re-run replaces the older copy)."""
    best = {}
    for f in glob.glob(pattern, recursive=True):
        b = os.path.basename(f)
        if not b.startswith("dir_"): continue
        k = b + "#" + job_env(f)
        if k not in best or os.path.getmtime(f) > os.path.getmtime(best[k]): best[k] = f
    return best


def rows_for(files, prefixes):
    out = []
    for b, f in sorted(files.items()):
        did = os.path.basename(f)[4:].split("_")[0]
        if any(did.startswith(p) for p in prefixes):
            try: out += json.load(open(f))
            except ValueError: pass
    return out


def evaluate(state_path, pattern, forced=None):
    st = json.load(open(state_path)); sd = os.path.dirname(state_path)
    gp = os.path.join(sd, "gates.json")
    try: cur = json.load(open(gp))
    except (OSError, ValueError): cur = {}
    cur.update(forced or {})
    files = result_files(pattern); log = []
    for name, g in GATES.items():
        if (cur.get(name) or {}).get("status") in ("pass", "fail") or not g["mod"]: continue
        feed = [s for s in st["sessions"] if (s.get("note") or "").split()[0:1] and (s.get("note") or "").split()[0] in g["src"]]
        if not feed or any(s["status"] not in TERMINAL for s in feed): continue
        rows = rows_for(files, g["dirs"])
        if not rows:                                 # zero rows = pipeline problem (glob, collect), not a scientific FAIL
            print(f"[gates] WARNING {name}: all {len(feed)} feeding sessions terminal but 0 result rows under the scan glob", flush=True)
            continue
        try:
            m = importlib.import_module(f"experiments.vector_search.sa_runs.{g['mod']}")
            r = getattr(m, g["fn"])(rows)
        except Exception as e:                       # a broken gate function must not silently pass anything
            r = dict(passed=False, evaluable=False, details=f"gate error: {type(e).__name__}: {e}"[:400])
        status = "pass" if (r.get("evaluable") and r.get("passed")) else "fail"
        cur[name] = dict(status=status, evaluable=bool(r.get("evaluable")), details=str(r.get("details"))[:2000],
                         nrows=len(rows), nfeed=len(feed), nfailed=sum(s["status"] == "failed" for s in feed), t=time.time())
        log.append(dict(gate=name, **cur[name]))
    atomic(gp, cur)
    if log:
        lp = os.path.join(ROOT, "research_plan", "results_data", "r5", "gates_log.jsonl"); os.makedirs(os.path.dirname(lp), exist_ok=True)
        with open(lp, "a") as f:
            for x in log: f.write(json.dumps(x) + "\n")
        for x in log: print(f"[gates] {x['gate']} -> {x['status'].upper()} ({x['details'][:200]})", flush=True)
    return cur


def main():
    ap = argparse.ArgumentParser(description="Evaluate round-5 gates from collected outputs (orchestrator merge hook).")
    ap.add_argument("--state", required=True, help="orchestrator state_<wave>.json")
    ap.add_argument("--scan", required=True, help="glob of collected outputs, e.g. '$SP/r5/k/cpu/out_*/jobs/*/out/dir_*.json'")
    ap.add_argument("--set", nargs="*", default=[], help="force gates, e.g. G-PK=pass (local unit tests)")
    a, _ = ap.parse_known_args()          # the orchestrator appends <out_dir> <kid>: ignored (full rescan)
    forced = {k: dict(status=v, evaluable=True, details="set by coordinator", t=time.time())
              for k, v in (x.split("=", 1) for x in a.set if "=" in x)}
    try:
        evaluate(a.state, a.scan, forced)
    except Exception as e:     # never block the collect of a session (the hook's rc != 0 makes the orchestrator re-collect)
        print(f"[gates] ERROR {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
