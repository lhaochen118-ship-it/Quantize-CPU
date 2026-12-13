#!/usr/bin/env python3
"""Online, resumable orchestrator for a wave of Kaggle CPU sessions (experience_good/experiences_CPU.md, C8).
Ported from HMM-Develop research/sched/orchestrate.py.
  python3 -m kaggle_ops.orchestrate <plan.json> <state_dir> --wave <tag> [--backend kaggle|fake] [--kag $SP/kag.sh]
        [--scratch DIR] [--prefix qa] [--code pkg1,pkg2] [--merge-cmd "python3 my_merge.py"] [--push-branches b1,b2]
        [--max-polls-per-min 30]
  --code: top-level folders of THIS repo shipped into every kernel (default: config "code_dirs" or kaggle_ops only).
  --merge-cmd: optional project hook run as `<cmd> <kernel_output_dir> <owner/slug>` after every collect (idempotent).
Guarantees: <= SLOTS running sessions per account (never more pushes than free slots), longest sessions pushed first,
each free slot refilled within one loop tick, adaptive polling (no poll storms), every finished session collected +
merged at once (idempotent), failures retried ONCE on another account (OOM -> jobs split into solo sessions), and a
state file written atomically after every change -> after a container restart, re-running the same command resumes
(nothing is pushed twice; running kernels are re-attached)."""
import os, sys, json, time, random, subprocess, shutil, collections

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from kaggle_ops.plan import CPU_ACCOUNTS
from kaggle_ops.accounts import GPU_EXCLUDED, T4_ONLY, NO_RULES, CPU_SLOTS, GPU_SLOTS, CFG
OBSERVED = os.environ.get("KAGGLE_OPS_OBSERVED") or os.path.join(HERE, "state", "observed.jsonl")

SLOTS = CPU_SLOTS                             # CPU commit sessions per account (Kaggle: 5)
SLOTS_BY_KIND = {"cpu": CPU_SLOTS, "l4": GPU_SLOTS}   # D29: 5 CPU + 2 GPU (L4x4 VM) commit sessions per account at once
TERMINAL = ("collected", "failed", "dropped")   # dropped: removed from the queue on purpose (user decision), never pushed
FULL_RETRY_S = 300.0                          # "Maximum batch ... session count": re-try that account after 5 min
POLL_MIN_S, POLL_MAX_S = 180.0, 420.0         # a finished session is seen (and its slot refilled) within <= 7 min even when
                                              # est_min is far too high (W1r: est 153 min, first poll came at 76 min);
                                              # 2-5 min polls hit the Kaggle API rate limit with ~70 running sessions
NO_L4 = GPU_EXCLUDED | T4_ONLY | NO_RULES.get("l4", set())      # no usable L4 / L4 competition rules not accepted


def atomic_json(path, obj):
    tmp = path + ".tmp"; json.dump(obj, open(tmp, "w"), indent=1); os.replace(tmp, path)


class KaggleBackend:
    """Real Kaggle via the token wrapper (`kag.sh <account> <kaggle args>`; tokens never printed)."""
    # Shared per-IP API gate (config.json api_*). 1.5 s (<= 40 calls/min over ALL processes) held 01-08/12 in HMM-Develop;
    # in Oct/Nov 59-80 pollers (~2 calls/s) and bulk output downloads got the IP blocked for 30+ min at a time
    # (experience_faults/experiences_dataset_api.md): every consecutive rate-limit reply DOUBLES the cooldown, up to api_cooldown_max_s.
    MIN_GAP_S = float(CFG.get("api_min_gap_s", 1.5))
    COOLDOWN_S = float(CFG.get("api_cooldown_s", 90.0))
    COOLDOWN_MAX_S = float(CFG.get("api_cooldown_max_s", 1800.0))

    def __init__(self, kag, scratch, code_dirs=None):
        self.kag, self.scratch = kag, scratch; self.code_dirs = code_dirs
        if not os.environ.get("SP"):              # A74: kag.sh reads the token file under $SP; without it every call fails
            raise SystemExit("orchestrate.py: export SP=<scratchpad> before running (kag.sh needs it; A74)")

    def _gate(self, cooldown=False):
        """Cross-process token gate (01/12: 6 orchestrators polling at once hit Kaggle's per-IP rate limit). A lock file in
        the shared state dir holds 'last_call_time cooldown_until'; callers serialise on it and sleep as needed."""
        import fcntl
        p = os.environ.get("KAGGLE_OPS_GATE") or os.path.join(self.scratch, ".kaggle_gate")   # E4: ONE gate file for all processes
        with open(p, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0); v = (f.read().split() + ["0", "0", "0"])[:3]; last, cool, nrl = float(v[0]), float(v[1]), int(float(v[2]))
                now = time.time()
                if cooldown:
                    nrl = nrl + 1 if now - cool < self.COOLDOWN_MAX_S else 1          # consecutive -> back off harder
                    cd = min(self.COOLDOWN_MAX_S, self.COOLDOWN_S * 2 ** (nrl - 1))
                    cool = max(cool, now + cd)
                    print(f"[gate] Kaggle rate limit #{nrl}: every process pauses {cd:.0f} s", flush=True)
                else:
                    wait = max(0.0, last + self.MIN_GAP_S - now, cool - now)
                    if wait > 0: time.sleep(wait)
                    last = time.time()
                    if nrl and last - cool > self.COOLDOWN_MAX_S: nrl = 0             # quiet long enough: reset
                f.seek(0); f.truncate(); f.write(f"{last} {cool} {nrl}"); f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _k(self, acc, *a, timeout=600):
        self._gate()
        r = subprocess.run([self.kag, acc, *a], capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, KAG_TIMEOUT=str(timeout)))
        o = (r.stdout + r.stderr).strip()
        if "rate limit" in o.lower() or "429" in o:
            if a[:2] == ("kernels", "status"):      # only the status endpoint is limited: use the file listing for a while
                open(os.path.join(self.scratch, ".status_blocked"), "w").write(str(time.time()))
            else:
                self._gate(cooldown=True)
        return o

    def _status_blocked(self, ttl=600.0):
        p = os.path.join(self.scratch, ".status_blocked")
        return os.path.exists(p) and time.time() - os.path.getmtime(p) < ttl

    def build(self, sess, acc, slug):
        out = os.path.join(self.scratch, "cpu", slug); jj = out + ".jobs.json"
        os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(sess["jobs"], open(jj, "w"))
        subprocess.run([sys.executable, os.path.join(HERE, "cpu_runner", "build_cpu.py"), out, f"{acc}/{slug}",
                        str(sess["lanes"]), sess["sources"], "--jobs-json", jj] + (["--l4"] if sess.get("kind") == "l4" else [])
                       + (["--internet"] if sess.get("internet") else [])
                       + (["--code", ",".join(self.code_dirs)] if self.code_dirs else []),
                       check=True, capture_output=True)
        return out

    def push(self, acc, slug, kdir):
        o = self._k(acc, "kernels", "push", "-p", kdir, timeout=300)
        # A74 (02/12): a push is accepted ONLY on the CLI's explicit success line; any other output (missing SP for the
        # token wrapper, auth error, empty output) used to pass silently and the session was recorded as pushed.
        if "successfully" not in o.lower(): raise RuntimeError(o[-300:] or "empty push output")

    def status(self, acc, slug):
        """Parse ONLY the CLI's 'has status "KernelWorkerStatus.X"' line (01/12 fix: a rate-limit / HTTP error text such as
        '429 Client Error' contains 'error' and was read as a FAILED kernel -> a running kernel was retried elsewhere).
        Anything else (rate limit, network, unexpected text) -> 'unknown' = poll again later."""
        import re
        o = "" if self._status_blocked() else self._k(acc, "kernels", "status", f"{acc}/{slug}", timeout=120)
        m = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', o)
        if not m:
            # 01/12: Kaggle rate-limits the status endpoint per IP for long periods while `kernels files` still answers; the
            # CPU runner writes cpu_manifest.json as its LAST step, so its presence in the output listing = complete.
            f = self._k(acc, "kernels", "files", f"{acc}/{slug}", "--page-size", "200", timeout=120)
            return "complete" if "cpu_manifest.json" in f else "unknown"
        k = m.group(1).lower()
        if k.startswith("complete"): return "complete"
        if k.startswith("error") or k.startswith("cancel"): return "error"
        if k.startswith("running"): return "running"
        if k.startswith("queued"): return "queued"
        return "unknown"

    def kernel_done(self, kid):
        """Status of a dependency kernel 'owner/slug' (e.g. a PUBLIC GPU extraction kernel whose output CPU jobs mount)."""
        return self.status(kid.split("/")[0], kid.split("/")[1])

    def collect(self, acc, slug):
        out = os.path.join(self.scratch, "cpu", f"out_{slug}")
        if os.path.exists(os.path.join(out, ".merged")): return out
        os.makedirs(out, exist_ok=True)
        self._k(acc, "kernels", "output", f"{acc}/{slug}", "-p", out, timeout=600)
        return out


class FakeBackend:
    """Simulation for tests / dry runs: a session takes est_min x U(0.8, 1.2) x `scale` seconds; optional failures."""
    def __init__(self, scale=0.01, fail=(), seed=0):
        self.scale, self.fail, self.rng = scale, set(fail), random.Random(seed); self.t = {}; self.running = {}

    def build(self, sess, acc, slug):
        self.est = getattr(self, "est", {}); self.est[slug] = sess["est_min"]
        self.kind = getattr(self, "kind", {}); self.kind[slug] = sess.get("kind", "cpu"); return slug

    def push(self, acc, slug, kdir):
        k = self.kind.get(slug, "cpu")
        n = sum(1 for (a, s), v in self.running.items() if a == acc and v and self.kind.get(s, "cpu") == k)
        assert n < SLOTS_BY_KIND[k], f"{k} slot violation on {acc}: {n} running"
        self.t[(acc, slug)] = (time.time(), self.est[slug] * self.rng.uniform(0.8, 1.2) * self.scale)
        self.running[(acc, slug)] = True

    def status(self, acc, slug):
        t0, d = self.t[(acc, slug)]
        if time.time() - t0 < d: return "running"
        self.running[(acc, slug)] = False
        return "error" if slug in self.fail else "complete"          # `fail` = slugs whose FIRST attempt fails

    def collect(self, acc, slug): return None

    def kernel_done(self, kid):                  # dependency kernels (GPU) finish `dep_delay` seconds after start
        self.t0 = getattr(self, "t0", time.time())
        return "complete" if time.time() - self.t0 >= getattr(self, "dep_delay", 0.0) else "running"


MERGE_CMD = None          # optional project hook: `<cmd> <out_dir> <owner/slug>` (set by --merge-cmd)


def merge(out, kid, state_dir):
    """Idempotent collect: append per-job measurements for the cost model, run the project's merge hook, mark .merged.
    Lessons: a kernel ends COMPLETE even when its jobs fail (A93) -> rc is read from cpu_manifest.json; `kernels output`
    can silently miss files (A89) -> every job folder must be present before .merged is written. Returns #ok jobs."""
    if out is None or os.path.exists(os.path.join(out, ".merged")): return 0
    mp = os.path.join(out, "cpu_manifest.json")
    if not os.path.exists(mp): raise RuntimeError(f"{kid}: cpu_manifest.json missing in the downloaded output (A89?)")
    man = json.load(open(mp))
    miss = [r["i"] for r in man.get("per_job", []) if not os.path.isdir(os.path.join(out, "jobs", f"{r['i']:02d}"))]
    if miss: raise RuntimeError(f"{kid}: job folders {miss} missing in the download (A89) -> re-fetch")
    import fcntl
    os.makedirs(os.path.dirname(OBSERVED), exist_ok=True)
    with open(OBSERVED, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for j in man.get("per_job", []):
            f.write(json.dumps(dict(j, kernel=kid, mount_s=man.get("mount_s"), lanes=man.get("lanes"))) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)
    if MERGE_CMD:
        r = subprocess.run(MERGE_CMD.split() + [out, kid], capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError(f"merge hook failed for {kid}: {(r.stdout + r.stderr)[-300:]}")
    bad = [r for r in man.get("per_job", []) if r.get("rc") != 0]
    if bad: print(f"[orch] {kid}: {len(bad)} job(s) with rc != 0: {[(r['cmd'], r['rc']) for r in bad][:5]}", flush=True)
    open(os.path.join(out, ".merged"), "w").close()
    return sum(1 for r in man.get("per_job", []) if r.get("rc") == 0)


def gpu_book_used(path, now, max_age_s=12.5 * 3600):
    """acc -> GPU sessions held in gpu_dispatch's shared slot book ($SP/gpu_slots.json, written atomically). An
    'l4' session here (CPU work on an L4x4 VM) needs one of the same 2 GPU slots per account, so they must be counted."""
    try:
        d = json.load(open(path))
    except (OSError, ValueError, TypeError):
        return {}
    return {a: sum(1 for e in es if now - e.get("t", 0) < max_age_s) for a, es in d.get("slots", {}).items()}


def run(plan_path, state_dir, wave, backend, accounts=CPU_ACCOUNTS, max_polls_per_min=30, tick=5.0, commit=None,
        max_ticks=None, prefix=None, gpu_book=None):
    if gpu_book is None and os.environ.get("SP"): gpu_book = os.path.join(os.environ["SP"], "gpu_slots.json")
    prefix = prefix or CFG.get("slug_prefix", "qa")
    os.makedirs(state_dir, exist_ok=True); sp = os.path.join(state_dir, f"state_{wave}.json")
    if os.path.exists(sp):
        st = json.load(open(sp)); print(f"[orch] resume {sp}: " + json.dumps({k: sum(1 for s in st['sessions'] if s['status'] == k) for k in {s['status'] for s in st['sessions']}}), flush=True)
    else:
        plan = json.load(open(plan_path))
        st = {"wave": wave, "created": time.time(), "accounts": plan.get("accounts_used") or list(accounts),
              "sessions": [dict(s, sid=i, status="planned", attempts=0, acc=None) for i, s in enumerate(plan["sessions"])]}
        atomic_json(sp, st)
    accounts = st.get("accounts") or list(accounts)            # parsimony: only the accounts the plan chose (D16)
    polls = []; ticks = 0; deps = {}; dep_next = 0.0
    full_until = {}             # acc -> time: slots held by kernels outside this wave (smoke, other waves) -> retry later
    while True:
        S = st["sessions"]; now = time.time()
        if all(s["status"] in TERMINAL for s in S): break
        running = collections.Counter((s["acc"], s.get("kind", "cpu")) for s in S if s["acc"] and s["status"] in ("pushed", "running"))
        # 0) dependencies (C7): a session waits until every kernel in its "after" list is COMPLETE (polled <= 1/min)
        waiting = {k for s in S if s["status"] == "planned" for k in s.get("after", []) if deps.get(k) != "complete"}
        if waiting and now >= dep_next:
            for k in sorted(waiting):
                deps[k] = backend.kernel_done(k); polls.append(now)
            dep_next = now + 60.0 * backend_scale(backend)
        # 0b) result gates (round 5, research_plan/PIPELINE_R5.md §3): a session with "gate": <name> waits until
        # <state_dir>/gates.json (written by the merge hook, e.g. sa_runs/gates_r5.py) says {"<name>": {"status": "pass"}};
        # "fail" drops it (kept in the state with note gate_fail, never pushed: the gate's negative result is the outcome)
        try: gates = json.load(open(os.path.join(state_dir, "gates.json")))
        except (OSError, ValueError): gates = {}
        gst = lambda s: (gates.get(s["gate"]) or {}).get("status", "pending") if s.get("gate") else "pass"
        for s in S:
            if s["status"] == "planned" and gst(s) == "fail":
                s.update(status="dropped", note=(s.get("note") or "") + " gate_fail:" + s["gate"]); atomic_json(sp, st)
                print(f"[orch] gate {s['gate']} FAIL -> drop sid {s['sid']}", flush=True)
        # 1) fill free slots: longest ready session first, highest-priority account with a free slot (pinned -> owner)
        ready = [s for s in S if s["status"] == "planned" and gst(s) == "pass"
                 and all(deps.get(k) == "complete" for k in s.get("after", []))]
        # per-account CPU caps (file {acc: n}, read every tick): some accounts run fewer than 5 CPU sessions at once
        # (Kaggle queues the rest, or refuses with "Maximum batch CPU session count of 1")
        cf = os.path.join(state_dir, "cpu_slot_caps.json")
        try: caps = json.load(open(cf)) if os.path.exists(cf) else {}
        except (OSError, ValueError): caps = {}
        cap = lambda a, kind: min(SLOTS_BY_KIND[kind], int(caps.get(a, SLOTS_BY_KIND[kind]))) if kind == "cpu" else SLOTS_BY_KIND[kind]
        for s in sorted(ready, key=lambda s: -s["est_min"]):
            kind = s.get("kind", "cpu")
            cand = [s["pin"]] if s.get("pin") else [a for a in accounts if a not in s.get("avoid", [])] or accounts
            if kind == "l4":                # accounts reserved for GPU extraction (file, one name per line; read every tick)
                cand = [a for a in cand if a not in NO_L4]
                xf = os.path.join(state_dir, "l4_exclude.txt")
                if os.path.exists(xf): cand = [a for a in cand if a not in set(open(xf).read().split())]
            book = gpu_book_used(gpu_book, now) if kind == "l4" and gpu_book else {}   # GPU slots held by gpu_dispatch
            cand = [a for a in cand if running[(a, kind)] + book.get(a, 0) < cap(a, kind)   # fill-first below
                    and full_until.get((a, kind), 0) <= now]
            if not cand: continue
            owners = {q.get("pin") for q in ready if q.get("pin") and q is not s}
            cand = sorted(cand, key=lambda x: (x in owners and not s.get("pin"), accounts.index(x) if x in accounts else -1))
            a = cand[0]               # user priority order (D16); owners of pending pinned work are kept for that work
            slug = f"{prefix}-{'l4cpu' if kind == 'l4' else 'cpu'}-{wave}-{s['sid']:03d}" + (f"-r{s['attempts']}" if s["attempts"] else "")
            try:
                kdir = backend.build(s, a, slug); backend.push(a, slug, kdir)
            except Exception as e:
                print(f"[orch] push failed {a}/{slug}: {str(e)[:200]}", flush=True)
                if "Maximum batch" in str(e):    # account full of kernels outside this wave: not a fault, retry it later
                    full_until[(a, kind)] = now + FULL_RETRY_S * backend_scale(backend)
                else:
                    s.setdefault("avoid", []).append(a)
                atomic_json(sp, st); continue
            s.update(status="pushed", acc=a, slug=slug, t_push=now, next_poll=now + min(POLL_MAX_S, max(POLL_MIN_S, 0.5 * s["est_min"] * 60)) * backend_scale(backend))
            running[(a, kind)] += 1; atomic_json(sp, st)
            print(f"[orch] push {a}/{slug} [{kind}] est {s['est_min']:.0f} min ({len(s['jobs'])} jobs, lanes {s['lanes']})", flush=True)
        # 2) adaptive polling with a global budget
        polls = [t for t in polls if now - t < 60]
        due = sorted([s for s in S if s["status"] in ("pushed", "running") and s["next_poll"] <= now], key=lambda s: s["next_poll"])
        for s in due:
            if len(polls) >= max_polls_per_min: break
            polls.append(now); k = backend.status(s["acc"], s["slug"])
            el = (now - s["t_push"]) / 60.0 / backend_scale(backend); rem = max(0.0, s["est_min"] - el)
            s["next_poll"] = now + max(POLL_MIN_S, min(POLL_MAX_S, 0.25 * rem * 60)) * backend_scale(backend)
            if k in ("running", "queued", "unknown"):
                s["status"] = "running" if k == "running" else s["status"]
            elif k == "complete":
                try:
                    out = backend.collect(s["acc"], s["slug"]); n = merge(out, f"{s['acc']}/{s['slug']}", state_dir)
                except Exception as e:      # a hung / failed download must not kill the wave: retry the collect later
                    print(f"[orch] collect retry {s['slug']}: {str(e)[:160]}", flush=True); s["next_poll"] = now + 120; continue
                s.update(status="collected", t_done=now, merged=n); print(f"[orch] done {s['acc']}/{s['slug']}: {n}/{len(s['jobs'])} jobs rc=0", flush=True)
                if commit: commit(s)
            elif k == "error":
                s["attempts"] += 1; s.setdefault("avoid", []).append(s["acc"])
                if s["attempts"] >= 2:
                    s["status"] = "failed"; print(f"[orch] FAILED twice {s['slug']}", flush=True)
                else:
                    s.update(status="planned"); print(f"[orch] error {s['acc']}/{s['slug']} -> retry on another account", flush=True)
            atomic_json(sp, st)
        ticks += 1
        if max_ticks and ticks >= max_ticks: return st
        time.sleep(tick)
    print(f"[orch] wave {wave} finished: {sum(1 for s in st['sessions'] if s['status'] == 'collected')} collected, "
          f"{sum(1 for s in st['sessions'] if s['status'] == 'failed')} failed", flush=True)
    return st


def backend_scale(b):
    return getattr(b, "scale", 1.0) / 60.0 if isinstance(b, FakeBackend) else 1.0


def git_commit_push(branches):
    def f(s):
        subprocess.run(["git", "-C", ROOT, "add", os.path.relpath(OBSERVED, ROOT)], capture_output=True)   # explicit paths only (A77)
        if subprocess.run(["git", "-C", ROOT, "commit", "-qm", f"Merge remote CPU session {s['slug']}"], capture_output=True).returncode == 0:
            for b in branches:
                for i in range(4):
                    if subprocess.run(["git", "-C", ROOT, "push", "-q", "origin", f"HEAD:refs/heads/{b}"], capture_output=True).returncode == 0: break
                    time.sleep(2 ** (i + 1))
    return f


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    wave = opt("--wave"); state_dir = a[1]
    if opt("--backend", "kaggle") == "fake":
        b = FakeBackend(scale=float(opt("--scale", "0.01")))
    else:
        code = opt("--code"); b = KaggleBackend(opt("--kag"), opt("--scratch", state_dir), code.split(",") if code else None)
    MERGE_CMD = opt("--merge-cmd")
    br = opt("--push-branches", "")
    run(a[0], state_dir, wave, b, max_polls_per_min=int(opt("--max-polls-per-min", "30")),
        commit=git_commit_push(br.split(",")) if br else None, prefix=opt("--prefix"))
