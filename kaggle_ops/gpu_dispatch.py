#!/usr/bin/env python3
"""GPU commit dispatcher for EVERY GPU kernel of this project (ported from HMM-Develop research/sched/gpu_dispatch.py;
lessons: experience_good/experiences_GPU.md, quy_tac_toi_uu/03_QUY_TAC_GPU.md).

Policy (per job) -- user decision 10/12/2026 (rules: quy_tac_toi_uu/03_QUY_TAC_GPU.md):
  rtx  RTX PRO 6000   machine_shape NvidiaRtxPro6000 + competition generalist-gaming-agent   (1 GPU, name "RTX PRO 6000")
  l4   L4 x4          machine_shape NvidiaL4         + competition gemma-4-developer-agent   (4 GPUs, name "L4")
  t4   T4 x2          machine_shape NvidiaTeslaT4, no competition                            (2 GPUs, name "T4")
  * Big-GPU cycle: RTX, no GPU_OK 15 min after the push -> cancel + re-push, 5 attempts -> PREFLIGHT (automatic check of
    the staged code + metadata: grant, machine, guard, compile, size; a problem stops the job as code_error with
    ERROR.log) -> L4, 15 min x 5 attempts -> back to RTX (config gpu_max_cycles, 0 = until done). Never T4.
  * T4 x2 exists ONLY on config t4_only (yeshenhi, mxuanquy) and they get nothing else. Jobs marked "t4_ok" (small GPU
    work) go there first (5 attempts); when both T4 accounts are full and a big-GPU slot would otherwise be idle (no
    non-T4 job waiting), the job moves to the big-GPU cycle (config t4_overflow).
  * A preflight also runs once before the first push of every job (catch broken code before it burns GPU time).
  * EXACTLY ONE grant competition per kernel: every other tier's grant is removed first (A96: a kernel that carried both
    the L4 and the RTX grant ran on 2x Tesla T4, 29/29 kernels). Other competition/dataset/kernel/model sources are kept.
  * kaggle_ops/gpu_guard.py is prepended to the code file: it checks the GPU COUNT and the GPU NAME of the tier and prints
    "GPU_OK <names> <count>" (flushed) or "NO_GPU ..." and exits 97. A wrong GPU (e.g. T4 on an RTX request) is therefore an
    infra failure like a missing GPU: cancel + re-push, never accepted. No GPU_OK within NO_OUTPUT_S (15 min) of the push ->
    cancel (official SDK cancel_kernel_session) + re-push (see the cycle above).
  * Infra failures (stuck queue, NO_GPU / wrong GPU, machine OOM, error before the guard ran, externally cancelled) ->
    re-push. CODE errors (Python traceback / non-zero exit after GPU_OK, SyntaxError, invalid sources, run-time limit) ->
    stop, report (out_dir/<job>/ERROR.log), never re-push.
  * "Maximum batch GPU session count" -> that account cools down 5 min, the job goes to another account (not an attempt);
    "must accept this competition's rules" -> (account, tier) excluded for good (shared book), not an attempt.
  * <= 2 GPU sessions per account (RTX + L4 + orchestrate.py "l4" CPU-on-GPU-VM sessions combined), counted in the
    shared book $SP/gpu_slots.json (fcntl lock) by every dispatcher of every agent; stale entries are released only when
    Kaggle reports the session terminal (`slots --cleanup`).
  * Weekly quota (30 GPU-h / account; L4x4 = 4 GPU-h per wall hour) is NOT readable through the API: the ledger
    kaggle_ops/state/gpu_ledger.jsonl is the book (one line per finished attempt).
  * Every Kaggle call passes the cross-process gate of orchestrate.py ($SP/orch/.kaggle_gate, >= 1.5 s, 90 s cooldown on a
    rate limit; A70). CLI calls go through $SP/kag.sh; SDK-only calls (session id, status, logs, cancel) build a KaggleClient
    from the account's token, read in-process from $SP/secrets/accounts.tsv and never printed.
  * Pool mode: N jobs over an account pool, slots refilled every tick, outputs downloaded into out_dir/<job>/ on success,
    stragglers (> 2 x median GPU run time, or > 2 x expect_min) replicated once on another account; the first successful
    copy wins and the other copies are cancelled (D33). The state file is written atomically after every change: re-running
    the same command resumes (running sessions are re-attached, nothing is pushed twice).
  * Kernel parameters: job "params" -> os.environ["GPU_JOB_PARAMS"] (JSON) set by the prepended header, plus GPU_JOB_ID
    and GPU_TIER; the guard writes /kaggle/working/gpu_guard.json (downloaded with the outputs).
Live-verified 03/12 (nhatlong1103, quynhle07): RTX probe GPU_OK seen, outputs + log downloaded, ledger lines written,
  slots released; SDK cancel of a QUEUED RTX session -> CANCELLED; a CPU-only session running the guard -> status ERROR
  with NO_GPU in the log -> judged infra/no_gpu.
Session id: the SDK has no direct getter; DownloadKernelOutput(owner, slug, version) answers with a redirect to
  .../download_zip/<kernel_session_id> even while the session is QUEUED (verified 03/12), which is what cancel and the
  log stream (GetKernelSessionLogsStream: SSE while running, persisted JSON after the end) need.

CLI (export SP=<scratchpad> first):
  python3 -m kaggle_ops.gpu_dispatch run --state S.json --kdir DIR [--kdir DIR2 ..] | --jobs jobs.json
        --pool extract|compute|all|acc1,acc2 --out OUTDIR [--tag w9x1] [--params P.jsonl] [--no-output-min 10]
        [--poll 60] [--no-replicate] [--max-polls-per-min 20] [--no-download]
     jobs.json = [{"id": "j01", "kdir": "...", "params": {...}, "label": "...", "expect_min": 30, "download": true,
                   "public": false, "expect_gpus": true}, ..]   (only id + kdir required)
     --params P.jsonl with ONE --kdir = one job per JSON line (the kernel reads json.loads(os.environ["GPU_JOB_PARAMS"])).
  python3 -m kaggle_ops.gpu_dispatch status --state S.json        # per-job summary
  python3 -m kaggle_ops.gpu_dispatch slots [--cleanup]            # shared slot book (cleanup checks real status)
  python3 -m kaggle_ops.gpu_dispatch stage --kdir DIR --acc A --tier rtx --dest D   # write a staged copy, no push
Python API:
  from kaggle_ops.gpu_dispatch import dispatch
  st = dispatch([{"id": "j01", "kdir": "kaggle/x"}], state="S.json", pool="extract", out_dir="OUT", tag="w9x1")
  st["jobs"][0]["status"] in ("done", "code_error", "failed"); ["winner"] = "acc/slug"; ["result_dir"] = OUT/j01
Pools (GPU-eligible accounts in priority order, config gpu_excluded removed): all | extract = first 10 | compute = 11-20 |
  acc1,acc2,... ."""
import os, calendar, sys, json, time, re, shutil, fcntl, statistics, collections, threading, contextlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from kaggle_ops.accounts import NO_RULES as _CFG_NO_RULES, GPU_SLOTS as _CFG_GPU_SLOTS, T4_ONLY, CFG as _CFG

TIERS = (                               # user 10/12/2026: big-GPU cycle rtx <-> l4; t4 only on the T4-only accounts
    {"tier": "rtx", "machine_shape": "NvidiaRtxPro6000", "competition": "generalist-gaming-agent", "gpus": 1,
     "gpu_name": "RTX PRO 6000"},
    {"tier": "l4", "machine_shape": "NvidiaL4", "competition": "gemma-4-developer-agent", "gpus": 4, "gpu_name": "L4"},
    {"tier": "t4", "machine_shape": "NvidiaTeslaT4", "competition": None, "gpus": 2, "gpu_name": "T4"},
)
BIG = ("rtx", "l4")
GRANT_COMPETITIONS = {"generalist-gaming-agent", "gemma-4-developer-agent", "arc-prize-2026-arc-agi-3"}   # never 2 at once
ATTEMPTS_PER_TIER = int(_CFG.get("gpu_attempts_per_tier", 5))
NO_OUTPUT_S = 60.0 * float(_CFG.get("gpu_wait_min", 15))   # user policy: no GPU_OK 15 min after the push -> cancel + re-push
MAX_CYCLES = int(_CFG.get("gpu_max_cycles", 0))           # RTX x5 -> L4 x5 cycles; 0 = until the job is done
T4_OVERFLOW = bool(_CFG.get("t4_overflow", True))
GPU_SLOTS = _CFG_GPU_SLOTS              # GPU commit sessions per account (RTX and L4 combined; Kaggle limit 2)
NO_RULES = {t: set(_CFG_NO_RULES.get(t, ())) for t in ("rtx", "l4", "t4")}   # (account, tier) exclusions from config.json
GPU_LIMIT_COOLDOWN_S = 300.0
MAX_SESSION_S = 12.5 * 3600             # a Kaggle GPU session cannot run longer than 12 h: older book entries are stale
WAIT_POLL_S = 90.0                      # poll interval while waiting for GPU_OK (plus one poll right at the 15-min deadline)
MAX_PUSH_ERRORS = 6
GUARD_FILE = os.path.join(HERE, "gpu_guard.py")
LEDGER = os.environ.get("GPU_LEDGER") or os.path.join(HERE, "state", "gpu_ledger.jsonl")
TERMINAL_JOB = ("done", "code_error", "failed")
LIVE = ("pushing", "pushed", "running", "downloading")
WEEK_QUOTA_H = float(_CFG.get("gpu_week_quota_h", 30))   # Kaggle: 30 GPU-h / week / account (L4x4 counts 4 per wall hour)
QUOTA_RESET = _CFG.get("gpu_quota_reset_weekday")         # 0=Mon..6=Sun reset at 00:00 UTC; None -> rolling 7 days (safe)
TIER_GPUS = {t["tier"]: t["gpus"] for t in TIERS}


def week_start(now, reset_weekday=QUOTA_RESET):
    """Start of the current quota window (epoch s): last <reset_weekday> 00:00 UTC, or now - 7 days when unknown."""
    if reset_weekday is None: return now - 7 * 86400.0
    day0 = now - (now % 86400.0); wd = time.gmtime(now).tm_wday
    return day0 - ((wd - int(reset_weekday)) % 7) * 86400.0


def quota_used(ledger, since, now=None):
    """acc -> GPU-hours billed since `since`, from the ledger (one line per finished attempt). Billed time = run time after
    GPU_OK (a session that never got a GPU costs no GPU quota) x the tier's GPU count (L4x4 = 4)."""
    used = collections.Counter()
    if not ledger or not os.path.exists(ledger): return used
    for line in open(ledger):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        t_end = r.get("t_end")
        if t_end is None:
            try: t_end = calendar.timegm(time.strptime(r["start_utc"], "%Y-%m-%dT%H:%MZ")) + 60.0 * r.get("wall_min", 0)
            except (KeyError, ValueError): continue
        if t_end < since: continue
        used[r["account"]] += float(r.get("run_s") or 0) / 3600.0 * TIER_GPUS.get(r.get("tier"), r.get("gpus") or 1)
    return used


def sp_dir():
    sp = os.environ.get("SP")
    if not sp: raise SystemExit("gpu_dispatch: export SP=<scratchpad> first (kag.sh, tokens, gate and slot book live there)")
    return sp


def atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def utc(t): return time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(t))


def pool_accounts(spec, tsv=None):
    """GPU pool in priority order. T4-only accounts are included (eligible for the t4 tier only)."""
    from kaggle_ops.accounts import gpu_accounts, GPU_EXCLUDED
    if isinstance(spec, (list, tuple)): return [a for a in spec if a not in GPU_EXCLUDED]
    g = gpu_accounts(tsv)
    if spec == "extract": return g[:10]
    if spec == "compute": return g[10:20]
    if spec == "all": return g
    return [a.strip() for a in spec.split(",") if a.strip() and a.strip() not in GPU_EXCLUDED]


# ----------------------------------------------------------------------------------------------------------- log parsing
def log_text(raw):
    """Kaggle log (persisted JSON array, SSE 'data: {...}' lines, or plain text) -> plain text."""
    if not raw: return ""
    s = raw.strip()
    if s.startswith("["):
        try:
            return "".join(e.get("data", "") for e in json.loads(s) if isinstance(e, dict))
        except ValueError:
            pass
    out = []
    for ln in raw.splitlines():
        if ln.startswith("data:"):
            p = ln[5:].strip()
            if p == "END_OF_LOG": continue
            try:
                e = json.loads(p); out.append(e.get("data", "") if isinstance(e, dict) else str(e)); continue
            except ValueError:
                ln = p
        out.append(ln + "\n")
    return "".join(out)


GPU_OK_RE = re.compile(r"^GPU_OK (.*) (\d+)\s*$", re.M)
NO_GPU_RE = re.compile(r"^NO_GPU\b(.*)$", re.M)
TRACE_RE = re.compile(r"Traceback \(most recent call last\)|^(SyntaxError|IndentationError|TabError): ", re.M)


def parse_log(raw):
    t = log_text(raw)
    m = GPU_OK_RE.search(t); n = NO_GPU_RE.search(t); tb = TRACE_RE.search(t)
    tail = "\n".join([l for l in t.splitlines() if l.strip()][-30:])
    err = ""
    if tb:
        errs = [l for l in t[tb.start():].splitlines() if re.match(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b", l)]
        err = (errs[-1] if errs else "traceback")[:300]
    return {"gpu_ok": bool(m), "gpu_names": m.group(1).split(" | ") if m else [], "gpus": int(m.group(2)) if m else None,
            "no_gpu": bool(n), "no_gpu_msg": n.group(0)[:200] if n else "", "traceback": bool(tb),
            "traceback_after_ok": bool(tb and m and tb.start() > m.start()), "error_line": err, "tail": tail}


def wrong_gpu(tier, names):
    """True when the GPUs seen are not the tier's GPU (e.g. 2x Tesla T4 on an RTX request, A96). Unknown tier -> False."""
    want = next((t.get("gpu_name") for t in TIERS if t["tier"] == tier), None)
    return bool(want and names and not all(want.lower() in n.lower() for n in names))


def judge(status, info, failure="", marker=None, tier=None):
    """Terminal session -> (category, reason). category: ok | infra | code."""
    failure = failure or ""
    if info["no_gpu"] or (marker is not None and not marker.get("ok", True)):
        return "infra", "no_gpu " + (info["no_gpu_msg"] or "marker")[:150]
    if info["gpu_ok"] and wrong_gpu(tier, info["gpu_names"]):
        return "infra", "no_gpu wrong GPU " + " | ".join(info["gpu_names"])[:120]
    if status == "complete":
        return "ok", "" if (info["gpu_ok"] or (marker or {}).get("ok")) else "complete (GPU_OK line not seen in the log)"
    if status == "cancelled":
        return "infra", "cancelled externally"
    fl = failure.lower()
    if re.search(r"time ?limit|timeout|timed out|exceeded the maximum|maximum run ?time", fl):
        return "code", "run-time limit: " + failure[:200]
    if info["traceback"]:
        return "code", "traceback: " + (info["error_line"] or failure)[:250]
    if re.search(r"memory|oom|killed", fl) and not info["traceback"]:
        return "infra", "machine OOM/killed: " + failure[:200]
    if not info["gpu_ok"]:
        return "infra", "error before gpu_guard ran: " + (failure or "no log")[:200]
    return "code", "non-zero exit after GPU_OK: " + (failure or info["tail"][-200:])[:250]


def parse_push(out):
    """CLI push output -> (kind, detail). kind: ok | gpu_limit | no_rules | rate | config | transient."""
    o = out or ""; ol = o.lower()
    if "successfully pushed" in ol:
        if re.search(r"not valid (dataset|competition|kernel|model) sources", ol):
            return "config", o.strip()[-400:]
        m = re.search(r"version (\d+) successfully", ol)
        return "ok", int(m.group(1)) if m else None
    if "maximum batch gpu session count" in ol: return "gpu_limit", o.strip()[-200:]
    if "accept this competition" in ol or "accept the competition" in ol: return "no_rules", o.strip()[-200:]
    if "rate limit" in ol or "429" in ol or "too many requests" in ol: return "rate", o.strip()[-200:]
    if re.search(r"not valid|invalid|does not exist|not found|no such file|code_file|kernel-metadata", ol):
        return "config", o.strip()[-400:]
    return "transient", (o.strip()[-300:] or "empty push output")


# ------------------------------------------------------------------------------------------------------------- staging
SLUG_RE = re.compile(r"[^a-z0-9-]+")


def make_slug(*parts):
    s = SLUG_RE.sub("-", "-".join(str(p) for p in parts if p != "").lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return s[:50].strip("-")


def guard_header(expect, job_id="", tier="", params=None, guard_file=GUARD_FILE, gpu_name=None):
    src = open(guard_file).read()
    h = ["# ---- prepended by kaggle_ops/gpu_dispatch.py (GPU policy: RTX / L4 x4 only, guard checks count AND name) ----",
         src, f"_gpu_guard({int(expect)}, expect_name={json.dumps(gpu_name)})",
         "import os as _gd_os",
         f"_gd_os.environ['GPU_JOB_ID'] = {json.dumps(str(job_id))}",
         f"_gd_os.environ['GPU_TIER'] = {json.dumps(str(tier))}",
         f"_gd_os.environ['GPU_JOB_PARAMS'] = {json.dumps(json.dumps(params if params is not None else {}, sort_keys=True))}",
         "# ---- end of gpu_dispatch header ----", ""]
    return "\n".join(h)


def inject_py(code, header):
    lines = code.splitlines(keepends=True)
    fut = [i for i, l in enumerate(lines) if l.startswith("from __future__")]
    k = fut[-1] + 1 if fut else 0
    return "".join(lines[:k]) + ("\n" if k and not lines[k - 1].endswith("\n") else "") + header + "".join(lines[k:])


def inject_ipynb(nb_text, header):
    nb = json.loads(nb_text)
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": header.splitlines(keepends=True)}
    nb["cells"] = [cell] + list(nb.get("cells", []))
    return json.dumps(nb, indent=1)


def stage(kdir, dest, acc, slug, tier, job_id="", params=None, expect=True, guard_file=GUARD_FILE, public=None):
    """Copy kernel dir `kdir` to `dest`, rewrite kernel-metadata.json for (acc, slug, tier) and prepend the guard.
    public=True/False overrides is_private (outputs mounted by other accounts' CPU jobs need a PUBLIC kernel)."""
    if os.path.exists(dest): shutil.rmtree(dest)
    shutil.copytree(kdir, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints"))
    mp = os.path.join(dest, "kernel-metadata.json"); meta = json.load(open(mp))
    # A96 (05/12): drop every OTHER tier's grant competition first. build.py writes gemma-4 (the L4 grant) into the base
    # metadata; merging it with the RTX grant made Kaggle start every "RTX" extraction kernel on T4 x2 (29/29 on 04/12).
    tier_comps = {t["competition"] for t in TIERS if t.get("competition")} | GRANT_COMPETITIONS
    comps = [c for c in (meta.get("competition_sources") or []) if c not in tier_comps]
    if tier.get("competition"): comps.append(tier["competition"])
    meta.update(id=f"{acc}/{slug}", title=slug, enable_gpu=True, enable_tpu=False, machine_shape=tier["machine_shape"],
                competition_sources=comps)
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        meta[k] = list(meta.get(k) or [])
    if public is not None: meta["is_private"] = not public
    json.dump(meta, open(mp, "w"), indent=1)
    cf = os.path.join(dest, meta["code_file"]); code = open(cf).read()
    hdr = guard_header(tier["gpus"] if expect else 0, job_id, tier["tier"], params, guard_file,
                       tier.get("gpu_name") if expect else None)
    open(cf, "w").write(inject_ipynb(code, hdr) if cf.endswith(".ipynb") else inject_py(code, hdr))
    return dest


MAX_CODE_BYTES = 1_000_000                  # Kaggle refuses scripts > ~1 MiB (1 034 247 B passed, 1 095 372 B -> HTTP 400)


def _compile_code(path):
    """Compile a staged .py / .ipynb without running it. Notebook magics (%, !) are skipped. -> error text or ''."""
    src = open(path).read()
    try:
        if path.endswith(".ipynb"):
            for i, c in enumerate(json.loads(src).get("cells", [])):
                if c.get("cell_type") != "code": continue
                code = "".join(c.get("source", []))
                code = "\n".join("" if l.lstrip().startswith(("%", "!")) else l for l in code.splitlines())
                compile(code, f"{os.path.basename(path)}[cell {i}]", "exec")
        else:
            compile(src, os.path.basename(path), "exec")
    except SyntaxError as e:
        return f"SyntaxError {e.filename}:{e.lineno}: {e.msg}"
    return ""


def preflight(kdir, tiers, work, guard_file=GUARD_FILE, expect=True):
    """Stage the kernel for every tier into `work` and check what Kaggle would receive. Returns a list of problems
    (empty = OK). Checks: metadata readable + code file present; machine_shape == tier; EXACTLY the tier's grant
    competition (none for T4) -- A96; enable_gpu; guard header with the tier's GPU count + name; the staged code
    compiles; code size <= ~1 MiB; dataset/kernel sources look like owner/slug."""
    probs = []
    mp = os.path.join(kdir, "kernel-metadata.json")
    if not os.path.exists(mp): return [f"{kdir}: kernel-metadata.json missing"]
    try:
        meta0 = json.load(open(mp))
    except Exception as e:
        return [f"kernel-metadata.json is not valid JSON: {e}"]
    cf0 = os.path.join(kdir, meta0.get("code_file") or "")
    if not meta0.get("code_file") or not os.path.isfile(cf0): return [f"code_file {meta0.get('code_file')!r} missing"]
    for k in ("dataset_sources", "kernel_sources"):
        bad = [x for x in meta0.get(k) or [] if not re.fullmatch(r"[\w.-]+/[\w.-]+", str(x))]
        if bad: probs.append(f"{k} not owner/slug: {bad}")
    grants = {t["competition"] for t in TIERS if t.get("competition")} | GRANT_COMPETITIONS
    for t in tiers:
        try:
            d = stage(kdir, os.path.join(work, t["tier"]), "preflight", f"preflight-{t['tier']}", t, "preflight", {},
                      expect, guard_file)
        except Exception as e:
            probs.append(f"[{t['tier']}] stage failed: {e}"); continue
        m = json.load(open(os.path.join(d, "kernel-metadata.json")))
        g = [c for c in m.get("competition_sources", []) if c in grants]
        want = [t["competition"]] if t.get("competition") else []
        if m.get("machine_shape") != t["machine_shape"]: probs.append(f"[{t['tier']}] machine_shape {m.get('machine_shape')}")
        if g != want: probs.append(f"[{t['tier']}] grant competitions {g} != {want} (A96: two grants -> T4)")
        if not m.get("enable_gpu"): probs.append(f"[{t['tier']}] enable_gpu is not true")
        cf = os.path.join(d, m["code_file"]); code = open(cf).read()
        if expect and f"_gpu_guard({t['gpus']}, expect_name={json.dumps(t['gpu_name'])})" not in code:
            probs.append(f"[{t['tier']}] guard header missing / wrong")
        err = _compile_code(cf)
        if err: probs.append(f"[{t['tier']}] {err}")
        if len(code.encode()) > MAX_CODE_BYTES: probs.append(f"[{t['tier']}] code {len(code.encode())} B > ~1 MiB")
    return sorted(set(probs), key=probs.index)


# ------------------------------------------------------------------------------------------------------- slot book
class SlotBook:
    """Shared per-account GPU slot book ($SP/gpu_slots.json, fcntl lock). Entries: slots[acc] = [{ref, owner, tier, t}];
    cool[acc] = until (after 'Maximum batch GPU session count'); no_rules[acc] = [tiers]. orchestrate.py 'l4' sessions
    (CPU work on an L4x4 VM, pushed/running in a state file touched in the last 24 h) count as occupied slots too."""

    def __init__(self, path=None, orch_dir=None, cap=GPU_SLOTS, clock=time.time):
        self.path = path or os.path.join(sp_dir(), "gpu_slots.json"); self.lock = self.path + ".lock"
        self.orch_dir = orch_dir; self.cap = cap; self.clock = clock; self._ext = (0.0, {})

    @contextlib.contextmanager
    def _locked(self, write=True):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.lock, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                try:
                    d = json.load(open(self.path))
                except (OSError, ValueError):
                    d = {}
                for k in ("slots", "cool", "no_rules"): d.setdefault(k, {})
                yield d
                if write: atomic_json(self.path, d)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def external(self):
        """acc -> number of orchestrate.py GPU-VM ('l4' kind) sessions pushed/running (read-only; cached 60 s)."""
        if not self.orch_dir or not os.path.isdir(self.orch_dir): return {}
        t, c = self._ext
        if self.clock() - t < 60: return c
        c = collections.Counter()
        for fn in os.listdir(self.orch_dir):
            p = os.path.join(self.orch_dir, fn)
            if not (fn.startswith("state_") and fn.endswith(".json")) or time.time() - os.path.getmtime(p) > 86400: continue
            try:
                for s in json.load(open(p)).get("sessions", []):
                    if s.get("kind") == "l4" and s.get("status") in ("pushed", "running") and s.get("acc"): c[s["acc"]] += 1
            except (OSError, ValueError):
                pass
        self._ext = (self.clock(), dict(c)); return self._ext[1]

    def used(self, acc, d=None):
        if d is None:
            with self._locked(write=False) as d: return self.used(acc, d)
        now = self.clock()
        return sum(1 for e in d["slots"].get(acc, []) if now - e["t"] < MAX_SESSION_S) + self.external().get(acc, 0)

    def free(self, acc):
        with self._locked(write=False) as d:
            if d["cool"].get(acc, 0) > self.clock(): return 0
            return max(0, self.cap - self.used(acc, d))

    def acquire(self, acc, ref, owner, tier):
        with self._locked() as d:
            L = d["slots"].setdefault(acc, [])
            if any(e["ref"] == ref for e in L): return True
            if d["cool"].get(acc, 0) > self.clock() or self.used(acc, d) >= self.cap: return False
            L.append({"ref": ref, "owner": owner, "tier": tier, "t": self.clock()}); return True

    def ensure(self, acc, ref, owner, tier):
        """Re-attach a live session's slot on resume (even above cap: the session is real)."""
        with self._locked() as d:
            L = d["slots"].setdefault(acc, [])
            if not any(e["ref"] == ref for e in L): L.append({"ref": ref, "owner": owner, "tier": tier, "t": self.clock()})

    def release(self, ref):
        with self._locked() as d:
            for acc in list(d["slots"]):
                d["slots"][acc] = [e for e in d["slots"][acc] if e["ref"] != ref]
                if not d["slots"][acc]: del d["slots"][acc]

    def owned(self, owner):
        with self._locked(write=False) as d:
            return [(acc, e["ref"]) for acc, L in d["slots"].items() for e in L if e["owner"] == owner]

    def cooldown(self, acc, s=GPU_LIMIT_COOLDOWN_S):
        with self._locked() as d: d["cool"][acc] = max(d["cool"].get(acc, 0), self.clock() + s)

    def mark_no_rules(self, acc, tier):
        with self._locked() as d:
            L = d["no_rules"].setdefault(acc, [])
            if tier not in L: L.append(tier)

    def no_rules(self, acc, tier):
        if acc in NO_RULES.get(tier, ()): return True
        with self._locked(write=False) as d: return tier in d["no_rules"].get(acc, [])

    def snapshot(self):
        with self._locked(write=False) as d: return json.loads(json.dumps(d))

    def cleanup(self, status_fn, min_age_s=120.0):
        """Release entries whose session Kaggle reports terminal (complete/error/cancelled). status_fn(acc, slug) -> str."""
        freed = []
        for acc, L in self.snapshot()["slots"].items():
            for e in L:
                if self.clock() - e["t"] < min_age_s: continue
                try:
                    st = status_fn(acc, e["ref"].split("/", 1)[1])
                except Exception:
                    continue
                if st in ("complete", "error", "cancelled"):
                    self.release(e["ref"]); freed.append((e["ref"], st))
        return freed


# ------------------------------------------------------------------------------------------------------ Kaggle backend
class RateLimited(Exception):
    pass


class KaggleGPU:
    """Real Kaggle. CLI calls (push, output) via orchestrate.KaggleBackend._k (kag.sh + shared gate); SDK calls via a
    KaggleClient built from the token read in-process (never printed), each preceded by the same shared gate."""

    def __init__(self, sp=None, gate_dir=None):
        from kaggle_ops.orchestrate import KaggleBackend
        self.sp = sp or sp_dir()
        self.kb = KaggleBackend(os.path.join(self.sp, "kag.sh"), gate_dir or os.path.join(self.sp, "orch"))
        os.makedirs(self.kb.scratch, exist_ok=True)
        self._c = {}

    def _client(self, acc):
        if acc not in self._c:
            from kagglesdk import KaggleClient
            tok = None
            with open(os.path.join(self.sp, "secrets", "accounts.tsv")) as f:
                for ln in f:
                    p = ln.rstrip("\n").split("\t")
                    if p[0].strip() == acc and len(p) > 1: tok = p[1].strip()
            if not tok: raise RuntimeError(f"no token for {acc}")
            self._c[acc] = KaggleClient(api_token=tok)
        return self._c[acc]

    def _sdk(self, acc, fn):
        import requests
        self.kb._gate()
        try:
            return fn(self._client(acc))
        except requests.exceptions.HTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code == 429 or "429" in str(e) or "rate limit" in str(e).lower():
                self.kb._gate(cooldown=True); raise RateLimited(str(e)[:200])
            raise

    def push(self, acc, kdir):
        return self.kb._k(acc, "kernels", "push", "-p", kdir, timeout=300)

    def session_id(self, acc, slug, version=None):
        from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest

        def f(c):
            q = ApiDownloadKernelOutputRequest(); q.owner_slug = acc; q.kernel_slug = slug
            if version: q.version_number = int(version)
            http = c._http_client; http._init_session()
            req = http._prepare_request("kernels.KernelsApiService", "DownloadKernelOutput", q)
            r = http._session.send(req, allow_redirects=False, timeout=60)
            if r.status_code == 429: raise __import__("requests").exceptions.HTTPError("429", response=r)
            m = re.search(r"download_zip/(\d+)", r.headers.get("Location", ""))
            return int(m.group(1)) if m else None
        return self._sdk(acc, f)

    def status(self, acc, slug):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest

        def f(c):
            q = ApiGetKernelSessionStatusRequest(); q.user_name = acc; q.kernel_slug = slug
            r = c.kernels.kernels_api_client.get_kernel_session_status(q)
            return str(r.status).split(".")[-1].lower(), (r.failure_message or "")
        try:
            k, msg = self._sdk(acc, f)
        except RateLimited:
            return "unknown", "rate limited"
        except Exception as e:
            return "unknown", str(e)[:200]
        if k.startswith("complete"): return "complete", msg
        if k.startswith("error"): return "error", msg
        if k.startswith("cancel"): return "cancelled", msg
        if k.startswith("running"): return "running", msg
        if k.startswith("queued") or k.startswith("new"): return "queued", msg
        return "unknown", msg

    def log(self, acc, slug, sid, live=False, budget_s=20.0):
        """Session log as raw text. live=True: read the SSE stream for at most budget_s (it replays from the start)."""
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest, \
            ApiListKernelSessionOutputRequest
        if sid:
            def f(c):
                q = ApiGetKernelSessionLogsStreamRequest(); q.kernel_session_id = int(sid); q.wait_for_logs_url_seconds = 5
                http = c._http_client; http._init_session()
                req = http._prepare_request("kernels.KernelsApiService", "GetKernelSessionLogsStream", q)
                r = http._session.send(req, stream=True, timeout=(15, 10))
                if r.status_code != 200: r.close(); return ""
                out, t0 = [], time.time()
                try:
                    for ln in r.iter_lines(decode_unicode=True):
                        if ln is None: continue
                        out.append(ln)
                        if "END_OF_LOG" in ln or time.time() - t0 > budget_s: break
                        if live and ("GPU_OK" in ln or "NO_GPU" in ln) and len(out) > 1: break
                except Exception:
                    pass
                finally:
                    r.close()
                return "\n".join(out)
            try:
                t = self._sdk(acc, f)
                if t or live: return t
            except Exception:
                if live: return ""
        def g(c):
            q = ApiListKernelSessionOutputRequest(); q.user_name = acc; q.kernel_slug = slug
            return c.kernels.kernels_api_client.list_kernel_session_output(q).log or ""
        try:
            return self._sdk(acc, g)
        except Exception:
            return ""

    def cancel(self, acc, sid):
        from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest

        def f(c):
            q = ApiCancelKernelSessionRequest(); q.kernel_session_id = int(sid)
            return c.kernels.kernels_api_client.cancel_kernel_session(q).error_message or ""
        return self._sdk(acc, f)

    def output(self, acc, slug, dest):
        os.makedirs(dest, exist_ok=True)
        return self.kb._k(acc, "kernels", "output", f"{acc}/{slug}", "-p", dest, "-o", timeout=3600)


# ------------------------------------------------------------------------------------------------------- dispatcher
class Dispatcher:
    def __init__(self, state_path, backend, slots, pool, out_dir=None, tag="gd", owner=None, no_output_s=NO_OUTPUT_S,
                 poll_s=60.0, tick=10.0, replicate=True, ledger=LEDGER, clock=time.time, sleep=time.sleep, tiers=TIERS,
                 attempts_per_tier=ATTEMPTS_PER_TIER, max_polls_per_min=20, stage_root=None, log=None, threads=True,
                 guard_file=GUARD_FILE, max_cycles=MAX_CYCLES, t4_only=None, t4_overflow=T4_OVERFLOW, preflight=True,
                 quota_h=WEEK_QUOTA_H, quota_reset=QUOTA_RESET):
        self.sp_path = state_path; self.b = backend; self.slots = slots; self.out_dir = out_dir; self.tag = tag
        self.no_output_s = no_output_s; self.poll_s = poll_s; self.tick = tick; self.replicate = replicate
        self.ledger = ledger; self.clock = clock; self.sleep = sleep; self.tiers = tiers; self.apt = attempts_per_tier
        self.max_polls = max_polls_per_min; self.polls = []; self.threads = threads; self.guard_file = guard_file
        self.max_cycles = max_cycles; self.t4_overflow = t4_overflow; self.do_preflight = preflight
        self.t4_only = set(T4_ONLY if t4_only is None else t4_only)
        self.quota_h = quota_h; self.quota_reset = quota_reset; self._qc = (None, None)
        self.ti = {t["tier"]: i for i, t in enumerate(self.tiers)}
        self.stage_root = stage_root or os.path.join(os.path.dirname(os.path.abspath(state_path)), "gd_stage")
        self.logf = log or (lambda m: print(f"[gpu_dispatch {time.strftime('%H:%M:%S')}] {m}", flush=True))
        self._lock = threading.RLock(); self._dl = {}
        if os.path.exists(state_path):
            self.st = json.load(open(state_path)); self.logf(f"resume {state_path}: {self._counts()}")
        else:
            self.st = {"tag": tag, "owner": owner or f"{tag}:{os.path.abspath(state_path)}", "created": clock(),
                       "pool": list(pool), "out_dir": out_dir, "jobs": []}
        if pool: self.st["pool"] = list(pool)
        self.owner = self.st["owner"]
        self._reconcile()

    # -- state helpers
    def _counts(self):
        return dict(collections.Counter(j["status"] for j in self.st["jobs"]))

    def save(self):
        with self._lock: atomic_json(self.sp_path, self.st)

    def add_jobs(self, jobs):
        have = {j["id"] for j in self.st["jobs"]}
        for j in jobs:
            if j["id"] in have: continue
            self.st["jobs"].append({"id": str(j["id"]), "kdir": os.path.abspath(j["kdir"]), "params": j.get("params"),
                                    "label": j.get("label", str(j["id"])), "expect_min": j.get("expect_min"),
                                    "download": j.get("download", True), "expect_gpus": j.get("expect_gpus", True),
                                    "public": j.get("public"), "t4_ok": bool(j.get("t4_ok")), "cycle": 0,
                                    "status": "queued", "need": True, "tier_idx": self._first_tier(j), "tier_tries": 0,
                                    "push_errs": 0, "attempts": [], "avoid": []})
        self.save()

    def _live(self, job):
        return [a for a in job["attempts"] if a["state"] in LIVE]

    def _reconcile(self):
        """Resume: slots of this owner without a live attempt are released; live attempts get their slot back."""
        live = {a["ref"]: a for j in self.st["jobs"] for a in j["attempts"] if a["state"] in LIVE}
        for acc, ref in self.slots.owned(self.owner):
            if ref not in live: self.slots.release(ref)
        for a in live.values():
            self.slots.ensure(a["acc"], a["ref"], self.owner, a["tier"])
            if a["state"] == "downloading": a["state"] = "pushed"; a["next_poll"] = 0      # re-check + re-download

    def _ledger(self, job, a):
        rec = {"account": a["acc"], "kernel": a["ref"], "start_utc": utc(a["t_push"]),
               "wall_min": round((a["t_end"] - a["t_push"]) / 60.0, 2), "gpus": a.get("gpus"), "task": job["label"],
               "machine": a["machine"], "tier": a["tier"], "attempt": a["n"], "tier_attempt": a["k"],
               "queue_s": round((a.get("t_gpu_ok") or a["t_end"]) - a["t_push"], 1),
               "run_s": round(a["t_end"] - a["t_gpu_ok"], 1) if a.get("t_gpu_ok") else 0.0, "t_end": round(a["t_end"], 1),
               "outcome": a["outcome"], "reason": a.get("reason", ""), "job": job["id"], "tag": self.st["tag"],
               "sid": a.get("sid"), "replica": a.get("replica", False), "gpu_names": a.get("gpu_names", [])}
        if not self.ledger: return
        with open(self.ledger, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX); f.write(json.dumps(rec) + "\n"); f.flush(); fcntl.flock(f, fcntl.LOCK_UN)

    # -- eligibility
    def _eligible(self, acc, tier):
        if (tier["tier"] == "t4") != (acc in self.t4_only): return False     # T4-only accounts <-> T4 tier
        return not self.slots.no_rules(acc, tier["tier"])

    def _tier_possible(self, tier):
        return any(self._eligible(a, tier) for a in self.st["pool"])

    def _first_tier(self, j):
        if j.get("t4_ok") and "t4" in self.ti and self._tier_possible(self.tiers[self.ti["t4"]]): return self.ti["t4"]
        return self.ti["rtx"] if "rtx" in self.ti else 0

    def _fail(self, job, why):
        if not self._live(job):
            job.update(status="failed", need=False, error=f"all tiers exhausted ({why})")
            self.logf(f"FAILED {job['id']}: all tiers exhausted ({why})")
        return False

    def _advance_tier(self, job, why):
        """t4 -> rtx; rtx -> PREFLIGHT -> l4; l4 -> (cycle + 1) -> rtx. Tiers no pool account may use are skipped."""
        cur = self.tiers[job["tier_idx"]]["tier"]; job["tier_tries"] = 0
        if cur == "rtx" and self.do_preflight and not self._preflight(job, "after RTX attempts"): return False
        if cur == "l4":
            job["cycle"] = job.get("cycle", 0) + 1
            if self.max_cycles and job["cycle"] >= self.max_cycles:
                return self._fail(job, f"{why}; {job['cycle']} RTX/L4 cycle(s)")
        nxt = {"t4": "rtx", "rtx": "l4", "l4": "rtx"}[cur]
        for _ in range(3):
            if nxt in self.ti and self._tier_possible(self.tiers[self.ti[nxt]]): break
            if nxt == "l4":
                job["cycle"] = job.get("cycle", 0) + 1
                if self.max_cycles and job["cycle"] >= self.max_cycles:
                    return self._fail(job, f"{why}; {job['cycle']} cycle(s), no account may use l4")
            nxt = "l4" if nxt == "rtx" else "rtx"
        else:
            return self._fail(job, f"{why}; no account in the pool may use rtx or l4")
        if nxt == cur == "rtx" and self.do_preflight and not self._preflight(job, "RTX only (no L4 account)"): return False
        job["tier_idx"] = self.ti[nxt]
        self.logf(f"{job['id']}: next tier {nxt} (cycle {job.get('cycle', 0)}; {why})")
        return True

    def _preflight(self, job, when):
        """Automatic check of the code + metadata a push would send (user rule: after the RTX attempts fail, check the
        code for any mistake before switching to L4). A problem stops the job: code_error + ERROR.log, no more GPU time."""
        tiers = [t for t in self.tiers if t["tier"] in BIG or job.get("t4_ok")]
        probs = preflight(job["kdir"], tiers, os.path.join(self.stage_root, "_preflight", job["id"]), self.guard_file,
                          job.get("expect_gpus", True))
        reasons = collections.Counter((a.get("reason") or a.get("outcome") or "")[:40] for a in job["attempts"]
                                      if a.get("state") == "done")
        if probs:
            msg = f"preflight ({when}) found problem(s): " + " | ".join(probs)
            job.update(status="code_error", need=False, error=msg); self._write_error(job, msg)
            self.logf(f"PREFLIGHT FAILED {job['id']}: {msg[:300]}"); return False
        self.logf(f"preflight ({when}) {job['id']}: code + metadata OK; failures so far {dict(reasons)}")
        job.setdefault("preflights", []).append({"when": when, "t": self.clock(), "ok": True})
        return True

    # -- weekly GPU quota (30 GPU-h / account; not readable through the API -> ledger + live attempts)
    def _quota_used(self, acc):
        now = self.clock(); since = week_start(now, self.quota_reset)
        try: sig = (os.path.getmtime(self.ledger), os.path.getsize(self.ledger), int(since))
        except (OSError, TypeError): sig = (None, None, int(since))
        if self._qc[0] != sig: self._qc = (sig, quota_used(self.ledger, since))
        live = sum((now - a["t_gpu_ok"]) / 3600.0 * TIER_GPUS.get(a["tier"], 1) for j in self.st["jobs"]
                   for a in j["attempts"] if a["acc"] == acc and a["state"] in LIVE and a.get("t_gpu_ok"))
        return self._qc[1].get(acc, 0.0) + live

    def _quota_ok(self, acc, tier, job):
        if not self.quota_h: return True
        need = float(job.get("expect_min") or 60) / 60.0 * tier["gpus"]
        return self._quota_used(acc) + need <= self.quota_h

    # -- push
    def _push(self, job, now, replica=False, big_waiting=False):
        if self.do_preflight and not job.get("preflights") and not job["attempts"]:
            if not self._preflight(job, "before the first push"): return "code_error"
        tier = self.tiers[job["tier_idx"]]
        if not self._tier_possible(tier):
            if not self._advance_tier(job, f"no account in the pool may use {tier['tier']}"): return "none"
            tier = self.tiers[job["tier_idx"]]
        used_by_job = {a["acc"] for a in job["attempts"]}
        live_accs = {a["acc"] for a in self._live(job)}
        cand = [a for a in self.st["pool"] if self._eligible(a, tier) and a not in live_accs and self.slots.free(a) > 0]
        if not cand and tier["tier"] == "t4" and not replica:
            big = self.tiers[self.ti["rtx"]]
            idle = any(self._eligible(a, big) and self.slots.free(a) > 0 for a in self.st["pool"])
            if self.t4_overflow and idle and not big_waiting:
                job["tier_idx"] = self.ti["rtx"]; job["tier_tries"] = 0
                self.logf(f"{job['id']}: T4 slots full, big-GPU slot idle -> RTX/L4 cycle")
                return self._push(job, now)
            return "noslot_t4"
        if cand:
            ok = [a for a in cand if self._quota_ok(a, tier, job)]
            if not ok:
                if not job.get("quota_wait"):
                    self.logf(f"{job['id']}: free {tier['tier']} slots only on accounts without weekly GPU quota left "
                              f"({', '.join(cand[:5])}); waiting")
                job["quota_wait"] = True
            cand = ok
        if not cand: return "noslot"
        job.pop("quota_wait", None)
        cand.sort(key=lambda a: (a in job["avoid"], a in used_by_job, self.st["pool"].index(a)))
        acc = cand[0]
        k = 1 + sum(1 for a in job["attempts"] if a["tier"] == tier["tier"])
        slug = make_slug(self.st["tag"], job["id"], f"{tier['tier']}{k}")
        ref = f"{acc}/{slug}"
        if not self.slots.acquire(acc, ref, self.owner, tier["tier"]): return "noslot"
        a = {"n": len(job["attempts"]) + 1, "k": k, "acc": acc, "slug": slug, "ref": ref, "tier": tier["tier"],
             "machine": tier["machine_shape"], "state": "pushing", "t_push": now, "replica": replica, "next_poll": 0}
        job["attempts"].append(a); self.save()
        try:
            kdir = stage(job["kdir"], os.path.join(self.stage_root, slug), acc, slug, tier, job["id"], job.get("params"),
                         job.get("expect_gpus", True), self.guard_file, job.get("public"))
            out = self.b.push(acc, kdir)
        except Exception as e:
            out = f"push exception: {e}"
        kind, det = parse_push(out)
        if kind == "ok":
            a.update(state="pushed", ver=det, t_push=self.clock(), next_poll=self.clock() + min(60.0, self.poll_s))
            job.update(status="active", need=False if not replica else job["need"])
            self.logf(f"push {ref} [{tier['tier']} try {job['tier_tries'] + 1}/{self.apt}{' replica' if replica else ''}] "
                      f"job {job['id']}")
            self.save(); return "ok"
        job["attempts"].remove(a); self.slots.release(ref)
        if kind == "gpu_limit":
            self.slots.cooldown(acc); self.logf(f"{acc}: GPU session limit reached -> cooldown, job {job['id']} elsewhere")
        elif kind == "no_rules":
            self.slots.mark_no_rules(acc, tier["tier"]); self.logf(f"{acc}: competition rules not accepted for {tier['tier']}")
        elif kind == "rate":
            self.logf("rate limited on push -> pause"); self.save(); return "rate"
        elif kind == "config":
            job.update(status="code_error", need=False, error="push rejected (config): " + det)
            self._write_error(job, job["error"]); self.logf(f"CODE/CONFIG ERROR {job['id']}: {det[:200]}")
        else:
            job["push_errs"] += 1; job["avoid"].append(acc)
            self.logf(f"push error {ref} ({job['push_errs']}/{MAX_PUSH_ERRORS}): {det[:200]}")
            if job["push_errs"] >= MAX_PUSH_ERRORS and not self._live(job):
                job.update(status="failed", need=False, error="push errors: " + det[:300])
        self.save(); return kind

    def _write_error(self, job, text):
        if not self.out_dir: return
        d = os.path.join(self.out_dir, job["id"]); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "ERROR.log"), "w").write(text + "\n")

    # -- end of an attempt
    def _end(self, job, a, cat, reason, cancel=False, outcome=None):
        if cancel and a.get("sid"):
            try:
                em = self.b.cancel(a["acc"], a["sid"])
                if em: reason += f" (cancel: {em[:80]})"
            except Exception as e:
                reason += f" (cancel failed: {str(e)[:80]})"
        a.update(state="done", outcome=outcome or {"ok": "ok", "infra": "infra", "code": "code_error"}.get(cat, cat),
                 reason=reason, t_end=self.clock())
        self.slots.release(a["ref"]); self._ledger(job, a)
        self.logf(f"end {a['ref']} job {job['id']}: {a['outcome']} {reason[:160]}")
        if job["status"] in TERMINAL_JOB: return
        others = [o for o in self._live(job) if o is not a]
        if cat == "ok":
            job.update(status="done", need=False, winner=a["ref"], tier_done=a["tier"],
                       result_dir=a.get("result_dir"))
            for o in others: self._end(job, o, "replica", f"lost to {a['ref']} (D33)", cancel=True, outcome="cancelled_replica")
        elif cat == "code":
            job.update(status="code_error", need=False, error=f"{a['ref']}: {reason}")
            self._write_error(job, f"{a['ref']} ({a['machine']}): {reason}\n\n--- log tail ---\n{a.get('tail', '')}")
            for o in others: self._end(job, o, "replica", "sibling hit a code error", cancel=True, outcome="cancelled_replica")
        elif cat == "infra":
            if others: return                               # a replica is still alive: let it run
            if a["tier"] == self.tiers[min(job["tier_idx"], len(self.tiers) - 1)]["tier"]:
                job["tier_tries"] += 1
            job["need"] = True
            if job["tier_tries"] >= self.apt:
                self._advance_tier(job, f"{self.apt} failed attempts on {a['tier']}")

    # -- poll one attempt
    def _poll(self, job, a, now):
        if a["state"] == "pushing":          # crashed between state save and push: does the kernel exist?
            st, msg = self.b.status(a["acc"], a["slug"])
            if st == "unknown":
                a["pushing_checks"] = a.get("pushing_checks", 0) + 1; a["next_poll"] = now + 30.0
                if re.search(r"404|not found|denied|403", msg or "", re.I) or a["pushing_checks"] >= 3:
                    job["attempts"].remove(a); self.slots.release(a["ref"]); job["need"] = not self._live(job)
                return
            a["state"] = "pushed"
        if not a.get("sid"):
            try:
                a["sid"] = self.b.session_id(a["acc"], a["slug"], a.get("ver"))
            except Exception:
                pass
        st, fail = self.b.status(a["acc"], a["slug"])
        a["last_status"] = st
        deadline = a["t_push"] + self.no_output_s
        a["next_poll"] = (min(now + max(self.poll_s, WAIT_POLL_S), deadline + 1.0) if a["state"] == "pushed" and now < deadline
                          else now + self.poll_s)
        if st == "unknown": return
        if st in ("queued", "running"):
            if st == "running" and not a.get("t_run"): a["t_run"] = now
            if a["state"] == "pushed" and st == "running":
                info = parse_log(self.b.log(a["acc"], a["slug"], a.get("sid"), live=True))
                if info["no_gpu"]:
                    a["tail"] = info["tail"]; return self._end(job, a, "infra", "no_gpu " + info["no_gpu_msg"], cancel=True)
                if info["gpu_ok"] and wrong_gpu(a.get("tier"), info["gpu_names"]):      # belt and braces over the guard
                    a["tail"] = info["tail"]
                    return self._end(job, a, "infra", "no_gpu wrong GPU " + " | ".join(info["gpu_names"])[:120], cancel=True)
                if info["gpu_ok"]:
                    a.update(state="running", t_gpu_ok=now, gpus=info["gpus"], gpu_names=info["gpu_names"])
                    self.logf(f"GPU_OK {a['ref']}: {info['gpus']} x {info['gpu_names'][:1]}"); return
            if a["state"] == "pushed" and now - a["t_push"] >= self.no_output_s:
                return self._end(job, a, "infra", f"no output {int(now - a['t_push'])} s after push ({st})", cancel=True,
                                 outcome="stuck")
            if a["state"] == "running":            # slow down polling of long runs
                med = self._median_run()
                exp = (job.get("expect_min") or 0) * 60 or med or 600
                rem = max(0.0, exp - (now - a["t_gpu_ok"]))
                a["next_poll"] = now + max(self.poll_s, 120.0, min(600.0, 0.25 * rem))
            return
        # terminal
        info = parse_log(self.b.log(a["acc"], a["slug"], a.get("sid"), live=False))
        a["tail"] = info["tail"]
        if info["gpu_ok"] and not a.get("t_gpu_ok"):
            a.update(t_gpu_ok=a.get("t_run") or now, gpus=info["gpus"], gpu_names=info["gpu_names"])
        cat, reason = judge(st, info, fail, tier=a.get("tier"))
        if cat == "ok" and job.get("download", True) and self.out_dir:
            a["state"] = "downloading"; self.save(); return self._download(job, a, st, info, fail)
        return self._end(job, a, cat, reason or st)

    def _download(self, job, a, st, info, fail):
        dest = os.path.join(self.out_dir, job["id"]); a["result_dir"] = dest

        def work():
            tmp = dest + f".part_{a['slug']}"
            if os.path.exists(tmp): shutil.rmtree(tmp)
            out = ""
            try:
                out = self.b.output(a["acc"], a["slug"], tmp)
            except Exception as e:
                out = str(e)
            with self._lock:
                if a["state"] == "done":                      # ended meanwhile (lost to a winner, D33): not imported
                    shutil.rmtree(tmp, ignore_errors=True); return
                marker = None
                mp = os.path.join(tmp, "gpu_guard.json")
                if os.path.exists(mp):
                    try: marker = json.load(open(mp))
                    except ValueError: marker = None
                cat, reason = judge(st, info, fail, marker)
                if job["status"] in TERMINAL_JOB:           # another copy already won (D33): not imported
                    shutil.rmtree(tmp, ignore_errors=True)
                    return self._end(job, a, "replica", "finished after the winner", outcome="cancelled_replica")
                got = os.path.isdir(tmp) and len(os.listdir(tmp)) > 0
                if cat == "ok" and not got:                      # download failed: retry at the next poll (3 x)
                    a["dl_err"] = (out or "")[-200:]; a["dl_tries"] = a.get("dl_tries", 0) + 1
                    a["state"] = "pushed"; a["next_poll"] = self.clock() + self.poll_s
                    if a["dl_tries"] >= 3: return self._end(job, a, "infra", "output download failed: " + a["dl_err"])
                    self.save(); return
                if cat == "ok":
                    if os.path.exists(dest): shutil.rmtree(dest)
                    os.replace(tmp, dest)
                    json.dump({k: a.get(k) for k in ("ref", "sid", "tier", "machine", "gpus", "gpu_names", "t_push",
                                                      "t_gpu_ok")} | {"job": job["id"], "params": job.get("params")},
                              open(os.path.join(dest, ".gpu_dispatch.json"), "w"), indent=1)
                self._end(job, a, cat, reason or "complete")
                self.save()
        if self.threads:
            th = threading.Thread(target=work, daemon=True); self._dl[a["ref"]] = th; th.start()
        else:
            work()

    def _median_run(self):
        rs = [a["t_end"] - a["t_gpu_ok"] for j in self.st["jobs"] for a in j["attempts"]
              if a.get("outcome") == "ok" and a.get("t_gpu_ok")]
        return statistics.median(rs) if len(rs) >= 3 else None

    def _replicate_stragglers(self, now):
        if not self.replicate or any(j["need"] and j["status"] not in TERMINAL_JOB for j in self.st["jobs"]): return
        med = self._median_run()
        for j in self.st["jobs"]:
            if j["status"] != "active" or j.get("replicated"): continue
            live = self._live(j)
            if len(live) != 1 or live[0]["state"] != "running": continue
            ref_s = med or ((j.get("expect_min") or 0) * 60) or None
            if not ref_s or now - live[0]["t_gpu_ok"] <= 2.0 * ref_s: continue
            if self._push(j, now, replica=True) == "ok":
                j["replicated"] = True; self.logf(f"straggler {j['id']}: replica pushed (> 2 x {ref_s / 60:.1f} min)")

    # -- main loop
    def step(self):
        with self._lock:
            now = self.clock()
            self.polls = [t for t in self.polls if now - t < 60]
            due = sorted([(a["next_poll"], j["id"], j, a) for j in self.st["jobs"] for a in j["attempts"]
                          if a["state"] in ("pushing", "pushed", "running") and a["next_poll"] <= now], key=lambda x: x[:2])
            for _, _, j, a in due:
                if len(self.polls) >= self.max_polls: break
                self.polls.append(now); self._poll(j, a, now); self.save()
            pending = [j for j in self.st["jobs"] if j["status"] not in TERMINAL_JOB and j["need"]]
            is_t4 = lambda j: self.tiers[j["tier_idx"]]["tier"] == "t4"
            big_full = False
            for j in [j for j in pending if not is_t4(j)]:       # big-GPU jobs first: a T4 job never takes their slot
                r = self._push(j, self.clock())
                if r == "rate": return False
                if r == "noslot": big_full = True; break
            big_waiting = big_full or any(j["need"] and j["status"] not in TERMINAL_JOB and not is_t4(j) for j in pending)
            for j in [j for j in pending if is_t4(j) and j["need"] and j["status"] not in TERMINAL_JOB]:
                r = self._push(j, self.clock(), big_waiting=big_waiting)
                if r == "rate": return False
                if r == "noslot": break
            self._replicate_stragglers(self.clock())
            self.save()
            return all(j["status"] in TERMINAL_JOB for j in self.st["jobs"])

    def run(self, max_ticks=None):
        n = 0
        while True:
            if self.step() and not any(t.is_alive() for t in self._dl.values()): break
            n += 1
            if max_ticks and n >= max_ticks: break
            self.sleep(self.tick)
        self.logf(f"finished: {self._counts()}")
        return self.st

    def summary(self):
        rows = []
        for j in self.st["jobs"]:
            rows.append({"id": j["id"], "status": j["status"], "tier": self.tiers[min(j["tier_idx"], len(self.tiers) - 1)]["tier"],
                         "attempts": len(j["attempts"]), "winner": j.get("winner"), "error": (j.get("error") or "")[:200],
                         "live": [f"{a['ref']}:{a['state']}" for a in self._live(j)]})
        return rows


def dispatch(jobs, state, pool="all", out_dir=None, tag="gd", backend=None, slots=None, **kw):
    """Blocking pool run (Python API). Returns the final state dict."""
    sp = sp_dir()
    b = backend or KaggleGPU(sp)
    sb = slots or SlotBook(os.path.join(sp, "gpu_slots.json"), orch_dir=os.path.join(sp, "orch"))
    d = Dispatcher(state, b, sb, pool_accounts(pool), out_dir=out_dir, tag=tag, **kw)
    d.add_jobs(jobs)
    return d.run()


def _cli(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--state", required=True); r.add_argument("--kdir", action="append", default=[])
    r.add_argument("--jobs"); r.add_argument("--params"); r.add_argument("--pool", default="all")
    r.add_argument("--out"); r.add_argument("--tag", default="gd"); r.add_argument("--no-output-min", type=float, default=NO_OUTPUT_S / 60.0)
    r.add_argument("--poll", type=float, default=60.0); r.add_argument("--tick", type=float, default=10.0)
    r.add_argument("--no-replicate", action="store_true"); r.add_argument("--max-polls-per-min", type=int, default=20)
    r.add_argument("--no-download", action="store_true"); r.add_argument("--expect-min", type=float)
    r.add_argument("--public", action="store_true", help="make every pushed kernel public (outputs mounted elsewhere)")
    r.add_argument("--max-cycles", type=int, default=MAX_CYCLES, help="RTX x5 -> L4 x5 cycles (0 = until done)")
    r.add_argument("--t4-ok", action="store_true", help="every job may run on T4 x2 (T4-only accounts first)")
    s = sub.add_parser("status"); s.add_argument("--state", required=True)
    sl = sub.add_parser("slots"); sl.add_argument("--cleanup", action="store_true")
    g = sub.add_parser("stage"); g.add_argument("--kdir", required=True); g.add_argument("--acc", required=True)
    g.add_argument("--tier", default="rtx"); g.add_argument("--dest", required=True); g.add_argument("--slug", default="gd-stage")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        st = json.load(open(a.state)); print(json.dumps(collections.Counter(j["status"] for j in st["jobs"])))
        for j in st["jobs"]:
            live = [f"{x['ref']}:{x['state']}" for x in j["attempts"] if x["state"] in LIVE]
            print(f"{j['id']:<24} {j['status']:<11} tier {TIERS[min(j['tier_idx'], len(TIERS) - 1)]['tier']:<4} attempts {len(j['attempts'])}"
                  f" winner {j.get('winner') or '-'} {' '.join(live)} {(j.get('error') or '')[:120]}")
        return 0
    if a.cmd == "slots":
        sp = sp_dir(); sb = SlotBook(os.path.join(sp, "gpu_slots.json"), orch_dir=os.path.join(sp, "orch"))
        if a.cleanup:
            b = KaggleGPU(sp); print("released:", sb.cleanup(lambda acc, slug: b.status(acc, slug)[0]))
        snap = sb.snapshot(); print(json.dumps(snap, indent=1)); print("external (orchestrate l4):", sb.external())
        return 0
    if a.cmd == "stage":
        tier = {t["tier"]: t for t in TIERS}[a.tier]
        print(stage(a.kdir, a.dest, a.acc, a.slug, tier, "stage-test", None)); return 0
    jobs = []
    if a.jobs:
        jobs = json.load(open(a.jobs))
    elif a.params:
        assert len(a.kdir) == 1, "--params needs exactly one --kdir"
        for i, ln in enumerate(l for l in open(a.params) if l.strip()):
            p = json.loads(ln); jobs.append({"id": str(p.get("id", f"p{i:03d}")), "kdir": a.kdir[0], "params": p})
    else:
        for i, k in enumerate(a.kdir):
            jobs.append({"id": make_slug(os.path.basename(os.path.normpath(k))) or f"k{i:03d}", "kdir": k})
    for j in jobs:
        if a.expect_min and not j.get("expect_min"): j["expect_min"] = a.expect_min
        if a.no_download: j["download"] = False
        if a.public and j.get("public") is None: j["public"] = True
        if a.t4_ok and "t4_ok" not in j: j["t4_ok"] = True
    dispatch(jobs, a.state, pool=a.pool, out_dir=a.out, tag=a.tag, no_output_s=a.no_output_min * 60.0, poll_s=a.poll,
             tick=a.tick, replicate=not a.no_replicate, max_polls_per_min=a.max_polls_per_min, max_cycles=a.max_cycles)
    st = json.load(open(a.state))
    print(json.dumps(collections.Counter(j["status"] for j in st["jobs"])))
    return 0 if all(j["status"] == "done" for j in st["jobs"]) else 1


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
