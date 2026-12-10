"""Cost and memory model for CPU jobs (lessons: experience/03_DIEU_PHOI_CPU_CHIA_TASK.md section 4).
A job is a dict {"cmd": "<python -m module> <args>", "sources": "...", "pin": None, optional "key", "est_min", "mem_gb",
"par_fraction", "after"}. Estimates come from MEASUREMENTS first:
  (1) kaggle_ops/state/observed.jsonl  (per-job wall + peak RSS written by the CPU runner, appended at collect time;
      wall of a parallel run is converted back to SERIAL minutes before it is learned: lesson A57, 2x under-estimate),
  (2) the job's own prior (est_min / mem_gb), (3) the median of the same module, (4) a conservative default.
Parallel model: t(ipar) = t1 * ((1 - f) + f / ipar), f = par_fraction (part of the job run by kaggle_ops.par.pmap).
Nothing here changes results; it only decides WHERE and HOW jobs run."""
import os, json, statistics, collections

HERE = os.path.dirname(os.path.abspath(__file__))
OBS = os.environ.get("KAGGLE_OPS_OBSERVED") or os.path.join(HERE, "state", "observed.jsonl")
DEFAULT_MIN = 10.0
MEM_DEFAULT_GB = 3.0
EXTRA_PER_WORKER = 0.5          # each extra fork worker: + 50 % of the base job memory [H until measured]


def job_key(j):
    """Cost key of a job: explicit "key", else module + first argument (e.g. 'pkg.exp.run cfgA ...' -> 'pkg.exp.run cfgA')."""
    if isinstance(j, dict) and j.get("key"): return j["key"]
    cmd = j["cmd"] if isinstance(j, dict) else j
    p = cmd.split(); return " ".join(p[:2])


def module_of(j):
    cmd = j["cmd"] if isinstance(j, dict) else j
    return cmd.split()[0] if cmd.split() else ""


class CostModel:
    def __init__(self, obs=OBS, par_fraction=None):
        self.t = collections.defaultdict(list); self.tm = collections.defaultdict(list); self.m = collections.defaultdict(list)
        self.f = dict(par_fraction or {})          # key or module -> fraction
        if obs and os.path.exists(obs):
            for l in open(obs):
                if not l.strip(): continue
                o = json.loads(l); k = o.get("key") or job_key(o["cmd"]); f = o.get("par_fraction", self.f.get(k, 0.0))
                ip = o.get("ipar", 1)
                if o.get("rc") == 0 and o.get("wall_min") is not None:
                    t1 = o["wall_min"] / ((1 - f) + f / ip)
                    self.t[k].append(t1); self.tm[module_of(o["cmd"])].append(t1)
                if o.get("peak_rss_gb"):
                    self.m[k].append(o["peak_rss_gb"] / (1 + EXTRA_PER_WORKER * (ip - 1)))

    def frac(self, j):
        if isinstance(j, dict) and "par_fraction" in j: return float(j["par_fraction"])
        return self.f.get(job_key(j), self.f.get(module_of(j), 0.0))

    def minutes(self, j, ipar=1):
        j = j if isinstance(j, dict) else {"cmd": j}
        k = job_key(j)
        if self.t.get(k): t1 = statistics.median(self.t[k])
        elif j.get("est_min") is not None: t1 = float(j["est_min"])
        elif self.tm.get(module_of(j)): t1 = statistics.median(self.tm[module_of(j)])
        else: t1 = DEFAULT_MIN
        f = self.frac(j)
        return t1 * ((1 - f) + f / max(1, ipar))

    def mem_gb(self, j, ipar=1):
        j = j if isinstance(j, dict) else {"cmd": j}
        k = job_key(j)
        m1 = max(self.m[k]) if self.m.get(k) else float(j.get("mem_gb") or MEM_DEFAULT_GB)
        return m1 * (1 + EXTRA_PER_WORKER * (max(1, ipar) - 1))


def load_jobs(path, default_sources=""):
    """jobs file: JSON lines ({"cmd": ..., ...}) or plain command lines ('#' = comment)."""
    jobs = []
    for l in open(path):
        l = l.strip()
        if not l or l.startswith("#"): continue
        j = json.loads(l) if l.startswith("{") else {"cmd": l}
        j.setdefault("sources", default_sources); j.setdefault("pin", None)
        jobs.append(j)
    return jobs
