#!/usr/bin/env python3
"""Build a Kaggle CPU kernel that runs a list of jobs (`python -m <module> <args>`) of THIS repo, LPT over `lanes`
concurrent jobs, each with `ipar` exact worker processes (kaggle_ops/par.py). Ported from HMM-Develop kaggle/cpu/build_cpu.py.
Usage: build_cpu.py <out_dir> <owner/slug> <lanes> <source,...> --jobs-json <file> [--code pkg1,pkg2] [--l4]
       build_cpu.py <out_dir> <owner/slug> <lanes> <source,...> JOB [JOB ...]
--jobs-json: [{"cmd": "<module> <args>", "ipar": k, "est_min": t}, ...] (written by kaggle_ops/orchestrate.py)
source = owner/kernel-slug | ds:owner/dataset-slug  (each mounted source is linked as $KAGGLE_OPS_DATA/<slug>; a job reads
         its inputs from there, so local and Kaggle runs use the same paths). Other accounts can mount only PUBLIC datasets
         and PUBLIC kernels (lesson C2 / A75).
--code: top-level folders of the repo to ship (default: config.json "code_dirs", else ["kaggle_ops"]). Shipped as a
        base64 tar.gz inside run.py: keep the total < ~900 KB (Kaggle refuses scripts > ~1 MiB: A31 / A71 -> put data in a
        dataset, never in the code pack). Missing modules kill every job in seconds (A74b): ship everything jobs import.
--l4:   the same runner on the 48-vCPU / 189 GB VM of an L4x4 session (machine_shape NvidiaL4 + gemma-4-developer-agent).
Per-job env: JOB_PAR = ipar (read by kaggle_ops.par.workers), OMP/OPENBLAS/MKL_NUM_THREADS = vCPU // (lanes * ipar),
KAGGLE_OPS_DATA, JOB_OUT = the job's output folder (/kaggle/working/jobs/<i>/out). Manifest: /kaggle/working/cpu_manifest.json
(rc, wall, peak RSS per job, build commit + code sha), written LAST (its presence = the session finished)."""
import os, sys, io, json, tarfile, base64, hashlib, subprocess

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
MAX_SCRIPT = 900_000


def code_dirs(arg=None):
    if arg: return [d for d in arg.split(",") if d]
    try:
        cfg = json.load(open(os.path.join(ROOT, "kaggle_ops", "config.json")))
        if cfg.get("code_dirs"): return list(cfg["code_dirs"])
    except (OSError, ValueError):
        pass
    return ["kaggle_ops"]


def _files(dirs):
    for top in dirs:
        for d, subs, fs in sorted(os.walk(os.path.join(ROOT, top))):
            subs[:] = sorted(s for s in subs if s not in ("__pycache__", "state", "tests", ".git"))
            for f in sorted(fs):
                if f.endswith((".py", ".json", ".yaml", ".yml", ".txt", ".sh", ".cpp", ".c", ".h", ".hpp")):
                    yield os.path.join(d, f)


def code_identity(dirs):
    """(commit, code_sha): git HEAD (+dirty flag) and a content hash of the shipped code (mtime-independent). Lesson A36:
    a kernel has no git, so the build commit is pinned here and travels in the manifest."""
    h = hashlib.sha256()
    for p in _files(dirs):
        h.update(os.path.relpath(p, ROOT).encode()); h.update(open(p, "rb").read())
    g = lambda *a: subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()
    commit = (g("rev-parse", "--short", "HEAD") or "nogit") + ("+dirty" if g("status", "--porcelain", *dirs) else "")
    return commit, h.hexdigest()[:16]


def pack(dirs):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in _files(dirs):
            tf.add(p, arcname=os.path.relpath(p, ROOT))
    return base64.b64encode(buf.getvalue()).decode()


RUNNER = r'''
import os, sys, io, json, time, tarfile, base64, subprocess, shutil, threading
from concurrent.futures import ThreadPoolExecutor
T0 = time.time(); W = "/kaggle/working"
NCPU = os.cpu_count() or 4
def meminfo(k):
    for l in open("/proc/meminfo"):
        if l.startswith(k + ":"): return int(l.split()[1]) / 2**20          # GB
    return 0.0
print("[cpu] vCPU", NCPU, "| RAM", round(meminfo("MemTotal"), 1), "GB | jobs", len(JOBS), "| lanes", PAR, "| commit", BUILD_COMMIT, flush=True)
# every mounted source -> /kaggle/working/data/<slug> (dataset or kernel output; mount depth differs between Kaggle versions)
DATA = os.path.join(W, "data"); os.makedirs(DATA, exist_ok=True)
for d, subs, fs in os.walk("/kaggle/input", followlinks=True):
    if d.count(os.sep) > 6: subs[:] = []; continue
    b = os.path.basename(d)
    if b in SOURCES and not os.path.lexists(os.path.join(DATA, b)):
        os.symlink(d, os.path.join(DATA, b)); subs[:] = []
T_MOUNT = time.time() - T0
print("[cpu] data:", sorted(os.listdir(DATA)), "missing:", sorted(set(SOURCES) - set(os.listdir(DATA))), f"({T_MOUNT:.0f}s)", flush=True)
def tree_rss_gb(pid):
    # sum of VmRSS over the job's process tree (upper bound: fork children share pages copy-on-write)
    kids = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            for l in open(f"/proc/{p}/status"):
                if l.startswith("PPid:"): kids.setdefault(int(l.split()[1]), []).append(int(p)); break
        except OSError: pass
    tot, st = 0, [pid]
    while st:
        q = st.pop(); st += kids.get(q, [])
        try:
            for l in open(f"/proc/{q}/status"):
                if l.startswith("VmRSS:"): tot += int(l.split()[1]); break
        except OSError: pass
    return tot / 2**20
MIN_AVAIL = [meminfo("MemAvailable")]
def run(i):
    j = JOBS[i]; jd = os.path.join(W, "jobs", f"{i:02d}"); os.makedirs(jd, exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall(jd, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    os.makedirs(os.path.join(jd, "out"), exist_ok=True)
    ipar = max(1, min(j["ipar"], NCPU // PAR))           # A92: never more workers than vCPUs (pmap is exact for any count)
    thr = str(max(1, NCPU // (PAR * ipar)))
    env = dict(os.environ, KAGGLE_OPS_DATA=DATA, JOB_PAR=str(ipar), JOB_OUT=os.path.join(jd, "out"), OMP_NUM_THREADS=thr,
               OPENBLAS_NUM_THREADS=thr, MKL_NUM_THREADS=thr, PYTHONPATH=jd)
    env.update({str(k): str(v) for k, v in (j.get("env") or {}).items()})   # per-job knobs (round 5: BF_B, CK_METHODS, ...)
    t = time.time(); log = os.path.join(jd, "job.log"); peak = [0.0]
    p = subprocess.Popen([sys.executable, "-m"] + j["cmd"].split(), cwd=jd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    hb = time.time()
    while p.poll() is None:
        peak[0] = max(peak[0], tree_rss_gb(p.pid)); MIN_AVAIL[0] = min(MIN_AVAIL[0], meminfo("MemAvailable")); time.sleep(2)
        if time.time() - hb >= 600:                       # A92: heartbeat, so a stalled job is visible in the live log
            hb = time.time(); print(f"[cpu] hb job {i} {(hb - t) / 60:.0f} min | rss {tree_rss_gb(p.pid):.1f} GB | "
                                    f"avail {meminfo('MemAvailable'):.1f} GB | min avail {MIN_AVAIL[0]:.1f} GB", flush=True)
    rc = p.returncode; tail = open(log).read().strip().splitlines()[-3:]
    rec = {"i": i, "cmd": j["cmd"], "key": j.get("key"), "par_fraction": j.get("par_fraction"), "ipar": ipar, "ipar_req": j["ipar"], "threads": int(thr), "est_min": j.get("est_min"), "rc": rc,
           "wall_min": round((time.time() - t) / 60, 2), "peak_rss_gb": round(peak[0], 2), "oom_suspect": rc in (-9, 137)}
    print(f"[cpu] job {i} '{j['cmd']}' rc={rc} {rec['wall_min']} min peak {rec['peak_rss_gb']} GB | {tail}", flush=True)
    return rec
order = sorted(range(len(JOBS)), key=lambda i: -(JOBS[i].get("est_min") or 0))     # LPT inside the session
with ThreadPoolExecutor(PAR) as ex:
    recs = sorted(ex.map(run, order), key=lambda r: r["i"])
man = {"jobs": [r["cmd"] for r in recs], "rc": [r["rc"] for r in recs], "per_job": recs, "lanes": PAR, "vcpu": NCPU,
       "mem_total_gb": round(meminfo("MemTotal"), 1), "min_mem_available_gb": round(MIN_AVAIL[0], 1),
       "t_start_epoch": T0, "mount_s": round(T_MOUNT, 1), "wall_min": (time.time() - T0) / 60,
       "build_commit": BUILD_COMMIT, "code_sha": CODE_SHA}
json.dump(man, open(os.path.join(W, "cpu_manifest.json"), "w"), indent=1)
for i in range(len(JOBS)):                               # keep only results + log (code copies are not needed)
    jd = os.path.join(W, "jobs", f"{i:02d}")
    for x in os.listdir(jd):
        if x not in ("out", "job.log"): shutil.rmtree(os.path.join(jd, x), ignore_errors=True)
shutil.rmtree(DATA, ignore_errors=True)
if any(r["rc"] != 0 for r in recs): print("CPU_JOB_FAILED", [r["i"] for r in recs if r["rc"] != 0], flush=True)
print("CPU_DONE rc", man["rc"], f"{man['wall_min']:.1f} min", flush=True)
'''


def main(a):
    out, kid, par, srcs = a[0], a[1], int(a[2]), [s for s in a[3].split(",") if s]   # "" = no data source
    dirs = code_dirs(a[a.index("--code") + 1] if "--code" in a else None)
    rest = [x for k, x in enumerate(a[4:], 4) if x not in ("--l4", "--code", "--internet") and a[k - 1] != "--code"]
    if rest[:1] == ["--jobs-json"]:
        jobs = json.load(open(rest[1]))
    else:
        jobs = [{"cmd": c, "ipar": 1} for c in rest]
    for j in jobs:
        j.setdefault("ipar", 1)
    commit, csha = code_identity(dirs)
    os.makedirs(out, exist_ok=True)
    ksrc = [s for s in srcs if not s.startswith("ds:")]; dsrc = [s[3:] for s in srcs if s.startswith("ds:")]
    slugs = [s.split("/")[1] for s in ksrc] + [d.split("=")[0].split("/")[1] for d in dsrc]
    src = (f'"""CPU jobs (kaggle_ops/cpu_runner/build_cpu.py) commit {commit}"""\n'
           f"JOBS = {json.dumps(jobs)}\nPAR = {par}\nSOURCES = {json.dumps(slugs)}\n"
           f"BUILD_COMMIT = {json.dumps(commit)}\nCODE_SHA = {json.dumps(csha)}\nCODE = \"{pack(dirs)}\"\n" + RUNNER)
    compile(src, "run.py", "exec")
    if len(src.encode()) > MAX_SCRIPT:
        raise SystemExit(f"run.py is {len(src.encode())} bytes > {MAX_SCRIPT}: Kaggle refuses scripts > ~1 MiB (A71). "
                         f"Ship fewer code dirs (--code) or move data into a dataset.")
    open(os.path.join(out, "run.py"), "w").write(src)
    l4 = "--l4" in a
    meta = {"id": kid, "title": kid.split("/")[1], "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": l4, "enable_tpu": False, "enable_internet": "--internet" in a,      # only sessions marked internet=True (e.g. encoders downloading models)
            "dataset_sources": [d.split("=")[0] for d in dsrc], "kernel_sources": ksrc,
            "competition_sources": ["gemma-4-developer-agent"] if l4 else [], "model_sources": []}
    if l4: meta["machine_shape"] = "NvidiaL4"
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
    print(f"built {out}: {len(jobs)} jobs, lanes {par}, ipar {[j['ipar'] for j in jobs]}, commit {commit}, sources {slugs}, "
          f"code {dirs}, run.py {len(src.encode()) / 1e3:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1:])
