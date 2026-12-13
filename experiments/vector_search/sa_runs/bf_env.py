"""Feasibility prober of the OFFICIAL baseline implementations (family BF, round 5: W0-04 BASELINE-FEASIBILITY and
W1-03 BASELINE-FAIR). Runs at the start of a BF job on a Kaggle CPU session WITH internet.

For every candidate of the static table CANDIDATES (official pip package and / or official git repository, as given
by the papers) the prober
  1. checks in a SUBPROCESS whether the module is already importable (never poisons the running interpreter);
  2. otherwise (and unless BF_NO_INSTALL=1) runs `pip install --only-binary=:all: <pkg>` with a constraints file that
     pins the numpy / scipy already loaded by the job (a second attempt with --no-deps if the first fails);
  3. clones the repository (`git clone --depth 1`) when one is known, records the commit hash / date and the build
     files present, and builds it with `pip install <dir>` ONLY when it ships a Python build file (pyproject.toml /
     setup.py); other build systems (CMake / make, C++ only) are recorded as not attempted, with the reason;
  4. imports the module in a subprocess and records version, file, presence of the required API symbols and, for
     faiss, the compile options (build flags) and whether multi-bit IndexRaBitQ exists.
Every step has a timeout; nothing raises: failures become `reason` strings in the records.

Entries whose official code location is not certain are kept with verified=False; entries with no known location
(repo=None, pip=None) are reported as `no_location`. The location of any candidate can be supplied or overridden from
the environment: BF_PIP_<KEY>, BF_REPO_<KEY>, BF_MODULE_<KEY> (KEY = candidate key in upper case), then
location_source='env'. A baseline is `supported` only when its package imports, its required symbols exist and this
repository has a harness for it (BASELINES[...]['harness']); everything else is `unsupported` with a reason. A proxy is
NEVER run under the paper's name.

Env knobs: BF_NO_INSTALL=1 (no pip / git at all; smoke), BF_PIP_TIMEOUT (900 s), BF_CLONE_TIMEOUT (300 s),
BF_BUILD_TIMEOUT (1800 s), BF_PROBE_BUDGET_S (2400 s for the whole probe; later network / build steps are skipped
with a reason once exceeded), BF_SRC (clone directory, default <tmp>/bf_src), BF_ONLY (comma list of candidate keys).

CLI: python -m experiments.vector_search.sa_runs.bf_env [--no-install] [--out file.json]"""
import os, sys, re, json, time, shutil, platform, tempfile, subprocess, importlib

MARK = "@@BF_PROBE@@"
TAIL = 600

# ------------------------------------------------------------------ static candidate table
# verified=True: the location is the documented official one (pip name / repo checked against the project docs known
# to the authors of this file). verified=False: plausible location, not confirmed; the job reports what happens.
CANDIDATES = (
    dict(key="faiss", title="Faiss: IndexPQ, OPQMatrix, IndexScalarQuantizer, IndexPQFastScan, IndexRaBitQ, IVF fast-scan",
         paper="Johnson et al. 2019 (Faiss); Douze et al. 2024 (The Faiss library)", pip="faiss-cpu", module="faiss",
         repo="https://github.com/facebookresearch/faiss", verified=True,
         attrs=("IndexPQ", "IndexPQFastScan", "OPQMatrix", "IndexPreTransform", "IndexScalarQuantizer", "ScalarQuantizer",
                "RandomRotationMatrix", "IndexRaBitQ", "IndexIVFPQFastScan", "IndexIVFRaBitQ"),
         note="pip wheel faiss-cpu is the official CPU build (conda is the primary channel); IndexRaBitQ exists from 1.11"),
    dict(key="scann", title="ScaNN: anisotropic vector quantisation (score-aware loss), AH scoring",
         paper="Guo et al. ICML 2020 (Accelerating large-scale inference with anisotropic vector quantization)",
         pip="scann", module="scann", repo="https://github.com/google-research/google-research/tree/master/scann",
         verified=True, attrs=("scann_ops_pybind",), note="Linux x86_64 wheels; repo is a sub-directory (not cloned)",
         clone=False),
    dict(key="rabitq_lib", title="RaBitQ-Library (RaBitQ + extended RaBitQ, the authors' library)",
         paper="Gao & Long SIGMOD 2024 (RaBitQ); Gao et al. SIGMOD 2025 (extended RaBitQ)", pip=None, module=None,
         repo="https://github.com/VectorDB-NTU/RaBitQ-Library", verified=False, attrs=(),
         note="location from memory, not confirmed; Python bindings unknown"),
    dict(key="rabitq_ref", title="RaBitQ reference code (SIGMOD 2024 artifact)", paper="Gao & Long SIGMOD 2024",
         pip=None, module=None, repo="https://github.com/gaoj0017/RaBitQ", verified=False, attrs=(),
         note="C++ artifact; location from memory, not confirmed"),
    dict(key="ext_rabitq_ref", title="Extended RaBitQ reference code (SIGMOD 2025 artifact)", paper="Gao et al. SIGMOD 2025",
         pip=None, module=None, repo="https://github.com/VectorDB-NTU/Extended-RaBitQ", verified=False, attrs=(),
         note="C++ artifact; location from memory, not confirmed"),
    dict(key="svs", title="Intel Scalable Vector Search (LVQ, LeanVec, LeanVec-OOD)",
         paper="Aguerrebere et al. VLDB 2023 (LVQ); Tepper et al. 2023 (LeanVec, incl. the OOD variant)",
         pip="scalable-vs", module="svs", repo="https://github.com/intel/ScalableVectorSearch", verified=False, attrs=(),
         api_re=r"(?i)lean|lvq|flat|vamana|compress", clone=False,
         note="pip name and module name from memory, not confirmed; LeanVec may need x86 AVX-512 at run time"),
    dict(key="turboquant", title="TurboQuant (online vector quantisation, near-optimal distortion rate)", paper="arXiv 2504.19874",
         pip=None, module=None, repo=None, verified=False, attrs=(),
         note="authors' code location unknown; official-LIBRARY route: faiss >= 1.16 ScalarQuantizer qtypes QT_<b>bit_tqmse / "
              "QT_<b>bit_tq (baselines faiss_tqmse / faiss_tq, faiss's implementation)"),
    dict(key="dashquant", title="DASHQuant", paper="arXiv 2605.13810", pip=None, module=None, repo=None, verified=False,
         attrs=(), note="no official code location known"),
    dict(key="saq", title="SAQ (code adjustment + dimension segmentation)", paper="arXiv 2509.12086", pip=None, module=None,
         repo=None, verified=False, attrs=(), note="no official code location known"),
    dict(key="ash", title="ASH", paper="arXiv 2606.07870", pip=None, module=None, repo=None, verified=False, attrs=(),
         note="no official code location known"),
    dict(key="ezpq", title="EZPQ", paper="arXiv 2611.31579", pip=None, module=None, repo=None, verified=False, attrs=(),
         note="no official code location known"),
    dict(key="ipaware", title="Inner-product-aware quantisation", paper="arXiv 2606.00289", pip=None, module=None,
         repo=None, verified=False, attrs=(), note="no official code location known"),
)

# baseline -> (candidate, required symbols, harness implemented in dirs_bf, description). Feasibility matrix rows.
BASELINES = {
    "faiss_pq": dict(cand="faiss", attrs=("IndexPQ",), harness=True, desc="PQ (Jegou et al. 2011): faiss IndexPQ, exact ADC"),
    "faiss_pq_fastscan": dict(cand="faiss", attrs=("IndexPQFastScan",), harness=True,
                              desc="4-bit PQ fast-scan (Andre et al.): faiss IndexPQFastScan (quantised LUT)"),
    "faiss_opq": dict(cand="faiss", attrs=("OPQMatrix", "IndexPreTransform", "IndexPQ"), harness=True,
                      desc="OPQ (Ge et al. 2013): faiss OPQMatrix + IndexPQ"),
    "faiss_sq": dict(cand="faiss", attrs=("IndexScalarQuantizer",), harness=True,
                     desc="faiss ScalarQuantizer (4 / 6 / 8 bits per dim only)"),
    "faiss_rabitq": dict(cand="faiss", attrs=("IndexRaBitQ",), harness=True,
                         desc="RaBitQ as implemented in faiss (IndexRaBitQ; not the authors' library)"),
    "faiss_ivf_fastscan": dict(cand="faiss", attrs=("IndexIVFPQFastScan",), harness=False,
                               desc="IVF-PQ fast-scan: probed for W2-01 (ANN), no flat-code harness"),
    "faiss_ivf_rabitq": dict(cand="faiss", attrs=("IndexIVFRaBitQ",), harness=False, desc="IVF-RaBitQ: probed for W2-01"),
    "scann_ah": dict(cand="scann", attrs=("scann_ops_pybind",), harness=True,
                     desc="ScaNN anisotropic AH (lut16), brute force, no tree, no reorder"),
    "rabitq_lib": dict(cand="rabitq_lib", attrs=(), harness=False, desc="RaBitQ / extended RaBitQ, authors' library"),
    "rabitq_ref": dict(cand="rabitq_ref", attrs=(), harness=False, desc="RaBitQ SIGMOD 2024 reference code"),
    "ext_rabitq_ref": dict(cand="ext_rabitq_ref", attrs=(), harness=False, desc="extended RaBitQ reference code"),
    "svs_lvq": dict(cand="svs", attrs=(), harness=False, desc="LVQ (Intel SVS)"),
    "leanvec": dict(cand="svs", attrs=(), harness=False, desc="LeanVec (Intel SVS)"),
    "leanvec_ood": dict(cand="svs", attrs=(), harness=False, desc="LeanVec-OOD (Intel SVS)"),
    "faiss_tqmse": dict(cand="faiss", attrs=("IndexScalarQuantizer",), harness=True,
                        desc="TurboQuant MSE-optimised scalar quantiser as implemented in faiss >= 1.16 (QT_<b>bit_tqmse; not the authors' code)"),
    "faiss_tq": dict(cand="faiss", attrs=("IndexScalarQuantizer",), harness=True,
                     desc="full TurboQuant (b-bit MSE + 1-bit QJL + factors) as implemented in faiss >= 1.16 (QT_<b>bit_tq)"),
    "faiss_eden": dict(cand="faiss", attrs=("IndexScalarQuantizer",), harness=True,
                       desc="EDEN scalar quantiser as implemented in faiss >= 1.16 (QT_<b>bit_eden)"),
    "turboquant": dict(cand="turboquant", attrs=(), harness=False,
                       desc="TurboQuant, authors' code (the faiss route is faiss_tqmse / faiss_tq)"),
    "dashquant": dict(cand="dashquant", attrs=(), harness=False, desc="DASHQuant"),
    "saq": dict(cand="saq", attrs=(), harness=False, desc="SAQ"),
    "ash": dict(cand="ash", attrs=(), harness=False, desc="ASH"),
    "ezpq": dict(cand="ezpq", attrs=(), harness=False, desc="EZPQ"),
    "ipaware": dict(cand="ipaware", attrs=(), harness=False, desc="IP-aware quantisation"),
}

# probe run inside a subprocess: imports the module, prints one JSON line after MARK
_PROBE = r'''
import sys, json, re, importlib
a = json.loads(sys.argv[1]); out = {"ok": False}
try:
    m = importlib.import_module(a["module"]); out["ok"] = True
    out["version"] = getattr(m, "__version__", None)
    if out["version"] is None and a.get("dist"):
        try:
            import importlib.metadata as md; out["version"] = md.version(a["dist"])
        except Exception as e: out["version_err"] = repr(e)[:200]
    out["file"] = getattr(m, "__file__", None)
    out["attrs"] = {s: hasattr(m, s) for s in a.get("attrs", [])}
    if a.get("api_re"):
        out["api"] = [n for n in dir(m) if re.search(a["api_re"], n)][:200]
    if a["module"] == "faiss":
        try: out["compile_options"] = m.get_compile_options()
        except Exception as e: out["compile_options"] = "n/a: " + repr(e)[:100]
        try: out["omp_max_threads"] = int(m.omp_get_max_threads())
        except Exception: pass
        try: m.IndexRaBitQ(8, m.METRIC_INNER_PRODUCT); out["rabitq_1bit"] = True
        except Exception as e: out["rabitq_1bit"] = False; out["rabitq_1bit_err"] = repr(e)[:200]
        try: m.IndexRaBitQ(8, m.METRIC_INNER_PRODUCT, 2); out["rabitq_multibit"] = True
        except Exception as e: out["rabitq_multibit"] = False; out["rabitq_multibit_err"] = repr(e)[:200]
        try: out["sq_qtypes"] = [q for q in dir(m.ScalarQuantizer) if q.startswith("QT_")]
        except Exception: pass
except BaseException as e:
    out["error"] = (type(e).__name__ + ": " + str(e))[:600]
print("''' + MARK + r'''" + json.dumps(out))
'''

# lists the importable top-level names of installed distributions (for repos built without a known module name)
_TOPLEVEL = r'''
import sys, json
import importlib.metadata as md
res = {}
for dist in json.loads(sys.argv[1]):
    try:
        names = set()
        for f in (md.files(dist) or []):
            p = str(f).split("/")[0]
            if p.endswith((".dist-info", ".egg-info", ".data")) or p.startswith("_") or p in ("..", "bin"): continue
            names.add(p.split(".")[0])
        res[dist] = sorted(names)[:20]
    except Exception as e: res[dist] = "err: " + repr(e)[:100]
print("''' + MARK + r'''" + json.dumps(res))
'''


def _tail(s, n=TAIL):
    s = (s or "").strip()
    return s if len(s) <= n else "..." + s[-n:]


def run_cmd(cmd, timeout, cwd=None):
    """subprocess.run that never raises. Returns dict(rc, out, err, secs, timed_out)."""
    t = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return dict(rc=p.returncode, out=_tail(p.stdout), err=_tail(p.stderr), secs=round(time.time() - t, 1), timed_out=False,
                    full_out=p.stdout or "")
    except subprocess.TimeoutExpired as e:
        return dict(rc=None, out=_tail(e.stdout if isinstance(e.stdout, str) else ""), err=f"timeout after {timeout}s",
                    secs=round(time.time() - t, 1), timed_out=True, full_out="")
    except Exception as e:                                # missing executable, permission, ...
        return dict(rc=None, out="", err=repr(e)[:TAIL], secs=round(time.time() - t, 1), timed_out=False, full_out="")


def _parse(res):
    for line in (res.get("full_out") or "").splitlines():
        if line.startswith(MARK):
            try: return json.loads(line[len(MARK):])
            except ValueError: return None
    return None


def import_probe(module, attrs=(), dist=None, api_re=None, timeout=180):
    """Import `module` in a fresh interpreter; returns the probe dict (ok, version, attrs, ...) or ok=False + error."""
    arg = json.dumps(dict(module=module, attrs=list(attrs), dist=dist, api_re=api_re))
    r = run_cmd([sys.executable, "-c", _PROBE, arg], timeout)
    p = _parse(r)
    if p is None: return dict(ok=False, error=f"probe subprocess rc={r['rc']}: {r['err']}")
    return p


def _flag(name, default="0"):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


def _env_loc(c):
    """Candidate with env overrides applied (BF_PIP_<KEY>, BF_REPO_<KEY>, BF_MODULE_<KEY>)."""
    c = dict(c); c["location_source"] = "table"; K = c["key"].upper()
    for fld in ("pip", "repo", "module"):
        v = os.environ.get(f"BF_{fld.upper()}_{K}")
        if v is not None:
            c[fld] = v.strip() or None; c["location_source"] = "env"
    return c


def _constraints(path):
    """Pin the numpy / scipy versions of this interpreter so that an install cannot swap them under the running job."""
    lines = []
    for dist in ("numpy", "scipy"):
        try:
            import importlib.metadata as md; lines.append(f"{dist}=={md.version(dist)}")
        except Exception:
            pass
    with open(path, "w") as f: f.write("\n".join(lines) + "\n")
    return lines


def _pip(spec, timeout, cfile, binary_only=True, no_deps=False, upgrade=False):
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "-c", cfile]
    if binary_only: cmd.append("--only-binary=:all:")
    if no_deps: cmd.append("--no-deps")
    if upgrade: cmd.append("--upgrade")
    r = run_cmd(cmd + [spec], timeout)
    r["cmd"] = " ".join(cmd[3:] + [spec]); return r


def _installed(r):
    m = re.search(r"Successfully installed (.+)", r.get("full_out") or "")
    if not m: return []
    return [re.sub(r"-[0-9][^-]*$", "", t) for t in m.group(1).split()]


def probe_candidate(c, no_install, src_root, deadline, cfile):
    """Probe one candidate (dict of CANDIDATES after env overrides). Never raises."""
    rec = dict(key=c["key"], title=c["title"], paper=c["paper"], pip=c.get("pip"), repo=c.get("repo"), module=c.get("module"),
               verified=bool(c.get("verified")), location_source=c.get("location_source", "table"), note=c.get("note", ""),
               status=None, reason="", steps=[], version=None, commit=None, commit_date=None, build_files=None,
               install_mode=None, attrs={}, api=None, compile_options=None)
    try:
        mod = c.get("module"); attrs = c.get("attrs", ())
        if mod:
            p = import_probe(mod, attrs, c.get("pip"), c.get("api_re"))
            rec["steps"].append(dict(step="import (pre-installed)", ok=p.get("ok"), err=p.get("error")))
            if p.get("ok"):
                _fill(rec, p); rec["install_mode"] = "preinstalled"; rec["status"] = "available"
                # review r5: an OLD preinstalled build (e.g. faiss without IndexRaBitQ / multi-bit RaBitQ) must not hide the
                # official API that a pip upgrade provides; one upgrade attempt, the preinstalled build is kept if it fails
                want = [a for a, v in (p.get("attrs") or {}).items() if not v]
                if mod == "faiss" and not p.get("rabitq_multibit"): want.append("IndexRaBitQ(d, metric, nb_bits)")
                if mod == "faiss" and not any(q.endswith(("_tq", "_tqmse", "_eden")) for q in (p.get("sq_qtypes") or [])):
                    want.append("ScalarQuantizer QT_*_tq / _tqmse / _eden (faiss >= 1.16)")
                if want and not no_install and c.get("pip") and time.time() < deadline:
                    r = _pip(c["pip"], int(os.environ.get("BF_PIP_TIMEOUT", "900")), cfile, upgrade=True)
                    rec["steps"].append(dict(step="pip --upgrade (preinstalled lacks %s)" % want, cmd=r["cmd"], rc=r["rc"],
                                             secs=r["secs"], err=r["err"] if r["rc"] else ""))
                    if r["rc"] == 0:
                        importlib.invalidate_caches(); p2 = import_probe(mod, attrs, c.get("pip"), c.get("api_re"))
                        rec["steps"].append(dict(step="import (after upgrade)", ok=p2.get("ok"), err=p2.get("error")))
                        if p2.get("ok"): _fill(rec, p2); rec["install_mode"] = "preinstalled -> pip --upgrade"
                        else:
                            rec["status"] = "installed_no_import"; rec["install_mode"] = "pip --upgrade"
                            rec["reason"] = "upgrade installed but import failed: " + str(p2.get("error"))[:300]
                elif want:
                    rec["reason"] = "preinstalled build lacks %s; upgrade not attempted" % want
                return rec
        if not c.get("pip") and not c.get("repo"):
            rec["status"] = "no_location"
            rec["reason"] = "no official code location known (supply BF_REPO_%s / BF_PIP_%s once confirmed); not substituted" % (
                c["key"].upper(), c["key"].upper())
            return rec
        if no_install:
            rec["status"] = "not_installed"; rec["reason"] = "BF_NO_INSTALL=1: no pip / git attempted"; return rec
        dists = []
        if c.get("pip"):
            if time.time() > deadline:
                rec["status"] = "install_failed"; rec["reason"] = "probe budget exhausted before pip install"; return rec
            r = _pip(c["pip"], int(os.environ.get("BF_PIP_TIMEOUT", "900")), cfile)
            rec["steps"].append(dict(step="pip", cmd=r["cmd"], rc=r["rc"], secs=r["secs"], err=r["err"] if r["rc"] else ""))
            if r["rc"] != 0 and time.time() < deadline:
                r = _pip(c["pip"], int(os.environ.get("BF_PIP_TIMEOUT", "900")), cfile, no_deps=True)
                rec["steps"].append(dict(step="pip --no-deps", cmd=r["cmd"], rc=r["rc"], secs=r["secs"], err=r["err"] if r["rc"] else ""))
            if r["rc"] == 0:
                rec["install_mode"] = "pip" + (" --no-deps" if "--no-deps" in r["cmd"] else ""); dists += _installed(r) or [c["pip"]]
        if c.get("repo") and c.get("clone", True) and rec["install_mode"] is None:
            _clone_build(c, rec, src_root, deadline, cfile, dists)
        mods = [mod] if mod else []
        if not mods and dists:                                 # module name unknown: ask the installed distributions
            r = run_cmd([sys.executable, "-c", _TOPLEVEL, json.dumps(dists)], 120); tl = _parse(r) or {}
            rec["steps"].append(dict(step="top-level names", names=tl))
            for v in tl.values():
                if isinstance(v, list): mods += v
        for m in mods:
            importlib.invalidate_caches()
            p = import_probe(m, attrs, c.get("pip"), c.get("api_re"))
            rec["steps"].append(dict(step=f"import {m}", ok=p.get("ok"), err=p.get("error")))
            if p.get("ok"):
                rec["module"] = m; _fill(rec, p); rec["status"] = "available"; return rec
        if rec["install_mode"] is not None:
            rec["status"] = "installed_no_import"
            rec["reason"] = "installed but no importable module" + (f" ({mods})" if mods else " name known")
        elif rec["status"] is None:
            rec["status"] = "install_failed"
            last = [s for s in rec["steps"] if s.get("err")]
            rec["reason"] = (rec["reason"] + "; " if rec["reason"] else "") + (str(last[-1].get("err"))[:300] if last else "no install route succeeded")
    except Exception as e:                                     # recorded, never raised (a probe failure is a result)
        rec["status"] = "probe_error"; rec["reason"] = f"{type(e).__name__}: {e}"[:TAIL]
    return rec


def _clone_build(c, rec, src_root, deadline, cfile, dists):
    if shutil.which("git") is None:
        rec["reason"] = "git not available"; return
    if time.time() > deadline:
        rec["reason"] = "probe budget exhausted before git clone"; return
    dst = os.path.join(src_root, c["key"])
    if os.path.isdir(dst): shutil.rmtree(dst, ignore_errors=True)
    r = run_cmd(["git", "clone", "--depth", "1", c["repo"], dst], int(os.environ.get("BF_CLONE_TIMEOUT", "300")))
    rec["steps"].append(dict(step="git clone", rc=r["rc"], secs=r["secs"], err=r["err"] if r["rc"] else ""))
    if r["rc"] != 0:
        rec["reason"] = f"git clone failed: {r['err'][:300]}"; return
    h = run_cmd(["git", "-C", dst, "log", "-1", "--format=%H %cI"], 30)
    if h["rc"] == 0 and h["out"]:
        parts = h["out"].split(); rec["commit"] = parts[0]; rec["commit_date"] = parts[1] if len(parts) > 1 else None
    names = sorted(os.listdir(dst))
    rec["build_files"] = [f for f in ("pyproject.toml", "setup.py", "setup.cfg", "CMakeLists.txt", "Makefile", "meson.build")
                          if f in names]
    rec["top_level"] = [f for f in names if not f.startswith(".")][:40]
    py = [f for f in ("pyproject.toml", "setup.py") if f in names]
    if not py:
        sub = [d for d in ("python", "pybind", "bindings") if os.path.isfile(os.path.join(dst, d, "setup.py")) or
               os.path.isfile(os.path.join(dst, d, "pyproject.toml"))]
        if sub: dst = os.path.join(dst, sub[0]); py = [sub[0]]
    if not py:
        rec["reason"] = ("cloned; no Python build file (build files: %s): C++ build not attempted, no harness" %
                         (rec["build_files"] or "none")); return
    if time.time() > deadline:
        rec["reason"] = "cloned; probe budget exhausted before the build"; return
    r = _pip(dst, int(os.environ.get("BF_BUILD_TIMEOUT", "1800")), cfile, binary_only=False)
    rec["steps"].append(dict(step="pip install <clone>", rc=r["rc"], secs=r["secs"], err=r["err"] if r["rc"] else ""))
    if r["rc"] == 0:
        rec["install_mode"] = f"git clone + pip install ({py[0]})"; dists += _installed(r)
    else:
        rec["reason"] = f"build of the clone failed: {r['err'][:300]}"


def _fill(rec, p):
    rec["version"] = p.get("version"); rec["attrs"] = p.get("attrs") or {}; rec["api"] = p.get("api")
    rec["file"] = p.get("file")
    for k in ("compile_options", "omp_max_threads", "rabitq_1bit", "rabitq_multibit", "rabitq_multibit_err", "sq_qtypes"):
        if k in p: rec[k] = p[k]


def host_info():
    info = dict(python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
                cpu_count=os.cpu_count(), omp_num_threads=os.environ.get("OMP_NUM_THREADS"))
    try:
        with open("/proc/cpuinfo") as f: txt = f.read()
        m = re.search(r"model name\s*:\s*(.+)", txt); info["cpu_model"] = m.group(1).strip() if m else None
        fl = re.search(r"flags\s*:\s*(.+)", txt); fl = set(fl.group(1).split()) if fl else set()
        info["isa"] = sorted(f for f in fl if f in ("avx", "avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vnni", "amx_tile"))
    except OSError:
        pass
    for dist in ("numpy", "scipy"):
        try:
            import importlib.metadata as md; info[dist] = md.version(dist)
        except Exception:
            pass
    return info


def baseline_matrix(cands):
    """Feasibility matrix: one row per baseline with status supported / unsupported and the reason."""
    rows = []
    for name, b in BASELINES.items():
        c = cands.get(b["cand"], {}); st = c.get("status")
        row = dict(baseline=name, desc=b["desc"], candidate=b["cand"], package=c.get("pip") or c.get("repo"),
                   version=c.get("version"), commit=c.get("commit"), verified=c.get("verified"), harness=b["harness"])
        if st != "available":
            row.update(status="unsupported", reason=f"{b['cand']}: {st}" + (f" ({c.get('reason')})" if c.get("reason") else ""))
        else:
            miss = [a for a in b["attrs"] if not (c.get("attrs") or {}).get(a, False)]
            if miss: row.update(status="unsupported", reason=f"{b['cand']} {c.get('version')}: missing symbols {miss}")
            elif not b["harness"]:
                row.update(status="unsupported", reason=f"{b['cand']} {c.get('version')} importable; no harness in this repo for "
                           f"this API (API names recorded in the feasibility row); not substituted by a proxy")
            else: row.update(status="supported", reason="")
        rows.append(row)
    return rows


def probe(keys=None, no_install=None, out=None):
    """Probe the candidates (all, or `keys`); write JSON to `out` (default $JOB_OUT/bf_env.json). Never raises."""
    t0 = time.time()
    no_install = _flag("BF_NO_INSTALL") if no_install is None else bool(no_install)
    only = os.environ.get("BF_ONLY")
    keys = set(keys) if keys else (set(k.strip() for k in only.split(",") if k.strip()) if only else None)
    src_root = os.environ.get("BF_SRC", os.path.join(tempfile.gettempdir(), "bf_src"))
    deadline = t0 + float(os.environ.get("BF_PROBE_BUDGET_S", "2400"))
    cands = {}
    try:
        os.makedirs(src_root, exist_ok=True)
        cfile = os.path.join(src_root, "bf_constraints.txt"); pins = _constraints(cfile)
    except OSError as e:
        cfile = os.devnull; pins = [f"constraints not written: {e}"]
    host = host_info(); host["pypi_reachable"] = None                  # None: not checked (no-install smoke)
    if not no_install:                                                  # review r5: tells "no internet" from "not installable"
        try:
            r = run_cmd([sys.executable, "-m", "pip", "index", "versions", "--disable-pip-version-check", "pip"], 120)
            host["pypi_reachable"] = r["rc"] == 0
            if r["rc"] != 0: host["pypi_check_err"] = str(r.get("err"))[:200]
        except Exception as e:
            host["pypi_check_err"] = repr(e)[:200]
    for c in CANDIDATES:
        if keys is not None and c["key"] not in keys: continue
        c = _env_loc(c); t = time.time()
        rec = probe_candidate(c, no_install, src_root, deadline, cfile); rec["probe_s"] = round(time.time() - t, 1)
        cands[c["key"]] = rec
        print(f"[bf_env] {c['key']}: {rec['status']} {rec.get('version') or ''} {rec['reason'][:160]}", flush=True)
    res = dict(no_install=no_install, host=host, pins=pins, candidates=cands, matrix=baseline_matrix(cands),
               probe_s=round(time.time() - t0, 1), time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out = out or os.path.join(os.environ.get("JOB_OUT", os.path.join(os.getcwd(), "sa_out")), "bf_env.json")
    try:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        tmp = out + ".tmp"
        with open(tmp, "w") as f: json.dump(res, f, indent=1, default=str)
        os.replace(tmp, out); res["path"] = out
    except OSError as e:
        res["write_error"] = repr(e)
    return res


_CACHE = {}


def ensure(no_install=None):
    """Probe once per process (BF01 and BF02 in one job share it)."""
    no_install = _flag("BF_NO_INSTALL") if no_install is None else bool(no_install)
    if no_install not in _CACHE: _CACHE[no_install] = probe(no_install=no_install)
    return _CACHE[no_install]


def status_of(env, baseline):
    for r in env["matrix"]:
        if r["baseline"] == baseline: return r
    return dict(baseline=baseline, status="unsupported", reason="unknown baseline")


def import_module(env, cand):
    """Import a probed package into THIS process (after a successful subprocess probe). Adds the probed package's
    parent directory to sys.path if the running interpreter does not see a fresh install."""
    c = env["candidates"][cand]; mod = c["module"]
    importlib.invalidate_caches()
    try:
        return importlib.import_module(mod)
    except ImportError:
        f = c.get("file")
        if not f: raise
        root = os.path.dirname(os.path.dirname(os.path.abspath(f)))
        if root not in sys.path: sys.path.append(root)
        importlib.invalidate_caches(); return importlib.import_module(mod)


def pkg_info(env, cand):
    """Version / commit / build flags of a candidate, for the result rows."""
    c = env["candidates"].get(cand, {})
    co = c.get("compile_options")
    return dict(package=c.get("pip") or c.get("repo"), pkg_version=c.get("version"), pkg_commit=c.get("commit"),
                install_mode=c.get("install_mode"), build_flags=co if co else None, verified=c.get("verified"))


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--no-install", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = probe(no_install=True if a.no_install else None, out=a.out)
    for r in res["matrix"]:
        print(f"{r['baseline']:20s} {r['status']:12s} {r.get('version') or '':10s} {r['reason'][:120]}")
    print("written:", res.get("path"))


if __name__ == "__main__":
    main()
