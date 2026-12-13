"""W0-00 RECOVER (research_plan/PIPELINE_R5.md): known state before any round-5 compute.

1. sha256 manifest of research_plan/results_data (what the repo already holds).
2. Dataset inventory: every file of each round-5 source dataset, listed FROM THE ACCOUNT THAT WILL RUN (all pages, G7),
   checked against the files sa_runs/data.py needs.
3. Direction C (experiments/direction_c/jobs_w*.json): status of every cq-* kernel; outputs of COMPLETE kernels are
   downloaded into experiments/direction_c/results/<job name>/ (the layout analyze.py reads), then analyze.py is run.

All Kaggle calls go through the shared API gate of kaggle_ops.orchestrate.KaggleBackend (one gate path, E4).
Writes research_plan/results_data/r5/{manifest.json, inventory.md}. Exit code 0 = G0 passes, 1 = something is missing.
python3 -m kaggle_ops.recover_r5 --kag $SP/kag.sh --scratch $SP/r5 --acc <account that runs the wave>"""
import argparse, glob, hashlib, json, os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kaggle_ops.orchestrate import KaggleBackend  # noqa: E402

OUT = os.path.join(ROOT, "research_plan", "results_data", "r5")
CDIR = os.path.join(ROOT, "experiments", "direction_c")
STATUS_RE = re.compile(r'has status "KernelWorkerStatus\.(\w+)"')   # A70: parse only this line


def sha(p, bs=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""): h.update(b)
    return h.hexdigest()


def manifest():
    base = os.path.join(ROOT, "research_plan", "results_data")
    files = sorted(f for f in glob.glob(os.path.join(base, "**", "*"), recursive=True)
                   if os.path.isfile(f) and "/r5/" not in f)
    return {os.path.relpath(f, base): dict(bytes=os.path.getsize(f), sha256=sha(f)[:16]) for f in files}


def ds_files(kb, acc, ref):
    """All file names of dataset `ref`, every page (the CLI returns 20 per page by default)."""
    names, tok = [], None
    for _ in range(100):
        a = ["datasets", "files", ref, "--format", "json", "--page-size", "200"] + (["--page-token", tok] if tok else [])
        o = kb._k(acc, *a, timeout=120)
        try:
            j = json.loads(o[o.index("{"):] if o.lstrip()[:1] != "[" else o)
        except ValueError:
            return None, o[-300:]
        items = j.get("datasetFiles", j.get("files", [])) if isinstance(j, dict) else j
        names += [x.get("name") or x.get("nameNullable") or str(x) for x in items]
        tok = j.get("nextPageToken") if isinstance(j, dict) else None
        if not tok: break
    return names, ""


def inventory(kb, acc):
    sys.path.insert(0, os.path.join(ROOT, "experiments", "vector_search"))
    from experiments.vector_search.sa_runs.make_jobs import DS
    from experiments.vector_search.sa_runs.data import SETS
    rows, ok = [], True
    for name, src in DS.items():
        ref = src.split(":", 1)[1]; need = [SETS[name][k] for k in ("base", "learn", "test", "gt") if SETS[name].get(k)]
        files, err = ds_files(kb, acc, ref)
        miss = [f for f in need if files is None or not any(x.endswith(f) for x in files)]
        ok &= not miss
        rows.append(dict(data=name, ref=ref, nfiles=None if files is None else len(files), missing=miss, error=err))
    return rows, ok


def c_jobs():
    out = []
    for p in sorted(glob.glob(os.path.join(CDIR, "jobs_w*.json"))):
        for j in json.load(open(p)):
            owner = j.get("owner")
            slug = re.sub(r"[^a-z0-9-]+", "-", ("cq-" + j["name"]).lower()).strip("-")[:50]   # launch.py::slug
            out.append(dict(wave=os.path.basename(p), name=j["name"], owner=owner, kid=f"{owner}/{slug}" if owner else None))
    return out


def recover_c(kb, accounts):
    rows = []
    for j in c_jobs():
        r = dict(j, status="NOT_PUSHED" if not j["owner"] else "UNKNOWN", files=0)
        if j["owner"]:
            if j["owner"] not in accounts:
                r["status"] = "NO_TOKEN"
            else:
                o = kb._k(j["owner"], "kernels", "status", j["kid"], timeout=120)
                m = STATUS_RE.search(o); r["status"] = m.group(1) if m else "ERR:" + o[-120:].replace("\n", " ")
                dst = os.path.join(CDIR, "results", j["name"])
                if r["status"] == "COMPLETE":
                    have = glob.glob(os.path.join(dst, "**", "*.json*"), recursive=True)
                    if not have:
                        os.makedirs(dst, exist_ok=True)
                        kb._k(j["owner"], "kernels", "output", j["kid"], "-p", dst, timeout=1800)
                    r["files"] = len([f for f in glob.glob(os.path.join(dst, "**", "*"), recursive=True) if os.path.isfile(f)])
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kag", required=True); ap.add_argument("--scratch", required=True)
    ap.add_argument("--acc", required=True, help="account that will run the wave (dataset listing must work from it)")
    ap.add_argument("--skip-c", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.scratch, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    kb = KaggleBackend(a.kag, a.scratch)
    accounts = {l.split("\t")[0] for l in open(os.path.join(os.environ["SP"], "secrets", "accounts.tsv")) if "\t" in l}
    man = manifest(); inv, ok = inventory(kb, a.acc)
    crows = [] if a.skip_c else recover_c(kb, accounts)
    json.dump(dict(results_data=man, datasets=inv, direction_c=crows), open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    L = ["# W0-00 RECOVER: inventory (generated by kaggle_ops/recover_r5.py)", "",
         f"results_data files: {len(man)}", "", "| data | dataset | files | missing | error |", "|---|---|---|---|---|"]
    L += [f"| {r['data']} | {r['ref']} | {r['nfiles']} | {', '.join(r['missing']) or '-'} | {r['error'][:80] or '-'} |" for r in inv]
    if crows:
        from collections import Counter
        L += ["", "## Direction C kernels", "", "| status | count |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in sorted(Counter(r["status"] for r in crows).items())]
        L += ["", "| job | owner | status | files |", "|---|---|---|---|"]
        L += [f"| {r['name']} | {r['owner']} | {r['status']} | {r['files']} |" for r in crows]
    open(os.path.join(OUT, "inventory.md"), "w").write("\n".join(L) + "\n")
    if crows and any(r["files"] for r in crows):
        subprocess.run([sys.executable, os.path.join(CDIR, "analyze.py")], check=False, stdout=subprocess.DEVNULL)
    print("\n".join(L[:12 + len(inv)]))
    print("G0", "PASS" if ok else "FAIL (dataset files missing or not listable)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
