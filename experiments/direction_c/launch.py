#!/usr/bin/env python3
"""Build + push Kaggle CPU kernels for cq jobs; poll; download outputs.
Tokens are read from env KG_<account> (never written to disk).
  python launch.py push <jobs.json> [name ...]
  python launch.py status <jobs.json>
  python launch.py pull <jobs.json>
"""
import json, os, sys, subprocess, re, time

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET = "nhatlong1103/cq-ptq-tokens"


def kg(account, *args, timeout=300):
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = os.environ["KG_" + account]
    env.pop("KAGGLE_USERNAME", None)
    env.pop("KAGGLE_KEY", None)
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, env=env, timeout=timeout)
    return (r.stdout + r.stderr).strip()


def slug(name):
    return re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")[:50]


def build(job, owner):
    d = os.path.join(ROOT, "kernels", job["name"])
    os.makedirs(d, exist_ok=True)
    J = dict(job["J"])
    J.setdefault("outdir", "/kaggle/working")
    code = open(os.path.join(ROOT, "cq.py")).read()
    script = "import json as _json\nJOB = _json.loads(" + repr(json.dumps(J)) + ")\n" + code
    assert len(script) < 900_000
    open(os.path.join(d, "run.py"), "w").write(script)
    meta = {"id": f"{owner}/{slug('cq-' + job['name'])}", "title": slug("cq-" + job["name"]), "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": [DATASET],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    return d, meta["id"]


def main():
    cmd, jf = sys.argv[1], sys.argv[2]
    jobs = json.load(open(jf))
    sel = set(sys.argv[3:])
    for job in jobs:
        if sel and job["name"] not in sel:
            continue
        acc, owner = job["account"], job["owner"]
        kid = f"{owner}/{slug('cq-' + job['name'])}"
        if cmd == "push":
            d, kid = build(job, owner)
            out = kg(acc, "kernels", "push", "-p", d)
            ok = "successfully pushed" in out and not re.search(r"not valid|invalid .*source", out, re.I)
            print(("PUSHED " if ok else "PUSH_FAIL ") + kid + " :: " + out.splitlines()[-1][:200], flush=True)
        elif cmd == "status":
            out = kg(acc, "kernels", "status", kid)
            m = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', out)
            print(f"{job['name']:28s} {kid:55s} {m.group(1) if m else 'unknown: ' + out[:120]}", flush=True)
        elif cmd == "pull":
            od = os.path.join(ROOT, "results", job["name"])
            os.makedirs(od, exist_ok=True)
            out = kg(acc, "kernels", "output", kid, "-p", od, "--file-pattern",
                     r".*(summary\.json|layers\.jsonl|arrays_L\d+\.npz|DONE|\.log)$", timeout=900)
            print(job["name"], sorted(os.listdir(od)), flush=True)


if __name__ == "__main__":
    main()
