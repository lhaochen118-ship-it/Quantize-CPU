#!/usr/bin/env python3
"""Build one Kaggle kernel (script) that runs a list of tasks on EVERY GPU of the session (ported from HMM-Develop
kaggle/l4x4/build.py; lessons: experience_good/experiences_parallel.md).
Usage:
  build.py <out_dir> <owner/slug> <tier l4|rtx> <run_id> --task-dir DIR [--smoke] [--wpg N] [--ds a,b,c]
           [--payload-dataset owner/slug] [--public] TASK.json...
  TASK.json: {"kind": "<k>", "task_id": "...", ...}; DIR must hold task_<k>.py for every kind used. A task module defines
             needed(cfg), accept(cfg, dir, file), make_units(tid, cfg, smoke=False), prepare(cfg, ctx),
             run_unit(state, unit, hb), merge(tid, cfg, parts) and optionally key(cfg, dir, file), setup(ctx).
  --public: PUBLIC kernel -> CPU sessions of ANY account can mount its output directly as `owner/slug` (no download +
            dataset upload); use "after": ["owner/slug"] in the CPU plan.
Tiers (user decision 10/12/2026: ONLY these two, NO T4):
  l4  -> machine_shape NvidiaL4 + competition gemma-4-developer-agent, 4 GPUs (default WPG 3)
  rtx -> machine_shape NvidiaRtxPro6000 + competition generalist-gaming-agent, 1 GPU
Exactly ONE grant competition per kernel (A96). Normally push through kaggle_ops/gpu_dispatch.py, which re-writes the
machine/grant per tier, prepends gpu_guard (count + name check) and re-pushes on infra failures; the metadata written
here is what a direct push would use."""
import os, sys, json, zlib, base64

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["common.py", "launcher.py", "worker.py"]
TIERS = {"l4": {"machine_shape": "NvidiaL4", "competition": "gemma-4-developer-agent", "gpus": 4},
         "rtx": {"machine_shape": "NvidiaRtxPro6000", "competition": "generalist-gaming-agent", "gpus": 1}}


def main(a):
    out, kid, tier, run_id = a[:4]; rest = a[4:]
    if tier not in TIERS:
        sys.exit(f"tier must be one of {sorted(TIERS)} (T4 is not used in this project), got {tier!r}")
    opt = lambda k, d=None: rest[rest.index(k) + 1] if k in rest else d
    smoke = "--smoke" in rest
    wpg = int(opt("--wpg", 3))
    ds = opt("--ds").split(",") if "--ds" in rest else []
    pds = opt("--payload-dataset")
    tdir = opt("--task-dir")
    public = "--public" in rest
    if not tdir: sys.exit("--task-dir DIR (with task_<kind>.py) is required")
    flags_with_value = {"--wpg", "--ds", "--payload-dataset", "--task-dir"}
    files_ = [x for i, x in enumerate(rest) if x.endswith(".json") and (i == 0 or rest[i - 1] not in flags_with_value)]
    tasks = {}
    for p in files_:
        cfg = json.load(open(p)); tasks[cfg["task_id"]] = cfg
    kinds = sorted({c["kind"] for c in tasks.values()})
    files = {n: open(os.path.join(HERE, n)).read() for n in FILES}
    for k in kinds:
        files[f"task_{k}.py"] = open(os.path.join(tdir, f"task_{k}.py")).read()
    T = TIERS[tier]
    bundle = {"opts": {"run_id": run_id, "smoke": smoke, "wpg": wpg if T["gpus"] > 1 else max(1, wpg),
                       "requested": tier, "requested_gpus": T["gpus"]},
              "tasks": tasks, "files": files}
    if pds:                                # Kaggle refuses scripts > ~1 MB: ship the task payload as a dataset
        tf = f"tasks_{run_id}.json"; pdir = os.path.join(out, "payload"); os.makedirs(pdir, exist_ok=True)
        json.dump(tasks, open(os.path.join(pdir, tf), "w"))
        json.dump({"title": pds.split("/")[1], "id": pds, "licenses": [{"name": "CC0-1.0"}]},
                  open(os.path.join(pdir, "dataset-metadata.json"), "w"))
        bundle["tasks"] = {}; bundle["tasks_file"] = tf; ds = ds + [pds]
    b64 = base64.b64encode(zlib.compress(json.dumps(bundle).encode(), 9)).decode()
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "run.py"), "w") as f:
        f.write('"""multi-GPU runner (kaggle_ops/multigpu): ' + run_id + '"""\n'
                "import os, sys, json, zlib, base64\n"
                f'BUNDLE = json.loads(zlib.decompress(base64.b64decode("{b64}")))\n'
                'JOBD = os.environ.setdefault("GPUJOB_DIR", "/kaggle/tmp/gpujob"); os.makedirs(JOBD, exist_ok=True)\n'
                'for _n, _s in BUNDLE["files"].items():\n'
                '    open(os.path.join(JOBD, _n), "w").write(_s)\n'
                'if "tasks_file" in BUNDLE:\n'
                '    for _d, _s, _f in os.walk("/kaggle/input"):\n'
                '        if _d.count(os.sep) >= 6: _s[:] = []\n'
                '        if BUNDLE["tasks_file"] in _f:\n'
                '            BUNDLE["tasks"] = json.load(open(os.path.join(_d, BUNDLE["tasks_file"]))); break\n'
                '    print("payload", BUNDLE["tasks_file"], "tasks", sorted(BUNDLE["tasks"]), flush=True)\n'
                "sys.path.insert(0, JOBD)\n"
                "import launcher\n"
                "sys.exit(0 if launcher.main(BUNDLE) else 1)\n")
    size = os.path.getsize(os.path.join(out, "run.py"))
    if size > 900_000:
        sys.exit(f"run.py is {size / 1e6:.2f} MB (> ~1 MB is refused by Kaggle): use --payload-dataset")
    meta = {"id": kid, "title": kid.split("/")[1], "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": not public, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": ds, "kernel_sources": [], "model_sources": [],
            "competition_sources": [T["competition"]], "machine_shape": T["machine_shape"]}
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
    print(f"built {out}: {len(tasks)} tasks {sorted(tasks)} | run.py {size / 1e6:.2f} MB | tier {tier} smoke={smoke}")


if __name__ == "__main__":
    main(sys.argv[1:])
