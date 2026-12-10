#!/usr/bin/env python3
"""Publish a reusable dataset / result folder as a PUBLIC Kaggle dataset under the dataset owner
(user rule 10/12/2026: nhatlong1103, or yuan1103 when the first is busy; config.json "dataset_owners"), so every other
account only mounts it. Rules: quy_tac_toi_uu/06_DATASET_TAI_SU_DUNG.md. Lessons built in:
  * --public at creation (a private dataset cannot be mounted by other accounts; A85a);
  * hardlinks, never symlinks (symlink upload -> empty 22 B zip; R6); `-r zip` for sub-folders;
  * title 6-50 chars (a too-long title fails AFTER the whole upload), slug >= 5 chars; '+' in file names is dropped by
    Kaggle; .zip files are auto-extracted by Kaggle -> warned;
  * wait for status "ready" before anything mounts it (A78: old version mounted, new flags silently ignored);
  * check the file count after upload (a 499 error can still create the dataset; R6);
  * same content (sha256) already published -> nothing is uploaded again (DATASETS.md is the catalog).
Every Kaggle call goes through orchestrate.KaggleBackend._k (kag.sh + shared API gate; tokens never printed).
CLI:  python3 -m kaggle_ops.publish_dataset <folder> <slug> --title "Title 6-50 chars" [--note "what it is"]
      [--owners a,b] [--kag $SP/kag.sh] [--wait-min 30] [--dry-run]"""
import os, re, sys, json, time, shutil, hashlib, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from kaggle_ops.accounts import DATASET_OWNERS, granted

CATALOG = os.path.join(ROOT, "DATASETS.md")
BUSY = re.compile(r"rate limit|429|too many requests|timed out|timeout|503|502|500 |internal server|no token for", re.I)


def files_of(folder):
    out = []
    for d, subs, fs in os.walk(folder, followlinks=True):
        subs[:] = sorted(s for s in subs if not s.startswith("."))
        out += [os.path.join(d, f) for f in sorted(fs) if not f.startswith(".") and f != "dataset-metadata.json"]
    return out


def content_hash(folder):
    h = hashlib.sha256()
    for p in files_of(folder):
        h.update(os.path.relpath(p, folder).encode() + b"\0")
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def check(folder, slug, title):
    """-> (errors, warnings). Errors stop the publish before any byte is uploaded."""
    err, warn = [], []
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,49}", slug): err.append(f"slug {slug!r}: 5-50 chars, a-z 0-9 '-'")
    if not 6 <= len(title) <= 50: err.append(f"title has {len(title)} chars (Kaggle: 6-50; fails after the upload)")
    fs = files_of(folder)
    if not fs: err.append("folder is empty")
    if any(os.path.islink(p) for p in fs): warn.append("symlinks are copied as hardlinks/copies (symlink upload = empty zip)")
    if any("+" in os.path.basename(p) for p in fs): warn.append("'+' in file names is dropped by Kaggle")
    if any(p.endswith(".zip") for p in fs): warn.append(".zip files are auto-extracted by Kaggle")
    return err, warn


def stage(folder, dest, owner, slug, title):
    if os.path.exists(dest): shutil.rmtree(dest)
    for p in files_of(folder):
        q = os.path.join(dest, os.path.relpath(p, folder)); os.makedirs(os.path.dirname(q), exist_ok=True)
        src = os.path.realpath(p)
        try:
            os.link(src, q)                          # hardlink: no copy, no symlink
        except OSError:
            shutil.copy2(src, q)                     # other file system
    json.dump({"title": title, "id": f"{owner}/{slug}", "licenses": [{"name": "CC0-1.0"}]},
              open(os.path.join(dest, "dataset-metadata.json"), "w"), indent=1)
    return dest


def catalog_find(h):
    if not os.path.exists(CATALOG): return None
    for l in open(CATALOG):
        if h[:16] in l and l.startswith("|"): return l.split("|")[1].strip().strip("`")
    return None


def catalog_add(ref, title, h, n, note):
    if not os.path.exists(CATALOG):
        open(CATALOG, "w").write("# Kaggle datasets tái sử dụng (PUBLIC)\n\n| Dataset | Tiêu đề | sha256[:16] | Số file | Ngày | Nội dung |\n"
                                 "|---|---|---|---|---|---|\n")
    with open(CATALOG, "a") as f:
        f.write(f"| `{ref}` | {title} | {h[:16]} | {n} | {time.strftime('%Y-%m-%d', time.gmtime())} | {note} |\n")


def publish(folder, slug, title, backend, owners=None, note="", wait_s=1800, poll_s=30, sleep=time.sleep, log=print):
    """-> {"ref", "owner", "reused", "files"}; raises RuntimeError with the reason when no owner can publish."""
    err, warn = check(folder, slug, title)
    if err: raise RuntimeError("; ".join(err))
    for w in warn: log("WARNING: " + w)
    h = content_hash(folder); n = len(files_of(folder))
    old = catalog_find(h)
    if old:
        log(f"same content already published as {old}: nothing uploaded"); return {"ref": old, "reused": True, "files": n}
    have = set(granted())
    owners = [o for o in (owners or DATASET_OWNERS) if o in have] or list(owners or DATASET_OWNERS)
    tmp = tempfile.mkdtemp(prefix="pubds_"); reasons = []
    try:
        for owner in owners:
            d = stage(folder, os.path.join(tmp, owner), owner, slug, title)
            st = backend._k(owner, "datasets", "status", f"{owner}/{slug}", timeout=120).strip().lower()
            exists = st.endswith("ready") or "pending" in st
            args = (["datasets", "version", "-p", d, "-m", f"sha256 {h[:16]}", "-r", "zip"] if exists else
                    ["datasets", "create", "-p", d, "--public", "-r", "zip"])
            out = backend._k(owner, *args, timeout=7200)
            st2 = backend._k(owner, "datasets", "status", f"{owner}/{slug}", timeout=120).strip().lower()
            landed = (st2.endswith("ready") or "pending" in st2) and not exists     # 10/12: CLI text lacked every keyword
            if not landed and (BUSY.search(out) or not re.search(r"success|created|uploaded|version", out, re.I)):
                reasons.append(f"{owner}: {out.strip()[-200:]}"); log(f"{owner} busy/failed -> next owner"); continue
            t0 = time.time(); st = ""
            while time.time() - t0 < wait_s:
                st = backend._k(owner, "datasets", "status", f"{owner}/{slug}", timeout=120).strip().lower()
                if st.endswith("ready"): break
                sleep(poll_s)
            if not st.endswith("ready"):
                raise RuntimeError(f"{owner}/{slug}: not ready after {wait_s / 60:.0f} min (status {st[-80:]!r})")
            lst = backend._k(owner, "datasets", "files", f"{owner}/{slug}", "--page-size", "200", "-v", timeout=300)
            seen = max(0, len([l for l in lst.splitlines() if l.strip()]) - 1)          # CSV minus the header
            if n <= 200 and seen < n:
                raise RuntimeError(f"{owner}/{slug}: Kaggle lists {seen} files, {n} were uploaded (R6)")
            if n > 200: log(f"{n} files: first page lists {seen}; check the rest with --page-token")
            ref = f"{owner}/{slug}"; catalog_add(ref, title, h, n, note)
            log(f"published PUBLIC {ref} ({n} files) -> DATASETS.md"); return {"ref": ref, "owner": owner, "reused": False, "files": n}
        raise RuntimeError("no dataset owner could publish: " + " | ".join(reasons))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Publish a folder as a PUBLIC Kaggle dataset (quy_tac_toi_uu/06).")
    ap.add_argument("folder"); ap.add_argument("slug")
    ap.add_argument("--title", required=True, help="6-50 chars")
    ap.add_argument("--note", default=""); ap.add_argument("--owners", help="comma list; default config dataset_owners")
    ap.add_argument("--kag", help="default $SP/kag.sh"); ap.add_argument("--wait-min", type=float, default=30)
    ap.add_argument("--dry-run", action="store_true", help="check only, no Kaggle call")
    ap.add_argument("--scratch", help="dir of the shared API gate file: MUST be the running orchestrator's --scratch "
                                      "(default $SP/orch); a different dir means a second, unshared gate")
    o = ap.parse_args()
    if o.dry_run:
        e, w = check(o.folder, o.slug, o.title); h = content_hash(o.folder)
        print(json.dumps({"errors": e, "warnings": w, "sha256": h, "files": len(files_of(o.folder)),
                          "already": catalog_find(h)}, indent=1)); sys.exit(1 if e else 0)
    from kaggle_ops.orchestrate import KaggleBackend
    sp = os.environ.get("SP") or sys.exit("export SP=<scratchpad> first")
    scratch = o.scratch or os.path.join(sp, "orch"); os.makedirs(scratch, exist_ok=True)
    b = KaggleBackend(o.kag or os.path.join(sp, "kag.sh"), scratch)
    r = publish(o.folder, o.slug, o.title, b, o.owners.split(",") if o.owners else None, o.note,
                wait_s=60 * o.wait_min)
    print(json.dumps(r))
