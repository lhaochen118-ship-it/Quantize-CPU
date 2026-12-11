"""Mechanical audit: what the session knows vs what the repo records.

Run before saying "nothing is missing". Each check prints MISSING lines; an empty report means covered.
  python3 kaggle_ops/audit_knowledge.py --sp $SP [--transcript <session.jsonl>]

Checks
  1. literature: every arXiv id fetched into $SP/*.xml appears somewhere in the repo
  2. results: every "MISSING" / "chưa về" marker in research_plan/RESULTS_R*.md vs results_data/r*.json keys
  3. scratch: result dirs under $SP (dir_*.json producers) whose json files are not copied under research_plan/results_data
  4. errors (with --transcript): distinct error lines from tool results, so each can be mapped to experience_faults/
Tokens and e-mail addresses are scrubbed from everything printed.
"""
import argparse, glob, json, os, re, subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRUB = [(re.compile(r"KGAT_\w+|hf_\w{20,}"), "<TOKEN>"), (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>")]


def scrub(t):
    for r, s in SCRUB:
        t = r.sub(s, t)
    return t


def in_repo(text):
    return subprocess.run(["git", "-C", ROOT, "grep", "-qF", "--", text]).returncode == 0


def literature(sp):
    ids = set()
    for f in glob.glob(os.path.join(sp, "*.xml")):
        ids |= {re.sub(r"v\d+$", "", m) for m in re.findall(r"<id>https?://arxiv.org/abs/([^<]+)</id>", open(f).read())}
    miss = sorted(i for i in ids if not in_repo(i))
    print(f"[literature] {len(ids)} arXiv ids fetched, {len(miss)} not in repo")
    for i in miss:
        print("  MISSING", i)


def results():
    for md in sorted(glob.glob(os.path.join(ROOT, "research_plan", "RESULTS_R*.md"))):
        tag = os.path.basename(md)[len("RESULTS_"):-3].lower()
        js = os.path.join(ROOT, "research_plan", "results_data", tag + ".json")
        keys = set(json.load(open(js))) if os.path.exists(js) else set()
        txt = open(md).read(); n = 0
        for line in txt.splitlines():
            m = re.match(r"- \*\*(\w\d\d)\*\*", line)
            if m and re.search(r"MISSING(?! at snapshot)|chưa về", line):
                have = sorted({k.split("|")[1] for k in keys if k.split("|")[0] == m.group(1)})
                print(f"  MISSING-MARKER {tag} {m.group(1)} data in json: {have}"); n += 1
        print(f"[results] {os.path.basename(md)}: {n} open MISSING markers")


def scratch(sp):
    saved = {os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "research_plan", "results_data", "**", "*.json"), recursive=True)}
    agg = os.path.join(ROOT, "research_plan", "results_data")
    aggtext = " ".join(open(p).read() for p in glob.glob(os.path.join(agg, "**", "*.json"), recursive=True))
    for d in sorted({os.path.dirname(p) for p in glob.glob(os.path.join(sp, "**", "dir_*.json"), recursive=True)}):
        if "/k/" in d + "/":            # Kaggle outputs: covered by results_data/r*.json aggregates
            continue
        fs = glob.glob(os.path.join(d, "dir_*.json"))
        def tag(f):
            try:
                r = json.load(open(f)); r = r[0] if isinstance(r, list) and r else r
                return (r.get("rows") or [{}])[0].get("tag") if isinstance(r, dict) and "rows" in r else (r.get("tag") if isinstance(r, dict) else None)
            except Exception:
                return None
        miss = [f for f in fs if os.path.basename(f) not in saved and os.path.basename(f)[:-5] not in aggtext
                and not ((t := tag(f)) and f'"{t}"' in aggtext)]
        if miss:
            print(f"  MISSING {len(miss)}/{len(fs)} result files from {os.path.relpath(d, sp)}")
    print("[scratch] done")


def errors(tr):
    seen = {}
    for line in open(tr):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        c = d.get("message", {}).get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if b.get("type") != "tool_result":
                continue
            cc = b.get("content")
            t = cc if isinstance(cc, str) else " ".join(x.get("text", "") for x in cc if isinstance(x, dict)) if isinstance(cc, list) else ""
            for m in re.findall(r"^\s*(\w+(?:Error|Exception)\b[^\n]{0,120})", t, re.M):
                k = re.sub(r"\d+", "N", m.strip())
                seen.setdefault(k, d.get("timestamp", "")[:16])
    print(f"[errors] {len(seen)} distinct error lines; map each to experience_faults/ (grep the key words)")
    for k, ts in sorted(seen.items(), key=lambda x: x[1]):
        print("  ", ts, scrub(k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sp", required=True, help="scratchpad root")
    ap.add_argument("--transcript", help="session transcript .jsonl (read locally only; output is scrubbed)")
    a = ap.parse_args()
    literature(a.sp); results(); scratch(a.sp)
    if a.transcript:
        errors(a.transcript)
