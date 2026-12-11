"""Collect the rows of every direction job (dir_<ID>_<data>_s<seed>[_n<items>].json under a root) into one markdown
report: one table per (direction, data, seed), constant columns moved to a header line, floats rounded to 4 digits.
python experiments/vector_search/sa_runs/aggregate_dirs.py <root> <out.md> [--json out.json] [--fams KLMN...]"""
import sys, os, glob, json, re, collections

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))   # repo root (titles)

DROP = {"tag", "data", "seed", "n", "d"}


def load(root, fams=None):
    """A key seen twice (retried session, or a re-run after a fix) keeps the NEWEST file: a re-run after a fix must
    supersede the old output even when it has fewer rows (the old rule kept the fuller file, which kept buggy runs)."""
    out = collections.OrderedDict(); mt = {}
    for f in sorted(glob.glob(os.path.join(root, "**", "dir_*.json"), recursive=True)):
        m = re.match(r"dir_([A-Z]+\d\d)_(.+)_s(\d+)(?:_n(\d+))?\.json$", os.path.basename(f))
        if not m: continue
        key = (m.group(1), m.group(2) + (f"_n{m.group(4)}" if m.group(4) else ""), int(m.group(3)))
        if fams and m.group(1).rstrip("0123456789") not in fams: continue
        rows = json.load(open(f)); t = os.path.getmtime(f)
        if key not in out or t > mt[key]: out[key], mt[key] = rows, t
    return out


def fmt(v):
    if isinstance(v, float): return f"{v:.4f}"
    return str(v)


def table(rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in DROP and k not in cols: cols.append(k)
    const = {k: rows[0].get(k) for k in cols if len(rows) > 1 and all(r.get(k) == rows[0].get(k) for r in rows)}
    var = [k for k in cols if k not in const]
    lines = []
    if const: lines.append("constant: " + ", ".join(f"{k}={fmt(v)}" for k, v in const.items()))
    if var:
        lines.append("| " + " | ".join(var) + " |"); lines.append("|" + "---|" * len(var))
        for r in rows: lines.append("| " + " | ".join(fmt(r.get(k, "")) for k in var) + " |")
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Aggregate dir_*.json direction results into markdown (+ json)")
    ap.add_argument("root"); ap.add_argument("out"); ap.add_argument("--json"); ap.add_argument("--fams")
    a = ap.parse_args(); root, out, fams = a.root, a.out, a.fams
    res = load(root, fams); titles = {}
    try:
        from experiments.vector_search.sa_runs import directions as dmod
        dmod.load_all()
        titles = {k: v[0] for k, v in dmod.REG.items()}
    except Exception:
        pass
    md = [f"# Direction results ({len(res)} jobs)", ""]
    for (did, data, seed), rows in res.items():
        md += [f"## {did} {data} s{seed}: {titles.get(did, '')}", "", table(rows), ""]
    open(out, "w").write("\n".join(md))
    if a.json:
        json.dump({f"{d}|{b}|{c}": r for (d, b, c), r in res.items()}, open(a.json, "w"))
    print(f"{len(res)} jobs -> {out}")


if __name__ == "__main__":
    main()
