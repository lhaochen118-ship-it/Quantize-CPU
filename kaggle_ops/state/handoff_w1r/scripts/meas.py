"""Collect (direction, data) -> (wall min, peak GB) from collected smoke2 session logs."""
import glob, json, re, sys
SP = "/tmp/claude-0/s/186534442298/scratchpad"; out = {}
for f in glob.glob(f"{SP}/w1/k/cpu/out_qsa-cpu-w1r-*/qsa-cpu-*.log"):
    for m in re.finditer(r"job \d+ '[^']*--data (\w+) --nitems 50000 --dir ([A-Z]\d\d) [^']*' rc=(\d+) ([0-9.]+) min peak ([0-9.]+) GB", open(f).read()):
        d, did, rc, w, g = m.groups()
        if did[0] in "KLMNPQRSTU": out[f"{did}|{d}"] = (float(w), float(g), int(rc))
json.dump(out, open(f"{SP}/d2/smoke2_meas.json", "w"), indent=0)
print(len(out), "measured;", "failed:", [k for k, v in out.items() if v[2]])
t = sorted(((v[0], k) for k, v in out.items()), reverse=True)[:8]; print("slowest:", t)
print("max GB:", max(v[1] for v in out.values()))
