"""Aggregate core_sweep / btq / rhom outputs (any folder tree of <tag>.json + <tag>.npz) into tables with per-query
bootstrap CIs. Selection rule (protocol §53): kappa* / tier plan are chosen on Q_val (r10_val), reported on Q_test.
python experiments/vector_search/sa_runs/aggregate.py <root> <out_dir>"""
import os, sys, glob, json, numpy as np, collections
from scipy.stats import spearmanr

import argparse
_ap = argparse.ArgumentParser(description="Aggregate core_sweep / btq / rhom outputs with bootstrap CIs")
_ap.add_argument("root"); _ap.add_argument("out"); _a = _ap.parse_args()
root, out = _a.root, _a.out; os.makedirs(out, exist_ok=True)
rows = []
for p in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
    try:
        r = json.load(open(p))
    except ValueError:
        continue
    if isinstance(r, list) and r and isinstance(r[0], dict) and "tag" in r[0]:
        for x in r: x["_npz"] = p[:-5] + ".npz"
        rows += r
core = [r for r in rows if r["tag"].startswith("core")]
btq = [r for r in rows if r["tag"].startswith("btq")]
rng = np.random.default_rng(0)


def boot_diff(a, b, nb=2000):
    """Paired bootstrap over queries of mean(a - b); returns (mean, lo, hi)."""
    d = (np.asarray(a, np.float64) - np.asarray(b, np.float64)); n = len(d)
    bs = d[rng.integers(0, n, (nb, n))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def arr(r, key):
    z = np.load(r["_npz"])
    if key not in z.files: key = key.split("|", 1)[1]          # single-method files of early versions
    return z[key].astype(np.float64) / 10


rep = collections.OrderedDict()
# ---- RC-Clip: kappa* on val vs kappa = 1, on test, per (data, B, seed, method)
g = collections.defaultdict(list)
for r in core: g[(r["data"], r["B"], r["seed"], r["method"])].append(r)
clip = []
for k, rs in sorted(g.items()):
    base = [r for r in rs if r["kappa"] == 1.0]
    if not base: continue
    best = max(rs, key=lambda r: (round(r["r10_val"], 6), r["kappa"] == 1.0))   # ties -> kappa = 1 (no change)
    m, lo, hi = boot_diff(arr(best, f"{best['method']}|k{best['kappa']:g}_rt"), arr(base[0], f"{base[0]['method']}|k1_rt"))
    clip.append(dict(data=k[0], B=k[1], seed=k[2], method=k[3], kappa_star=best["kappa"], r10_k1=base[0]["r10"],
                     r10_kstar=best["r10"], gain=m, ci_lo=lo, ci_hi=hi, oracle_best_test=max(r["r10"] for r in rs)))
rep["rc_clip"] = clip
# ---- sigma_b vs MSE as predictors of 1 - recall (across configurations, per dataset)
pred = []
for data in sorted({r["data"] for r in core}):
    rs = [r for r in core if r["data"] == data and np.isfinite(r["sigma_b_med"]) and np.isfinite(r["mse"])]
    if len(rs) < 5: continue
    y = [1 - r["r10"] for r in rs]
    pred.append(dict(data=data, n_cfg=len(rs), rho_sigma_b=float(spearmanr([r["sigma_b_med"] for r in rs], y)[0]),
                     rho_mse=float(spearmanr([r["mse"] for r in rs], y)[0]),
                     rho_mse_top=float(spearmanr([r["mse_top"] for r in rs], y)[0])))
rep["predictors"] = pred
# ---- decomposition summary
rep["decomposition"] = [{k: r[k] for k in ("data", "B", "seed", "method", "kappa", "r_gauss", "r_gauss_q", "r_perm", "r_act",
                                           "corr_se", "corr_se_top100")} for r in core]
# ---- BTQ: per (data, base, kappa, seed, budget): best plan chosen on val per propensity vs uniform at the same budget
bt = []
gb = collections.defaultdict(list)
for r in btq: gb[(r["data"], r["base"], r["kappa"], r["seed"])].append(r)
for k, rs in sorted(gb.items()):
    uni = {int(r["lo"]): r for r in rs if r["plan"].startswith("uniform")}
    for B in sorted({round(r["avgbits"], 3) for r in rs if not r["plan"].startswith("uniform")}):
        cand = [r for r in rs if not r["plan"].startswith("uniform") and abs(r["avgbits"] - B) < 1e-3]
        ref = uni.get(int(B)) if float(B).is_integer() else None
        for prop in sorted({r["prop"] for r in cand}):
            c = [r for r in cand if r["prop"] == prop]; best = max(c, key=lambda r: r["r10_val"])
            e = dict(data=k[0], base=k[1], kappa=k[2], seed=k[3], budget=B, prop=prop, plan=best["plan"], r10=best["r10"],
                     r10_val=best["r10_val"])
            if ref is not None:
                m, lo, hi = boot_diff(arr(best, f"{best['plan']}|{prop}_rt"), arr(ref, f"{ref['plan']}|-_rt"))
                e.update(uniform_r10=ref["r10"], gain=m, ci_lo=lo, ci_hi=hi)
            bt.append(e)
rep["btq"] = bt
json.dump(rep, open(os.path.join(out, "aggregate.json"), "w"), indent=1)
print(f"{len(core)} core rows, {len(btq)} btq rows")
for x in pred: print("predictors", x)
for x in clip[:400]:
    print("clip {data:.14} B{B} s{seed} {method:18} k*={kappa_star:<5} {r10_k1:.4f} -> {r10_kstar:.4f} gain {gain:+.4f} [{ci_lo:+.4f},{ci_hi:+.4f}]".format(**x))
