#!/usr/bin/env python3
"""Aggregate E1/E2 results -> results/report.md + results/e1_layers.csv"""
import json, os, glob, math, sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
MODELS = {"q06": "Qwen3-0.6B", "q17": "Qwen3-1.7B", "l1b": "Llama-3.2-1B"}


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def load_e1(tag):
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, f"e1-{tag}-L*"))):
        f = os.path.join(d, "layers.jsonl")
        if os.path.exists(f):
            rows += [json.loads(l) for l in open(f)]
    return rows


def q(x, p):
    return float(np.quantile(np.asarray(x, float), p))


def e1_section(tag, out):
    rows = load_e1(tag)
    if not rows:
        return
    nl = len({r["layer"] for r in rows})
    out.append(f"\n## E1 {MODELS[tag]} ({nl} layers, {len(rows)//2} linears)\n")
    out.append("| rot | R_crit strict (median [p10,p90]) | R_crit q01 | R_crit q05 | R_crit q10 | 1/2log2 AM/GM SIC | KLT | gap@2 | gap@3 | zero-frac@2 | param-wtd R_crit q05 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for rot in ("none", "haar:0"):
        rr = [r for r in rows if r["rot"] == rot]
        if not rr:
            continue
        w = np.array([r["m"] * r["sic_n"] for r in rr], float)
        f = lambda k: f"{q([r[k] for r in rr], .5):.2f} [{q([r[k] for r in rr], .1):.2f},{q([r[k] for r in rr], .9):.2f}]"
        pw = float(np.sum(w * np.array([r["sic_R_crit_q05"] for r in rr])) / w.sum())
        out.append(f"| {rot} | {f('sic_R_crit')} | {f('sic_R_crit_q01')} | {f('sic_R_crit_q05')} | {f('sic_R_crit_q10')} | "
                   f"{f('sic_amgm_bits')} | {f('klt_amgm_bits')} | {f('sic_gap_bits@2')} | {f('sic_gap_bits@3')} | "
                   f"{f('sic_zero_frac@2')} | {pw:.2f} |")
    # by linear type
    out.append("\nR_crit q05 / AM-GM bits by linear type (median, rot=none -> haar):\n")
    out.append("| linear | R_crit q05 none | haar | AM/GM none | haar | relD GPTQ b2 none | haar | relD GPTQ b3 none | haar |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for nm in sorted({r["name"] for r in rows}):
        a = [r for r in rows if r["name"] == nm and r["rot"] == "none"]
        b = [r for r in rows if r["name"] == nm and r["rot"] == "haar:0"]
        med = lambda rr, k: q([r[k] for r in rr], .5) if rr else float("nan")
        out.append(f"| {nm} | {med(a,'sic_R_crit_q05'):.2f} | {med(b,'sic_R_crit_q05'):.2f} | {med(a,'sic_amgm_bits'):.2f} | "
                   f"{med(b,'sic_amgm_bits'):.2f} | {med(a,'gptq_b2_g128_relD'):.4f} | {med(b,'gptq_b2_g128_relD'):.4f} | "
                   f"{med(a,'gptq_b3_g128_relD'):.5f} | {med(b,'gptq_b3_g128_relD'):.5f} |")
    # H-A2: predicted vs measured
    out.append("\nH-A2 (Spearman across linears, rot=none): predictor vs measured relative distortion\n")
    out.append("| predictor | GPTQ b2 | GPTQ b3 | GPTQ b4 | RTN b2 | RTN b3 |")
    out.append("|---|---|---|---|---|---|")
    rr = [r for r in rows if r["rot"] == "none"]
    preds = {
        "pred D_unif (n*m*AM*2^-2b / trWHW)": lambda r, b: r["m"] * r["sic_n"] * 2 ** r["sic_log2_am"] * 2 ** (-2 * b) / r["tr_WHW"],
        "gap@2 (wf vs uniform)": lambda r, b: r["sic_gap_bits@2"],
        "R_crit q05": lambda r, b: r["sic_R_crit_q05"],
        "AM/GM bits": lambda r, b: r["sic_amgm_bits"],
    }
    for pn, pf in preds.items():
        cells = []
        for meth, b in (("gptq", 2), ("gptq", 3), ("gptq", 4), ("rtn", 2), ("rtn", 3)):
            k = f"{meth}_b{b}_g128_relD"
            cells.append(f"{spearman([pf(r, b) for r in rr], [r[k] for r in rr]):.2f}")
        out.append(f"| {pn} | " + " | ".join(cells) + " |")
    # operational loss c_Q(b) = measured / Gaussian-ideal uniform
    out.append("\nOperational loss of GPTQ-g128 vs ideal Gaussian uniform-rate SIC, 1/2 log2(D_meas/D_ideal) bits (median [p10,p90]):\n")
    for rot in ("none", "haar:0"):
        rr = [r for r in rows if r["rot"] == rot]
        cells = []
        for b in (2, 3, 4):
            v = [0.5 * math.log2(r[f"gptq_b{b}_g128_relD"] / (r["m"] * r["sic_n"] * 2 ** r["sic_log2_am"] * 2 ** (-2 * b) / r["tr_WHW"])) for r in rr]
            cells.append(f"b{b}: {q(v,.5):.2f} [{q(v,.1):.2f},{q(v,.9):.2f}]")
        out.append(f"- {rot}: " + "; ".join(cells))
    # rotation effect vs R - R_crit
    out.append("\nRotation effect: fraction of linears where Haar rotation lowers GPTQ distortion\n")
    byk = {(r["layer"], r["name"]): {} for r in rows}
    for r in rows:
        byk[(r["layer"], r["name"])][r["rot"]] = r
    for b in (2, 3, 4):
        pairs = [(v["none"], v["haar:0"]) for v in byk.values() if "none" in v and "haar:0" in v]
        k = f"gptq_b{b}_g128_relD"
        wins = np.mean([h[k] < n_[k] for n_, h in pairs])
        dl = [0.5 * math.log2(h[k] / n_[k]) for n_, h in pairs]
        below = [d for (n_, h), d in zip(pairs, dl) if b < n_["sic_R_crit_q05"]]
        above = [d for (n_, h), d in zip(pairs, dl) if b >= n_["sic_R_crit_q05"]]
        out.append(f"- b={b}: rotation helps in {wins*100:.0f}% of linears; median Δ = {np.median(dl):+.3f} bit "
                   f"(below R_crit_q05: n={len(below)}, median {np.median(below) if below else float('nan'):+.3f}; "
                   f"above: n={len(above)}, median {np.median(above) if above else float('nan'):+.3f})")
    # GPTQ vs RTN
    for b in (2, 3):
        rr = [r for r in rows if r["rot"] == "none"]
        g = np.mean([r[f"gptq_b{b}_g128_relD"] < r[f"rtn_b{b}_g128_relD"] for r in rr])
        out.append(f"- GPTQ beats RTN at b={b} in {g*100:.0f}% of linears (rot=none)")


def e3_section(tag, out):
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, f"e3-{tag}-L*"))):
        f = os.path.join(d, "layers.jsonl")
        if os.path.exists(f):
            rows += [json.loads(l) for l in open(f)]
    if not rows:
        return
    out.append(f"\n## E3 {MODELS[tag]}: tiered vs uniform GPTQ, per linear (non-sequential), {len({r['layer'] for r in rows})} layers\n")
    out.append("Δ = 1/2 log2(D_tiered / D_uniform-at-same-bits) in bits (negative = tiered better); uniform at R=2.5 is time-sharing "
               "(linear in D) of uniform b2/b3 at the tiered layer's own eff bits. Median [p10,p90], % linears improved, and Δ of summed relD.\n")
    out.append("| variant | R | eff bits (median) | median Δ [p10,p90] | % improved | Δ on total |")
    out.append("|---|---|---|---|---|---|")
    keys = sorted({k[:-5] for k in rows[0] if k.endswith("_relD") and k.startswith("tier")})
    for k in keys:
        R = float(k.split("_R")[1])
        def uni(r):
            e2, e3 = r["uni_b2_eff"], r["uni_b3_eff"]
            d2, d3 = r["uni_b2_relD"], r["uni_b3_relD"]
            e = r[k + "_eff"]
            if e <= e2:  # below uniform-2: extrapolate with the 6.02 dB/bit slope (conservative for tiered)
                return d2 * 2 ** (-2 * (e - e2))
            if e >= e3:
                return d3 * 2 ** (-2 * (e - e3))
            t = (e - e2) / (e3 - e2)
            return (1 - t) * d2 + t * d3  # time-sharing between uniform 2- and 3-bit groups
        dl = [0.5 * math.log2(r[k + "_relD"] / uni(r)) for r in rows]
        tot = 0.5 * math.log2(sum(r[k + "_relD"] * r["tr_WHW"] for r in rows) / sum(uni(r) * r["tr_WHW"] for r in rows))
        out.append(f"| {k.split('_R')[0]} | {R:g} | {q([r[k + '_eff'] for r in rows], .5):.3f} | {q(dl, .5):+.3f} [{q(dl, .1):+.3f},{q(dl, .9):+.3f}] | "
                   f"{100 * np.mean([d < 0 for d in dl]):.0f}% | {tot:+.3f} |")
    for nm in sorted({r["name"] for r in rows}):
        rr = [r for r in rows if r["name"] == nm]
        k = "tier0234_meas_R2.5"
        if k + "_relD" in rr[0]:
            h = {}
            for r in rr:
                for t, c in r[k + "_hist"].items():
                    h[t] = h.get(t, 0) + c
            out.append(f"- {nm}: tiers used by {k}: {h}")


def e4_section(tag, out):
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, f"e4-{tag}-L*"))):
        f = os.path.join(d, "layers.jsonl")
        if os.path.exists(f):
            rows += [json.loads(l) for l in open(f)]
    if not rows:
        return
    out.append(f"\n## E4 {MODELS[tag]}: operational loss of fixed-rate GPTQ, {len({r['layer'] for r in rows})} layers\n")
    out.append("Loss = 1/2 log2(D / D_RD) in bits, D_RD = m * sum_k s_k * 2^-2b (Gaussian rate-distortion, uniform rate). "
               "Lloyd = Gaussian fixed-rate scalar floor. Median over linears [p10,p90].\n")
    out.append("| rot | b | Lloyd floor | GPTQ min-max | GPTQ MSE-clip | feedback-aware min-max | feedback-aware MSE | GPTQ LUT (Lloyd levels) | RTN min-max | clamp % | var inflation |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for rot in ("none", "haar:0"):
        rr = [r for r in rows if r["rot"] == rot]
        for b in (2, 3, 4):
            def cell(k):
                v = [0.5 * math.log2(r[k] / r[f"b{b}_ideal_gauss_rd"]) for r in rr if k in r]
                return f"{q(v,.5):.2f} [{q(v,.1):.2f},{q(v,.9):.2f}]" if v else "-"
            cl = q([r[f"b{b}_minmax_clamp"] * 100 for r in rr], .5)
            inf = q([r[f"b{b}_inflation_median"] for r in rr], .5)
            out.append(f"| {rot} | {b} | {cell(f'b{b}_ideal_lloyd')} | {cell(f'b{b}_minmax_relD')} | {cell(f'b{b}_mseclip_relD')} | "
                       f"{cell(f'b{b}_fbaware_minmax_relD')} | {cell(f'b{b}_fbaware_mse_relD')} | {cell(f'b{b}_lut_relD')} | "
                       f"{cell(f'b{b}_rtn_minmax_relD')} | {cl:.2f} | {inf:.2f} |")


def e2_section(out):
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, "e2-*"))):
        f = os.path.join(d, "summary.json")
        if not os.path.exists(f):
            continue
        s = json.load(open(f))
        J = s["job"]
        rows.append((J["model"], J["method"], J.get("bits"), J.get("groupsize"), J.get("rotation"), s.get("eff_bits"),
                     s.get("ppl_wikitext2"), s.get("t_quant_s", 0) / 3600, s.get("t_ppl_s", 0) / 3600))
    if not rows:
        return
    out.append("\n## E2 sequential quantization, WikiText-2 PPL (ctx 2048)\n")
    out.append("| model | method | bits | g | rot | eff bits | PPL | quant h | eval h |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: (x[0], x[1] != "fp", -(x[2] or 99), x[4] or "")):
        out.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]:.3f} | {r[6]:.3f} | {r[7]:.2f} | {r[8]:.2f} |")


def main():
    out = ["# Direction C — E1/E2 results (auto-generated)"]
    for tag in MODELS:
        e1_section(tag, out)
        e3_section(tag, out)
        e4_section(tag, out)
    e2_section(out)
    txt = "\n".join(out) + "\n"
    open(os.path.join(RES, "report.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
