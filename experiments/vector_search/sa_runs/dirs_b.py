"""Family B: clipping and scalar levels (where should the quantizer spend its range for the items that get selected?)."""
import numpy as np
from .directions import D
from qvs.core import quantize_codes
from qvs.sa import topk, empirical_propensity

KG = (0.75, 1.0, 1.25, 1.5, 2.0)


def transform_chunks(e, X, f, chunk=131072):
    """Apply f(Y_chunk) -> Yh_chunk over the transformed data; returns float32 (n, d)."""
    out = np.empty((X.shape[0], len(e.bits)), np.float32)
    for s in range(0, X.shape[0], chunk):
        out[s:s + chunk] = f(e.transform(X[s:s + chunk]))
    return out


def enc_scale(e, X, scale):
    return transform_chunks(e, X, lambda Y: quantize_codes(Y, e.bits, scale)[1])


def best_on_val(C, e, cands, make):
    """cands: list of params; make(p) -> Yh. Returns (best param, metrics, all [(p, metrics)])."""
    allm = []
    for p in cands:
        m, _ = C.eval_enc(e, make(p)); allm.append((p, m))
    p, m = max(allm, key=lambda t: t[1]["r10_val"])
    return p, m, allm


@D("B01", "fine kappa grid for isotropic quantizers at B >= 2")
def b01(C):
    for meth in ("iso_identity", "iso_geomean_ridge"):
        for B in (2, 3, 4):
            ms = []
            for k in (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2):
                m, _ = C.eval_enc(C.enc(meth, B, k)); ms.append((k, m)); C.row(method=meth, B=B, kappa=k, **m)
            k, m = max(ms, key=lambda t: t[1]["r10_val"]); base = dict(ms)[1.0]
            C.row(method=meth, B=B, kappa_star=k, gain_test=m["r10"] - base["r10"], summary=1)


@D("B02", "per-bit-level clip kappa_b (coordinate search on val)")
def b02(C):
    for meth in ("pca_qaware", "joint_qaware"):
        for B in (2, 3):
            e = C.enc(meth, B); base = np.asarray(e.scale, np.float64).copy(); levels = sorted(set(e.bits[e.bits > 0]))
            kap = {b: 1.0 for b in levels}
            sc = lambda kp: base * np.array([kp.get(int(b), 1.0) for b in e.bits])
            glob = {}
            for k in KG: glob[k], _ = C.eval_enc(e, enc_scale(e, C.X, base * k))
            kg = max(glob, key=lambda k: glob[k]["r10_val"]); kap = {b: kg for b in levels}
            cur, _ = C.eval_enc(e, enc_scale(e, C.X, sc(kap)))
            for _ in range(2):
                for b in levels:
                    for k in (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5):
                        t = dict(kap); t[b] = k; m, _ = C.eval_enc(e, enc_scale(e, C.X, sc(t)))
                        if m["r10_val"] > cur["r10_val"] + 1e-9: kap, cur = t, m
            C.row(method=meth, B=B, kappa_global=kg, r10_global=glob[kg]["r10"], r10_base=glob[1.0]["r10"],
                  kappa_b=json_s(kap), r10_per_level=cur["r10"], r10_val_per_level=cur["r10_val"])


def json_s(d): return ";".join(f"{k}:{v}" for k, v in sorted(d.items()))


@D("B03", "per-dimension-group clip (8 groups by variance rank), coordinate search on val")
def b03(C):
    for meth in ("pca_qaware", "joint_qaware", "rand"):
        B = 2; e = C.enc(meth, B); base = np.asarray(e.scale, np.float64).copy()
        var = np.diag(e.T @ C.Sx @ e.T.T); grp = np.zeros(len(var), int); grp[np.argsort(-var)] = np.arange(len(var)) * 8 // len(var)
        kap = np.ones(8); cur, _ = C.eval_enc(e, enc_scale(e, C.X, base)); r0 = cur["r10"]
        for _ in range(2):
            for g in range(8):
                for k in (0.75, 1.0, 1.25, 1.5, 2.0):
                    t = kap.copy(); t[g] = k; m, _ = C.eval_enc(e, enc_scale(e, C.X, base * t[grp]))
                    if m["r10_val"] > cur["r10_val"] + 1e-9: kap, cur = t, m
        C.row(method=meth, B=B, r10_base=r0, r10_groups=cur["r10"], kappas=",".join(f"{x:g}" for x in kap))


def boundary_items(C, nq=2000, k=100):
    I, _ = topk(C.Qc[:nq], C.X, k); return np.unique(I.ravel())


@D("B04", "clip range from the coordinate quantiles of boundary (selected) items vs all items")
def b04(C):
    bi = boundary_items(C); rng = np.random.default_rng(1); ri = rng.choice(C.n, min(50000, C.n), replace=False)
    for meth in ("pca_qaware", "joint_qaware", "rand"):
        for B in (2, 3):
            e = C.enc(meth, B); Yb = np.abs(e.transform(C.X[bi])); Yr = np.abs(e.transform(C.X[ri]))
            for src, Y in (("boundary", Yb), ("all", Yr)):
                for p in (0.99, 0.995, 0.999):
                    sc = np.quantile(Y, p, axis=0)
                    m, _ = C.eval_enc(e, enc_scale(e, C.X, sc)); C.row(method=meth, B=B, source=src, quantile=p, **m)
            m, _ = C.eval_enc(e); C.row(method=meth, B=B, source="gauss_table", quantile=0, **m)


def lloyd(y, L, w=None, iters=25):
    """1-D weighted Lloyd-Max: returns sorted levels (L,)."""
    y = np.asarray(y, np.float64); w = np.ones_like(y) if w is None else np.asarray(w, np.float64)
    lv = np.quantile(y, (np.arange(L) + 0.5) / L)
    for _ in range(iters):
        mid = (lv[1:] + lv[:-1]) / 2; a = np.searchsorted(mid, y)
        num = np.bincount(a, w * y, L); den = np.bincount(a, w, L)
        lv = np.where(den > 0, num / np.maximum(den, 1e-30), lv); lv.sort()
    return lv


def enc_levels(e, X, tables):
    """tables[i] = sorted levels of dim i (None for 0 bits)."""
    def f(Y):
        Z = np.zeros_like(Y)
        for i, lv in enumerate(tables):
            if lv is None: continue
            mid = (lv[1:] + lv[:-1]) / 2; Z[:, i] = lv[np.searchsorted(mid, Y[:, i])]
        return Z
    return transform_chunks(e, X, f)


def lloyd_tables(e, Ys, w=None):
    return [None if b == 0 else lloyd(Ys[:, i], 1 << int(b), w) for i, b in enumerate(e.bits)]


@D("B05", "Lloyd-Max (MSE-optimal non-uniform) levels per dimension")
def b05(C):
    rng = np.random.default_rng(2); ri = rng.choice(C.n, min(100000, C.n), replace=False)
    for meth in ("pca_qaware", "joint_qaware", "rand"):
        for B in (1, 2, 3):
            e = C.enc(meth, B); Ys = e.transform(C.X[ri])
            m0, _ = C.eval_enc(e); m1, _ = C.eval_enc(e, enc_levels(e, C.X, lloyd_tables(e, Ys)))
            C.row(method=meth, B=B, r10_uniform=m0["r10"], r10_lloyd=m1["r10"], r10_val_uniform=m0["r10_val"],
                  r10_val_lloyd=m1["r10_val"], rr_uniform=m0["r10_rerank100"], rr_lloyd=m1["r10_rerank100"])


@D("B06", "selection-aware Lloyd levels: items weighted by empirical selection propensity")
def b06(C):
    rng = np.random.default_rng(2); ri = rng.choice(C.n, min(100000, C.n), replace=False)
    pi = empirical_propensity(C.X, C.Qc[:20000])
    for meth in ("pca_qaware", "joint_qaware", "rand"):
        for B in (1, 2, 3):
            e = C.enc(meth, B); Ys = e.transform(C.X[ri])
            for lam in (0.0, 1.0, 10.0):
                w = 1.0 + lam * pi[ri] / max(pi[ri].mean(), 1e-30)
                m, _ = C.eval_enc(e, enc_levels(e, C.X, lloyd_tables(e, Ys, w)))
                C.row(method=meth, B=B, lam=lam, **m)


@D("B07", "asymmetric clip: uniform levels on [q_lo, q_hi] quantiles per dimension")
def b07(C):
    rng = np.random.default_rng(2); ri = rng.choice(C.n, min(100000, C.n), replace=False)
    for meth in ("pca_qaware", "joint_qaware"):
        for B in (2, 3):
            e = C.enc(meth, B); Ys = e.transform(C.X[ri])
            for p in (0.001, 0.005, 0.02):
                lo = np.quantile(Ys, p, 0); hi = np.quantile(Ys, 1 - p, 0)
                tables = [None if b == 0 else lo[i] + (hi[i] - lo[i]) * (np.arange(1 << int(b)) + 0.5) / (1 << int(b))
                          for i, b in enumerate(e.bits)]
                m, _ = C.eval_enc(e, enc_levels(e, C.X, tables)); C.row(method=meth, B=B, tail=p, **m)
            m, _ = C.eval_enc(e); C.row(method=meth, B=B, tail="symmetric_table", **m)


@D("B08", "outlier side channel: keep the m largest |coordinates| of each vector exact")
def b08(C):
    for meth in ("pca_qaware", "rand", "joint_qaware"):
        for B in (1, 2):
            e = C.enc(meth, B); sc = np.asarray(e.scale, np.float64)
            for mo in (0, 2, 4, 8):
                def f(Y, mo=mo):
                    Z = quantize_codes(Y, e.bits, sc)[1]
                    if mo:
                        idx = np.argpartition(-np.abs(Y / np.maximum(sc, 1e-30)), mo - 1, 1)[:, :mo]
                        np.put_along_axis(Z, idx, np.take_along_axis(Y, idx, 1), 1)
                    return Z
                m, _ = C.eval_enc(e, transform_chunks(e, C.X, f))
                extra = mo * (np.ceil(np.log2(C.d)) + 16) / C.d
                C.row(method=meth, B=B, m_outliers=mo, bits_per_dim=B + extra, **m)


@D("B09", "transfer of kappa*: chosen on one seed / budget, applied to another")
def b09(C):
    for meth in ("pca_qaware", "joint_qaware", "pca_recon"):
        tab = {}
        for B in (1, 2, 3):
            for s in (0, 1):
                for k in KG:
                    m, _ = C.eval_enc(C.enc(meth, B, k, seed=s)); tab[(B, s, k)] = m
        for B in (1, 2, 3):
            for s in (0, 1):
                kv = max(KG, key=lambda k: tab[(B, s, k)]["r10_val"]); ko = max(KG, key=lambda k: tab[(B, 1 - s, k)]["r10_val"])
                kb = max(KG, key=lambda k: tab[(min(3, B + 1) if B < 3 else 2, s, k)]["r10_val"])
                C.row(method=meth, B=B, seed_eval=s, k_own=kv, k_other_seed=ko, k_other_B=kb, r10_own=tab[(B, s, kv)]["r10"],
                      r10_other_seed=tab[(B, s, ko)]["r10"], r10_other_B=tab[(B, s, kb)]["r10"], r10_k1=tab[(B, s, 1.0)]["r10"])


@D("B10", "clip fitted to the coordinate distribution of selected items (MSE on top-10 items) vs measured kappa*")
def b10(C):
    I, _ = topk(C.Qv, C.X, 10); sel = np.unique(I.ravel())
    for meth in ("pca_qaware", "joint_qaware", "pca_recon"):
        for B in (2, 3):
            e = C.enc(meth, B); base = np.asarray(e.scale, np.float64); Ys = e.transform(C.X[sel]).astype(np.float64)
            mse = {}
            for k in np.linspace(0.6, 3.0, 25):
                Z = quantize_codes(Ys.astype(np.float32), e.bits, base * k)[1]; mse[round(float(k), 2)] = float(np.mean((Z - Ys) ** 2))
            k_sel = min(mse, key=mse.get)
            meas = {k: C.eval_enc(e, enc_scale(e, C.X, base * k))[0] for k in KG + (k_sel,)}
            k_meas = max(KG, key=lambda k: meas[k]["r10_val"])
            C.row(method=meth, B=B, kappa_from_selected_mse=k_sel, kappa_measured=k_meas,
                  r10_sel=meas[k_sel]["r10"], r10_meas=meas[k_meas]["r10"], r10_k1=meas[1.0]["r10"])
