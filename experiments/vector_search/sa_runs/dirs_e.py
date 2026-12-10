"""Family E: score estimators on top of the codes (scale corrections, query precision, bounds, ensembles, centering)."""
import numpy as np
from .directions import D
from qvs.core import Encoder, quantize_codes, random_orthogonal
from qvs.sa import topk, recall_rows, gather_scores
from .dirs_b import transform_chunks


def yfull(e, X, chunk=131072):
    return transform_chunks(e, X, lambda Y: Y)


@D("E01", "query precision: quantized (4 / 8 bit) mapped queries vs float")
def e01(C):
    for meth, B in (("iso_identity", 2), ("iso_identity", 3), ("joint_qaware", 2), ("rand", 2)):
        e = C.enc(meth, B); Yh = e.encode(C.X); Qm = e.qmap(C.Qall); off = C.Qall @ e.muf
        for qb in (0, 4, 8):
            if qb:
                sc = np.abs(Qm).max(1, keepdims=True) / (2 ** (qb - 1) - 0.5)
                Qq = (np.round(Qm / sc) * sc).astype(np.float32)
            else:
                Qq = Qm
            I, _ = topk(Qq, Yh, 100, off); C.row(method=meth, B=B, query_bits=qb, **C.evaluate(I))


def corrected(e, X, Yh, kind):
    Y = yfull(e, X); ip = (Y * Yh).sum(1); n2 = (Yh * Yh).sum(1); y2 = (Y * Y).sum(1)
    if kind == "none": f = np.ones(len(Y))
    elif kind == "unbiased": f = y2 / np.maximum(ip, 1e-30)        # RaBitQ-style: rescale so <yh, y> = ||y||^2
    elif kind == "ls": f = ip / np.maximum(n2, 1e-30)              # least squares fit of y by f * yh
    elif kind == "norm": f = np.sqrt(y2 / np.maximum(n2, 1e-30))   # preserve the norm
    return (Yh * f[:, None].astype(np.float32)), f


@D("E02", "isotropic codes + one stored float per vector: unbiased (RaBitQ-style) vs LS vs norm rescaling")
def e02(C):
    for meth in ("iso_identity", "iso_geomean_ridge"):
        for B in (1, 2, 3):
            e = C.enc(meth, B); Yh = e.encode(C.X)
            for kind in ("none", "unbiased", "ls", "norm"):
                Z, _ = corrected(e, C.X, Yh, kind); m, _ = C.eval_enc(e, Z); C.row(method=meth, B=B, correction=kind, **m)


@D("E03", "per-vector rescaling for non-isotropic codes (one float per vector)")
def e03(C):
    for meth in ("rand", "pca_qaware", "joint_qaware"):
        for B in (1, 2, 3):
            e = C.enc(meth, B); Yh = e.encode(C.X)
            for kind in ("none", "unbiased", "ls", "norm"):
                Z, _ = corrected(e, C.X, Yh, kind); m, _ = C.eval_enc(e, Z); C.row(method=meth, B=B, correction=kind, **m)


@D("E04", "probabilistic error bounds per vector: candidate-set size needed for a recall guarantee")
def e04(C):
    for meth, B in (("rand", 2), ("joint_qaware", 2), ("iso_identity", 2)):
        e = C.enc(meth, B); Yh = e.encode(C.X); Y = yfull(e, C.X); err = np.linalg.norm(Y - Yh, axis=1).astype(np.float32); del Y
        Qa = C.Qt[:500]; Qm = e.qmap(Qa); off = Qa @ e.muf; qn = np.linalg.norm(Qm, axis=1) / np.sqrt(C.d)
        for c in (1.0, 2.0, 3.0):
            sizes, rec = [], []
            for a in range(0, len(Qa), 50):
                S = Qm[a:a + 50] @ Yh.T + off[a:a + 50, None]; sg = c * qn[a:a + 50, None] * err[None, :]
                lo = S - sg; t = -np.partition(-lo, 9, 1)[:, 9:10]; cand = (S + sg) >= t
                sizes += list(cand.sum(1)); gt = C.ex[0][a:a + 50, :10]
                rec += [cand[i, gt[i]].mean() for i in range(len(S))]
            C.row(method=meth, B=B, c=c, cand_median=float(np.median(sizes)), cand_p90=float(np.percentile(sizes, 90)),
                  recall_in_candidates=float(np.mean(rec)))


def quant_stoch(Y, bits, scale, rng):
    L = (1 << bits).astype(np.float32) if isinstance(bits, np.ndarray) else float(1 << bits)
    st = 2 * scale / L; k = np.clip(np.floor(Y / st + L / 2 + rng.random(Y.shape, dtype=np.float32) - 0.5), 0, L - 1)
    return ((k - L / 2 + 0.5) * st).astype(np.float32)


@D("E05", "stochastic rounding: two independent 1-bit codes averaged vs one deterministic 2-bit code")
def e05(C):
    rng = np.random.default_rng(C.seed)
    for meth in ("rand", "pca_qaware"):
        e1 = C.enc(meth, 1); sc1 = np.asarray(e1.scale, np.float32)
        Z = 0.5 * (transform_chunks(e1, C.X, lambda Y: quant_stoch(Y, e1.bits, sc1, rng)) +
                   transform_chunks(e1, C.X, lambda Y: quant_stoch(Y, e1.bits, sc1, rng)))
        m, _ = C.eval_enc(e1, Z); C.row(method=meth, variant="2x stochastic 1-bit", **m)
        m, _ = C.eval_enc(e1, transform_chunks(e1, C.X, lambda Y: quant_stoch(Y, e1.bits, sc1, rng))); C.row(method=meth, variant="1x stochastic 1-bit", **m)
        m, _ = C.eval_enc(e1); C.row(method=meth, variant="deterministic 1-bit", **m)
        m, _ = C.eval_enc(C.enc(meth, 2)); C.row(method=meth, variant="deterministic 2-bit", **m)


@D("E06", "ensemble of two 1-bit codes under different random rotations vs one 2-bit code")
def e06(C):
    e1 = C.enc("rand", 1, seed=C.seed); e2 = C.enc("rand", 1, seed=C.seed + 100)
    Y1 = e1.encode(C.X); Y2 = e2.encode(C.X)

    def sb(q, s, t):
        return 0.5 * (e1.qmap(q) @ Y1[s:t].T + e2.qmap(q) @ Y2[s:t].T) + (q @ e1.muf)[:, None]
    C.row(variant="2 rotations x 1 bit (averaged)", **C.eval_scores(sb))
    for b in (1, 2):
        m, _ = C.eval_enc(C.enc("rand", b)); C.row(variant=f"1 rotation x {b} bit", **m)
    for meth in ("iso_identity",):
        f1 = C.enc(meth, 1, seed=C.seed); f2 = C.enc(meth, 1, seed=C.seed + 100); Z1 = f1.encode(C.X); Z2 = f2.encode(C.X)
        C.row(variant=f"{meth} 2 x 1 bit", **C.eval_scores(lambda q, s, t: 0.5 * (f1.qmap(q) @ Z1[s:t].T + f2.qmap(q) @ Z2[s:t].T) + (q @ f1.muf)[:, None]))
        m, _ = C.eval_enc(C.enc(meth, 2)); C.row(variant=f"{meth} 1 x 2 bit", **m)


@D("E07", "centering: data mean vs zero vs mean of boundary items")
def e07(C):
    I, _ = topk(C.Qc[:5000], C.X, 100); mb = C.X[np.unique(I.ravel())].mean(0).astype(np.float64)
    for name, mu in (("data_mean", C.mu), ("zero", np.zeros(C.d)), ("boundary_mean", mb)):
        for meth, B in (("rand", 1), ("rand", 2), ("iso_identity", 1), ("iso_identity", 2)):
            from qvs.sa import build_any
            e = build_any(meth, C.Sx, C.Sq, mu, B, C.alphas, C.deltas, np.random.default_rng(C.seed))
            m, _ = C.eval_enc(e); C.row(center=name, method=meth, B=B, **m)


@D("E08", "1-bit thresholds at the per-dimension median (rotated space) instead of the mean")
def e08(C):
    rng = np.random.default_rng(1); ri = rng.choice(C.n, min(100000, C.n), replace=False)
    for meth in ("rand", "pca_qaware"):
        e = C.enc(meth, 1); Ys = e.transform(C.X[ri]); med = np.median(Ys, 0).astype(np.float32)
        sc = np.asarray(e.scale, np.float32)
        lo = np.array([Ys[Ys[:, i] < med[i], i].mean() if (Ys[:, i] < med[i]).any() else 0 for i in range(C.d)], np.float32)
        hi = np.array([Ys[Ys[:, i] >= med[i], i].mean() for i in range(C.d)], np.float32)
        Z = transform_chunks(e, C.X, lambda Y: np.where(Y >= med, hi, lo).astype(np.float32))
        m, _ = C.eval_enc(e, Z); C.row(method=meth, variant="median threshold, conditional-mean levels", **m)
        lo0 = np.array([Ys[Ys[:, i] < 0, i].mean() for i in range(C.d)], np.float32); hi0 = np.array([Ys[Ys[:, i] >= 0, i].mean() for i in range(C.d)], np.float32)
        Z = transform_chunks(e, C.X, lambda Y: np.where(Y >= 0, hi0, lo0).astype(np.float32))
        m, _ = C.eval_enc(e, Z); C.row(method=meth, variant="zero threshold, conditional-mean levels", **m)
        m, _ = C.eval_enc(e); C.row(method=meth, variant="default (symmetric levels)", **m)


@D("E09", "learned per-dimension gains on the codes (ridge fit on calibration boundary pairs)")
def e09(C):
    Qc = C.Qc[:2000]
    for meth, B in (("rand", 1), ("rand", 2), ("pca_qaware", 2), ("joint_qaware", 2)):
        e = C.enc(meth, B); Yh = e.encode(C.X); I, V = topk(Qc, C.X, 100)
        Qm = e.qmap(Qc); off = Qc @ e.muf
        F = Qm[:, None, :] * Yh[I]                       # features: per-dim contributions (m, 100, d)
        F = F.reshape(-1, C.d).astype(np.float64); y = (V - off[:, None]).reshape(-1).astype(np.float64)
        for lam in (1e-3, 1e-1, 10.0):
            g = np.linalg.solve(F.T @ F + lam * np.trace(F.T @ F) / C.d * np.eye(C.d), F.T @ y)
            m, _ = C.eval_enc(e, Yh * g.astype(np.float32)); C.row(method=meth, B=B, ridge=lam, **m)
        m, _ = C.eval_enc(e, Yh); C.row(method=meth, B=B, ridge="none", **m)


@D("E10", "item-wise score correction by norm decile (fitted on calibration boundary pairs)")
def e10(C):
    Qc = C.Qc[:2000]; nrm = np.linalg.norm(C.X - C.mu.astype(np.float32), axis=1); dec = np.searchsorted(np.quantile(nrm, np.linspace(0.1, 0.9, 9)), nrm)
    for meth, B in (("iso_identity", 1), ("iso_identity", 2), ("rand", 2), ("joint_qaware", 2)):
        e = C.enc(meth, B); Yh = e.encode(C.X); I, V = topk(Qc, C.X, 100)
        est = gather_scores(e.qmap(Qc), Yh, I) ; true = V - (Qc @ e.muf)[:, None]
        f = np.ones(10)
        for b in range(10):
            sel = dec[I] == b
            if sel.sum() > 100: f[b] = float((est[sel] * true[sel]).sum() / max((est[sel] ** 2).sum(), 1e-30))
        m, _ = C.eval_enc(e, Yh * f[dec][:, None].astype(np.float32)); C.row(method=meth, B=B, correction="norm_decile", f_min=float(f.min()), f_max=float(f.max()), **m)
        m, _ = C.eval_enc(e, Yh); C.row(method=meth, B=B, correction="none", **m)
