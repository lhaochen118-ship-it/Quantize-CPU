"""Family F: reranking and two-stage codes (spend bits where the ranking is decided: the candidate set)."""
import numpy as np
from .directions import D
from qvs.core import quantize_codes
from qvs.sa import topk, recall_rows, gather_scores
from .dirs_b import transform_chunks
from .dirs_e import yfull

LS = (10, 20, 50, 100, 200, 400)


def rerank_curve(C, I, Q, gt, Ls=LS):
    out = {}
    for L in Ls:
        ex = gather_scores(Q, C.X, I[:, :L]); rr = np.take_along_axis(I[:, :L], np.argsort(-ex, 1), 1)
        out[L] = float(recall_rows(rr, gt, 10).mean() / 10)
    return out


def est_top(C, e, Yh, Q, L=400):
    return topk(e.qmap(Q), Yh, L, Q @ e.muf)


@D("F01", "rerank depth curves: recall@10 after exact rerank of the top-L, L = 10..400")
def f01(C):
    for meth in ("rand", "pca_qaware", "joint_qaware", "iso_identity"):
        for B in (1, 2, 3, 4):
            e = C.enc(meth, B); Yh = e.encode(C.X); I, _ = est_top(C, e, Yh, C.Qt)
            C.row(method=meth, B=B, **{f"rr_L{L}": v for L, v in rerank_curve(C, I, C.Qt, C.gt).items()})


@D("F02", "adaptive per-query rerank depth from a ground-truth-free difficulty estimate (same mean L)")
def f02(C):
    for meth, B in (("rand", 1), ("rand", 2), ("joint_qaware", 1), ("iso_identity", 2)):
        e = C.enc(meth, B); Yh = e.encode(C.X); Y = yfull(e, C.X); rms = float(np.sqrt(np.mean((Y - Yh) ** 2))); del Y
        I, V = est_top(C, e, Yh, C.Qt); sig = np.linalg.norm(e.qmap(C.Qt), axis=1) * rms
        gap = np.maximum(V[:, 9] - V[:, 49], 1e-12); diff = sig / gap
        for Lm in (20, 50, 100):
            fixed = rerank_curve(C, I, C.Qt, C.gt, (Lm,))[Lm]
            Lq = np.clip(np.round(Lm * diff / diff.mean()), 10, 400).astype(int)
            for _ in range(20):                               # renormalise mean after clipping
                Lq = np.clip(np.round(Lq * Lm / Lq.mean()), 10, 400).astype(int)
            rec = []
            for i in range(len(I)):
                c = I[i, :Lq[i]]; ex = C.Qt[i] @ C.X[c].T; top = c[np.argsort(-ex)[:10]]
                rec.append(len(np.intersect1d(top, C.gt[i, :10])) / 10)
            C.row(method=meth, B=B, mean_L=float(Lq.mean()), recall_fixed=fixed, recall_adaptive=float(np.mean(rec)))


@D("F03", "two-stage codes: 1-bit filter + 3-bit refine on the top-L vs single 3- and 4-bit codes (no float rerank)")
def f03(C):
    for meth in ("rand", "joint_qaware"):
        e1 = C.enc(meth, 1); Y1 = e1.encode(C.X); e3 = C.enc(meth, 3); Y3 = e3.encode(C.X)
        I1, _ = est_top(C, e1, Y1, C.Qt)
        for L in (100, 400):
            c = I1[:, :L]; s3 = gather_scores(e3.qmap(C.Qt), Y3, c, C.Qt @ e3.muf); top = np.take_along_axis(c, np.argsort(-s3, 1), 1)
            C.row(method=meth, variant=f"1b filter L={L} + 3b refine", bits_memory=4, r10=float(recall_rows(top, C.gt, 10).mean() / 10),
                  bytes_scanned_per_q=C.n * C.d / 8 + L * C.d * 3 / 8)
        for B in (3, 4):
            m, _ = C.eval_enc(C.enc(meth, B)); C.row(method=meth, variant=f"single {B}b", bits_memory=B, r10=m["r10"], bytes_scanned_per_q=C.n * C.d * B / 8)


@D("F04", "residual bit-planes: 1-bit code + 1-bit code of the residual vs a 2-bit code")
def f04(C):
    for meth in ("rand", "pca_qaware", "joint_qaware"):
        e = C.enc(meth, 1); sc = np.asarray(e.scale, np.float64)
        rng = np.random.default_rng(1); ri = rng.choice(C.n, min(50000, C.n), replace=False)
        Ys = e.transform(C.X[ri]); R = Ys - quantize_codes(Ys, e.bits, sc)[1]; sc2 = C.alphas[1] * R.std(0)
        Z1 = e.encode(C.X); Z = transform_chunks(e, C.X, lambda Y: (lambda q1: q1 + quantize_codes(Y - q1, e.bits, sc2)[1])(quantize_codes(Y, e.bits, sc)[1]))
        m, _ = C.eval_enc(e, Z); C.row(method=meth, variant="1+1 residual planes", **m)
        I1, _ = est_top(C, e, Z1, C.Qt, 100); s2 = gather_scores(e.qmap(C.Qt), Z, I1, C.Qt @ e.muf)
        top = np.take_along_axis(I1, np.argsort(-s2, 1), 1); C.row(method=meth, variant="scan plane 1, refine top-100 with plane 2",
                                                                    r10=float(recall_rows(top, C.gt, 10).mean() / 10))
        m, _ = C.eval_enc(C.enc(meth, 2)); C.row(method=meth, variant="single 2-bit", **m)


@D("F05", "first-stage objective: kappa chosen by val recall@100 (for reranking) vs by recall@10")
def f05(C):
    for meth in ("pca_qaware", "joint_qaware", "pca_recon"):
        for B in (1, 2):
            ms = {k: C.eval_enc(C.enc(meth, B, k))[0] for k in (0.75, 1.0, 1.25, 1.5, 2.0, 2.5)}
            # val recall@100 needs the val top-100: recompute with the stored metric on val via r100 proxy on test is a leak,
            # so use r10_val for the recall@10 choice and the val-side r100 computed here
            e_r100 = {}
            for k in ms:
                e = C.enc(meth, B, k); Yh = e.encode(C.X); I, _ = topk(e.qmap(C.Qv), Yh, 100, C.Qv @ e.muf)
                e_r100[k] = float(recall_rows(I, C.gv, 100).mean() / 100)
            k10 = max(ms, key=lambda k: ms[k]["r10_val"]); k100 = max(e_r100, key=e_r100.get)
            C.row(method=meth, B=B, kappa_by_r10=k10, kappa_by_r100=k100, rr100_by_r10=ms[k10]["r10_rerank100"],
                  rr100_by_r100=ms[k100]["r10_rerank100"], r10_by_r10=ms[k10]["r10"])


@D("F06", "rerank with a 4-bit code instead of float32 (memory-light rerank)")
def f06(C):
    for meth in ("rand", "joint_qaware", "iso_identity"):
        for B in (1, 2):
            e = C.enc(meth, B); Yh = e.encode(C.X); I, _ = est_top(C, e, Yh, C.Qt, 100)
            e4 = C.enc(meth, 4); Y4 = e4.encode(C.X); s4 = gather_scores(e4.qmap(C.Qt), Y4, I, C.Qt @ e4.muf)
            top = np.take_along_axis(I, np.argsort(-s4, 1), 1)
            C.row(method=meth, B=B, r10_rerank4bit=float(recall_rows(top, C.gt, 10).mean() / 10),
                  r10_rerank_float=rerank_curve(C, I, C.Qt, C.gt, (100,))[100], r10_no_rerank=float(recall_rows(I, C.gt, 10).mean() / 10))


@D("F07", "Pareto: bytes touched per query vs recall@10 over (method, B, rerank depth L)")
def f07(C):
    pts = []
    for meth in ("rand", "pca_qaware", "joint_qaware", "iso_identity"):
        for B in (1, 2, 3, 4):
            e = C.enc(meth, B); Yh = e.encode(C.X); I, _ = est_top(C, e, Yh, C.Qt)
            for L, r in rerank_curve(C, I, C.Qt, C.gt, LS).items():
                cost = C.n * C.d * B / 8 + L * C.d * 4; pts.append((cost, r, meth, B, L))
                C.row(method=meth, B=B, L=L, bytes=cost, r10=r)
    pts.sort()
    best = -1
    for cost, r, meth, B, L in pts:
        if r > best: best = r; C.row(pareto=1, method=meth, B=B, L=L, bytes=cost, r10=r)


@D("F08", "skip the rerank when a ground-truth-free confidence says the code top-10 is already right")
def f08(C):
    for meth, B in (("joint_qaware", 2), ("iso_identity", 3), ("rand", 3)):
        e = C.enc(meth, B); Yh = e.encode(C.X); Y = yfull(e, C.X); rms = float(np.sqrt(np.mean((Y - Yh) ** 2))); del Y
        I, V = est_top(C, e, Yh, C.Qt, 100); conf = (V[:, 9] - V[:, 10]) / (np.linalg.norm(e.qmap(C.Qt), axis=1) * rms + 1e-30)
        r_no = recall_rows(I, C.gt, 10) / 10
        ex = gather_scores(C.Qt, C.X, I); rr = recall_rows(np.take_along_axis(I, np.argsort(-ex, 1), 1), C.gt, 10) / 10
        for th in np.quantile(conf, (0.5, 0.75, 0.9)):
            skip = conf >= th
            C.row(method=meth, B=B, skip_frac=float(skip.mean()), recall=float(np.where(skip, r_no, rr).mean()),
                  recall_all_rerank=float(rr.mean()), recall_skipped_only=float(r_no[skip].mean()))


@D("F09", "multi-k: recall@1 and recall@100 under codes + rerank")
def f09(C):
    for meth in ("rand", "joint_qaware", "iso_identity"):
        for B in (1, 2, 3):
            e = C.enc(meth, B); Yh = e.encode(C.X); I, _ = est_top(C, e, Yh, C.Qt, 400)
            ex = gather_scores(C.Qt, C.X, I); rr = np.take_along_axis(I, np.argsort(-ex, 1), 1)
            C.row(method=meth, B=B, r1=float((I[:, 0] == C.gt[:, 0]).mean()), r1_rerank400=float((rr[:, 0] == C.gt[:, 0]).mean()),
                  r100=float(recall_rows(I, C.gt, 100).mean() / 100), r100_rerank400=float(recall_rows(rr, C.gt, 100).mean() / 100))


@D("F10", "cheap rerank with only the leading PCA dimensions of the float vectors")
def f10(C):
    w, U = np.linalg.eigh(C.Sx); U = U[:, ::-1].astype(np.float32)
    for meth, B in (("rand", 1), ("joint_qaware", 1), ("iso_identity", 2)):
        e = C.enc(meth, B); Yh = e.encode(C.X); I, _ = est_top(C, e, Yh, C.Qt, 100)
        for frac in (0.125, 0.25, 0.5, 1.0):
            r = max(1, int(frac * C.d)); P = U[:, :r]
            Xp = (C.X - C.mu.astype(np.float32)) @ P if frac < 1 else None
            if frac < 1:
                s = np.einsum("qd,qld->ql", C.Qt @ P, Xp[I])
            else:
                s = gather_scores(C.Qt, C.X, I)
            top = np.take_along_axis(I, np.argsort(-s, 1), 1)
            C.row(method=meth, B=B, rerank_dims_frac=frac, r10=float(recall_rows(top, C.gt, 10).mean() / 10))
