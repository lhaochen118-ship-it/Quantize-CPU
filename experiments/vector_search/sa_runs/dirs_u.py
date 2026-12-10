"""Family U (round 2): scaling of the round-2 effects (calibration gain, calibrated tier gain, query-mean channel) with
database size n, dimension d, bit rate B and list size k, so that claims are stated with their range of validity."""
import numpy as np
from .directions import D
from .dirs_d import emp
from .dirs_m import CTiers
from .dirs_g import subctx
from qvs.sa import tier_assign, recall_rows, topk

CAL = "val"; F32 = np.float32


def core_rows(C, S, **kw):
    p = emp(S, min(30000, len(S.Qc))); bits = tier_assign(p, S.n, (1, 3, 0.5))
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(S, base, (1, 2, 3)); u = np.full(S.n, 2, np.int8)
        C.row(base=base, **kw, uniform2=T.eval(u)["r10"], uniform2_cal=T.eval(u, CAL)["r10"], tiers=T.eval(bits)["r10"], tiers_cal=T.eval(bits, CAL)["r10"])


@D("U01", "database size: n = 10% / 30% / 100% (exact GT recomputed): calibration gain and calibrated tier gain vs n")
def u01(C):
    rng = np.random.default_rng(C.seed)
    for f in (0.1, 0.3, 1.0):
        idx = np.sort(rng.choice(C.n, int(f * C.n), replace=False)) if f < 1 else np.arange(C.n)
        S = subctx(C, C.X[idx], C.Qc[:30000], C.Qv, C.Qt) if f < 1 else C; core_rows(C, S, n_frac=f, n_items=len(idx))


@D("U02", "dimension: PCA-truncate data and queries to r = 32 / 64 / 128 dims (new exact problem): calibration and tier gains vs d")
def u02(C):
    w, U = np.linalg.eigh(C.Sx + C.Sq); U = U[:, np.argsort(-w)]
    for r in (32, 64, 128):
        if r >= C.d: continue
        P = U[:, :r].astype(F32); S = subctx(C, (C.X - C.mu.astype(F32)) @ P, C.Qc[:30000] @ P, C.Qv @ P, C.Qt @ P); core_rows(C, S, r=r)


@D("U03", "high rate: B = 1..6 for iso, rand, joint, each with and without the unbiased factor (where do gains vanish?)")
def u03(C):
    for base in ("iso_identity", "rand", "joint_qaware"):
        T = CTiers(C, base, (1, 2, 3, 4, 5, 6))
        for b in (1, 2, 3, 4, 5, 6):
            u = np.full(C.n, b, np.int8); m0 = T.eval(u); m1 = T.eval(u, CAL)
            C.row(base=base, B=b, r10=m0["r10"], r10_cal=m1["r10"], gain=m1["r10"] - m0["r10"], r100=m0["r100"], r100_cal=m1["r100"])


@D("U04", "recall@k for k = 1 / 10 / 100 / 1000 (exact top-1000 GT for 500 test queries): calibrated tiers vs uniform vs joint")
def u04(C):
    Q = C.Qt[:500]; G, _ = topk(Q, C.X, 1000); rows = np.arange(C.nv, C.nv + 500); p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    T = CTiers(C, "iso_identity", (1, 2, 3)); Tj = CTiers(C, "joint_qaware", (2,))
    for nm, TT, b, cal in (("iso_uniform2", T, np.full(C.n, 2, np.int8), "none"), ("iso_tiers_cal", T, bits, CAL), ("joint_uniform2", Tj, np.full(C.n, 2, np.int8), "none")):
        I = TT.topk(b, cal, rows=rows, K=1000)
        C.row(config=nm, **{f"r{k}": float(recall_rows(I, G, k).mean() / k) for k in (1, 10, 100, 1000)})


@D("U05", "tier gain vs bit budget: calibrated (lo, lo+2, 0.5) tiers at 2 / 3 / 4 / 5 bits vs uniform at the same budget")
def u05(C):
    p = emp(C); T = CTiers(C, "iso_identity", (1, 2, 3, 4, 5, 6))
    for lo in (1, 2, 3, 4):
        bits = tier_assign(p, C.n, (lo, lo + 2, 0.5)); u = np.full(C.n, lo + 1, np.int8)
        C.row(budget=lo + 1, uniform=T.eval(u)["r10"], uniform_cal=T.eval(u, CAL)["r10"], tiers_cal=T.eval(bits, CAL)["r10"], tiers=T.eval(bits)["r10"])


@D("U06", "query-mean channel vs n (10% / 100%) and vs B (1, 2, 3): does the exact channel's gain shrink with rate?")
def u06(C):
    from .dirs_r import qdirs, channel_eval
    Pm = qdirs(C, "mean")
    for B in (1, 2, 3):
        m0, _ = C.eval_enc(C.enc("iso_identity", B)); C.row(B=B, n_frac=1.0, codes=m0["r10"], codes_channel=channel_eval(C, "iso_identity", B, Pm)["r10"])
    rng = np.random.default_rng(C.seed); idx = np.sort(rng.choice(C.n, C.n // 10, replace=False)); S = subctx(C, C.X[idx], C.Qc[:90000], C.Qv, C.Qt)
    for B in (1, 2):
        m0, _ = S.eval_enc(S.enc("iso_identity", B)); C.row(B=B, n_frac=0.1, codes=m0["r10"], codes_channel=channel_eval(S, "iso_identity", B, Pm)["r10"])


@D("U07", "number of test queries: spread of recall@10 differences (tiers_cal - uniform) over random 500 / 1000 / 2000-query subsets")
def u07(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); T = CTiers(C, "iso_identity", (1, 2, 3)); rng = np.random.default_rng(C.seed)
    d = (recall_rows(T.topk(bits, CAL)[C.nv:], C.gt, 10) - recall_rows(T.topk(np.full(C.n, 2, np.int8))[C.nv:], C.gt, 10)) / 10
    for m in sorted({min(500, len(d)), min(1000, len(d)), len(d)}):          # bootstrap subsets (with replacement)
        ms = [d[rng.integers(0, len(d), m)].mean() for _ in range(500)]
        C.row(nq=m, mean=float(np.mean(ms)), sd=float(np.std(ms)), frac_sign_flip=float(np.mean(np.sign(ms) != np.sign(d.mean()))))


@D("U08", "calibration gain vs dimension for iso codes (PCA-truncated r = 32 / 64 / 128 / full) at B = 1, 2")
def u08(C):
    w, U = np.linalg.eigh(C.Sx + C.Sq); U = U[:, np.argsort(-w)]
    for r in (32, 64, 128, C.d):
        if r > C.d: continue
        P = U[:, :r].astype(F32); S = C if r == C.d else subctx(C, (C.X - C.mu.astype(F32)) @ P, C.Qc[:30000] @ P, C.Qv @ P, C.Qt @ P)
        for B in (1, 2):
            T = CTiers(S, "iso_identity", (B,)); u = np.full(S.n, B, np.int8)
            C.row(r=r, B=B, r10=T.eval(u)["r10"], r10_cal=T.eval(u, CAL)["r10"])


@D("U09", "tier plan vs n at a fixed 1.5 bits: val-chosen among (1,2,.5) / (1,3,.25) / (1,4,1/6) at n = 10% / 100%")
def u09(C):
    rng = np.random.default_rng(C.seed)
    for fr in (0.1, 1.0):
        idx = np.sort(rng.choice(C.n, int(fr * C.n), replace=False)) if fr < 1 else np.arange(C.n)
        S = subctx(C, C.X[idx], C.Qc[:30000], C.Qv, C.Qt) if fr < 1 else C; p = emp(S, 30000); T = CTiers(S, "iso_identity", (1, 2, 3, 4)); res = []
        for f in ((1, 2, 0.5), (1, 3, 0.25), (1, 4, 1 / 6)):            # all 1.5 bits per dim on average
            bits = tier_assign(p, S.n, f); m = T.eval(bits, CAL); res.append((str(f), m)); C.row(n_frac=fr, f=str(f), avgbits=float(bits.mean()), **m)
        b = max(res, key=lambda r: r[1]["r10_val"]); C.row(n_frac=fr, summary="val_choice", f=b[0], r10=b[1]["r10"])


@D("U10", "recall-vs-memory frontier (bits incl. side floats) over {iso, joint} x {uniform B, +factor, tiers+cal, +channel}")
def u10(C):
    from .dirs_r import qdirs, channel_eval
    p = emp(C); Pm = qdirs(C, "mean"); fl = 32.0 / C.d
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(C, base, (1, 2, 3, 4))
        for B in (1, 2, 3):
            u = np.full(C.n, B, np.int8)
            C.row(base=base, config="uniform", bits=float(B), r10=T.eval(u)["r10"])
            C.row(base=base, config="uniform+factor", bits=B + fl, r10=T.eval(u, CAL)["r10"])
            C.row(base=base, config="uniform+channel", bits=B + fl, r10=channel_eval(C, base, B, Pm)["r10"])
            if B >= 2:
                bits = tier_assign(p, C.n, (B - 1, B + 1, 0.5)); C.row(base=base, config="tiers+factor", bits=B + fl, r10=T.eval(bits, CAL)["r10"])
