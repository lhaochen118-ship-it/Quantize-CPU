"""Family S (round 2): stack v2 = query-aware basis + RC-Clip kappa* + item tiers + CALIBRATED merge (the missing piece
in round 1, where the uncalibrated stack lost to plain joint codes on DBpedia). Every choice is made on Q_val; Q_test only
reports. Includes a factorial ablation, strong baselines at matched bits, seeds, paired bootstrap CIs and timing."""
import time
import numpy as np
from .directions import D
from .dirs_d import emp
from .dirs_i import choose_kappa
from .dirs_m import CTiers
from .dirs_h import Lin, chunks, ext_rabitq, lvq, pq_eval
from qvs.core import random_orthogonal
from qvs.sa import tier_assign, recall_rows

F32 = np.float32
PLANS = {1.5: [(1, 2, 0.5), (1, 3, 0.25)], 2.0: [(1, 3, 0.5), (1, 4, 1 / 3), (2, 2, 0.0)], 2.5: [(2, 3, 0.5), (1, 4, 0.5)],
         3.0: [(2, 4, 0.5), (3, 3, 0.0)]}


def bits_of(p, n, pl):
    return np.full(n, pl[0], np.int8) if pl[2] == 0 else tier_assign(p, n, pl)


def kstar(C, base, levels):
    return {b: (choose_kappa(C, base, b)[0] if not base.startswith("iso") else 1.0) for b in levels}


def val_pick(C, T, p, budget, cals=("none", "val")):
    """All plans within the budget x calibrations; the one with the best r10_val (ties -> uniform, then 'none')."""
    res = []
    for pl in PLANS[budget]:
        bits = bits_of(p, C.n, pl)
        for cal in cals: res.append((pl, cal, T.eval(bits, cal)))
    return res, max(res, key=lambda r: (round(r[2]["r10_val"], 6), r[0][2] == 0, r[1] == "none"))


@D("S01", "stack v2 (joint + kappa* + tiers + calibration), all choices on Q_val, at 1.5 / 2 / 2.5 / 3 bits vs best uniform")
def s01(C):
    p = emp(C)
    for base in ("joint_qaware", "iso_identity"):
        T = CTiers(C, base, (1, 2, 3, 4), kappa=kstar(C, base, (1, 2, 3, 4)))
        for budget in (1.5, 2.0, 2.5, 3.0):
            res, best = val_pick(C, T, p, budget)
            for pl, cal, m in res: C.row(base=base, budget=budget, plan=str(pl), cal=cal, **m)
            C.row(base=base, budget=budget, summary="val_choice", plan=str(best[0]), cal=best[1], r10=best[2]["r10"],
                  r10_rerank100=best[2]["r10_rerank100"], r100=best[2]["r100"])


@D("S02", "2^4 factorial at 2 bits: basis {rand, joint} x kappa {1, kappa*} x tiers {uniform, 1/3} x calibration {none, item}")
def s02(C):
    p = emp(C); bt = tier_assign(p, C.n, (1, 3, 0.5)); u = np.full(C.n, 2, np.int8)
    for base in ("rand", "joint_qaware"):
        ks = kstar(C, base, (1, 2, 3))
        for kn, kap in (("1", None), ("star", ks)):
            T = CTiers(C, base, (1, 2, 3), kappa=kap)
            for tn, bits in (("uniform", u), ("tiers", bt)):
                for cal in ("none", "item_unbiased", "val"): C.row(base=base, kappa=kn, tiers=tn, cal=cal, **T.eval(bits, cal))


@D("S03", "matched-bit baselines vs stack v2 at 1 / 2 bits: PQ (rand rot), LVQ (rot), ext-RaBitQ-like, iso + factor")
def s03(C):
    L = Lin(random_orthogonal(C.d, np.random.default_rng(C.seed)), C.mu)
    for B in (1, 2):
        pq_eval(C, L, B, method="pq_rand")
        Yh = np.empty((C.n, C.d), F32)
        for s, e in chunks(C.n): Yh[s:e] = lvq(L.transform(C.X[s:e]), B)
        m, _ = C.eval_enc(L, Yh); C.row(method="lvq_rot", B=B, **m)
        for s, e in chunks(C.n): Yh[s:e], _ = ext_rabitq(L.transform(C.X[s:e]), B)
        m, _ = C.eval_enc(L, Yh); C.row(method="ext_rabitq_like", B=B, **m); del Yh
        T = CTiers(C, "iso_identity", (B,)); C.row(method="iso+factor", B=B, **T.eval(np.full(C.n, B, np.int8), "item_unbiased"))
        Tj = CTiers(C, "joint_qaware", (B,), kappa=kstar(C, "joint_qaware", (B,)))
        for cal in ("none", "item_unbiased", "item_ls"): C.row(method=f"joint_kstar_{cal}", B=B, **Tj.eval(np.full(C.n, B, np.int8), cal))


@D("S04", "seeds: stack v2 val-chosen config at 2 bits under 3 rotation seeds (spread of test recall and of the chosen config)")
def s04(C):
    p = emp(C)
    for sd in (0, 1, 2):
        C.seed = sd; T = CTiers(C, "joint_qaware", (1, 2, 3, 4), kappa=kstar(C, "joint_qaware", (1, 2, 3, 4)))
        res, best = val_pick(C, T, p, 2.0); u = max((r for r in res if r[0][2] == 0), key=lambda r: round(r[2]["r10_val"], 6))   # best uniform, same calibration freedom
        C.row(rot_seed=sd, plan=str(best[0]), cal=best[1], r10=best[2]["r10"], r10_uniform2=u[2]["r10"], uniform_cal=u[1], delta=best[2]["r10"] - u[2]["r10"])
    C.seed = 0


@D("S05", "paired bootstrap CI (2000 resamples of test queries) of stack v2 minus best uniform, per budget")
def s05(C):
    p = emp(C); T = CTiers(C, "joint_qaware", (1, 2, 3, 4), kappa=kstar(C, "joint_qaware", (1, 2, 3, 4))); rng = np.random.default_rng(C.seed)
    for budget in (2.0, 3.0):
        res, best = val_pick(C, T, p, budget); bpl, bcal = best[0], best[1]
        a = recall_rows(T.topk(bits_of(p, C.n, bpl), bcal)[C.nv:], C.gt, 10) / 10
        u = max((r for r in res if r[0][2] == 0), key=lambda r: round(r[2]["r10_val"], 6))   # best uniform, same calibration freedom
        b = recall_rows(T.topk(bits_of(p, C.n, u[0]), u[1])[C.nv:], C.gt, 10) / 10
        d = a - b; bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        C.row(budget=budget, plan=str(bpl), cal=bcal, uniform_cal=u[1], mean_delta=float(d.mean()), ci_lo=float(np.quantile(bs, 0.025)), ci_hi=float(np.quantile(bs, 0.975)))


@D("S06", "very low budgets: 1.0 / 1.25 bits: (1,2,.25) tiers + calibration, joint 1-bit + factor, iso 1-bit + factor")
def s06(C):
    p = emp(C)
    for base in ("joint_qaware", "iso_identity"):
        T = CTiers(C, base, (1, 2), kappa=kstar(C, base, (1, 2)))
        for cal in ("none", "item_unbiased", "val"):
            C.row(base=base, avgbits=1.0, plan="uniform1", cal=cal, **T.eval(np.full(C.n, 1, np.int8), cal))
            b = tier_assign(p, C.n, (1, 2, 0.25)); C.row(base=base, avgbits=float(b.mean()), plan="(1,2,0.25)", cal=cal, **T.eval(b, cal))


@D("S07", "timing (numpy, 1 thread equivalent shares): encode time / item and scan time / query of each stack component")
def s07(C):
    import os
    p = emp(C); n = min(C.n, 200000); Q = C.Qt[:200]
    for base in ("iso_identity", "joint_qaware"):
        e = C.enc(base, 2); t = time.time(); Yh = e.encode(C.X[:n]); te = time.time() - t
        Qm = e.qmap(Q); t = time.time(); S = Qm @ Yh.T; ts = time.time() - t
        C.row(base=base, encode_us_per_item=1e6 * te / n, scan_ms_per_query_per_100k=1e3 * ts / len(Q) * 1e5 / n, threads=os.cpu_count())
    T = CTiers(C, "iso_identity", (1, 3)); bits = tier_assign(p, C.n, (1, 3, 0.5)); t = time.time(); T.topk(bits, "item_unbiased"); tt = time.time() - t
    t = time.time(); T.topk(np.full(C.n, 1, np.int8)); tu = time.time() - t
    C.row(variant="tiers_topk_vs_uniform1_topk_time_ratio", ratio=tt / max(tu, 1e-9), note="float16 decoded scan; packed-code kernels not measured")


@D("S08", "per-tier kappa + calibration: (kappa_lo, kappa_hi) grid chosen on Q_val with val-chosen calibration, joint basis, 1/3 tiers")
def s08(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); res = []
    for klo in (1.0, 1.25, 1.5, 2.0):
        for khi in (1.0, 1.25, 1.5):
            T = CTiers(C, "joint_qaware", (1, 3), kappa={1: klo, 3: khi}); m = T.eval(bits, "val"); res.append((klo, khi, m))
            C.row(k_lo=klo, k_hi=khi, **m)
    b = max(res, key=lambda r: (round(r[2]["r10_val"], 6), r[0] == 1.0 and r[1] == 1.0))
    C.row(summary="val_choice", k_lo=b[0], k_hi=b[1], r10=b[2]["r10"], best_test=max(r[2]["r10"] for r in res))


@D("S09", "stack v2 on IVF residuals (1024 lists, exhaustive scoring): tiers + calibration on residual codes")
def s09(C):
    from .dirs_h import ivf
    from .dirs_g import subctx
    Cn, a = ivf(C, 1024, C.seed); R = (C.X - Cn[a]).astype(F32); S = subctx(C, R, C.Qc, C.Qv, C.Qt); S.gt, S.gv = C.gt, C.gv
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); cs = (C.Qall @ Cn.T)                      # exact centroid term
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(S, base, (1, 2, 3))
        for nm, bb, cal in (("uniform2", np.full(C.n, 2, np.int8), "none"), ("tiers", bits, "none"), ("tiers_ls", bits, "item_ls"), ("tiers_unb", bits, "item_unbiased")):
            I = ivf_topk(T, bb, cal, cs, a); C.row(base=base, config=nm, **C.evaluate(I))


def ivf_topk(T, bits, cal, cs, a, K=100, qchunk=128):
    """score = code(q, residual_j) + exact <q, centroid of j>."""
    out = []
    Ys = {}
    for b in np.unique(bits):
        idx = np.nonzero(bits == b)[0]; Ys[int(b)] = (idx, T.Yh[b][idx].astype(F32) * T.factor(b, cal, idx).astype(F32)[:, None])
    for s in range(0, len(cs), qchunk):
        Sall = []; Iall = []
        for b, (idx, Y) in Ys.items():
            S = T.Qm[b][s:s + qchunk] @ Y.T + T.off[b][s:s + qchunk, None] + cs[s:s + qchunk][:, a[idx]]
            p = np.argpartition(-S, K - 1, 1)[:, :K]; Sall.append(np.take_along_axis(S, p, 1)); Iall.append(idx[p])
        S = np.concatenate(Sall, 1); I = np.concatenate(Iall, 1); out.append(np.take_along_axis(I, np.argsort(-S, 1)[:, :K], 1))
    return np.concatenate(out)


@D("S10", "stack v2 + exact query-mean channel (round-2 R01) at 2 bits: does the channel add on top of tiers + calibration?")
def s10(C):
    from .dirs_r import qdirs, channel_eval
    Pm = qdirs(C, "mean"); p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    T = CTiers(C, "joint_qaware", (1, 2, 3)); C.row(variant="joint_uniform2", **T.eval(np.full(C.n, 2, np.int8)))
    C.row(variant="joint_tiers_cal", **T.eval(bits, "val"))
    C.row(variant="joint_uniform2+channel", **channel_eval(C, "joint_qaware", 2, Pm))
    C.row(variant="joint_uniform2+channel+factor", **channel_eval(C, "joint_qaware", 2, Pm, cal="item_unbiased"))
