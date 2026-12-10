"""Family L (round 2): merging and reranking across item tiers.
Wave 1 (T2I): tiers raise code-only recall@10 but LOWER recall after exact rerank of the top-100 (joint 0.836 vs 0.952):
the low tier's true neighbours drop out of the merged candidate list. L tests merge rules that keep them (quotas,
rank / z-score normalisation, calibrated scores) and rerank budgets, judged on recall@10 after rerank and recall@100."""
import numpy as np
from .directions import D
from .dirs_d import emp
from .dirs_m import CTiers, VAL_MODES
from qvs.sa import topk, tier_assign, recall_rows, gather_scores

F32 = np.float32


def per_tier(T, bits, cal, K):
    """Per tier b: (global indices, scores) of each query's top-K within the tier."""
    out = {}
    if cal in VAL_MODES: cal = T.choose_cal(bits, VAL_MODES[cal])
    if cal == "affine": T.topk(bits, "affine", rows=np.arange(1), K=1)          # fits the per-tier affine map if needed
    for b in np.unique(bits):
        idx = np.nonzero(bits == b)[0]; f = T.factor(b, cal, idx).astype(F32); a, c = T.aff.get(int(b), (1.0, 0.0)) if cal == "affine" else (1.0, 0.0)
        I, V = topk(T.Qm[b], T.Yh[b][idx].astype(F32) * (a * f)[:, None], min(K, len(idx)), T.off[b] * a + c); out[int(b)] = (idx[I], V)
    return out


def merge(parts, rule, L, quota=None):
    """rule: score (plain sort), z (per-query per-tier z-score), rank (interleave by within-tier rank, quota-weighted),
    quota (fixed share per tier: dict b -> fraction of L)."""
    bs = sorted(parts)
    if rule == "score":
        I = np.concatenate([parts[b][0] for b in bs], 1); V = np.concatenate([parts[b][1] for b in bs], 1)
        return np.take_along_axis(I, np.argsort(-V, 1)[:, :L], 1)
    if rule == "z":
        Is, Zs = [], []
        for b in bs:
            I, V = parts[b]; ref = V[:, : min(100, V.shape[1])]
            Is.append(I); Zs.append((V - ref.mean(1, keepdims=True)) / (ref.std(1, keepdims=True) + 1e-12))
        I = np.concatenate(Is, 1); Z = np.concatenate(Zs, 1); return np.take_along_axis(I, np.argsort(-Z, 1)[:, :L], 1)
    if rule in ("rank", "quota"):
        q = quota or {b: 1 / len(bs) for b in bs}; Is, Rs = [], []
        for b in bs:
            I, _ = parts[b]; Is.append(I); Rs.append(np.tile((np.arange(I.shape[1]) + 0.5) / max(q[b], 1e-9), (len(I), 1)))
        I = np.concatenate(Is, 1); R = np.concatenate(Rs, 1); return np.take_along_axis(I, np.argsort(R, 1, kind="stable")[:, :L], 1)
    raise ValueError(rule)


def after_rerank(C, I, ks=(10,)):
    It = I[C.nv:]; ex = gather_scores(C.Qt, C.X, It); rr = np.take_along_axis(It, np.argsort(-ex, 1), 1)
    return {f"r{k}_rerank{I.shape[1]}": float(recall_rows(rr, C.gt, k).mean() / k) for k in ks} | {
        f"r100_in_list{I.shape[1]}": in_list(It, C.gt, 100)}


def in_list(I, gt, k):
    """Share of each query's true top-k found anywhere in its candidate list (any length)."""
    return float(np.mean([np.intersect1d(a, b).size for a, b in zip(I, gt[:, :k])]) / k)


def setup(C, base="iso_identity", levels=(1, 2, 3)):
    return emp(C), CTiers(C, base, levels)


@D("L01", "merge rule x calibration for 1/3 tiers: recall@10 after exact rerank of L = 100 / 200 / 400 vs uniform 2-bit")
def l01(C):
    p, T = setup(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); u = np.full(C.n, 2, np.int8)
    for L in (100, 200, 400):
        C.row(plan="uniform2", rule="score", cal="none", L=L, **after_rerank(C, merge(per_tier(T, u, "none", L), "score", L)))
        for cal in ("none", "item_unbiased", "val"):
            parts = per_tier(T, bits, cal, L)
            ch = T.choose_cal(bits, VAL_MODES[cal]) if cal in VAL_MODES else cal
            for rule in ("score", "z", "rank"): C.row(plan="1/3@0.5", rule=rule, cal=cal, cal_chosen=ch, L=L, **after_rerank(C, merge(parts, rule, L)))


@D("L02", "quota merge: share of the candidate list given to the low tier (0.1 .. 0.9), L = 200, recall after rerank")
def l02(C):
    p, T = setup(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); parts = per_tier(T, bits, "none", 200)
    for qlo in (0.1, 0.25, 0.5, 0.75, 0.9):
        C.row(q_lo=qlo, **after_rerank(C, merge(parts, "quota", 200, {1: qlo, 3: 1 - qlo})))
    # quota from the propensity mass of each tier (no labels)
    mlo = float(p[bits == 1].sum() / p.sum()); C.row(q_lo=f"prop_mass={mlo:.3f}", **after_rerank(C, merge(parts, "quota", 200, {1: mlo, 3: 1 - mlo})))


@D("L03", "plan chosen on Q_val for recall AFTER rerank (L = 100) vs for code-only recall: does the choice change?")
def l03(C):
    p, T = setup(C, levels=(1, 2, 3, 4)); res = []
    for pl in ((1, 3, 0.5), (1, 4, 1 / 3), (2, 3, 0.0), (1, 3, 0.25), (1, 2, 0.0)):
        bits = tier_assign(p, C.n, pl) if pl[2] > 0 else np.full(C.n, pl[0], np.int8)
        for cal in ("none", "item_unbiased", "val"):
            I = T.topk(bits, cal); m = C.evaluate(I)
            ev = I[:C.nv]; exv = gather_scores(C.Qv, C.X, ev); rv = np.take_along_axis(ev, np.argsort(-exv, 1), 1)
            m["r10_rerank100_val"] = float(recall_rows(rv, C.gv, 10).mean() / 10); res.append((str(pl), cal, float(bits.mean()), m))
            C.row(plan=str(pl), cal=cal, avgbits=float(bits.mean()), **m)
    for crit in ("r10_val", "r10_rerank100_val"):
        for budget in (1.5, 2.0):
            ok = [r for r in res if r[2] <= budget + 1e-6]
            b = max(ok, key=lambda r: round(r[3][crit], 6)); C.row(summary=crit, budget=budget, plan=b[0], cal=b[1], r10=b[3]["r10"], r10_rerank100=b[3]["r10_rerank100"])


@D("L04", "floor on the low tier: 2/3 and 2/4 tiers (2.5 / 3 bits) vs uniform 3: does a 2-bit floor remove the rerank loss?")
def l04(C):
    p, T = setup(C, "joint_qaware", (2, 3, 4))
    for pl in ((2, 3, 0.5), (2, 4, 0.5), (2, 3, 0.25)):
        bits = tier_assign(p, C.n, pl)
        for cal in ("none", "item_unbiased", "val"): C.row(plan=str(pl), avgbits=float(bits.mean()), cal=cal, **T.eval(bits, cal))
    for b in (2, 3): C.row(plan=f"uniform{b}", avgbits=float(b), **T.eval(np.full(C.n, b, np.int8)))


@D("L05", "rerank depth needed for recall@10 >= 0.9 / 0.95 / 0.99 per configuration (uniform, tiers, calibrated tiers)")
def l05(C):
    p, T = setup(C, "joint_qaware"); bits = tier_assign(p, C.n, (1, 3, 0.5))
    for nm, b, cal in (("uniform2", np.full(C.n, 2, np.int8), "none"), ("tiers", bits, "none"), ("tiers_cal", bits, "val"),
                       ("uniform1", np.full(C.n, 1, np.int8), "none")):
        I = T.topk(b, cal, K=800)[C.nv:]; ex = gather_scores(C.Qt, C.X, I); out = {}
        for L in (10, 20, 50, 100, 200, 400, 800):
            ee = ex[:, :L]; rr = np.take_along_axis(I[:, :L], np.argsort(-ee, 1), 1); out[L] = float(recall_rows(rr, C.gt, 10).mean() / 10)
        need = {t: next((L for L in out if out[L] >= t), -1) for t in (0.9, 0.95, 0.99)}
        C.row(config=nm, **{f"r10_L{L}": v for L, v in out.items()}, **{f"L_for_{t}": v for t, v in need.items()})


def val_rerank(C, I):
    """Recall@10 after exact rerank of the candidate list, on the Q_val rows (for choices)."""
    Iv = I[:C.nv]; ex = gather_scores(C.Qv, C.X, Iv); rr = np.take_along_axis(Iv, np.argsort(-ex, 1), 1)
    return float(recall_rows(rr, C.gv, 10).mean() / 10)


@D("L06", "low-tier score offset c x (tier noise x |q|) before the score merge, c chosen on Q_val after rerank (L = 100 / 200)")
def l06(C):
    p, T = setup(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); parts = per_tier(T, bits, "none", 200)
    T.set_noise(); sc = (T.noise[1] * np.linalg.norm(T.Qm[1], axis=1)).astype(F32)[:, None]
    for L in (100, 200):
        res = []
        for c in (-1.0, 0.0, 0.5, 1.0, 2.0, 4.0):
            P = dict(parts); P[1] = (parts[1][0], parts[1][1] + c * sc); I = merge(P, "score", L)
            v, t = val_rerank(C, I), after_rerank(C, I); res.append((c, v, t)); C.row(L=L, c=c, rerank_val=v, **t)
        b = max(res, key=lambda r: (round(r[1], 6), r[0] == 0.0)); C.row(L=L, summary="val_choice", c=b[0], **b[2])


@D("L07", "recall@100 of the candidate list (L = 100 / 1000) under tiers vs uniform: is the loss confined to the rerank boundary?")
def l07(C):
    p, T = setup(C, "joint_qaware"); bits = tier_assign(p, C.n, (1, 3, 0.5))
    for nm, b, cal in (("uniform2", np.full(C.n, 2, np.int8), "none"), ("tiers", bits, "none"), ("tiers_cal", bits, "val")):
        for L in (100, 1000):
            I = T.topk(b, cal, K=L)[C.nv:]
            C.row(config=nm, L=L, r100_in_list=in_list(I, C.gt, 100), r10_in_list=in_list(I, C.gt, 10))


@D("L08", "where do missed neighbours live: share of missed true top-10 (after rerank100) in the low tier vs its population share")
def l08(C):
    p, T = setup(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    for cal in ("none", "item_unbiased", "val"):
        I = T.topk(bits, cal)[C.nv:]; miss_lo = miss = 0
        for i in range(len(I)):
            m = np.setdiff1d(C.gt[i, :10], I[i]); miss += len(m); miss_lo += int((bits[m] == 1).sum())
        C.row(cal=cal, missed_total=miss, missed_in_low_tier=miss_lo, low_tier_share_missed=miss_lo / max(miss, 1),
              low_tier_share_true_top10=float((bits[C.gt[:, :10]] == 1).mean()), low_tier_share_items=float((bits == 1).mean()))


@D("L09", "merge rule under a 3-tier plan 1/2/4 (5% / 85% / 10%): plain score vs calibrated vs z-score, after rerank 100")
def l09(C):
    p = emp(C); T = CTiers(C, "iso_identity", (1, 2, 4)); o = np.argsort(-p); bits = np.full(C.n, 1, np.int8)
    bits[o[: int(0.85 * C.n)]] = 2; bits[o[: int(0.05 * C.n)]] = 4
    for cal in ("none", "item_unbiased", "item_ls", "tier_unbiased"):
        parts = per_tier(T, bits, cal, 100)
        for rule in ("score", "z"): C.row(cal=cal, rule=rule, avgbits=float(bits.mean()), **after_rerank(C, merge(parts, rule, 100)))


@D("L10", "k-dependence of the tier effect: recall@1 / @10 / @50 / @100 (codes only and after rerank 200), tiers_cal vs uniform")
def l10(C):
    p, T = setup(C, "joint_qaware"); bits = tier_assign(p, C.n, (1, 3, 0.5))
    for nm, b, cal in (("uniform2", np.full(C.n, 2, np.int8), "none"), ("tiers_cal", bits, "val"), ("tiers", bits, "none")):
        I = T.topk(b, cal, K=200)[C.nv:]; ex = gather_scores(C.Qt, C.X, I); rr = np.take_along_axis(I, np.argsort(-ex, 1), 1)
        C.row(config=nm, **{f"r{k}": float(recall_rows(I, C.gt, k).mean() / k) for k in (1, 10, 50, 100)},
              **{f"r{k}_rerank200": float(recall_rows(rr, C.gt, k).mean() / k) for k in (1, 10, 50, 100)})
