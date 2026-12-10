"""Family P (round 2): which items deserve bits? Propensity alone ignores how much an item's code error matters.
Value of extra bits for item j ~ propensity_j x (error reduction_j); P tests error-aware, boundary-aware, graph-smoothed
and cold-start scores, always with the calibrated merge (item_unbiased) that family M / I04 showed is required."""
import numpy as np
from .directions import D
from .dirs_d import emp
from .dirs_m import CTiers
from .dirs_k import counts
from qvs.sa import topk, tier_assign, empirical_propensity

CAL = "val"            # calibration chosen on Q_val among VAL_CANDS (round-1: no single choice wins on both datasets)


def err_sq(T, b):
    ip, n2, y2 = T.st[b]; f = y2 / np.maximum(ip, 1e-3 * y2 + 1e-30)
    return np.maximum(y2 - 2 * f * ip + f * f * n2, 0.0)          # |y - f yhat|^2 after the unbiased rescale


def boundary_counts(C, lo=5, hi=50, m=30000):
    """Counts of appearances at ranks lo..hi of calibration queries' exact lists (items near the top-10 boundary)."""
    I, _ = topk(np.asarray(C.Qc[:m], np.float32), C.X, hi)
    return np.bincount(I[:, lo:hi].ravel(), minlength=C.n).astype(np.float64)


def eval_scores(C, T, scores, plan=(1, 3, 0.5), cals=(CAL,)):
    for nm, sc in scores.items():
        bits = tier_assign(sc, C.n, plan)
        for cal in cals: C.row(score=nm, plan=str(plan), cal=cal, **T.eval(bits, cal))


@D("P01", "error-aware tiers: score = propensity x (1-bit error - 3-bit error) vs propensity alone vs error alone")
def p01(C):
    p = emp(C)
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(C, base, (1, 3)); gain = err_sq(T, 1) - err_sq(T, 3)
        eval_scores(C, T, dict(propensity=p, err_gain=gain, prop_x_gain=p * gain, prop_x_sqrtgain=p * np.sqrt(np.maximum(gain, 0))), cals=("none", CAL))


@D("P02", "boundary-aware propensity: counts at ranks 5..50 (near the cut) vs top-100 counts vs top-10 counts")
def p02(C):
    T = CTiers(C, "iso_identity", (1, 3))
    eval_scores(C, T, dict(top100=emp(C), top10=emp(C, 90000, 10), ranks5_50=boundary_counts(C), ranks5_50_plus_top10=boundary_counts(C) + emp(C, 90000, 10)))


@D("P03", "four levels 1/2/3/4 by greedy marginal value (propensity x error reduction per bit) at 2 bits average vs two tiers")
def p03(C):
    p = emp(C); T = CTiers(C, "iso_identity", (1, 2, 3, 4)); e = {b: err_sq(T, b) for b in (1, 2, 3, 4)}
    bits = np.ones(C.n, np.int8); budget = int(C.n * 1.0)                         # 1 extra bit per item on average
    import heapq
    h = [(-(p[j] * (e[1][j] - e[2][j])), j) for j in range(C.n)]; heapq.heapify(h); used = 0
    while used < budget and h:
        v, j = heapq.heappop(h); bits[j] += 1; used += 1
        if bits[j] < 4: heapq.heappush(h, (-(p[j] * (e[bits[j]][j] - e[bits[j] + 1][j])), j))
    C.row(variant="greedy_1234", avgbits=float(bits.mean()), share=str(np.bincount(bits, minlength=5)[1:].tolist()), cal=CAL, **T.eval(bits, CAL))
    for pl in ((1, 3, 0.5), (1, 2, 1.0)):
        b = tier_assign(p, C.n, pl) if pl[2] < 1 else np.full(C.n, 2, np.int8)
        C.row(variant=str(pl), avgbits=float(b.mean()), cal=CAL, **T.eval(b, CAL))


@D("P04", "graph-smoothed propensity: counts of items near the tier cut (30-70% quantile, 30k-query log) mixed with their item 10-NN mean")
def p04(C):
    p = emp(C, 30000); T = CTiers(C, "iso_identity", (1, 3)); rng = np.random.default_rng(C.seed)
    lo_q, hi_q = np.quantile(p, [0.3, 0.7]); cold = np.nonzero((p >= lo_q) & (p <= hi_q))[0]   # items near the 50% tier cut
    sub = cold if len(cold) <= 50000 else rng.choice(cold, 50000, replace=False)
    Ig, _ = topk(C.X[sub], C.X, 11); sm = p.copy(); C.row(band_frac=float(len(cold) / C.n), smoothed_items=len(sub))
    for a in (0.25, 0.5, 1.0):
        q = p.copy(); q[sub] = (1 - a) * p[sub] + a * p[Ig[:, 1:]].mean(1)
        eval_scores(C, T, {f"smoothed_a{a}": q})
    eval_scores(C, T, dict(raw_30k=sm, raw_90k=emp(C)))


@D("P05", "cold start: 20% of items 'inserted later' (excluded from propensity), scored by their item-kNN neighbours vs by zero")
def p05(C):
    rng = np.random.default_rng(C.seed); new = rng.random(C.n) < 0.2; old = np.nonzero(~new)[0]
    I, _ = topk(np.asarray(C.Qc[:90000], np.float32), C.X[old], 100); p = np.zeros(C.n); p[old] = np.bincount(I.ravel(), minlength=len(old))
    nid = np.nonzero(new)[0]; In, _ = topk(C.X[nid], C.X[old], 10)
    T = CTiers(C, "iso_identity", (1, 3)); full = emp(C)
    q = p.copy(); q[nid] = p[old][In].mean(1); j = 1e-9 * rng.random(C.n)
    eval_scores(C, T, dict(new_zero=p + j, new_knn=q + j, full_oracle_log=full))
    C.row(new_share_of_test_top10=float(new[C.gt[:, :10]].mean()))


@D("P06", "fraction sweep at 2 bits average (lo/hi, f): (1,3,.5) (1,4,.33) (1,5,.25) (1,6,.2) (0,4,.5)* with calibration")
def p06(C):
    p = emp(C); T = CTiers(C, "iso_identity", (1, 3, 4, 5, 6))
    for pl in ((1, 3, 0.5), (1, 4, 1 / 3), (1, 5, 0.25), (1, 6, 0.2)):
        bits = tier_assign(p, C.n, pl)
        for cal in ("none", CAL): C.row(plan=str(pl), cal=cal, avgbits=float(bits.mean()), **T.eval(bits, cal))
    C.row(plan="uniform2", cal="none", avgbits=2.0, **CTiers(C, "iso_identity", (2,)).eval(np.full(C.n, 2, np.int8)))


@D("P07", "hybrid basis per tier: high tier joint_qaware, low tier iso 1-bit (different encoders), calibrated merge")
def p07(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    Ti = CTiers(C, "iso_identity", (1, 3)); Tj = CTiers(C, "joint_qaware", (1, 3))
    H = CTiers.__new__(CTiers); H.C = C; H.aff, H.affkey = {}, None
    for combo in (("iso", "joint"), ("joint", "iso"), ("joint", "joint"), ("iso", "iso")):
        src = {1: Ti if combo[0] == "iso" else Tj, 3: Ti if combo[1] == "iso" else Tj}
        H.e = {b: src[b].e[b] for b in (1, 3)}; H.Yh = {b: src[b].Yh[b] for b in (1, 3)}; H.st = {b: src[b].st[b] for b in (1, 3)}
        H.Qm = {b: src[b].Qm[b] for b in (1, 3)}; H.off = {b: src[b].off[b] for b in (1, 3)}
        H.base = f"{combo[0]}/{combo[1]}"; H._calc = {}      # new encoders per combo: no stale calibration choice
        for cal in ("none", CAL, "affine"): H.affkey = None; C.row(lo=combo[0], hi=combo[1], cal=cal, **H.eval(bits, cal))


@D("P08", "low budgets with calibration: 1.25 / 1.5 bits via (1,2,f) and (1,3,f) vs uniform 1 and joint 1-bit")
def p08(C):
    p = emp(C)
    for base in ("iso_identity", "joint_qaware"):
        T = CTiers(C, base, (1, 2, 3))
        for pl in ((1, 2, 0.25), (1, 2, 0.5), (1, 3, 0.125), (1, 3, 0.25)):
            bits = tier_assign(p, C.n, pl); C.row(base=base, plan=str(pl), avgbits=float(bits.mean()), cal=CAL, **T.eval(bits, CAL))
        C.row(base=base, plan="uniform1", avgbits=1.0, cal=CAL, **T.eval(np.full(C.n, 1, np.int8), CAL))


@D("P09", "item norm x propensity (MIPS: large-norm items dominate top lists): score = p * |x|^a, a in {0, 1, 2}")
def p09(C):
    p = emp(C); nr = np.linalg.norm(C.X, axis=1); T = CTiers(C, "iso_identity", (1, 3))
    eval_scores(C, T, {f"p_x_norm^{a}": p * nr ** a for a in (0, 1, 2)} | {"norm_only": nr})
    C.row(norm_cv=float(nr.std() / nr.mean()))


@D("P10", "oracle ceiling: tiers from test-query counts (label leak, upper bound) vs learn counts, with calibration")
def p10(C):
    T = CTiers(C, "iso_identity", (1, 2, 3)); o = np.bincount(C.gt[:, :100].ravel(), minlength=C.n) + 1e-9 * np.arange(C.n)[::-1] / C.n
    for nm, sc in (("test_oracle", o), ("learn", emp(C))):
        for pl in ((1, 3, 0.5), (1, 2, 0.5)):
            bits = tier_assign(sc, C.n, pl); C.row(score=nm, oracle=int(nm == "test_oracle"), plan=str(pl), cal=CAL, **T.eval(bits, CAL))
    C.row(score="uniform2", **T.eval(np.full(C.n, 2, np.int8)))
