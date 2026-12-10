"""Family I: combined stacks (do the gains of basis / RC-Clip / item tiers / estimators add up?), with ablations."""
import numpy as np
from .directions import D
from .dirs_d import Tiers, emp
from .dirs_e import corrected
from qvs.core import second_moment
from qvs.sa import topk, recall_rows, gather_scores, tier_assign, build_any


def choose_kappa(C, meth, b, ks=(1.0, 1.25, 1.5)):
    """kappa chosen on Q_val (ties -> kappa = 1)."""
    best = None
    for k in ks:
        if meth.startswith("iso") and k != 1.0: continue
        m, _ = C.eval_enc(C.enc(meth, b, k))
        if best is None or m["r10_val"] > best[1]["r10_val"] + 1e-9: best = (k, m)
    return best


class TS(Tiers):
    """Tiers from any make(b) -> (encoder, decoded Yh)."""
    def __init__(self, C, make, levels):
        self.C = C; self.Yh, self.Qm, self.off = {}, {}, {}
        for b in levels:
            e, Yh = make(b); self.Yh[b] = Yh.astype(np.float16); self.Qm[b] = e.qmap(C.Qall); self.off[b] = C.Qall @ e.muf


def mk(C, meth, kap=None, corr=None):
    def f(b):
        e = C.enc(meth, b, (kap or {}).get(b, 1.0)); Yh = e.encode(C.X)
        if corr: Yh, _ = corrected(e, C.X, Yh, corr)
        return e, Yh
    return f


def plan_for(avg):
    return {1.5: (1, 2, 0.5), 2.0: (1, 3, 0.5), 2.5: (2, 3, 0.5), 3.0: (2, 4, 0.5)}[avg]


@D("I01", "full stack (joint basis + kappa* + empirical item tiers) at 1.5 / 2 / 2.5 / 3 bits vs each single component")
def i01(C):
    p = emp(C); kap = {b: choose_kappa(C, "joint_qaware", b)[0] for b in (1, 2, 3, 4)}
    C.row(kappa_star=";".join(f"{b}:{k}" for b, k in kap.items()))
    stack = TS(C, mk(C, "joint_qaware", kap), (1, 2, 3, 4)); iso = Tiers(C, levels=(1, 2, 3, 4))
    for avg in (1.5, 2.0, 2.5, 3.0):
        pl = plan_for(avg); bits = tier_assign(p, C.n, pl)
        C.row(avg=avg, config="stack", **stack.eval(bits))
        C.row(avg=avg, config="iso_tiers", **iso.eval(bits))
        if avg == int(avg):
            u = np.full(C.n, int(avg), np.int8)
            C.row(avg=avg, config="joint_kstar_uniform", **stack.eval(u)); C.row(avg=avg, config="iso_uniform", **iso.eval(u))


@D("I02", "stack + low-precision (4-bit iso) rerank of the top-L candidates: honest memory accounting")
def i02(C):
    p = emp(C); kap = {b: choose_kappa(C, "joint_qaware", b)[0] for b in (1, 3)}
    stack = TS(C, mk(C, "joint_qaware", kap), (1, 3)); bits = tier_assign(p, C.n, (1, 3, 0.5))
    e4 = C.enc("iso_identity", 4); Y4 = e4.encode(C.X); Q4 = e4.qmap(C.Qall); o4 = C.Qall @ e4.muf
    I0 = stack.topk(bits); C.row(config="stack2", rerank="none", bits_per_dim=2.0, **C.evaluate(I0))
    for L in (20, 50, 100):
        S = gather_scores(Q4, Y4, I0[:, :L], o4); Ir = np.take_along_axis(I0[:, :L], np.argsort(-S, 1), 1)
        Ir = np.concatenate([Ir, I0[:, L:]], 1)
        C.row(config="stack2", rerank=f"iso4_top{L}", bits_per_dim=6.0, **C.evaluate(Ir))
    m, _ = C.eval_enc(C.enc("iso_identity", 6)); C.row(config="iso_uniform6", bits_per_dim=6.0, **m)


@D("I03", "2^3 factorial ablation at 2 bits: basis {rand, joint} x kappa {1, kappa*} x tiers {uniform, empirical 1/3}")
def i03(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); u = np.full(C.n, 2, np.int8)
    for meth in ("rand", "joint_qaware"):
        ks = {b: choose_kappa(C, meth, b)[0] for b in (1, 2, 3)}
        for kname, kap in (("k1", None), ("kstar", ks)):
            T = TS(C, mk(C, meth, kap), (1, 2, 3))
            C.row(basis=meth, kappa=kname, tiers="uniform", **T.eval(u))
            C.row(basis=meth, kappa=kname, tiers="emp1/3", kstar=str(ks), **T.eval(bits))


@D("I04", "item tiers + per-vector unbiased rescale (RaBitQ-style factor) inside every tier")
def i04(C):
    p = emp(C)
    for corr in (None, "unbiased", "ls"):
        T = TS(C, mk(C, "iso_identity", None, corr), (1, 2, 3))
        for pl in ((1, 3, 0.5), (1, 2, 0.5)):
            C.row(correction=str(corr), plan=str(pl), **T.eval(tier_assign(p, C.n, pl)))
        C.row(correction=str(corr), plan="uniform2", **T.eval(np.full(C.n, 2, np.int8)))


@D("I05", "kappa per tier: (kappa_lo, kappa_hi) chosen jointly on Q_val vs one kappa for both")
def i05(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); ks = (0.75, 1.0, 1.25, 1.5, 2.0)
    for meth in ("pca_qaware", "joint_qaware"):
        enc = {(b, k): C.enc(meth, b, k) for b in (1, 3) for k in ks}
        Y = {key: e.encode(C.X).astype(np.float16) for key, e in enc.items()}
        res = []
        for klo in ks:
            for khi in ks:
                T = Tiers.__new__(Tiers); T.C = C
                T.Yh = {1: Y[(1, klo)], 3: Y[(3, khi)]}
                T.Qm = {1: enc[(1, klo)].qmap(C.Qall), 3: enc[(3, khi)].qmap(C.Qall)}
                T.off = {1: C.Qall @ enc[(1, klo)].muf, 3: C.Qall @ enc[(3, khi)].muf}
                m = T.eval(bits); res.append((klo, khi, m)); C.row(method=meth, k_lo=klo, k_hi=khi, **m)
        best = max(res, key=lambda r: (round(r[2]["r10_val"], 6), r[0] == r[1]))
        same = max((r for r in res if r[0] == r[1]), key=lambda r: round(r[2]["r10_val"], 6))
        C.row(method=meth, summary="val_choice", per_tier=f"{best[0]}/{best[1]}", r10_per_tier=best[2]["r10"],
              shared=f"{same[0]}", r10_shared=same[2]["r10"])


def wsm(C, w):
    w = w / w.sum(); Xc = C.X - C.mu.astype(np.float32); S = np.zeros((C.d, C.d))
    for s in range(0, C.n, 131072):
        Z = Xc[s:s + 131072].astype(np.float64); S += (Z * w[s:s + 131072, None]).T @ Z
    return S


@D("I06", "basis and scales from propensity-weighted item moments (the items that get selected) + tiers")
def i06(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); u = np.full(C.n, 2, np.int8)
    for nm, w in (("uniform", np.ones(C.n)), ("prop+1", p + 1.0), ("prop+0.1", p + 0.1)):
        Sx = wsm(C, w)
        def make(b, Sx=Sx):
            e = build_any("joint_qaware", Sx, C.Sq, C.mu, b, C.alphas, C.deltas, np.random.default_rng(C.seed)); return e, e.encode(C.X)
        T = TS(C, make, (1, 2, 3))
        C.row(moments=nm, tiers="uniform2", **T.eval(u)); C.row(moments=nm, tiers="emp1/3", **T.eval(bits))


@D("I07", "tier-specific encoders: each tier's basis / scales fitted to the moments of its own items")
def i07(C):
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5))
    hi = (bits == 3).astype(float); lo = 1.0 - hi
    S = {1: wsm(C, lo + 1e-12), 3: wsm(C, hi + 1e-12)}
    for meth in ("joint_qaware", "pca_qaware", "iso_identity"):
        def own(b):
            e = build_any(meth, S[b], C.Sq, C.mu, b, C.alphas, C.deltas, np.random.default_rng(C.seed)); return e, e.encode(C.X)
        def shared(b):
            e = C.enc(meth, b); return e, e.encode(C.X)
        C.row(method=meth, encoders="per_tier", **TS(C, own, (1, 3)).eval(bits))
        C.row(method=meth, encoders="shared", **TS(C, shared, (1, 3)).eval(bits))


@D("I08", "memory Pareto with side information counted (bytes / vector incl. norms, factors, tier flags)")
def i08(C):
    p = emp(C); kap = {b: choose_kappa(C, "joint_qaware", b)[0] for b in (1, 2, 3, 4)}
    stack = TS(C, mk(C, "joint_qaware", kap), (1, 2, 3, 4)); iso = Tiers(C, levels=(1, 2, 3, 4))
    for b in (1, 2, 3, 4):
        u = np.full(C.n, b, np.int8)
        C.row(config="iso_uniform", bytes=b * C.d / 8 + 4, **iso.eval(u))
        C.row(config="joint_kstar_uniform", bytes=b * C.d / 8, **stack.eval(u))
        m, _ = C.eval_enc(C.enc("rand", b)); C.row(config="rand_uniform", bytes=b * C.d / 8, **m)
    for avg in (1.5, 2.0, 2.5, 3.0):
        bits = tier_assign(p, C.n, plan_for(avg))
        C.row(config="stack_tiers", bytes=avg * C.d / 8 + 1 / 8, **stack.eval(bits))
        C.row(config="iso_tiers", bytes=avg * C.d / 8 + 4 + 1 / 8, **iso.eval(bits))


@D("I09", "stack on IVF residuals: residual moments + joint basis + item tiers (exhaustive scoring)")
def i09(C):
    from .dirs_h import ivf
    Cn, a = ivf(C, 1024, C.seed); R = (C.X - Cn[a]).astype(np.float32); Sr = second_moment(R, np.zeros(C.d))
    p = emp(C); bits = tier_assign(p, C.n, (1, 3, 0.5)); cq = C.Qall @ Cn.T
    for meth in ("rand", "joint_qaware"):
        enc = {b: build_any(meth, Sr, C.Sq, np.zeros(C.d), b, C.alphas, C.deltas, np.random.default_rng(C.seed)) for b in (1, 2, 3)}
        Yh = {b: enc[b].encode(R).astype(np.float16) for b in enc}
        for nm, bv in (("uniform2", np.full(C.n, 2, np.int8)), ("emp1/3", bits)):
            Is, Vs = [], []
            for b in np.unique(bv):
                idx = np.nonzero(bv == b)[0]; Qm = enc[b].qmap(C.Qall)
                Y = Yh[b][idx].astype(np.float32)          # score = <q', yhat> + <q, c_a>
                I_, V_ = [], []
                for s in range(0, len(C.Qall), 256):
                    S = Qm[s:s + 256] @ Y.T + cq[s:s + 256][:, a[idx]]
                    kk = min(100, S.shape[1]); t = np.argpartition(-S, kk - 1, 1)[:, :kk]; I_.append(idx[t]); V_.append(np.take_along_axis(S, t, 1))
                Is.append(np.concatenate(I_)); Vs.append(np.concatenate(V_))
            I = np.concatenate(Is, 1); V = np.concatenate(Vs, 1); I = np.take_along_axis(I, np.argsort(-V, 1)[:, :100], 1)
            C.row(method=meth, coding="ivf_residual", plan=nm, **C.evaluate(I))


@D("I10", "per-query complementarity: oracle routing among methods (upper bound, uses Q_test labels) vs best single")
def i10(C):
    p = emp(C); conf = {}
    for meth in ("rand", "joint_qaware", "iso_identity", "pca_qaware"):
        e = C.enc(meth, 2); Yh = e.encode(C.X); I, _ = topk(e.qmap(C.Qall), Yh, 100, C.Qall @ e.muf); conf[meth] = I
    conf["iso_tiers"] = Tiers(C, levels=(1, 3)).topk(tier_assign(p, C.n, (1, 3, 0.5)))
    R = {k: recall_rows(I[C.nv:], C.gt, 10) / 10 for k, I in conf.items()}
    Rv = {k: recall_rows(I[:C.nv], C.gv, 10) / 10 for k, I in conf.items()}
    M = np.stack(list(R.values()), 1); best_val = max(Rv, key=lambda k: Rv[k].mean())
    C.row(oracle_r10=float(M.max(1).mean()), best_single_val_choice=best_val, best_single_r10=float(R[best_val].mean()),
          frac_queries_best_unique=float((M == M.max(1, keepdims=True)).sum(1).__eq__(1).mean()),
          **{f"r10_{k}": float(v.mean()) for k, v in R.items()})
    for k in R:
        C.row(method=k, wins_vs_best_single=float((R[k] > R[best_val]).mean()), losses=float((R[k] < R[best_val]).mean()))
