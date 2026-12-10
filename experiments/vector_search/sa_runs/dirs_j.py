"""Family J: methodology (is the evidence trustworthy? variance sources, power, selection with small validation sets,
cold start, integrity of ground truth). These directions decide how strong the paper's claims may be stated."""
import numpy as np
from .directions import D
from .dirs_d import Tiers, emp
from .dirs_g import subctx
from qvs.core import second_moment
from qvs.sa import topk, recall_rows, tier_assign, empirical_propensity, propensities, build_any

PAIRS = (("joint_qaware", 2, 1.0), ("rand", 2, 1.0), ("pca_qaware", 2, 1.25), ("pca_qaware", 2, 1.0), ("iso_identity", 2, 1.0))


def per_query(C, meth, B, k=1.0, seed=None):
    e = C.enc(meth, B, k, seed=seed); I, _ = topk(e.qmap(C.Qall), e.encode(C.X), 100, C.Qall @ e.muf)
    return recall_rows(I[:C.nv], C.gv, 10) / 10, recall_rows(I[C.nv:], C.gt, 10) / 10


@D("J01", "item bootstrap: re-draw 50% of the database 5x (exact GT recomputed); spread of method differences")
def j01(C):
    rng = np.random.default_rng(C.seed + 77)
    for rep in range(5):
        idx = np.sort(rng.choice(C.n, C.n // 2, replace=False)); S = subctx(C, C.X[idx], C.Qc, C.Qv, C.Qt)
        r = {f"{m}_k{k}": per_query(S, m, B, k)[1].mean() for m, B, k in PAIRS}
        C.row(rep=rep, **{f"r10_{a}": float(v) for a, v in r.items()}, d_joint_minus_rand=float(r["joint_qaware_k1.0"] - r["rand_k1.0"]),
              d_pca_k125_minus_k1=float(r["pca_qaware_k1.25"] - r["pca_qaware_k1.0"]))


def logistic(X, y, iters=500, lr=0.5, l2=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w)); w -= lr * (Z.T @ (p - y) / len(y) + l2 * w)
    return lambda Xn: 1 / (1 + np.exp(-np.c_[(Xn - mu) / sd, np.ones(len(Xn))] @ w))


@D("J02", "routing from query features: choose joint vs iso per query (logistic on Q_val features) vs best single")
def j02(C):
    rv_a, rt_a = per_query(C, "joint_qaware", 2); rv_b, rt_b = per_query(C, "iso_identity", 2)
    w, U = np.linalg.eigh(C.Sx); top = U[:, np.argsort(-w)[:8]]
    def feats(Q):
        nq = np.linalg.norm(Q, axis=1); return np.c_[nq, ((Q @ top) ** 2).sum(1) / nq ** 2, Q @ C.mu / nq]
    Fv, Ft = feats(C.Qv), feats(C.Qt); dv = rv_a - rv_b; keep = dv != 0
    if keep.sum() < 20:
        C.row(skipped="too few disagreeing val queries", n=int(keep.sum())); return
    f = logistic(Fv[keep], (dv[keep] > 0).astype(float)); use_a = f(Ft) > 0.5
    routed = np.where(use_a, rt_a, rt_b)
    C.row(r10_joint=float(rt_a.mean()), r10_iso=float(rt_b.mean()), r10_routed=float(routed.mean()),
          r10_oracle=float(np.maximum(rt_a, rt_b).mean()), frac_joint=float(use_a.mean()), n_train=int(keep.sum()))


@D("J03", "kappa* stability: chosen on Q_val for 5 rotation seeds; spread of kappa* and of the test gain")
def j03(C):
    for meth in ("pca_qaware", "joint_qaware"):
        for B in (2, 3):
            for s in range(5):
                res = {k: per_query(C, meth, B, k, seed=C.seed * 100 + s) for k in (1.0, 1.25, 1.5, 2.0)}
                ks = max(res, key=lambda k: (round(res[k][0].mean(), 6), k == 1.0))
                C.row(method=meth, B=B, rot_seed=s, kappa_star=ks, gain_test=float(res[ks][1].mean() - res[1.0][1].mean()))


@D("J04", "statistical power: per-query paired SD of method differences -> queries needed to detect a gain")
def j04(C):
    pq = {(m, B, k): per_query(C, m, B, k)[1] for m, B, k in PAIRS}
    comps = ((("joint_qaware", 2, 1.0), ("rand", 2, 1.0)), (("pca_qaware", 2, 1.25), ("pca_qaware", 2, 1.0)),
             (("joint_qaware", 2, 1.0), ("iso_identity", 2, 1.0)))
    for a, b in comps:
        dlt = pq[a] - pq[b]; sd = float(dlt.std(ddof=1)); mean = float(dlt.mean())
        need = {f"n_for_{g}": int(np.ceil(((1.96 + 0.84) * sd / g) ** 2)) for g in (0.002, 0.005, 0.01)}
        rng = np.random.default_rng(0); widths = {}
        for m in (250, 500, 1000, 2000):
            bs = [dlt[rng.integers(0, len(dlt), m)].mean() for _ in range(1000)]; widths[f"ci95_width_m{m}"] = float(np.subtract(*np.percentile(bs, [97.5, 2.5])))
        C.row(a=str(a), b=str(b), mean_diff=mean, sd_diff=sd, frac_tied=float((dlt == 0).mean()), **need, **widths)


@D("J05", "cold start: moments fitted on a random half of the items (or 10%) and applied to all items")
def j05(C):
    rng = np.random.default_rng(C.seed + 5)
    for frac in (1.0, 0.5, 0.1, 0.01):
        idx = np.sort(rng.choice(C.n, max(1000, int(frac * C.n)), replace=False)); Xs = C.X[idx]
        mu = Xs.mean(0).astype(np.float64); Sx = second_moment(Xs, mu)
        for meth in ("joint_qaware", "pca_qaware", "iso_identity", "rand"):
            e = build_any(meth, Sx, C.Sq, mu, 2, C.alphas, C.deltas, np.random.default_rng(C.seed))
            m, _ = C.eval_enc(e); C.row(item_frac=frac, method=meth, **m)


@D("J06", "new items in item tiers: propensity from 80% old items; new 20% get lo / analytic / hi tier")
def j06(C):
    rng = np.random.default_rng(C.seed + 6); new = rng.random(C.n) < 0.2; old = ~new
    T = Tiers(C, levels=(1, 3)); pe_old = np.zeros(C.n); pe_old[old] = empirical_propensity(C.X[old], C.Qc[:90000])
    pa, _, _ = propensities(C.X, C.Qc); full = emp(C)
    nhi = int(0.5 * C.n)
    def bits_from(score):
        return tier_assign(score, C.n, (1, 3, nhi / C.n))
    a = pe_old.copy(); a[new] = -1                                   # new -> lowest
    b = pe_old.copy(); b[new] = np.inf                               # new -> highest
    r = pa / pa.max(); c = pe_old / max(pe_old.max(), 1e-30); c[new] = r[new] * np.median(c[old & (c > 0)]) / max(np.median(r[old & (c > 0)]), 1e-30)
    for nm, sc in (("new_lo", a), ("new_hi", np.where(np.isinf(b), 1e30, b)), ("new_analytic_matched", c), ("oracle_full_emp", full)):
        bits = bits_from(sc); C.row(policy=nm, avgbits=float(bits.mean()), **T.eval(bits))


@D("J07", "tail behaviour: worst-10% queries (CVaR) and worst decile by exact top-10 gap, per method")
def j07(C):
    Iex, Vex = C.ex; gap = Vex[:, 9] - Vex[:, 10]; hard = gap <= np.quantile(gap, 0.1)
    for m, B, k in PAIRS + (("rand", 3, 1.0), ("joint_qaware", 3, 1.0)):
        rt = per_query(C, m, B, k)[1]; srt = np.sort(rt)
        C.row(method=m, B=B, kappa=k, r10=float(rt.mean()), cvar10=float(srt[:len(srt) // 10].mean()),
              r10_hard_gap_decile=float(rt[:C.nana][hard].mean()))


@D("J08", "kappa chosen with tiny validation sets (50..1000 queries, 30 draws): regret vs the test-best kappa (labelled)")
def j08(C):
    ks = (0.75, 1.0, 1.25, 1.5, 2.0)
    for meth, B in (("pca_qaware", 2), ("joint_qaware", 2), ("rand", 2)):
        res = {k: per_query(C, meth, B, k) for k in ks}; test = {k: res[k][1].mean() for k in ks}; kbest = max(test, key=test.get)
        rng = np.random.default_rng(0)
        for m in (50, 100, 200, 500, 1000):
            reg = []
            for _ in range(30):
                sel = rng.choice(C.nv, m, replace=False); kk = max(ks, key=lambda k: (round(res[k][0][sel].mean(), 6), k == 1.0)); reg.append(test[kbest] - test[kk])
            C.row(method=meth, B=B, val_size=m, regret_mean=float(np.mean(reg)), regret_p90=float(np.quantile(reg, 0.9)),
                  kappa_test_best_LABELLED=kbest, r10_k1=float(test[1.0]))


@D("J09", "empirical propensity hyper-parameters: kp (top-kp counts) x calibration size, for item tiers")
def j09(C):
    T = Tiers(C, levels=(1, 3)); pa, _, _ = propensities(C.X, C.Qc)
    for m in (10_000, 30_000, 90_000):
        for kp in (10, 30, 100, 300):
            p = empirical_propensity(C.X, C.Qc[:m], kp) + 1e-9 * pa / pa.max()
            C.row(calib=m, kp=kp, frac_zero=float((p < 1e-6).mean()), **T.eval(tier_assign(p, C.n, (1, 3, 0.5))))


@D("J10", "ground-truth integrity: exact top-100 recomputed vs the GT file (set overlap at 10 / 100, ties)")
def j10(C):
    I, V = topk(C.Qt, C.X, 101)
    if C.data.startswith("synth"):
        C.row(skipped="GT computed in-process for synthetic data"); return
    from .data import SETS, _find
    c = SETS[C.data]
    if not c["gt"]:
        C.row(skipped="no GT file"); return
    nfile = int(np.fromfile(_find(c["slug"], c["base"]), np.int32, 1)[0])
    if nfile != C.n:
        C.row(skipped="item subset: GT file does not apply", n_file=nfile); return
    g = np.load(_find(c["slug"], c["gt"]))[:len(C.Qt)]
    r10 = recall_rows(I[:, :10], g, 10) / 10; r100 = recall_rows(I[:, :100], g, 100) / 100
    tie10 = np.abs(V[:, 9] - V[:, 10]) <= 1e-6 * np.abs(V[:, 9])
    C.row(agree10=float(r10.mean()), agree100=float(r100.mean()), frac_q_mismatch10=float((r10 < 1).mean()),
          frac_tie_at_10=float(tie10.mean()))
