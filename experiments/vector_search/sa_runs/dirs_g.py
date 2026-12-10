"""Family G: generality and scaling (does the selection view hold across n, d, normalisation, tails, clusters, seeds?)."""
import numpy as np
from .directions import D, Ctx
from .data import SETS, _find, NCAL, NVAL
from qvs.core import second_moment, read_fbin, random_orthogonal
from qvs.sa import topk, propensities, empirical_propensity, tier_assign

GRID = (("rand", 2), ("pca_qaware", 2), ("joint_qaware", 2), ("iso_identity", 2), ("joint_qaware", 1), ("rand", 3))


def subctx(C, X, Qc, Qv, Qt):
    """A Ctx over new arrays (exact ground truth recomputed)."""
    S = Ctx.__new__(Ctx)
    S.data, S.seed, S.t0 = C.data, C.seed, C.t0
    S.X = np.ascontiguousarray(X, np.float32); S.Qc = np.ascontiguousarray(Qc, np.float32)
    S.Qv = np.ascontiguousarray(Qv, np.float32); S.Qt = np.ascontiguousarray(Qt, np.float32)
    S.n, S.d = S.X.shape; S.mu = S.X.mean(0).astype(np.float64); S.Sx = second_moment(S.X, S.mu); S.Sq = second_moment(S.Qc)
    S.alphas, S.deltas = C.alphas, C.deltas
    S.gt = topk(S.Qt, S.X, 100)[0]; S.gv = topk(S.Qv, S.X, 100)[0]
    S.Qall = np.ascontiguousarray(np.concatenate([S.Qv, S.Qt])); S.nv = len(S.Qv); S.nana = min(C.nana, len(S.Qt)); S._ex = None
    S.rows, S.arrs, S.tag = C.rows, C.arrs, C.tag
    return S


def grid_rows(C, S, grid=GRID, kappas=(1.0, 1.5), **kw):
    for m, B in grid:
        for k in kappas:
            if m.startswith("iso") and k != 1.0: continue
            r, _ = S.eval_enc(S.enc(m, B, k)); C.row(method=m, B=B, kappa=k, **kw, **r)


@D("G01", "database size: n = 100k, 300k, full (same queries); do method gaps and clip gains grow with n?")
def g01(C):
    rng = np.random.default_rng(0)
    for n in (100_000, 300_000, C.n):
        if n > C.n: continue
        idx = np.sort(rng.choice(C.n, n, replace=False)) if n < C.n else np.arange(C.n)
        S = subctx(C, C.X[idx], C.Qc, C.Qv, C.Qt) if n < C.n else C
        grid_rows(C, S, n_items=n)


@D("G02", "dimension: PCA-truncate data and queries to r dims (new exact problem)")
def g02(C):
    w, U = np.linalg.eigh(C.Sx); U = U[:, ::-1]
    for r in (32, 64, 128, 256, 512):
        if r >= C.d: continue
        P = U[:, :r].astype(np.float32); f = lambda A: (A - C.mu.astype(np.float32)) @ P
        S = subctx(C, f(C.X), C.Qc @ P, C.Qv @ P, C.Qt @ P); grid_rows(C, S, dims=r)


@D("G03", "normalisation: cosine problem (unit vectors) vs raw inner product")
def g03(C):
    nz = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    S = subctx(C, nz(C.X), nz(C.Qc), nz(C.Qv), nz(C.Qt)); grid_rows(C, S, problem="cosine")
    grid_rows(C, C, problem="raw_ip")


def synth_problem(C, kind, d=64, n=200_000, seed=0):
    rng = np.random.default_rng(seed); U = random_orthogonal(d, rng); lx = np.arange(1, d + 1.0) ** -1.0
    if kind == "student_t3":
        Z = rng.standard_t(3, (n, d)) / np.sqrt(3.0)
        X = (Z * np.sqrt(lx)) @ U
    elif kind == "gaussian":
        X = (rng.standard_normal((n, d)) * np.sqrt(lx)) @ U
    elif kind == "mixture50":
        cent = rng.standard_normal((50, d)) * 1.5 * np.sqrt(lx); a = rng.integers(0, 50, n)
        X = (cent[a] + 0.5 * rng.standard_normal((n, d)) * np.sqrt(lx)) @ U
    Uq = random_orthogonal(d, rng); lq = np.arange(1, d + 1.0) ** -1.5
    qm = 0.5 * rng.standard_normal(d) * np.sqrt(lq.sum() / d)
    Q = lambda m: ((rng.standard_normal((m, d)) * np.sqrt(lq)) @ Uq + qm).astype(np.float32)
    return X.astype(np.float32), Q(40000), Q(1000), Q(2000)


@D("G04", "heavy-tailed coordinates (Student-t, 3 dof) vs Gaussian: clipping and method ranking")
def g04(C):
    for kind in ("gaussian", "student_t3"):
        S = subctx(C, *synth_problem(C, kind, seed=C.seed))
        grid_rows(C, S, grid=GRID, kappas=(0.75, 1.0, 1.5, 2.0, 3.0), problem=kind)


@D("G05", "clustered data (mixture of 50 Gaussians): methods and item tiers")
def g05(C):
    S = subctx(C, *synth_problem(C, "mixture50", seed=C.seed)); grid_rows(C, S, problem="mixture50")
    from .dirs_d import Tiers
    T = Tiers(S, levels=(1, 2, 3, 4, 6)); pe = empirical_propensity(S.X, S.Qc); pa, _, _ = propensities(S.X, S.Qc)
    for pl in ((1, 3, 0.5), (1, 6, 0.2)):
        for nm, sc in (("empirical", pe + 1e-9 * pa), ("analytic", pa)):
            bits = tier_assign(sc, S.n, pl); C.row(problem="mixture50", tiers=f"{pl}", prop=nm, **T.eval(bits))
    C.row(problem="mixture50", tiers="uniform2", **T.eval(np.full(S.n, 2, np.int8)))


@D("G06", "synthetic sweep for BTQ: query/data overlap x query anisotropy, analytic vs empirical vs uniform")
def g06(C):
    from .data import synth
    from .dirs_d import Tiers
    for ov in (0.0, 0.5, 1.0):
        for aq in (0.5, 1.5):
            X, L, T_, _ = synth(f"synth:d=64,n=100000,ov={ov},aq={aq},ln=0.25,mtest=2000", C.seed)
            S = subctx(C, X, L[:NCAL], L[NCAL:NCAL + NVAL], T_)
            T = Tiers(S, levels=(1, 2, 3, 6)); pe = empirical_propensity(S.X, S.Qc[:20000]); pa, _, _ = propensities(S.X, S.Qc)
            for pl in ((1, 3, 0.5), (1, 6, 0.2)):
                for nm, sc in (("empirical", pe + 1e-9 * pa), ("analytic", pa)):
                    C.row(ov=ov, aq=aq, plan=f"{pl}", prop=nm, **T.eval(tier_assign(sc, S.n, pl)))
            C.row(ov=ov, aq=aq, plan="uniform2", **T.eval(np.full(S.n, 2, np.int8)))


@D("G07", "replication grid on the job's dataset (run on MSMARCO when published): methods x B x kappa")
def g07(C):
    grid_rows(C, C, grid=tuple((m, B) for m in ("rand", "pca_qaware", "joint_qaware", "iso_identity", "iso_geomean_ridge")
                               for B in (1, 2, 3)), kappas=(1.0, 1.25, 1.5))


@D("G08", "kappa* chosen for k = 1 / 10 / 100: does the best clip depend on k?")
def g08(C):
    for meth in ("pca_qaware", "joint_qaware", "pca_recon"):
        for B in (1, 2, 3):
            ms = {k: C.eval_enc(C.enc(meth, B, k))[0] for k in (0.75, 1.0, 1.25, 1.5, 2.0)}
            C.row(method=meth, B=B, **{f"r1_k{k}": v["r1"] for k, v in ms.items()}, **{f"r10_k{k}": v["r10"] for k, v in ms.items()},
                  **{f"r100_k{k}": v["r100"] for k, v in ms.items()})


@D("G09", "calibration queries from another file (public queries beyond the test slice) vs learn queries")
def g09(C):
    if C.data not in SETS:
        C.row(skipped="synthetic data"); return
    c = SETS[C.data]; T = np.ascontiguousarray(read_fbin(_find(c["slug"], c["test"])))
    alt = T[2000:min(len(T), 2000 + 8000)]
    for name, Qs in (("learn_8000", C.Qc[:8000]), ("other_file_8000", alt)):
        Sq = second_moment(Qs)
        from .dirs_c import joint_enc
        for B in (1, 2):
            r, _ = C.eval_enc(joint_enc(C, C.Sx, Sq, B, 1.0, C.seed)); C.row(calib=name, B=B, n_alt=len(alt), **r)


@D("G10", "seed variance: 5 rotation seeds per configuration")
def g10(C):
    for m, B in (("rand", 2), ("joint_qaware", 2), ("iso_identity", 2), ("pca_qaware", 1)):
        for k in (1.0, 1.5):
            if m.startswith("iso") and k != 1.0: continue
            rs = [C.eval_enc(C.enc(m, B, k, seed=s))[0]["r10"] for s in range(5)]
            C.row(method=m, B=B, kappa=k, r10_mean=float(np.mean(rs)), r10_sd=float(np.std(rs, ddof=1)), r10_all=",".join(f"{x:.4f}" for x in rs))
