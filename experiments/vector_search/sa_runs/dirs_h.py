"""Family H: strong baselines at matched bits (PQ / OPQ / anisotropic PQ / LVQ / extended-RaBitQ / IVF / SimHash), and
the selection-aware ideas transplanted onto them. Every code here is reconstructed to floats and scored with the same
exact top-k machinery, so recall differences are due to the codes only (ADC == inner product with the decoded vector)."""
import numpy as np
from .directions import D
from qvs.core import random_orthogonal
from qvs.methods import psd_sqrt
from qvs.sa import empirical_propensity, tier_assign

F32 = np.float32


class Lin:
    """y = (x - mu) @ Tf; scores <q, x> = <q, mu> + <q @ inv(Tf)^T, y>  (duck-types Encoder for Ctx.eval_enc)."""
    def __init__(self, Tf, mu):
        Tf = np.asarray(Tf, np.float64); self.Tf = Tf.astype(F32); self.Qf = np.linalg.inv(Tf).T.astype(F32)
        self.muf = np.asarray(mu, F32)

    def transform(self, Z): return (np.asarray(Z, F32) - self.muf) @ self.Tf
    def qmap(self, Q): return np.asarray(Q, F32) @ self.Qf


def chunks(n, c=131072):
    for s in range(0, n, c): yield s, min(n, s + c)


def kmeans_w(Z, k, iters=12, w=None, seed=0, aniso=0.0):
    """Weighted k-means (weights w per row). aniso > 0: ScaNN-like assignment cost ||r||^2 + aniso * <r, z/|z|>^2."""
    rng = np.random.default_rng(seed); Z = np.asarray(Z, F32)
    Cn = Z[rng.choice(len(Z), k, replace=len(Z) < k)].copy()
    for _ in range(iters):
        a = assign_pq(Z, Cn, aniso)
        ww = np.ones(len(Z)) if w is None else w
        cnt = np.bincount(a, ww, minlength=k)
        S = np.zeros((k, Z.shape[1])); np.add.at(S, a, Z * ww[:, None])
        empty = cnt <= 0; Cn = (S / np.maximum(cnt, 1e-30)[:, None]).astype(F32)
        if empty.any(): Cn[empty] = Z[rng.choice(len(Z), int(empty.sum()))]
    return Cn


def assign_pq(Z, Cn, aniso=0.0, chunk=65536):
    out = np.empty(len(Z), np.int64); c2 = (Cn ** 2).sum(1)
    for s, e in chunks(len(Z), chunk):
        z = Z[s:e]; G = z @ Cn.T; z2 = (z ** 2).sum(1, keepdims=True); cost = z2 - 2 * G + c2
        if aniso:
            par = (z2 - G) ** 2 / np.maximum(z2, 1e-30); cost = cost + aniso * par
        out[s:e] = np.argmin(cost, 1)
    return out


class PQ:
    """Product quantizer: nsub sub-spaces of ds dims, 2^nb centroids each (B bits per dim -> ds = nb / B)."""
    def __init__(self, Ytrain, B, nb=8, w=None, seed=0, aniso=0.0, iters=12):
        n, d = Ytrain.shape
        for nb_ in [nb] + [x for x in (7, 6, 5, 4, 3, 2) if x < nb]:      # largest codebook whose sub-space width divides d
            ds = nb_ / B
            if ds == int(ds) and d % int(ds) == 0: nb = nb_; break
        else:
            raise ValueError(f"no PQ layout for d={d}, B={B}")
        self.ds = int(nb / B); self.nb = nb
        self.nsub = d // self.ds; self.aniso = aniso
        self.cb = [kmeans_w(Ytrain[:, m * self.ds:(m + 1) * self.ds], 2 ** nb, iters, w, seed + m, aniso) for m in range(self.nsub)]

    def decode_all(self, Y):
        Yh = np.empty(Y.shape, F32)
        for m in range(self.nsub):
            sl = slice(m * self.ds, (m + 1) * self.ds); Yh[:, sl] = self.cb[m][assign_pq(Y[:, sl], self.cb[m], self.aniso)]
        return Yh


def ytrans(L, X):
    Y = np.empty((len(X), L.Tf.shape[1]), F32)
    for s, e in chunks(len(X)): Y[s:e] = L.transform(X[s:e])
    return Y


def sample(C, m=100_000, seed=0):
    rng = np.random.default_rng(seed); return np.sort(rng.choice(C.n, min(m, C.n), replace=False))


def pq_eval(C, L, B, w=None, aniso=0.0, name=None, **kw):
    Y = ytrans(L, C.X); idx = sample(C, seed=C.seed)
    pq = PQ(Y[idx], B, w=None if w is None else w[idx], seed=C.seed, aniso=aniso)
    Yh = pq.decode_all(Y); m, _ = C.eval_enc(L, Yh, name=name); del Y
    C.row(B=B, pq_nb=pq.nb, pq_ds=pq.ds, **kw, **m); return m, Yh


def pca_balanced(C, ds):
    """OPQ-lite initial basis: PCA eigenvectors dealt to sub-spaces so every sub-space gets ~equal variance product."""
    w, U = np.linalg.eigh(C.Sx); o = np.argsort(-w); nsub = C.d // ds
    groups = [[] for _ in range(nsub)]; logv = np.zeros(nsub)
    for i in o:
        g = min((j for j in range(nsub) if len(groups[j]) < ds), key=lambda j: logv[j]); groups[g].append(i)
        logv[g] += np.log(max(w[i], 1e-12))
    return U[:, np.concatenate(groups)]


@D("H01", "PQ (random rotation, 256 centroids / sub-space) vs scalar SA codes at matched bits")
def h01(C):
    for B in (0.5, 1, 2):
        pq_eval(C, Lin(random_orthogonal(C.d, np.random.default_rng(C.seed)), C.mu), B, method="pq_rand")
        if B in (1, 2):
            for meth in ("joint_qaware", "iso_identity"):
                m, _ = C.eval_enc(C.enc(meth, int(B))); C.row(B=B, method=meth, **m)


@D("H02", "OPQ-lite: balanced PCA basis + 4 Procrustes rotations (learned on a sample)")
def h02(C):
    for B in (1, 2):
        ds = int(round(8 / B)); R = pca_balanced(C, ds); idx = sample(C, 50_000, C.seed)
        Xs = (C.X[idx] - C.mu.astype(F32)).astype(F32)
        for it in range(5):
            Y = Xs @ R.astype(F32); pq = PQ(Y, B, seed=C.seed, iters=8); Yh = pq.decode_all(Y)
            if it == 4: break
            U, _, Vt = np.linalg.svd(Xs.T.astype(np.float64) @ Yh.astype(np.float64)); R = U @ Vt
        pq_eval(C, Lin(R, C.mu), B, method="opq_lite")
        pq_eval(C, Lin(pca_balanced(C, ds), C.mu), B, method="pq_pca_balanced")


@D("H03", "selection-aware PQ: k-means weighted by empirical propensity (selection-weighted distortion)")
def h03(C):
    p = empirical_propensity(C.X, C.Qc[:20000]); L = Lin(random_orthogonal(C.d, np.random.default_rng(C.seed)), C.mu)
    for B in (1, 2):
        pq_eval(C, L, B, method="pq_rand")
        for floor in (0.1, 1.0):
            pq_eval(C, L, B, w=p + floor, method="pq_propw", floor=floor)


@D("H04", "query-metric PQ: PQ in Sq^{1/2}-whitened coordinates (score distortion E_q<q, r>^2)")
def h04(C):
    Sh = psd_sqrt(C.Sq); R = random_orthogonal(C.d, np.random.default_rng(C.seed))
    for B in (1, 2):
        pq_eval(C, Lin(Sh @ R.T, C.mu), B, method="pq_qmetric")
        pq_eval(C, Lin(R.T, C.mu), B, method="pq_rand")


@D("H05", "ScaNN-like anisotropic PQ (parallel residual penalised, per-sub-space approximation, uncentred)")
def h05(C):
    R = random_orthogonal(C.d, np.random.default_rng(C.seed)); z = np.zeros(C.d)
    for B in (1, 2):
        for eta in (0.0, 1.0, 3.0, 9.0):
            pq_eval(C, Lin(R, z), B, aniso=eta, method="pq_aniso_uncentred", eta=eta)


def lvq(Y, B):
    lo = Y.min(1, keepdims=True); hi = Y.max(1, keepdims=True); L = 2 ** B - 1
    st = np.maximum(hi - lo, 1e-30) / L
    return (lo + np.round((Y - lo) / st) * st).astype(F32)


@D("H06", "LVQ (per-vector min/max scalar quantizer after centring) vs SA codes, + rotation")
def h06(C):
    for rot in (False, True):
        T = random_orthogonal(C.d, np.random.default_rng(C.seed)) if rot else np.eye(C.d); L = Lin(T, C.mu)
        for B in (1, 2, 3, 4):
            Yh = np.empty((C.n, C.d), F32)
            for s, e in chunks(C.n): Yh[s:e] = lvq(L.transform(C.X[s:e]), B)
            m, _ = C.eval_enc(L, Yh); C.row(method="lvq" + ("_rot" if rot else ""), B=B, **m)


def ext_rabitq(Y, B, ntry=24):
    """Extended-RaBitQ-like: per vector pick the grid scale maximising cos(y, code); store the unbiased factor."""
    nr = np.linalg.norm(Y, axis=1, keepdims=True); U = Y / np.maximum(nr, 1e-30); L = 2 ** B
    best = np.full(len(Y), -1.0); out = np.zeros_like(Y)
    mx = np.abs(U).max(1, keepdims=True)
    for t in np.linspace(0.35, 1.0, ntry):
        st = (t * mx) / (L / 2); q = np.clip(np.floor(U / st), -L / 2, L / 2 - 1); Z = (q + 0.5) * st
        cs = (Z * U).sum(1) / np.maximum(np.linalg.norm(Z, axis=1), 1e-30); bt = cs > best
        best[bt] = cs[bt]; out[bt] = Z[bt]
    f = (nr[:, 0] ** 2) / np.maximum((out * Y).sum(1), 1e-30)       # <f z, y> = ||y||^2  (unbiased in RaBitQ sense)
    return (out * f[:, None]).astype(F32), best


@D("H07", "extended-RaBitQ-like multi-bit (per-vector grid search + unbiased rescale) vs iso + fixed clip")
def h07(C):
    L = Lin(random_orthogonal(C.d, np.random.default_rng(C.seed)), C.mu)
    for B in (1, 2, 3, 4):
        Yh = np.empty((C.n, C.d), F32); cs = np.empty(C.n)
        for s, e in chunks(C.n): Yh[s:e], cs[s:e] = ext_rabitq(L.transform(C.X[s:e]), B)
        m, _ = C.eval_enc(L, Yh); C.row(method="ext_rabitq_like", B=B, mean_cos=float(cs.mean()), **m)
        if B <= 3:
            m, _ = C.eval_enc(C.enc("iso_identity", B)); C.row(method="iso_identity", B=B, **m)


def ivf(C, k=1024, seed=0):
    from .dirs_d import kmeans, assign
    idx = sample(C, min(C.n, 100 * k), seed); Cn = kmeans(C.X[idx].astype(F32), k, 10, seed)
    return Cn.astype(F32), assign(C.X, Cn)


@D("H08", "IVF residual coding: quantise x - centroid (moments of residuals) vs x itself (exhaustive scoring)")
def h08(C):
    Cn, a = ivf(C, 1024, C.seed); Rres = (C.X - Cn[a]).astype(F32)
    from qvs.core import second_moment
    Sr = second_moment(Rres, np.zeros(C.d)); z = np.zeros(C.d)
    from qvs.sa import build_any
    for meth in ("rand", "joint_qaware", "iso_identity"):
        for B in (1, 2):
            e = build_any(meth, Sr, C.Sq, z, B, C.alphas, C.deltas, np.random.default_rng(C.seed))
            Yh = e.encode(Rres)
            # exhaustive: score = <q, c_a> + <q', y_hat>
            I = C.topk_generic(lambda q, s, t: (q @ e.Qf) @ Yh[s:t].T + (q @ Cn[a[s:t]].T), C.Qall, 100)
            m = C.evaluate(I); C.row(method=meth, B=B, coding="residual", **m)
            m2, _ = C.eval_enc(C.enc(meth, B)); C.row(method=meth, B=B, coding="direct", **m2)


@D("H09", "IVF probing x item tiers: recall vs nprobe for uniform 2-bit vs propensity tiers (1/3 bits)")
def h09(C):
    from .dirs_d import Tiers, emp
    Cn, a = ivf(C, 1024, C.seed); T = Tiers(C, levels=(1, 2, 3)); p = emp(C)
    cs = C.Qall @ Cn.T; order = np.argsort(-cs, 1)
    plans = {"uniform2": np.full(C.n, 2, np.int8), "tier1/3@0.5": tier_assign(p, C.n, (1, 3, 0.5))}
    members = [np.nonzero(a == j)[0] for j in range(len(Cn))]
    for npb in (8, 32, 128):
        for nm, bits in plans.items():
            I = np.zeros((len(C.Qall), 100), np.int64)
            for qi in range(len(C.Qall)):
                cand = np.concatenate([members[j] for j in order[qi, :npb]])
                sc = np.empty(len(cand), F32)
                for b in np.unique(bits[cand]):
                    sel = bits[cand] == b; sc[sel] = T.Yh[b][cand[sel]].astype(F32) @ T.Qm[b][qi] + T.off[b][qi]
                kk = min(100, len(cand)); top = np.argpartition(-sc, kk - 1)[:kk]; top = top[np.argsort(-sc[top])]
                I[qi, :kk] = cand[top]; I[qi, kk:] = cand[top[-1]]
            C.row(nprobe=npb, plan=nm, **C.evaluate(I))


@D("H10", "sign random projections (SimHash, m = B*d bits, angle estimator x norms) vs rotated 1-bit codes")
def h10(C):
    rng = np.random.default_rng(C.seed); mu = C.mu.astype(F32)
    for B in (1, 2):
        m = int(B * C.d); P = rng.standard_normal((C.d, m)).astype(F32)
        Sx = np.empty((C.n, m), np.int8); nx = np.empty(C.n, F32)
        for s, e in chunks(C.n):
            Z = C.X[s:e] - mu; Sx[s:e] = np.sign(Z @ P).astype(np.int8); nx[s:e] = np.linalg.norm(Z, axis=1)
        def score(q, s, t):
            sq = np.sign(q @ P); agree = (sq @ Sx[s:t].astype(F32).T + m) / (2 * m)
            return np.linalg.norm(q, axis=1, keepdims=True) * nx[s:t] * np.cos(np.pi * (1 - agree)) + (q @ mu)[:, None]
        C.row(method="simhash", B=B, **C.eval_scores(score))
        if B == 1:
            mm, _ = C.eval_enc(C.enc("iso_identity", 1)); C.row(method="iso_identity", B=B, **mm)
