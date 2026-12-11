"""Family V (round 3): faithful baselines at equal bits. Is the joint query-aware scalar code (joint / joint+) still ahead
once the published baselines are implemented as published and tuned on Q_val with the same freedom?

Baselines: AVQ-PQ (ScaNN score-aware loss on the FULL datapoint direction, coordinate-descent assignment, least-squares
centroid update; baselines.AVQPQ), OPQ (Ge et al., 10 Procrustes rotations; baselines.OPQ), PQ (k-means, 256 or 16
centroids), RaBitQ (1-bit sign code of the rotated normalised residual + unbiased estimator <o_bar,q>/<o_bar,o>),
extended RaBitQ (per-vector search of the grid rescaling, 64 levels), LVQ (per-vector min/max after centring), faiss SQ
(per-dimension min/max, faiss codec rounding), ITQ. Every code is reconstructed to floats and scored with the same exact
top-k machinery (ADC with a float LUT == inner product with the decoded vector), so recall differences are due to codes.

Memory accounting (every arm records): code_bits (per item), side_bits_item (32 per stored float, or the bits of a
quantised factor), bits_item = code + side, global_floats (codebooks, rotations, means, clip ranges, level tables;
counted separately as the protocol asks) and bits_total = bits_item + 32 * global_floats / n (amortised).
"Equal bytes" = equal bits_item: joint arms are re-built at the baseline's bits_item with a fractional bit allocation
(joint@eq), and joint+@eq = joint code of bits_item - 8 bits + the unbiased per-vector factor quantised to 8 bits (log
grid), i.e. exactly the same bytes per item. Every knob (T / eta, kappa, lambda, nbits, factor kind, range statistic,
centring, basis) is chosen on Q_val (r10_val); Q_test only reports (summary rows say which config Q_val chose)."""
import os, time
import numpy as np
from scipy import sparse
from .directions import D
from .data import log
from .dirs_g import subctx
from .baselines import AVQPQ, OPQ, eta_of, _nearest
from qvs.core import Encoder, allocate_bits, random_orthogonal, uq
from qvs.methods import joint_basis, psd_sqrt
from qvs.sa import topk, recall_rows, gather_scores, scaled

F32, F64 = np.float32, np.float64
TS = (0.1, 0.2, 0.3, 0.4)        # ScaNN threshold grid (spec of V01; also V10 16-centroid AVQ, V11, V12)
TS2 = (0.2, 0.3)                 # cheaper grid where AVQ-PQ (256 centroids) is a competitor, not the subject (cost)
KS = (1.0, 1.25, 1.5)            # joint clip multiplier kappa, chosen on Q_val
NTRAIN = 100_000                 # training sample of every learned codebook / rotation (V17 varies it)
FB = 8                           # bits of the quantised per-vector factor of joint+
# Cost guard for AVQ-PQ (coordinate descent over sub-spaces with a K-column cost matrix): work units per config =
# nsub * K * (23 * ntrain + 3 * n_encoded), measured 1.05e8 units/s on 2 free cores (smoke box: 2.7e7 when shared 2.5x).
# Faithful AVQ-256 on dbp (d=1536, 384 sub-spaces at B=2) is ~2 h per T, so heavy directions run on the largest
# (item subsample, training size) of LADDER that fits the budget; every arm of the direction then uses the same items
# and training size (rows carry n = items used, ntrain, and a summary='budget' row).
AVQ_RATE = 8e7
AVQ_BUDGET_H = float(os.environ.get("V_AVQ_BUDGET_H", "2.5"))
LADDER = ((None, 100_000), (None, 50_000), (300_000, 50_000), (200_000, 50_000), (100_000, 50_000), (100_000, 25_000),
          (50_000, 25_000), (50_000, 10_000))


# ============================================================== bookkeeping
def tic():
    return time.time()


def sidx(C, m, salt=0):
    m = min(int(m), C.n)
    if m >= C.n: return np.arange(C.n)
    return np.sort(np.random.default_rng(C.seed * 1000 + salt).choice(C.n, m, replace=False))


def acct(C, code_bits, item_floats=0, item_bits=0, global_floats=0):
    side = 32 * item_floats + item_bits; bi = float(code_bits + side); tot = bi + 32.0 * global_floats / C.n
    return dict(code_bits=float(code_bits), side_bits_item=float(side), bits_item=bi, bytes_item=bi / 8.0,
                global_floats=int(global_floats), bits_total=float(tot), bits_per_dim=float(tot / C.d))


def ev(C, enc, Yh, L=100):
    """Exact top-L of the decoded codes for Qall (val rows first) -> (standard metrics, I)."""
    I, _ = topk(enc.qmap(C.Qall), Yh, L, C.Qall @ enc.muf)
    return C.evaluate(I[:, :100]), I


def store(C, name, I):
    """Per-query hit counts (as C.evaluate(name=...) stores them) for later paired bootstraps."""
    C.arrs[f"{name}_rt"] = recall_rows(I[C.nv:], C.gt, 10).astype(np.int8)
    C.arrs[f"{name}_rv"] = recall_rows(I[:C.nv], C.gv, 10).astype(np.int8)


def pick(rs):
    """Q_val choice (ties -> earlier)."""
    best = None
    for r in rs:
        if best is None or r["m"]["r10_val"] > best["m"]["r10_val"] + 1e-9: best = r
    return best


def summ(C, B, family, R, **kw):
    m, a = R["m"], R["acct"]
    C.row(summary="val_choice", family=family, B=B, method=R["method"], cfg=str(R.get("cfg")), bits_item=a["bits_item"],
          bits_total=a["bits_total"], r10_val=m["r10_val"], r10=m["r10"], r100=m["r100"], r1=m["r1"],
          r10_rerank100=m["r10_rerank100"], **kw)


def boot(a, b, nb=2000, seed=0):
    """Paired bootstrap over test queries of mean(a - b): (mean, lo95, hi95)."""
    dd = np.asarray(a, F64) - np.asarray(b, F64); rng = np.random.default_rng(seed)
    bm = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(nb)])
    return float(dd.mean()), float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))


def rt_of(C, I):
    return recall_rows(I[C.nv:], C.gt, 10) / 10.0


def avq_units(nitems, dim, plan, ntrain):
    u = 0.0
    for B, nb, k, *nt in plan:
        nsub = -(-dim // int(nb / B)); t = min(nt[0] if nt else ntrain, nitems)
        u += k * nsub * (2 ** nb) * (23.0 * t + 3.0 * nitems)
    return u


def budget(C, plan):
    """plan: (B, nbits, n_configs[, fixed ntrain]) of the AVQ-PQ fits of a direction. Returns (ctx, ntrain): C itself with
    NTRAIN when it fits AVQ_BUDGET_H, else the first LADDER rung that fits (item subsample via subctx: exact GT recomputed,
    moments re-estimated; all arms of the direction use it)."""
    for m, nt in LADDER:
        m = C.n if m is None else min(m, C.n)
        h = avq_units(m, C.d, plan, nt) / AVQ_RATE / 3600
        if h <= AVQ_BUDGET_H: break
    if m < C.n:
        idx = np.sort(np.random.default_rng(C.seed + 777).choice(C.n, m, replace=False))
        log("V budget: item subsample", m, "of", C.n, "ntrain", nt, f"est {h:.2f} h")
        S = subctx(C, C.X[idx], C.Qc, C.Qv, C.Qt)
    else: S = C
    S.row(summary="budget", nitems_used=int(S.n), nitems_full=int(C.n), ntrain=int(min(nt, S.n)), est_avq_hours=round(h, 2),
          budget_hours=AVQ_BUDGET_H, subsampled=int(m < C.n))
    return S, nt


# ============================================================== coding bases (zero-padded to a multiple of the sub-space)
class Basis:
    """y = (pad(x) - c) @ A^T (A: dp x dp invertible), q' = pad(q) @ A^{-1}, so <q', y> = <q, x - c>; padded dims are 0.
    Duck-types qvs Encoder for Ctx.eval_enc / Ctx.sigma_b (transform, qmap, muf, Qf)."""

    def __init__(self, A, c, d, gf=0, kind="raw"):
        A = np.asarray(A, F64); self.d, self.dp = d, A.shape[0]
        self.Tf = A.T.astype(F32); self.Qf = np.linalg.inv(A).astype(F32)
        c = np.zeros(d) if c is None else np.asarray(c, F64)
        self.cp = np.zeros(self.dp, F32); self.cp[:d] = c; self.muf = c.astype(F32); self.gf, self.kind = gf, kind

    def pad(self, Z):
        Z = np.asarray(Z, F32)
        return Z if self.dp == self.d else np.concatenate([Z, np.zeros((len(Z), self.dp - self.d), F32)], 1)

    def transform(self, Z):
        return (self.pad(Z) - self.cp) @ self.Tf

    def qmap(self, Q):
        return self.pad(Q) @ self.Qf


def lift(M, dp):
    out = np.eye(dp); out[:M.shape[0], :M.shape[0]] = M; return out


def make_basis(C, kind, dp, centred, lam=None):
    rng = np.random.default_rng(C.seed + 17); g = dp * dp
    if kind == "raw": A, g = np.eye(dp), 0
    elif kind == "rand": A = random_orthogonal(dp, rng)
    elif kind == "joint": A = lift(joint_basis(C.Sx, C.Sq)[0], dp)
    elif kind == "joint_rot": A = random_orthogonal(dp, rng) @ lift(joint_basis(C.Sx, C.Sq)[0], dp)
    elif kind == "qmetric":                        # Sq_lam = (1-lam) Sq + lam tr(Sq)/d I, then a random rotation
        S = (1 - lam) * C.Sq + lam * np.trace(C.Sq) / C.d * np.eye(C.d)
        A = random_orthogonal(dp, rng) @ lift(psd_sqrt(S), dp)
    else: raise ValueError(kind)
    return Basis(A, C.mu if centred else None, C.d, g + (C.d if centred else 0), kind)


def ytrans(bs, X, chunk=131072):
    Y = np.empty((len(X), bs.dp), F32)
    for s in range(0, len(X), chunk): Y[s:s + chunk] = bs.transform(X[s:s + chunk])
    return Y


def nbits_default(B):
    for nb in (8, 6, 4):
        if float(nb / B).is_integer(): return nb
    raise ValueError(B)


def layout(C, B, nb):
    ds = nb / B
    if not float(ds).is_integer() or ds < 1: raise ValueError(f"no PQ layout for B={B}, nbits={nb}")
    ds = int(ds); dp = -(-C.d // ds) * ds
    return ds, dp // ds, dp


def balanced_pca(Xs, ds):
    """Ge et al. eigenvalue allocation (parametric OPQ, used as the PCA init of non-parametric OPQ): eigenvectors dealt in
    decreasing eigenvalue order to the sub-space with the smallest product of eigenvalues that still has room."""
    S = Xs.T.astype(F64) @ Xs.astype(F64) / len(Xs); w, U = np.linalg.eigh(S); o = np.argsort(-w); nsub = len(w) // ds
    groups = [[] for _ in range(nsub)]; lv = np.zeros(nsub); fl = 1e-12 * max(w.max(), 1e-30)
    for i in o:
        g = min((j for j in range(nsub) if len(groups[j]) < ds), key=lambda j: lv[j]); groups[g].append(i)
        lv[g] += np.log(max(w[i], fl))
    return U[:, np.concatenate(groups)]


# ============================================================== diagnostics
def diag_metrics(C, enc, Yh, m=20000, nq=500):
    """Reconstruction MSE (original space) and score MSE on Q_val queries, both relative; sigma_b (boundary score-error
    std, analysis queries test[:nana]; diagnostic only, never used to choose)."""
    idx = sidx(C, m, 7); Y = enc.transform(C.X[idx]); E = np.asarray(Yh[idx], F32) - Y
    Xe = (E @ enc.Qf.T)[:, :C.d]; Xc = C.X[idx] - C.mu.astype(F32)
    rel_mse = float((Xe.astype(F64) ** 2).sum(1).mean() / (Xc.astype(F64) ** 2).sum(1).mean())
    S = enc.qmap(C.Qv[:nq]) @ E.T; S0 = C.Qv[:nq] @ Xc.T
    rel_smse = float((S.astype(F64) ** 2).mean() / (S0.astype(F64) ** 2).mean())
    sb, beta, _ = C.sigma_b(enc, Yh)
    return dict(rel_mse=rel_mse, rel_score_mse=rel_smse, sigma_b=float(np.mean(sb)), sigma_b_med=float(np.median(sb)),
                beta_mean=float(np.mean(beta)))


# ============================================================== quantisers that baselines.py does not have
def kmeans(Z, k, iters, rng):
    """Lloyd k-means, same algorithm / seeding as baselines._kmeans, but sums by a sparse one-hot product (np.add.at is
    ~50x slower)."""
    Z = np.ascontiguousarray(Z, F32); n = len(Z); C = Z[rng.choice(n, k, replace=n < k)].copy()
    for _ in range(iters):
        a = _nearest(Z, C); cnt = np.bincount(a, minlength=k)
        S = np.asarray(sparse.csr_matrix((np.ones(n, F32), (a, np.arange(n))), shape=(k, n)) @ Z)
        emp = cnt == 0; C = (S / np.maximum(cnt, 1)[:, None]).astype(F32)
        if emp.any(): C[emp] = Z[rng.choice(n, int(emp.sum()))]
    return C


class PQ:
    """Plain product quantiser (k-means, faiss-like 25 iterations), uniform sub-space width."""

    def __init__(self, nsub, nbits=8, iters=25, seed=0):
        self.nsub, self.K, self.iters, self.rng = nsub, 2 ** nbits, iters, np.random.default_rng(seed)

    def fit(self, Y):
        d = Y.shape[1]; self.ds = d // self.nsub; self.sl = [slice(m * self.ds, (m + 1) * self.ds) for m in range(self.nsub)]
        self.cb = [kmeans(Y[:, sl], self.K, self.iters, self.rng) for sl in self.sl]; return self

    def encode(self, Y):
        return np.stack([_nearest(np.ascontiguousarray(Y[:, sl]), self.cb[m]) for m, sl in enumerate(self.sl)], 1)

    def decode(self, A):
        return np.concatenate([self.cb[m][A[:, m]] for m in range(self.nsub)], 1).astype(F32)


class AnisoSQ:
    """Per-coordinate scalar codebooks (2^b_i levels, b_i = the joint allocation) under the ScaNN loss
    |r|^2 + (eta-1) <r, u>^2, u = y/|y| in the coding basis: AVQ with 1-dim sub-spaces and per-coordinate codebook sizes.
    Coordinate-descent assignment, exact weighted least-squares level update. eta = 1: Lloyd-Max (MSE) levels.
    Initial levels: the uniform midrise levels of the encoder (clip range scale_i). 0-bit coordinates stay 0."""

    def __init__(self, bits, scale, eta, iters=6, cd=2):
        self.bits = np.asarray(bits); self.w = float(eta) - 1.0; self.iters, self.cd = iters, cd
        self.act = [int(i) for i in np.nonzero(self.bits > 0)[0]]; self.inact = np.nonzero(self.bits == 0)[0]
        self.lv = {}
        for i in self.act:
            L = 1 << int(min(self.bits[i], 8)); st = 2.0 * float(scale[i]) / L
            self.lv[i] = (np.arange(L) - L // 2 + 0.5) * st

    def nlevels(self):
        return int(sum(len(v) for v in self.lv.values()))

    @staticmethod
    def _unit(Y):
        return (Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-30)).astype(F32)

    def _init(self, Y):
        A = np.zeros(Y.shape, np.uint8)
        for i in self.act:
            L = self.lv[i]; A[:, i] = np.searchsorted((L[1:] + L[:-1]) / 2, Y[:, i])
        return A

    def _par(self, Y, U, A):
        s = (Y[:, self.inact].astype(F64) * U[:, self.inact]).sum(1) if len(self.inact) else np.zeros(len(Y))
        for i in self.act: s += (Y[:, i] - self.lv[i][A[:, i]]) * U[:, i]
        return s

    def _assign(self, Y, U, A, chunk=65536):
        w = self.w
        for a in range(0, len(Y), chunk):
            y, u, Ac = Y[a:a + chunk], U[a:a + chunk], A[a:a + chunk]
            s = self._par(y, u, Ac)
            for _ in range(self.cd):
                for i in self.act:
                    L = self.lv[i]; yi = y[:, i].astype(F64); ui = u[:, i].astype(F64)
                    sm = s - (yi - L[Ac[:, i]]) * ui; t = sm + yi * ui
                    cost = (yi[:, None] - L[None]) ** 2
                    if w != 0.0: cost = cost + w * (t[:, None] - ui[:, None] * L[None]) ** 2
                    k = cost.argmin(1); Ac[:, i] = k; s = sm + (yi - L[k]) * ui
        return A

    def fit(self, Y):
        Y = np.asarray(Y, F32); U = self._unit(Y); A = self._init(Y); w = self.w
        for _ in range(self.iters):
            A = self._assign(Y, U, A); s = self._par(Y, U, A)
            for i in self.act:
                L = self.lv[i]; K = len(L); yi = Y[:, i].astype(F64); ui = U[:, i].astype(F64); a = A[:, i].astype(np.int64)
                t = s - (yi - L[a]) * ui + yi * ui
                num = np.bincount(a, yi + w * t * ui, K); den = np.bincount(a, 1.0 + w * ui * ui, K)
                ok = np.bincount(a, minlength=K) > 0
                newL = L.copy(); newL[ok] = num[ok] / den[ok]
                s = s + (L[a] - newL[a]) * ui
                o = np.argsort(newL, kind="stable"); inv = np.argsort(o); self.lv[i] = newL[o]; A[:, i] = inv[a]
        return self

    def encode(self, Y, chunk=262144):
        out = np.empty(Y.shape, np.uint8)
        for s in range(0, len(Y), chunk):
            y = np.asarray(Y[s:s + chunk], F32); out[s:s + chunk] = self._assign(y, self._unit(y), self._init(y))
        return out

    def decode(self, A):
        Yh = np.zeros(A.shape, F32)
        for i in self.act: Yh[:, i] = self.lv[i][A[:, i]]
        return Yh


def rabitq_decode(Y, B, alpha=None, ngrid=64):
    """Rows of Y = rotated centred vectors. B = 1: RaBitQ sign code. B >= 2, alpha None: extended RaBitQ (per vector, the
    clip scale of the 2^B-level midrise grid maximising cos(code, y), searched over ngrid geometric values from heavy
    clipping to no clipping). alpha given: one global clip alpha (in coordinate-std units; = iso code). The stored scalar
    makes the estimator unbiased (RaBitQ): y_hat = v |y|^2 / <v, y>. Returns (y_hat, cos(v, y))."""
    Y = np.asarray(Y, F32); n, d = Y.shape; nr = np.linalg.norm(Y, axis=1, keepdims=True)
    Z = Y / np.maximum(nr, 1e-30) * np.float32(np.sqrt(d)); L = 2 ** B

    def code(c):
        st = 2.0 * c / L; return np.clip(np.floor(Z / st), -(L // 2), L // 2 - 1) + 0.5

    def cosv(V):
        return (V * Z).sum(1) / np.maximum(np.linalg.norm(V, axis=1) * np.sqrt(d), 1e-30)
    if B == 1:
        V = np.where(Z >= 0, 0.5, -0.5).astype(F32)
    elif alpha is not None:
        V = code(np.float32(alpha)).astype(F32)
    else:
        amax = np.abs(Z).max(1, keepdims=True); lo = np.log(0.5); hi = np.log(np.maximum(1.05 * amax, 0.6))
        best = np.full(n, -np.inf); V = np.zeros_like(Z)
        for j in range(ngrid):
            Vj = code(np.exp(lo + (hi - lo) * j / (ngrid - 1)).astype(F32)); cs = cosv(Vj); u = cs > best
            best[u] = cs[u]; V[u] = Vj[u]
    cs = cosv(V); ip = (V * Y).sum(1); f = (nr[:, 0] ** 2) / np.maximum(ip, 1e-30)
    return (V * f[:, None]).astype(F32), cs


def lvq_decode(Y, B):
    lo = Y.min(1, keepdims=True); hi = Y.max(1, keepdims=True); L = 2 ** B - 1
    st = np.maximum(hi - lo, 1e-30) / L
    return (lo + np.round((Y - lo) / st) * st).astype(F32)


# ============================================================== per-vector factors (one scalar per item)
def enc_stats(e, X, Yh, chunk=131072):
    n = len(X); ip, n2, y2 = np.empty(n), np.empty(n), np.empty(n)
    for s in range(0, n, chunk):
        Y = e.transform(X[s:s + chunk]); Z = np.asarray(Yh[s:s + chunk], F32)
        ip[s:s + chunk] = (Y * Z).sum(1); n2[s:s + chunk] = (Z * Z).sum(1); y2[s:s + chunk] = (Y * Y).sum(1)
    return ip, n2, y2


def factor(st, kind, eta=1.0):
    """f minimising a per-item loss of y - f*y_hat: ls = |r|^2; unbiased = <f y_hat, y> = |y|^2 (RaBitQ);
    aniso = |r|^2 + (eta-1)<r, u>^2 (u = y/|y|): f = ip (1+w) / (n2 + w ip^2/y2), w = eta-1 (eta=1: ls, eta->inf: unbiased)."""
    ip, n2, y2 = st
    if kind == "unbiased": return y2 / np.maximum(ip, 1e-3 * y2 + 1e-30)
    if kind == "ls": return ip / np.maximum(n2, 1e-30)
    if kind == "aniso":
        w = float(eta) - 1.0; return ip * (1 + w) / np.maximum(n2 + w * ip ** 2 / np.maximum(y2, 1e-30), 1e-30)
    raise ValueError(kind)


def qfactor(f, fb):
    """fb = 0: float32 factor; fb > 0: log-uniform grid of 2^fb levels between the 0.1 / 99.9 % quantiles (2 global floats)."""
    if not fb: return f
    lf = np.log(np.maximum(f, 1e-6)); lo, hi = np.quantile(lf, [0.001, 0.999]); L = 2 ** fb
    q = np.clip(np.round((lf - lo) / max(hi - lo, 1e-12) * (L - 1)), 0, L - 1); return np.exp(lo + q / (L - 1) * (hi - lo))


# ============================================================== runners (each records one row per config it evaluates)
def fit_codes(C, Y, q, ntrain, salt=1):
    idx = sidx(C, ntrain, salt); t = tic(); q.fit(Y[idx]); A = q.encode(Y); Yh = q.decode(A); return A, Yh, tic() - t, len(idx)


def run_pq(C, B, nb=None, kind="rand", centred=True, ntrain=NTRAIN, keep=False, method=None, name=None, diag=False,
           lam=None, **kw):
    nb = nb or nbits_default(B); ds, nsub, dp = layout(C, B, nb); bs = make_basis(C, kind, dp, centred, lam)
    Y = ytrans(bs, C.X); q = PQ(nsub, nb, seed=C.seed); A, Yh, secs, nt = fit_codes(C, Y, q, ntrain); del Y
    m, I = ev(C, bs, Yh); ac = acct(C, nsub * nb, global_floats=bs.gf + (2 ** nb) * dp)
    meth = method or f"pq{2 ** nb}_{kind}" + ("" if centred else "_uncentred")
    ex = diag_metrics(C, bs, Yh) if diag else {}
    C.row(method=meth, B=B, nbits=nb, ds=ds, nsub=nsub, ntrain=nt, centred=int(centred), basis=kind, lam=lam, secs=round(secs, 1),  # review fix: lam was missing from V05 rows
          **kw, **ex, **ac, **m)
    if name: store(C, name, I)
    R = dict(method=meth, B=B, m=m, acct=ac, cfg=dict(nbits=nb, basis=kind, centred=centred, lam=lam), I=I)
    if keep: R.update(bs=bs, Yh=Yh, A=A, cb=q.cb)
    return R


def run_avq(C, B, Ts, nb=None, kind="raw", centred=False, ntrain=NTRAIN, keep=False, method=None, name=None, diag=False, **kw):
    """One AVQ-PQ per T (eta = eta_of(T, d); T = None: eta = 1, i.e. the plain reconstruction loss with the same code path).
    Returns (all results, Q_val-best among T != None) ; keep: arrays of the best only."""
    nb = nb or nbits_default(B); ds, nsub, dp = layout(C, B, nb); bs = make_basis(C, kind, dp, centred)
    Y = ytrans(bs, C.X); meth = method or f"avq{2 ** nb}_{kind}" + ("_centred" if centred else "")
    out, best = [], None
    for T in Ts:
        eta = 1.0 if T is None else float(eta_of(T, C.d))
        q = AVQPQ(nsub, nb, eta, seed=C.seed); A, Yh, secs, nt = fit_codes(C, Y, q, ntrain)
        m, I = ev(C, bs, Yh); ac = acct(C, nsub * nb, global_floats=bs.gf + (2 ** nb) * dp)
        ex = diag_metrics(C, bs, Yh) if diag else {}
        C.row(method=meth, B=B, T=T, eta=eta, nbits=nb, ds=ds, nsub=nsub, ntrain=nt, centred=int(centred), basis=kind,
              secs=round(secs, 1), **kw, **ex, **ac, **m)
        R = dict(method=meth, B=B, m=m, acct=ac, cfg=dict(T=T, eta=eta, nbits=nb, basis=kind, centred=centred), I=I)
        out.append(R)
        if T is not None and (best is None or m["r10_val"] > best["m"]["r10_val"] + 1e-9):
            if best is not None:
                for k in ("bs", "Yh", "A", "cb"): best.pop(k, None)
            best = R
            if keep: R.update(bs=bs, Yh=Yh, A=A, cb=q.cb)
        del A, Yh, q
    best = best or out[0]
    if name: store(C, name, best["I"])
    return out, best


def run_opq(C, B, init="random", outer=10, nb=None, ntrain=NTRAIN, keep=False, method=None, name=None, diag=False, **kw):
    nb = nb or nbits_default(B); ds, nsub, dp = layout(C, B, nb)
    base = Basis(np.eye(dp), C.mu, C.d); idx = sidx(C, ntrain, 2); Xs = base.transform(C.X[idx]); t = tic()
    R0 = balanced_pca(Xs, ds) if init == "pca" else None
    o = OPQ(nsub, nb, outer=outer, init=init, seed=C.seed).fit(Xs, R0); del Xs
    bs = Basis(o.R.astype(F64).T, C.mu, C.d, dp * dp + C.d, "opq")
    Y = ytrans(bs, C.X); A = o.encode_rot(Y); del Y; Yh = o.decode(A); secs = tic() - t
    m, I = ev(C, bs, Yh); ac = acct(C, nsub * nb, global_floats=bs.gf + (2 ** nb) * dp)
    meth = method or f"opq{2 ** nb}_{init}"; ex = diag_metrics(C, bs, Yh) if diag else {}
    C.row(method=meth, B=B, nbits=nb, ds=ds, nsub=nsub, ntrain=len(idx), outer=outer, init=init, secs=round(secs, 1),
          **kw, **ex, **ac, **m)
    if name: store(C, name, I)
    R = dict(method=meth, B=B, m=m, acct=ac, cfg=dict(nbits=nb, init=init, outer=outer), I=I)
    if keep: R.update(bs=bs, Yh=Yh, A=A, cb=o.cb)
    return R


def run_rabitq(C, B, mode="ext", keep=False, name=None, diag=False, **kw):
    """mode ext: RaBitQ (B = 1) / extended RaBitQ (B >= 2); mode iso: same rotation + unbiased factor but one global
    Gaussian clip alpha_B (= iso_identity + item_unbiased). One stored float per item (the estimator needs the product
    |o_r - c| / <o_bar, o>; the paper stores both factors, i.e. one float more, for its error bound)."""
    bs = Basis(random_orthogonal(C.d, np.random.default_rng(C.seed + 31)), C.mu, C.d, C.d * C.d + C.d, "rand")
    al = None if mode == "ext" else float(C.alphas[min(int(B), 8)])
    Yh = np.empty((C.n, C.d), F32); cs = np.empty(C.n); ch = int(max(2048, min(65536, 2e7 // C.d))); t = tic()
    for s in range(0, C.n, ch): Yh[s:s + ch], cs[s:s + ch] = rabitq_decode(bs.transform(C.X[s:s + ch]), B, al)
    secs = tic() - t; m, I = ev(C, bs, Yh); ac = acct(C, B * C.d, item_floats=1, global_floats=bs.gf)
    meth = ("rabitq" if B == 1 else "ext_rabitq") if mode == "ext" else "iso_fixedclip+unbiased32"
    ex = diag_metrics(C, bs, Yh) if diag else {}
    C.row(method=meth, B=B, mean_cos=float(cs.mean()), secs=round(secs, 1), item_floats_paper=2, **kw, **ex, **ac, **m)
    if name: store(C, name, I)
    R = dict(method=meth, B=B, m=m, acct=ac, cfg=dict(mode=mode), I=I)
    if keep: R.update(bs=bs, Yh=Yh)
    return R


def run_lvq(C, B, rot=False, keep=False, name=None, **kw):
    """LVQ (Aguerrebere et al. 2023): centre by the data mean, per-vector [min, max] uniform grid with round-to-nearest,
    two stored floats per item (lower bound, step); paper mode has no rotation (rot=True is an extra variant)."""
    A = random_orthogonal(C.d, np.random.default_rng(C.seed + 41)) if rot else np.eye(C.d)
    bs = Basis(A, C.mu, C.d, C.d + (C.d * C.d if rot else 0), "rand" if rot else "raw")
    Yh = np.empty((C.n, C.d), F32)
    for s in range(0, C.n, 131072): Yh[s:s + 131072] = lvq_decode(bs.transform(C.X[s:s + 131072]), B)
    m, I = ev(C, bs, Yh); ac = acct(C, B * C.d, item_floats=2, global_floats=bs.gf); meth = "lvq" + ("_rot" if rot else "")
    C.row(method=meth, B=B, **kw, **ac, **m)
    if name: store(C, name, I)
    R = dict(method=meth, B=B, m=m, acct=ac, cfg=dict(rot=rot), I=I)
    if keep: R.update(bs=bs, Yh=Yh)
    return R


def run_sq(C, B, rs="minmax", keep=False, name=None, **kw):
    """faiss ScalarQuantizer (non-uniform = per-dimension range, no centring, no rotation): x01 = clip((x-vmin)/vdiff, 0, 1),
    code = int(x01 * (2^B-1)), decode vmin + (code + 0.5)/(2^B-1) * vdiff (faiss Codec4bit / Codec8bit). Range statistic:
    RS_minmax over the data, or RS_quantiles 'q<p>' (p and 1-p quantiles of a 100k sample)."""
    if rs == "minmax":
        vmin = np.min(C.X, 0).astype(F64); vmax = np.max(C.X, 0).astype(F64)
    else:
        p = float(rs[1:]); Xs = C.X[sidx(C, NTRAIN, 6)]; vmin, vmax = np.quantile(Xs, [p, 1 - p], axis=0)
    vdiff = np.maximum(vmax - vmin, 1e-30).astype(F32); vmin = vmin.astype(F32); L = 2 ** B - 1
    bs = Basis(np.eye(C.d), None, C.d, 2 * C.d, "raw"); Yh = np.empty((C.n, C.d), F32)
    for s in range(0, C.n, 131072):
        z = np.clip((C.X[s:s + 131072] - vmin) / vdiff, 0, 1); code = np.floor(z * L)
        Yh[s:s + 131072] = vmin + (code + 0.5) / L * vdiff
    m, I = ev(C, bs, Yh); ac = acct(C, B * C.d, global_floats=bs.gf); meth = f"sq_faiss_{rs}"
    C.row(method=meth, B=B, **kw, **ac, **m)
    if name: store(C, name, I)
    R = dict(method=meth, B=B, m=m, acct=ac, cfg=dict(rs=rs), I=I)
    if keep: R.update(bs=bs, Yh=Yh)
    return R


def best_enc(C, mk, fac=None, fb=0, eta=1.0, ks=KS):
    """kappa chosen on Q_val (with the per-vector factor applied, if any). mk(kappa) -> encoder."""
    best = None
    for k in ks:
        e = mk(k); Yh = e.encode(C.X)
        if fac:
            f = qfactor(factor(enc_stats(e, C.X, Yh), fac, eta), fb); Yh *= f[:, None].astype(F32)
        m, I = ev(C, e, Yh)
        if best is None or m["r10_val"] > best["m"]["r10_val"] + 1e-9: best = dict(kappa=k, e=e, m=m, I=I, Yh=Yh)
        del Yh
    return best


def joint_arm(C, code_bits, B, fac=None, fb=FB, meth="joint_qaware", label=None, keep=False, name=None, eta=1.0,
              diag=False, **kw):
    """Joint (or iso) code with exactly code_bits bits per item (fractional allocation; capped at 8 bits / dim), kappa on
    Q_val, optional per-vector factor (fb = 0: float32, else fb-bit log grid)."""
    code = int(min(round(code_bits), 8 * C.d)); Bc = code / C.d; t = tic()
    iso = meth.startswith("iso")
    if iso:
        if not float(Bc).is_integer(): raise ValueError("iso needs integer bits")
        Bc = int(Bc)
    # review fix (Q20 / A1): iso used kappa = 1 only while the joint arm it is compared with (V08, V09, V12, V14) chose
    # kappa on Q_val; both now get the same candidate set KS.
    ks = KS
    R = best_enc(C, lambda k: C.enc(meth, Bc, k), fac, fb, eta, ks)
    code = int(np.asarray(R["e"].bits).sum())        # review fix: account the bits actually allocated (cap at 8 / dim)
    fbits = 0 if not fac else (fb if fb else 32)
    # review fix (memory accounting): the isotropic encoder decodes Z * ||y|| -> one stored float32 norm per item that
    # was not counted. A float32 factor folds into that float (one scalar per item); a quantised factor is stored extra.
    ibits = (32 + (fb if fac and fb else 0)) if iso else fbits
    gf = C.d * C.d + 2 * C.d + (2 if fac and fb else 0)
    ac = acct(C, code, item_bits=ibits, global_floats=gf)
    lab = label or (("joint" if meth == "joint_qaware" else meth) + ("" if not fac else f"+{fac}{fbits}"))
    ex = diag_metrics(C, R["e"], R["Yh"]) if diag else {}
    C.row(method=lab, B=B, code_B=round(Bc, 4), kappa=R["kappa"], factor=fac or "none", factor_bits=fbits, norm_bits=32 if iso else 0,
          secs=round(tic() - t, 1), **kw, **ex, **ac, **R["m"])
    if name: store(C, name, R["I"])
    out = dict(method=lab, B=B, m=R["m"], acct=ac, cfg=dict(kappa=R["kappa"], fac=fac, fbits=fbits, code_B=Bc), I=R["I"])
    if keep: out.update(e=R["e"], Yh=R["Yh"])
    return out


def matched(C, bits_item, B, plus=True, **kw):
    """Joint arms at exactly the baseline's bytes per item: joint@eq (code only) and joint+@eq (code bits_item - 8 + 8-bit
    unbiased factor)."""
    a = joint_arm(C, bits_item, B, label="joint@eq", matched_bits=bits_item, **kw)
    b = joint_arm(C, bits_item - FB, B, fac="unbiased", fb=FB, label="joint+@eq", matched_bits=bits_item, **kw) if plus else None
    return a, b


# ============================================================== query-side precision (V16) and rerank depth (V15)
def qquant(Qm, bq):
    lo = Qm.min(1, keepdims=True); hi = Qm.max(1, keepdims=True); st = np.maximum(hi - lo, 1e-30) / (2 ** bq - 1)
    return (lo + np.round((Qm - lo) / st) * st).astype(F32)


def lut_rescore(C, bs, A, cb, Ic, bq, qchunk=64):
    """faiss fast-scan / ScaNN-style LUT quantisation: LUT[m, k] = <q'_m, c_mk>, per-sub-space bias min_k, one scale per
    query (bq bits over the largest sub-space span), round to nearest; candidates Ic (float-LUT top-L) re-ranked by the
    quantised sums. Approximation: items outside the float top-L are not re-scored (labelled in the rows)."""
    Qm = bs.qmap(C.Qall); nsub = len(cb); ds = cb[0].shape[1]; out = np.empty((len(Qm), 100), np.int64)
    for s in range(0, len(Qm), qchunk):
        q = Qm[s:s + qchunk]; LUT = np.stack([q[:, m * ds:(m + 1) * ds] @ cb[m].T for m in range(nsub)], 1)
        b = LUT.min(2, keepdims=True); span = (LUT - b).max(2).max(1)
        a = (2 ** bq - 1) / np.maximum(span, 1e-30); LQ = np.floor((LUT - b) * a[:, None, None] + 0.5).astype(F32)
        ic = Ic[s:s + qchunk]; sc = np.zeros(ic.shape, F32); rows = np.arange(len(q))[:, None]
        for m in range(nsub): sc += LQ[rows, m, A[ic, m]]
        o = np.argsort(-sc, 1, kind="stable")[:, :100]; out[s:s + qchunk] = np.take_along_axis(ic, o, 1)
    return out


def vec_rescore(C, enc, Yh, Ic, bq):
    Qh = qquant(enc.qmap(C.Qall), bq); S = gather_scores(Qh, Yh, Ic)
    return np.take_along_axis(Ic, np.argsort(-S, 1, kind="stable")[:, :100], 1)


def gtpos(I, G, chunk=256):
    """Position of each true top-k item (columns of G) in the candidate list I (len(I[0]) if absent)."""
    out = np.empty(G.shape, np.int64); L = I.shape[1]
    for s in range(0, len(I), chunk):
        eq = I[s:s + chunk, :, None] == G[s:s + chunk, None, :]
        out[s:s + chunk] = np.where(eq.any(1), eq.argmax(1), L)
    return out


def depth_for(pos, Lmax, tgt):
    """Smallest L with mean_q |true top-k in the first L| / k >= tgt (pos from gtpos, Lmax = absent); -1 if the list of
    length Lmax does not reach tgt."""
    v = np.sort(pos.ravel()); need = max(1, int(np.ceil(tgt * v.size - 1e-9)))
    return int(v[need - 1]) + 1 if v[need - 1] < Lmax else -1


# ============================================================== V01-V03: AVQ-PQ
@D("V01", "faithful AVQ-PQ (ScaNN loss, CD assignment, LS centroids), uncentred raw coords, T in {.1,.2,.3,.4} on Q_val, B = 1, 2, 256 centroids")
def v01(C):
    C, nt = budget(C, [(1, 8, 5), (2, 8, 5)])
    for B in (1, 2):
        out, best = run_avq(C, B, (None,) + TS, kind="raw", centred=False, ntrain=nt)
        summ(C, B, "avq256_raw", best)
        matched(C, best["acct"]["bits_item"], B)


@D("V02", "AVQ-PQ uncentred (MIPS form) vs centred + <q, mu> added back, raw coords, T in {.2,.3} on Q_val, B = 1, 2")
def v02(C):
    C, nt = budget(C, [(1, 8, 4), (2, 8, 4)])
    for B in (1, 2):
        bests = []
        for centred in (False, True):
            out, best = run_avq(C, B, TS2, kind="raw", centred=centred, ntrain=nt); summ(C, B, f"avq_centred{int(centred)}", best)
            bests.append(best)
        summ(C, B, "avq_centring_val_choice", pick(bests))
        matched(C, bests[0]["acct"]["bits_item"], B)


@D("V03", "AVQ-PQ in the joint basis (query-whitened coords + random rotation) vs random rotation (both centred), T on Q_val; does query-awareness add to score-awareness?")
def v03(C):
    C, nt = budget(C, [(1, 8, 4), (2, 8, 4)])
    for B in (1, 2):
        bests = []
        for kind in ("rand", "joint_rot"):
            run_pq(C, B, kind=kind, centred=True, ntrain=nt)         # plain-loss reference in the same basis (cheap)
            out, best = run_avq(C, B, TS2, kind=kind, centred=True, ntrain=nt); summ(C, B, f"avq_{kind}", best); bests.append(best)
        summ(C, B, "avq_basis_val_choice", pick(bests))
        matched(C, bests[0]["acct"]["bits_item"], B)


# ============================================================== V04-V05: OPQ / query-metric PQ
def opq_lite_r1(C, B):
    """Round-1 H02 as it was: balanced-PCA start, 5 PQ fits / 4 Procrustes rotations on 50k, H's PQ (12 k-means iters)."""
    from .dirs_h import pca_balanced, Lin, PQ as HPQ
    ds = int(round(8 / B)); R = pca_balanced(C, ds); idx = sidx(C, 50_000, 3); Xs = (C.X[idx] - C.mu.astype(F32)).astype(F32)
    t = tic()
    for it in range(5):
        Y = Xs @ R.astype(F32); pq = HPQ(Y, B, seed=C.seed, iters=8); Yh = pq.decode_all(Y)
        if it == 4: break
        U, _, Vt = np.linalg.svd(Xs.T.astype(F64) @ Yh.astype(F64)); R = U @ Vt
    L = Lin(R, C.mu); Y = np.empty((C.n, C.d), F32)
    for s in range(0, C.n, 131072): Y[s:s + 131072] = L.transform(C.X[s:s + 131072])
    pq = HPQ(Y[sidx(C, NTRAIN, 4)], B, seed=C.seed); Yh = pq.decode_all(Y); del Y; secs = tic() - t
    m, I = ev(C, L, Yh); ac = acct(C, C.d // pq.ds * pq.nb, global_floats=C.d * C.d + C.d + (2 ** pq.nb) * C.d)
    C.row(method="opq_lite_r1", B=B, nbits=pq.nb, ds=pq.ds, secs=round(secs, 1), **diag_metrics(C, L, Yh), **ac, **m)


@D("V04", "full OPQ (10 rotations, random / balanced-PCA init) vs round-1 OPQ-lite vs PQ (random rotation); MSE and sigma_b: does OPQ cut MSE but raise sigma_b?")
def v04(C):
    for B in (1, 2):
        run_pq(C, B, kind="rand", centred=True, diag=True)
        run_pq(C, B, kind="raw", centred=True, diag=True)
        for init in ("random", "pca"): run_opq(C, B, init=init, diag=True)
        try: opq_lite_r1(C, B)
        except Exception as ex: C.row(method="opq_lite_r1", B=B, skipped=str(ex)[:120])
        joint_arm(C, B * C.d, B, diag=True)
        joint_arm(C, B * C.d - FB, B, fac="unbiased", fb=FB, label="joint+@eq", diag=True)


@D("V05", "PQ in the regularised query metric Sq_lam = (1-lam)Sq + lam tr(Sq)/d I, lam in {.03,.1,.3,1} on Q_val (lam = 0 = round-1 H04, reference)")
def v05(C):
    for B in (1, 2):
        rs = [run_pq(C, B, kind="qmetric", centred=True, lam=lam, method="pq256_qmetric") for lam in (0.0, 0.03, 0.1, 0.3, 1.0)]
        summ(C, B, "pq_qmetric_lam>0", pick(rs[1:]))
        matched(C, rs[1]["acct"]["bits_item"], B)


# ============================================================== V06-V09: RaBitQ family, LVQ, faiss SQ
@D("V06", "RaBitQ 1 bit as published (sign of rotated normalised residual + unbiased estimator) vs joint 1 bit, joint + factor, joint at equal bytes")
def v06(C):
    r = run_rabitq(C, 1)
    # At B = 1 the fixed-clip grid has 2 levels, i.e. the sign code: this row equals the RaBitQ row BY CONSTRUCTION
    # (review: the identical rows in the Kaggle smoke are this check passing, not a bug). Labelled so it is not read as
    # an independent arm.
    run_rabitq(C, 1, mode="iso", sanity_check="equals_rabitq_by_construction_B1")
    joint_arm(C, C.d, 1)
    joint_arm(C, C.d, 1, fac="unbiased", fb=0)
    joint_arm(C, C.d, 1, fac="unbiased", fb=FB)
    matched(C, r["acct"]["bits_item"], 1)


@D("V07", "extended RaBitQ (per-vector optimal grid rescaling, 64-level search) at B = 2, 3, 4 vs iso fixed clip + factor and joint (+ factor, + equal bytes)")
def v07(C):
    for B in (2, 3, 4):
        r = run_rabitq(C, B)
        run_rabitq(C, B, mode="iso")
        joint_arm(C, B * C.d, B)
        joint_arm(C, B * C.d, B, fac="unbiased", fb=0)
        matched(C, r["acct"]["bits_item"], B)


@D("V08", "LVQ paper mode (4 / 8 bits, per-vector min/max after centring, 2 floats) vs iso / joint at 4 / 8 bits and joint at equal bytes")
def v08(C):
    for B in (4, 8):
        r = run_lvq(C, B)
        run_lvq(C, B, rot=True)
        joint_arm(C, B * C.d, B, meth="iso_identity")
        joint_arm(C, B * C.d, B)
        matched(C, r["acct"]["bits_item"], B)


@D("V09", "faiss SQ (per-dimension min/max, faiss codec rounding) 4 / 8 bits, range statistic on Q_val, vs joint / iso at the same bits")
def v09(C):
    for B in (4, 8):
        rs = [run_sq(C, B, s) for s in ("minmax", "q0.001", "q0.01")]
        summ(C, B, "sq_faiss", pick(rs))
        joint_arm(C, B * C.d, B, meth="iso_identity")
        matched(C, rs[0]["acct"]["bits_item"], B)


# ============================================================== V10: fast-scan PQ
def lut_rows(C, R, bqs=(8,), depth=1000):
    """Quantised-LUT variants of a kept PQ-type result (rescoring within the float top-depth)."""
    bs, Yh = R["bs"], R["Yh"]; Lc = min(depth, C.n)
    Ic, _ = topk(bs.qmap(C.Qall), Yh, Lc, C.Qall @ bs.muf)
    for bq in bqs:
        C.row(method=R["method"], B=R["B"], cfg=str(R["cfg"]), lut=f"u{bq}_rescore{Lc}", **R["acct"],
              **C.evaluate(lut_rescore(C, bs, R["A"], R["cb"], Ic, bq)))
    return Ic


@D("V10", "PQ fast-scan (16 centroids: B=1 <-> 4 dims, B=2 <-> 2 dims; faiss raw / random rotation; ScaNN AVQ-16, T on Q_val), float and 8-bit LUT, vs joint")
def v10(C):
    C, nt = budget(C, [(1, 4, 4), (2, 4, 4)])
    for B in (1, 2):
        r = run_pq(C, B, nb=4, kind="raw", centred=False, keep=True, method="pq16_raw", ntrain=nt); lut_rows(C, r); del r
        r = run_pq(C, B, nb=4, kind="rand", centred=True, keep=True, method="pq16_rand", ntrain=nt); lut_rows(C, r); del r
        out, best = run_avq(C, B, TS, nb=4, kind="raw", centred=False, keep=True, method="avq16_raw", ntrain=nt)
        summ(C, B, "avq16_raw", best); lut_rows(C, best); bits = best["acct"]["bits_item"]; del best, out
        matched(C, bits, B)


# ============================================================== V11-V13: anisotropic losses on scalar codes and factors
@D("V11", "anisotropic scalar quantisation: per-coordinate joint levels learned with the ScaNN loss (T on Q_val) vs Gaussian uniform levels vs Lloyd-Max (MSE) levels")
def v11(C):
    for B in (1, 2):
        J = joint_arm(C, B * C.d, B, keep=True); e = J["e"]
        Y = np.empty((C.n, C.d), F32)
        for s in range(0, C.n, 131072): Y[s:s + 131072] = e.transform(C.X[s:s + 131072])
        idx = sidx(C, NTRAIN, 5); rs = []
        for T in (None,) + TS:
            eta = 1.0 if T is None else float(eta_of(T, C.d)); t = tic()
            q = AnisoSQ(e.bits, e.scale, eta, cd=1 if T is None else 2).fit(Y[idx]); Yh = q.decode(q.encode(Y))
            m, I = ev(C, e, Yh); ac = acct(C, B * C.d, global_floats=C.d * C.d + C.d + q.nlevels())
            meth = "joint_lloyd_levels" if T is None else "joint_aniso_levels"
            C.row(method=meth, B=B, T=T, eta=eta, kappa_init=J["cfg"]["kappa"], secs=round(tic() - t, 1), **ac, **m)
            if T is not None: rs.append(dict(method=meth, B=B, m=m, acct=ac, cfg=dict(T=T, eta=eta)))
            del Yh
        summ(C, B, "joint_aniso_levels", pick(rs)); del Y, J, e


@D("V12", "per-vector factor optimal under the anisotropic loss (T on Q_val) vs item_ls vs unbiased, for joint and iso, B = 1, 2 (+ joint at equal bytes)")
def v12(C):
    for meth in ("joint_qaware", "iso_identity"):
        for B in (1, 2):
            # review fix: iso gets the same kappa grid as joint (equal calibration freedom); iso stores its per-item norm
            # (one float32, counted; a float factor folds into it, so iso+factor is still one float per item).
            iso = meth.startswith("iso"); ks = KS
            R = best_enc(C, lambda k: C.enc(meth, B, k), ks=ks); e, Yh = R["e"], R["Yh"]
            gf = C.d * C.d + 2 * C.d; st = enc_stats(e, C.X, Yh)
            C.row(method=meth, B=B, kappa=R["kappa"], factor="none",
                  **acct(C, B * C.d, item_floats=1 if iso else 0, global_floats=gf), **R["m"])
            rs, base2 = [], []
            for kind, T in [("ls", None), ("unbiased", None)] + [("aniso", T) for T in TS]:
                eta = 1.0 if T is None else float(eta_of(T, C.d))
                m, _ = ev(C, e, Yh * factor(st, kind, eta)[:, None].astype(F32)); ac = acct(C, B * C.d, item_floats=1, global_floats=gf)
                C.row(method=meth, B=B, kappa=R["kappa"], factor=kind, T=T, eta=eta, **ac, **m)
                r = dict(method=f"{meth}+{kind}", B=B, m=m, acct=ac, cfg=dict(kind=kind, T=T)); rs.append(r)
                if T is None: base2.append(r)
            summ(C, B, f"{meth}_factor_all", pick(rs)); summ(C, B, f"{meth}_factor_ls_or_unbiased", pick(base2))
            del R, e, Yh
            if meth == "joint_qaware": joint_arm(C, B * C.d + 32, B, label="joint@eq", matched_bits=B * C.d + 32)


@D("V13", "AVQ-PQ in joint coords + per-vector factor: best combination of the two ideas vs each component (factor kind on Q_val)")
def v13(C):
    C, nt = budget(C, [(1, 8, 4), (2, 8, 4)])
    for B in (1, 2):
        joint_arm(C, B * C.d, B)
        joint_arm(C, B * C.d, B, fac="unbiased", fb=0)
        bits = None
        for kind in ("rand", "joint_rot"):
            out, best = run_avq(C, B, TS2, kind=kind, centred=True, keep=True, method=f"avq_{kind}", ntrain=nt)
            summ(C, B, f"avq_{kind}", best); bs, Yh = best["bs"], best["Yh"]; st = enc_stats(bs, C.X, Yh); rs = []
            for fk in ("unbiased", "ls", "aniso"):
                m, _ = ev(C, bs, Yh * factor(st, fk, best["cfg"]["eta"])[:, None].astype(F32))
                ac = acct(C, best["acct"]["code_bits"], item_floats=1, global_floats=best["acct"]["global_floats"])
                C.row(method=f"avq_{kind}+{fk}", B=B, T=best["cfg"]["T"], **ac, **m)
                rs.append(dict(method=f"avq_{kind}+{fk}", B=B, m=m, acct=ac, cfg=dict(T=best["cfg"]["T"], fac=fk)))
            summ(C, B, f"avq_{kind}+factor", pick(rs)); bits = best["acct"]["bits_item"]; del best, out, bs, Yh
        joint_arm(C, bits + 32, B, label="joint@eq", matched_bits=bits + 32)


# ============================================================== V14-V16: memory table, rerank depth, query precision
def pareto(rows, key):
    out = []
    for r in rows:
        b, v = r["acct"]["bits_total"], r["m"][key]
        out.append(not any((o["acct"]["bits_total"] <= b and o["m"][key] >= v) and
                           (o["acct"]["bits_total"] < b or o["m"][key] > v) for o in rows))
    return out


@D("V14", "full memory table: bytes / vector (code + norm / factor + codebook / n) vs recall@10 for every method and budget; Pareto fronts (val / test)")
def v14(C):
    C, nt = budget(C, [(1, 8, 2), (2, 8, 2)]); res = []
    for B in (1, 2, 3, 4):
        res.append(joint_arm(C, B * C.d, B))
        res.append(joint_arm(C, B * C.d, B, fac="unbiased", fb=FB))
        res.append(joint_arm(C, B * C.d, B, fac="unbiased", fb=0))
        res.append(joint_arm(C, B * C.d, B, meth="iso_identity"))
        res.append(run_rabitq(C, B))
        if B > 1: res.append(run_rabitq(C, B, mode="iso"))
    for B in (0.5, 1, 2): res.append(run_pq(C, B, ntrain=nt))
    for B in (1, 2):
        res.append(run_pq(C, B, nb=4, kind="raw", centred=False, method="pq16_raw", ntrain=nt))
        res.append(run_opq(C, B, ntrain=nt))
        res += run_avq(C, B, TS2, ntrain=nt)[0]
    for B in (4, 8):
        res.append(run_lvq(C, B)); res.append(run_sq(C, B))
    fv, ft = pareto(res, "r10_val"), pareto(res, "r10")
    for r, a, b in zip(res, fv, ft):
        C.row(summary="pareto", method=r["method"], B=r["B"], cfg=str(r.get("cfg")), bits_item=r["acct"]["bits_item"],
              bits_total=r["acct"]["bits_total"], bytes_item=r["acct"]["bytes_item"], bytes_item_ivf_id32=r["acct"]["bytes_item"] + 4,
              global_floats=r["acct"]["global_floats"], r10_val=r["m"]["r10_val"], r10=r["m"]["r10"],
              r10_rerank100=r["m"]["r10_rerank100"], front_val=int(a), front_test=int(b))


def depth_rows(C, R, enc, Yh, LS=(10, 20, 50, 100, 200, 500, 1000, 2000)):
    Lmax = min(2000, C.n); I, _ = topk(enc.qmap(C.Qall), Yh, Lmax, C.Qall @ enc.muf)
    pv, pt = gtpos(I[:C.nv], C.gv[:, :10]), gtpos(I[C.nv:], C.gt[:, :10])
    for L in LS:
        if L > Lmax: continue
        C.row(method=R["method"], B=R["B"], L=L, rerank_r10_val=float((pv < L).mean()), rerank_r10=float((pt < L).mean()),
              bits_item=R["acct"]["bits_item"])
    for tgt in (0.95, 0.99):
        Lv, Lt = depth_for(pv, Lmax, tgt), depth_for(pt, Lmax, tgt)
        C.row(summary="depth", method=R["method"], B=R["B"], target=tgt, L_star_val=Lv, L_star_test=Lt, Lmax=Lmax,
              test_recall_at_L_star_val=float((pt < Lv).mean()) if Lv > 0 else -1.0, bits_item=R["acct"]["bits_item"])


@D("V15", "rerank depth L* needed for recall@10 after exact rerank >= 0.95 / 0.99, per method (1 and 2 bits)")
def v15(C):
    C, nt = budget(C, [(1, 8, 2), (2, 8, 2)])
    for B in (1, 2):
        for f in (lambda: joint_arm(C, B * C.d, B, keep=True),
                  lambda: joint_arm(C, B * C.d - FB, B, fac="unbiased", fb=FB, label="joint+@eq", keep=True),
                  lambda: run_rabitq(C, B, keep=True), lambda: run_pq(C, B, keep=True, ntrain=nt),
                  lambda: run_opq(C, B, keep=True, ntrain=nt), lambda: run_avq(C, B, TS2, keep=True, ntrain=nt)[1]):
            R = f(); depth_rows(C, R, R["e"] if "e" in R else R["bs"], R["Yh"]); del R


@D("V16", "query precision 8 / 4 bit (query vector for all; LUT for PQ-type) for every method: is the method ranking unchanged?")
def v16(C):
    from scipy.stats import spearmanr
    C, nt = budget(C, [(1, 8, 2), (2, 8, 2), (1, 4, 2), (2, 4, 2)])
    for B in (1, 2):
        tab = {}
        for f in (lambda: joint_arm(C, B * C.d, B, keep=True),
                  lambda: joint_arm(C, B * C.d - FB, B, fac="unbiased", fb=FB, label="joint+@eq", keep=True),
                  lambda: run_rabitq(C, B, keep=True), lambda: run_pq(C, B, keep=True, ntrain=nt),
                  lambda: run_avq(C, B, TS2, keep=True, ntrain=nt)[1],
                  lambda: run_pq(C, B, nb=4, kind="raw", centred=False, keep=True, method="pq16_raw", ntrain=nt),
                  lambda: run_avq(C, B, TS2, nb=4, kind="raw", centred=False, keep=True, method="avq16_raw", ntrain=nt)[1]):
            R = f(); enc = R["e"] if "e" in R else R["bs"]; Yh = R["Yh"]; mth = R["method"]; tab[(mth, "float")] = R["m"]
            Qm = enc.qmap(C.Qall); off = C.Qall @ enc.muf
            for bq in (8, 4):
                m = C.evaluate(topk(qquant(Qm, bq), Yh, 100, off)[0]); tab[(mth, f"qvec{bq}")] = m
                C.row(method=mth, B=B, qprec=f"qvec{bq}", exact=1, bits_item=R["acct"]["bits_item"], **m)
            if "A" in R or mth.startswith("joint"):
                Ic, _ = topk(Qm, Yh, min(1000, C.n), off)
                for bq in (8, 4):
                    if "A" in R:
                        m = C.evaluate(lut_rescore(C, enc, R["A"], R["cb"], Ic, bq)); tab[(mth, f"lut{bq}")] = m
                        C.row(method=mth, B=B, qprec=f"lut{bq}", exact=0, rescore_depth=len(Ic[0]), bits_item=R["acct"]["bits_item"], **m)
                    else:                                          # check of the depth-1000 rescoring approximation
                        C.row(method=mth, B=B, qprec=f"qvec{bq}", exact=0, rescore_depth=len(Ic[0]), check=1,
                              **C.evaluate(vec_rescore(C, enc, Yh, Ic, bq)))
            del R, enc, Yh, Qm
        meths = sorted({k[0] for k in tab})
        f0 = np.array([tab[(mm, "float")]["r10"] for mm in meths])
        for p in ("qvec8", "qvec4", "lut8", "lut4"):
            mm = [x for x in meths if (x, p) in tab]
            if len(mm) < 2: continue
            a = np.array([tab[(x, "float")]["r10"] for x in mm]); b = np.array([tab[(x, p)]["r10"] for x in mm])
            av = np.array([tab[(x, "float")]["r10_val"] for x in mm]); bv = np.array([tab[(x, p)]["r10_val"] for x in mm])
            # review fix (A2): spearman of a constant vector is NaN (silent); flag it instead of reporting NaN as a value
            ok = int(min(np.ptp(a), np.ptp(b), np.ptp(av), np.ptp(bv)) > 0)
            C.row(summary="rank", B=B, qprec=p, methods=",".join(mm), rank_evaluable=ok,
                  spearman_test=float(spearmanr(a, b)[0]) if ok else -2.0,
                  spearman_val=float(spearmanr(av, bv)[0]) if ok else -2.0, same_best_test=int(np.argmax(a) == np.argmax(b)),
                  max_drop=float((a - b).max()))
        C.row(summary="float_order", B=B, order=",".join(np.array(meths)[np.argsort(-f0)]))


# ============================================================== V17-V18: training size, codebook size
@D("V17", "training sample of PQ / OPQ / AVQ-PQ (T = 0.2): 10k / 50k / 200k items: are the baselines under-trained?")
def v17(C):
    C, _ = budget(C, [(B, 8, 1, m) for B in (1, 2) for m in (10_000, 50_000, 200_000)])
    for B in (1, 2):
        done = set()
        for m in (10_000, 50_000, 200_000):
            mm = min(m, C.n)
            if mm in done: continue
            done.add(mm)
            run_pq(C, B, ntrain=mm, ntrain_req=m)
            run_opq(C, B, ntrain=mm, ntrain_req=m)
            run_avq(C, B, (0.2,), ntrain=mm, ntrain_req=m)


@D("V18", "PQ codebook size at equal bits: nbits 4 / 6 / 8 (sub-space width nbits / B), PQ (random rotation) and AVQ-PQ (T on Q_val); best layout on Q_val")
def v18(C):
    C, nt = budget(C, [(B, nb, 2) for B in (1, 2) for nb in (4, 6, 8)])
    for B in (1, 2):
        pq, avq = [], []
        for nb in (4, 6, 8):
            pq.append(run_pq(C, B, nb=nb, ntrain=nt))
            avq.append(run_avq(C, B, TS2, nb=nb, ntrain=nt)[1])
        bp, ba = pick(pq), pick(avq)
        summ(C, B, "pq_rand_nbits", bp); summ(C, B, "avq_raw_nbits", ba)
        # review fix: when d is not a multiple of the sub-space width (t2i d=200, nbits 6) the PQ layout is zero-padded
        # and uses dp * B > d * B bits; match the joint arms to the bits of the Q_val-chosen layouts, not to B * d.
        for bits in sorted({B * C.d, bp["acct"]["bits_item"], ba["acct"]["bits_item"]}): matched(C, bits, B)


# ============================================================== V19: ITQ inside the joint equal-bit blocks
def itq_rot(V, rng, iters=50):
    R = random_orthogonal(V.shape[1], rng).T; V = V.astype(F64)
    for _ in range(iters):
        Bm = np.sign(V @ R); Bm[Bm == 0] = 1
        U, _, Wt = np.linalg.svd(V.T @ Bm); R = U @ Wt
    return R


def lloyd_rot(V, b, alpha, rng, iters=30):
    """Multi-bit ITQ: alternate the b-bit uniform quantiser (clip alpha * per-coordinate std) and the Procrustes rotation."""
    R = random_orthogonal(V.shape[1], rng).T; V = V.astype(F64)
    for _ in range(iters):
        Z = V @ R; Bq = uq(Z, alpha * Z.std(0)[None], b)
        U, _, Wt = np.linalg.svd(V.T @ Bq); R = U @ Wt
    return R


@D("V19", "ITQ + joint at 1 bit: learned (ITQ / multi-bit Procrustes) rotations inside the equal-bit blocks of the joint code vs random vs none")
def v19(C):
    B = 1; d = C.d; W, _ = joint_basis(C.Sx, C.Sq); Wi = np.linalg.inv(W)
    s_ = np.diag(W @ C.Sx @ W.T); a_ = np.diag(Wi.T @ C.Sq @ Wi); bits = allocate_bits(a_ * s_, int(round(B * d)), C.deltas, 8)
    idx = sidx(C, 50_000, 8); Y0 = (C.X[idx].astype(F64) - C.mu) @ W.T
    for arm in ("identity", "random", "itq1", "itq_all"):
        rng = np.random.default_rng(C.seed + 51); Rb = np.eye(d); t = tic(); l1 = []
        for b in np.unique(bits):
            ii = np.nonzero(bits == b)[0]
            if b == 0 or len(ii) < 2 or arm == "identity": continue
            if b == 1 and arm in ("itq1", "itq_all"):
                R = itq_rot(Y0[:, ii], rng); r0 = random_orthogonal(len(ii), np.random.default_rng(C.seed)).T
                l1.append((float(np.abs(Y0[:, ii] @ R).mean()), float(np.abs(Y0[:, ii] @ r0).mean())))
            elif b > 1 and arm == "itq_all": R = lloyd_rot(Y0[:, ii], int(min(b, 8)), float(C.alphas[min(int(b), 8)]), rng)
            else: R = random_orthogonal(len(ii), rng).T
            Rb[np.ix_(ii, ii)] = R.T
        A = Rb @ W; Sxt = A @ C.Sx @ A.T; secs = tic() - t
        mk = lambda k: scaled(Encoder(A, bits, C.mu, Sxt, C.alphas, block_rotate=False), k)
        gf = d * d + 2 * d; ex = dict(itq_l1=l1[0][0], rand_l1=l1[0][1]) if l1 else {}
        for fac in (None, "unbiased"):
            R = best_enc(C, mk, fac, 0); ac = acct(C, B * d, item_bits=32 if fac else 0, global_floats=gf)
            C.row(method=f"joint_{arm}", B=B, factor=fac or "none", kappa=R["kappa"], n1bit=int((bits == 1).sum()),
                  rot_secs=round(secs, 1), **ex, **ac, **R["m"])
            del R


# ============================================================== V20: summary with paired bootstrap CIs
@D("V20", "summary: Q_val-best config of each baseline family vs joint+ at equal bytes, paired bootstrap CI (2000) at 1 / 2 / 3 bits")
def v20(C):
    C, nt = budget(C, [(1, 8, 2), (2, 8, 2), (3, 6, 2), (1, 4, 2), (2, 4, 2)])
    for B in (1, 2, 3):
        fam = {}; nbd = nbits_default(B)
        fam["pq"] = [run_pq(C, B, nb=nb, ntrain=nt) for nb in sorted({nbd} | ({4} if float(4 / B).is_integer() else set()))]
        fam["opq"] = [run_opq(C, B, ntrain=nt)]
        fam["avq"] = run_avq(C, B, TS2, ntrain=nt)[0] + (run_avq(C, B, TS2, nb=4, ntrain=nt)[0] if float(4 / B).is_integer() else [])
        fam["rabitq"] = [run_rabitq(C, B)]
        if B > 1: fam["iso+factor"] = [run_rabitq(C, B, mode="iso")]
        fam["lvq"] = [run_lvq(C, B), run_lvq(C, B, rot=True)]
        fam["sq"] = [run_sq(C, B, "minmax"), run_sq(C, B, "q0.001")]
        fam["avq"] = [r for r in fam["avq"] if r["cfg"]["T"] is not None]
        jo = joint_arm(C, B * C.d, B, name=f"B{B}_joint")
        bestf = {f: pick(v) for f, v in fam.items()}
        for f, r in bestf.items(): summ(C, B, f, r); store(C, f"B{B}_{f}", r["I"])
        jp = {}
        for bits in sorted({r["acct"]["bits_item"] for r in bestf.values()}):
            jp[bits] = joint_arm(C, bits - FB, B, fac="unbiased", fb=FB, label="joint+@eq", matched_bits=bits,
                                 name=f"B{B}_jointplus_{int(bits)}")
        overall = pick(list(bestf.values()))
        for f, r in list(bestf.items()) + [("overall_val_best", overall)]:
            j = jp[r["acct"]["bits_item"]]; mu_, lo, hi = boot(rt_of(C, j["I"]), rt_of(C, r["I"]), seed=C.seed)
            # review fix (A1): CI rows carry both sides' memory; equal_bits_item must be 1 for the row to enter a verdict
            # (bits_total differs by the amortised global floats: rotation / codebooks, reported, not equalised).
            C.row(summary="ci", B=B, family=f, baseline=r["method"], baseline_cfg=str(r["cfg"]), bits_item=r["acct"]["bits_item"],
                  joint_plus_bits_item=j["acct"]["bits_item"], equal_bits_item=int(j["acct"]["bits_item"] == r["acct"]["bits_item"]),
                  joint_plus_bits_total=j["acct"]["bits_total"], baseline_bits_total=r["acct"]["bits_total"],
                  joint_plus_r10=j["m"]["r10"], baseline_r10=r["m"]["r10"], diff=mu_, ci_lo=lo, ci_hi=hi,
                  joint_plus_r10_val=j["m"]["r10_val"], baseline_r10_val=r["m"]["r10_val"])
            if r["acct"]["bits_item"] >= jo["acct"]["bits_item"]:
                mu_, lo, hi = boot(rt_of(C, jo["I"]), rt_of(C, r["I"]), seed=C.seed)
                C.row(summary="ci_joint_plain", B=B, family=f, baseline=r["method"], bits_item_joint=jo["acct"]["bits_item"],
                      bits_item_baseline=r["acct"]["bits_item"], diff=mu_, ci_lo=lo, ci_hi=hi)
