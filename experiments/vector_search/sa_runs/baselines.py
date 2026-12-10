"""Faithful re-implementations of the published baselines that round 1 approximated (round-3 family V).

* AVQ-PQ (ScaNN, Guo et al. ICML 2020): product quantisation under the score-aware loss
  h_par * |r_par|^2 + h_perp * |r_perp|^2, r_par measured along the FULL datapoint direction u = x / |x|.
  With eta = h_par / h_perp the loss is |r|^2 + (eta - 1) <r, u>^2 (up to h_perp). Assignment: coordinate descent over
  sub-spaces (the parallel residual couples them); codebook update: the exact weighted least-squares solution
  [n_k I + (eta-1) sum u u^T] c = sum y + (eta-1) sum t u per centroid. eta from the threshold T: eta = (d-1) T^2 / (1-T^2).
  Data are not centred (MIPS form, as in ScaNN).
* OPQ (non-parametric, Ge et al. CVPR 2013): alternate PQ codebook training and the orthogonal Procrustes rotation.
Round 1's H05 penalised the parallel part of each SUB-vector and updated centroids by plain means (inconsistent with the
loss); its H02 ran 4 rotations from a variance-balanced PCA start only.
"""
import numpy as np

F32 = np.float32


def eta_of(T, d):
    return (d - 1) * T * T / (1 - T * T)


def _kmeans(Z, k, iters, rng):
    C = Z[rng.choice(len(Z), k, replace=len(Z) < k)].astype(F32).copy()
    for _ in range(iters):
        a = _nearest(Z, C)
        cnt = np.bincount(a, minlength=k).astype(np.float64)
        S = np.zeros((k, Z.shape[1])); np.add.at(S, a, Z)
        emp = cnt == 0; C = (S / np.maximum(cnt, 1)[:, None]).astype(F32)
        if emp.any(): C[emp] = Z[rng.choice(len(Z), int(emp.sum()))]
    return C


def _nearest(Z, C, chunk=65536):
    out = np.empty(len(Z), np.int64); c2 = (C.astype(np.float64) ** 2).sum(1)
    for s in range(0, len(Z), chunk):
        z = Z[s:s + chunk]; out[s:s + chunk] = np.argmin(c2[None] - 2 * (z @ C.T), 1)
    return out


class AVQPQ:
    """PQ with the anisotropic (score-aware) loss. Y: (n, d) float32 in the coding basis (uncentred)."""

    def __init__(self, nsub, nbits=8, eta=4.0, iters=6, cd_passes=2, seed=0):
        self.nsub, self.K, self.eta, self.iters, self.cd = nsub, 2 ** nbits, float(eta), iters, cd_passes
        self.rng = np.random.default_rng(seed)

    def _split(self, d):
        assert d % self.nsub == 0, (d, self.nsub)
        self.ds = d // self.nsub; return [slice(m * self.ds, (m + 1) * self.ds) for m in range(self.nsub)]

    def _par(self, Y, U, A):
        """s_i = <r_i, u_i> for the current codes."""
        s = np.zeros(len(Y))
        for m, sl in enumerate(self.sl): s += ((Y[:, sl] - self.cb[m][A[:, m]]) * U[:, sl]).sum(1)
        return s

    def _assign(self, Y, U, A, chunk=32768):
        """Coordinate descent over sub-spaces under |r|^2 + (eta-1) <r, u>^2 (A updated in place)."""
        w = self.eta - 1.0
        for s0 in range(0, len(Y), chunk):
            y, u, a = Y[s0:s0 + chunk], U[s0:s0 + chunk], A[s0:s0 + chunk]
            s = np.zeros(len(y))
            for m, sl in enumerate(self.sl): s += ((y[:, sl] - self.cb[m][a[:, m]]) * u[:, sl]).sum(1)
            for _ in range(self.cd):
                for m, sl in enumerate(self.sl):
                    C = self.cb[m]; ym, um = y[:, sl], u[:, sl]
                    s_minus = s - ((ym - C[a[:, m]]) * um).sum(1)
                    t = s_minus + (ym * um).sum(1)                                   # parallel residual without c
                    cost = (C.astype(np.float64) ** 2).sum(1)[None] - 2 * (ym @ C.T) + w * (t[:, None] - um @ C.T) ** 2
                    a[:, m] = np.argmin(cost, 1); s = s_minus + ((ym - C[a[:, m]]) * um).sum(1)
        return A

    def fit(self, Y):
        Y = np.asarray(Y, F32); n, d = Y.shape; self.sl = self._split(d)
        U = (Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-30)).astype(F32)
        self.cb = [_kmeans(Y[:, sl], self.K, 10, self.rng) for sl in self.sl]
        A = np.stack([_nearest(Y[:, sl], self.cb[m]) for m, sl in enumerate(self.sl)], 1)
        w = self.eta - 1.0
        for _ in range(self.iters):
            A = self._assign(Y, U, A)
            s = self._par(Y, U, A)
            for m, sl in enumerate(self.sl):
                ym, um = Y[:, sl].astype(np.float64), U[:, sl].astype(np.float64); C = self.cb[m]
                t = s - ((ym - C[A[:, m]]) * um).sum(1) + (ym * um).sum(1)         # target of <c, u> for each item
                a = A[:, m]; k, ds = self.K, self.ds
                M = np.zeros((k, ds, ds)); b = np.zeros((k, ds)); cnt = np.bincount(a, minlength=k).astype(np.float64)
                np.add.at(M, a, w * um[:, :, None] * um[:, None, :]); np.add.at(b, a, ym + w * t[:, None] * um)
                M += cnt[:, None, None] * np.eye(ds)[None]
                ok = cnt > 0
                newC = C.astype(np.float64).copy(); newC[ok] = np.linalg.solve(M[ok], b[ok][..., None])[..., 0]
                self.cb[m] = newC.astype(F32)
                s = s - ((ym - C[a]) * um).sum(1) + ((ym - self.cb[m][a]) * um).sum(1)
        return self

    def encode(self, Y, chunk=200_000):
        Y = np.asarray(Y, F32); out = np.empty((len(Y), self.nsub), np.int64)
        for s0 in range(0, len(Y), chunk):
            y = Y[s0:s0 + chunk]; U = (y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-30)).astype(F32)
            A = np.stack([_nearest(y[:, sl], self.cb[m]) for m, sl in enumerate(self.sl)], 1)
            out[s0:s0 + chunk] = self._assign(y, U, A)
        return out

    def decode(self, A):
        return np.concatenate([self.cb[m][A[:, m]] for m in range(self.nsub)], 1).astype(F32)


class OPQ:
    """Non-parametric OPQ: R (d x d orthogonal), codebooks in Y = X R. X: centred training sample."""

    def __init__(self, nsub, nbits=8, outer=10, inner=4, init="random", seed=0):
        self.nsub, self.K, self.outer, self.inner, self.init = nsub, 2 ** nbits, outer, inner, init
        self.rng = np.random.default_rng(seed)

    def fit(self, X, R0=None):
        X = np.asarray(X, F32); n, d = X.shape; self.ds = d // self.nsub
        self.sl = [slice(m * self.ds, (m + 1) * self.ds) for m in range(self.nsub)]
        R = R0 if R0 is not None else np.linalg.qr(self.rng.standard_normal((d, d)))[0]
        self.cb = None
        for it in range(self.outer):
            Y = X @ R.astype(F32)
            if self.cb is None:
                self.cb = [_kmeans(Y[:, sl], self.K, self.inner, self.rng) for sl in self.sl]
            else:                                  # warm-started Lloyd steps
                for m, sl in enumerate(self.sl):
                    z = Y[:, sl]; C = self.cb[m]
                    for _ in range(self.inner):
                        a = _nearest(z, C); cnt = np.bincount(a, minlength=self.K)
                        S = np.zeros((self.K, self.ds)); np.add.at(S, a, z); ok = cnt > 0
                        C = C.copy(); C[ok] = (S[ok] / cnt[ok, None]).astype(F32)
                    self.cb[m] = C
            Yh = self.decode(self.encode_rot(Y))
            Uu, _, Vt = np.linalg.svd(X.T.astype(np.float64) @ Yh.astype(np.float64)); R = Uu @ Vt
        self.R = R.astype(F32); return self

    def encode_rot(self, Y):
        return np.stack([_nearest(Y[:, sl], self.cb[m]) for m, sl in enumerate(self.sl)], 1)

    def decode(self, A):
        return np.concatenate([self.cb[m][A[:, m]] for m in range(self.nsub)], 1).astype(F32)
