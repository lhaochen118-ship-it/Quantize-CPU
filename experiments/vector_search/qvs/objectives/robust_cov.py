"""Distributionally robust query second moment for the score-MSE objective (DRQP, research_plan/PIPELINE_R5.md §2.2).

Model (same as qvs.core.allocate_bits / methods.build). Items are coded in coordinates y = A (x - mu). The coding error
e_y has (approximately) diagonal covariance M_e = diag(D_k(b_k)), D_k(b) = s_k delta(b), s_k = (A Sx A^T)_kk, where
delta is the normalised MSE table of the b-bit Gaussian quantiser (decreasing, convex, delta(0) = 1). The score error
of a query q is q^T A^-1 e_y. Its mean square under a query second moment Sigma is tr(Sigma C), C = A^-1 M_e A^-T (psd).
The Encoder adds a random rotation inside equal-bit blocks after the allocation; like allocate_bits, the model below
ignores it (it only mixes coordinates with equal delta).

(i) Support function. U_rho = {Sigma psd : ||Sigma - S_hat||_* <= rho}, S_hat psd. For C psd,
        sup_{Sigma in U_rho} tr(Sigma C) = tr(S_hat C) + rho lambda_max(C),
    attained at Sigma* = S_hat + rho v v^T, v a unit top eigenvector of C.
    Proof: tr(Sigma C) - tr(S_hat C) = tr((Sigma - S_hat) C) <= ||Sigma - S_hat||_* ||C||_op <= rho lambda_max(C)
    (trace duality of the nuclear and operator norms; ||C||_op = lambda_max(C) for C psd). Sigma* is psd (sum of two psd
    matrices), ||Sigma* - S_hat||_* = rho ||v||^2 = rho, and tr(Sigma* C) = tr(S_hat C) + rho v^T C v attains the bound,
    so the psd constraint is inactive. Dual view: the operator-norm ball ||Sigma - S_hat||_op <= rho gives
    tr(S_hat C) + rho tr(C) = tr((S_hat + rho I) C), which is the round-3 X17 rule "S_hat + rho I"; DRQP is the
    nuclear-norm ball (the adversary may move a fixed amount of query energy into its worst few directions).

(ii) Robust bit allocation. For a fixed basis, min_b sum_k a_k D_k(b_k) + rho lambda_max(C(b)), sum_k b_k = total,
    0 <= b_k <= bmax, a_k = (A^-T S_hat A^-1)_kk.
    * Diagonal C (A orthogonal: lambda_max(C) = max_k D_k(b_k)), or any per-coordinate weights c_k (robust term
      rho max_k c_k D_k(b_k)): EXACT threshold sweep, `DiagPath`. For a threshold t let m_k(t) be the fewest bits with
      c_k D_k(m_k) <= t and b(t) the greedy (marginal-gain) allocation of the remaining budget on the separable part
      subject to b_k >= m_k(t). Exactness: let b* be optimal and t* = max_k c_k D_k(b*_k), which is one of the finitely
      many values c_k D_k(b). b* is feasible for the constraints at t*, and the greedy is optimal for a separable
      convex objective with box constraints (a_k D_k(.) is convex decreasing because delta is), so
      sum a D(b(t*)) <= sum a D(b*), while max_k c_k D_k(b_k(t*)) <= t* = max_k c_k D_k(b*_k). Hence
      F(b(t*)) <= F(b*), and min over the candidate thresholds of the TRUE objective F(b(t)) is the optimum.
      b(t) does not depend on rho, so one sweep serves every rho (`DiagPath.choose`).
    * Non-orthogonal A (the joint basis): C is not diagonal. DECISION: lambda_max(C) is computed EXACTLY (eigh) inside a
      local search, `robust_bits_fp` (fictitious play): the adversary answers the AVERAGE of the past plays C_bar with
      a trace-one psd P on the top eigenspace of C_bar (answering only the last play oscillates at large rho; found
      in the first smoke), the allocator answers the running average P_bar with the plain water-filling on the
      weights s_k (a_k + rho g_k^T P_bar g_k) (g_k = column k of A^-1), and the iterate with the smallest exact robust
      objective is kept. phi(P_bar) = min_b sum_k D_k (a_k + rho g_k^T P_bar g_k) is a valid LOWER bound on the
      optimum (tr(P_bar C) <= lambda_max(C)), so every result carries a certified relative gap. Rows: robust_term=exact,
      alloc_solver=fictitious_play (gap reported) or threshold_sweep (provably optimal). The cheaper upper bound
      lambda_max(C) <= ||A^-1||_2^2 max_k D_k is NOT used: for the joint basis ||A^-1||^2 = 1 / lambda_min(S_hat) is
      huge (S_hat is often rank deficient), so every rho > 0 would give the same min-max allocation.
(iii) Robust basis. Fixed point of Sigma_rho = S_hat + rho P: the defender's best answer to Sigma_rho is the joint
    basis + water-filling of Sigma_rho (= joint_qaware(Sigma_rho)); the adversary's answer is a trace-one P on the top
    eigenspace of the average past C (fictitious play). P = v v^T when lambda_max is simple (beta = inf); with a (near-)degenerate top eigenspace (the
    usual case when S_hat is rank deficient) v v^T jumps between eigenvectors, so the answer is the soft projector
    P = sum_i w_i v_i v_i^T, w_i ∝ exp(beta (lambda_i / lambda_max - 1)) (beta = 20: eigenvalues within ~5 % of the top
    get weight >= 1/e), an element of the subdifferential's neighbourhood. The first robust play is the eigenvalue
    floor of S_hat (`spectral_floor`, the saddle point when C ~ theta Sigma^-1); without it the iteration from P = 0
    never beat the plug-in at large rho in the first smoke. P_bar = average of the plays (fictitious play) and the
    iterate with the smallest exact robust objective under S_hat is returned (t = 0 plug-in, t = 1 floor, t >= 2
    fictitious play).
(iv) rho calibration from the calibration log only: split-half nuclear distance ||S_a - S_b||_* / 2 (the CLT scaling
    of an m-sample estimate's distance to the truth from two m/2 halves) and a bootstrap quantile of ||S* - S_hat||_*.
    The family code uses rho = c * rho0 with c chosen on validation queries, never on test queries.
    Scale: rho must be set relative to the scale of S_hat. Scaling the queries by alpha scales S_hat, the nominal term
    and rho0 by alpha^2, so the robust problem with rho = c * rho0 is unchanged (same bits, same basis): c is a
    scale-free knob (tested: test_rho_scale_invariance). An absolute rho would not be. rho0 / tr(S_hat) is reported.
    Distinct content: since the operator-norm ball only reproduces S_hat + rho I (X17 = shrinkage, see (i)), everything
    DRQP adds over family X comes from the lambda_max(C) term of the nuclear ball.
numpy / scipy only (rule B2)."""
from __future__ import annotations
import numpy as np

from ..core import allocate_bits, second_moment
from ..methods import joint_basis

BETA = 20.0                     # soft top-eigenspace temperature (see (iii))
_PMIN = 1e-6                    # soft weights below this fraction of the largest are dropped


# ------------------------------------------------------------------ (i) support function
def sym(S):
    S = np.asarray(S, np.float64)
    return (S + S.T) / 2


def nuclear(S):
    """Nuclear norm of a symmetric matrix (sum of |eigenvalues|)."""
    return float(np.abs(np.linalg.eigvalsh(sym(S))).sum())


def support(S_hat, C, rho):
    """sup over U_rho of tr(Sigma C) for C psd: returns (value, maximiser S_hat + rho v v^T, lambda_max(C))."""
    assert rho >= 0
    w, V = np.linalg.eigh(sym(C)); lam, v = float(w[-1]), V[:, -1]
    val = float(np.sum(sym(S_hat) * sym(C))) + rho * lam
    return val, sym(S_hat) + rho * np.outer(v, v), lam


def verify_support(S_hat, C, rho, rng, ntrial=300, tol=1e-9):
    """Numeric check of (i): the maximiser is feasible (psd, nuclear distance rho) and attains the value; random
    feasible Sigma (random symmetric perturbations scaled into the ball, kept when Sigma is psd; random psd rank-1 / rank-2
    perturbations) never exceed it. Returns a dict of the checks (max_violation <= tol * scale means pass)."""
    S_hat, C = sym(S_hat), sym(C); d = len(C)
    val, Sm, lam = support(S_hat, C, rho)
    scale = max(abs(val), 1e-300)
    out = dict(value=val, lam=lam, maximiser_min_eig=float(np.linalg.eigvalsh(Sm)[0]),
               maximiser_dist=nuclear(Sm - S_hat), maximiser_gap=abs(float(np.sum(Sm * C)) - val) / scale)
    viol, nfeas = -np.inf, 0
    for i in range(ntrial):
        kind = i % 3
        if kind == 0:
            Dl = sym(rng.standard_normal((d, d)))
        else:
            Z = rng.standard_normal((d, kind)); Dl = Z @ Z.T
        nn = nuclear(Dl)
        if nn <= 0: continue
        Dl *= rho * rng.uniform(0.2, 1.0) / nn
        Sig = S_hat + Dl
        if np.linalg.eigvalsh(Sig)[0] < -1e-12 * max(1.0, abs(np.trace(Sig))): continue
        nfeas += 1; viol = max(viol, (float(np.sum(Sig * C)) - val) / scale)
    out.update(n_feasible=nfeas, max_violation=float(viol) if nfeas else None,
               passed=bool(out["maximiser_min_eig"] >= -1e-9 * max(1.0, abs(np.trace(Sm))) and
                           abs(out["maximiser_dist"] - rho) <= 1e-8 * max(1.0, rho) and out["maximiser_gap"] <= tol and
                           nfeas > 0 and viol <= tol))
    return out


# ------------------------------------------------------------------ (ii) robust allocation, diagonal C (exact)
def dtable(deltas, bmax):
    """delta[0..bmax] as float64; raises unless decreasing and convex (the exactness conditions)."""
    dl = np.asarray(deltas[: bmax + 1], np.float64)
    g = dl[:-1] - dl[1:]
    if np.any(g < -1e-15) or np.any(np.diff(g) > 1e-12):
        raise ValueError("delta table must be decreasing and convex")
    return dl


class DiagPath:
    """Exact solver of min_b sum_k a_k s_k delta(b_k) + rho max_k c_k s_k delta(b_k), sum b = total, 0 <= b <= bmax,
    for every rho >= 0 (threshold sweep, see the module docstring). a, s, c >= 0 (c = 1: orthogonal basis, exact
    lambda_max; c = ||A^-1||^2: the upper bound for a non-orthogonal basis)."""

    def __init__(self, a, s, c, total, deltas, bmax=8):
        a, s = np.asarray(a, np.float64), np.asarray(s, np.float64)
        c = np.broadcast_to(np.asarray(c, np.float64), a.shape).copy()
        d = len(a); total = int(total)
        assert a.shape == s.shape == (d,) and np.isfinite(a).all() and np.isfinite(s).all() and np.isfinite(c).all()
        assert (a >= 0).all() and (s >= 0).all() and (c >= 0).all(), "weights must be >= 0"
        assert 0 <= total <= bmax * d, (total, bmax, d)
        self.a, self.s, self.c, self.total, self.bmax, self.d = a, s, c, total, bmax, d
        dl = dtable(deltas, bmax)
        self.Dm = s[:, None] * dl[None, :]                     # D_k(b), (d, bmax+1), decreasing in b
        self.CD = c[:, None] * self.Dm
        gain = a[:, None] * (self.Dm[:, :-1] - self.Dm[:, 1:])  # marginal gains, non-increasing in b
        kk = np.repeat(np.arange(d), bmax); bb = np.tile(np.arange(bmax), d); g = gain.ravel()
        o = np.lexsort((kk, bb, -g))                           # by gain desc, then b asc (prefix property), then k
        self.ko, self.bo = kk[o], bb[o]
        self.ar = np.arange(d)
        ts, sep, mx = [], [], []
        for t in np.concatenate([[np.inf], np.unique(self.CD.ravel())[::-1]]):
            m = self._m(t)
            if m is None: break                                 # m_k(t) only grows as t decreases: no smaller t is feasible
            b = self._fill(m)
            ts.append(t); sep.append(float((a * self.Dm[self.ar, b]).sum())); mx.append(float(self.CD[self.ar, b].max()))
        self.t, self.sep, self.mx = np.array(ts), np.array(sep), np.array(mx)
        assert len(self.t) >= 1

    def _m(self, t):
        m = (self.CD > t).sum(1)                                # fewest bits with c_k D_k(b) <= t (D decreasing)
        if (m > self.bmax).any() or m.sum() > self.total: return None
        return m

    def _fill(self, m):
        valid = self.bo >= m[self.ko]
        take = valid & (np.cumsum(valid) <= self.total - m.sum())
        return m + np.bincount(self.ko[take], minlength=self.d)

    def choose(self, rho):
        """Optimal bits for this rho (ties: the largest threshold, i.e. the allocation closest to the plain one)."""
        assert rho >= 0
        F = self.sep + rho * self.mx; i = int(np.argmin(F))
        b = self._fill(self._m(self.t[i]))
        return b, dict(t=float(self.t[i]), nominal=float(self.sep[i]), robust_term=float(self.mx[i]), obj=float(F[i]),
                       n_thresholds=int(len(self.t)), alloc_solver="threshold_sweep")


def robust_alloc_diag(a, s, c, rho, total, deltas, bmax=8):
    return DiagPath(a, s, c, total, deltas, bmax).choose(rho)


def objective_diag(b, a, s, c, rho, deltas):
    D = np.asarray(s, np.float64) * np.asarray(deltas, np.float64)[np.asarray(b)]
    return float((np.asarray(a) * D).sum() + rho * (np.asarray(c) * D).max())


# ------------------------------------------------------------------ (ii) robust allocation, general basis (exact lambda_max)
def c_matrix(G, D):
    """C = G diag(D) G^T (G = A^-1)."""
    return sym((G * D[None, :]) @ G.T)


def soft_top(w, V, beta=BETA):
    """Trace-one psd answer of the adversary from an ascending eigen-decomposition (w, V) of C: (weights p, vectors)."""
    lam = float(w[-1])
    if not np.isfinite(beta) or lam <= 0:
        return np.ones(1), V[:, -1:]
    p = np.exp(beta * (np.asarray(w, np.float64) / lam - 1.0)); keep = p >= _PMIN * p.max()
    p = p[keep]; return p / p.sum(), V[:, keep]


def robust_eval(G, a_nom, s, bits, rho, deltas):
    """Exact robust objective of an allocation in basis A (G = A^-1): (obj, nominal, lambda_max, eigen-decomposition)."""
    D = np.asarray(s, np.float64) * np.asarray(deltas, np.float64)[np.asarray(bits)]
    w, V = np.linalg.eigh(c_matrix(G, D)); lam = max(float(w[-1]), 0.0); nom = float((a_nom * D).sum())
    return nom + rho * lam, nom, lam, (w, V)


def robust_bits_fp(G, a, s, rho, total, deltas, bmax=8, iters=6, beta=BETA, P0=None):
    """Fictitious-play local search for min_b sum_k a_k D_k(b_k) + rho lambda_max(G diag(D(b)) G^T) in a fixed
    non-orthogonal basis (G = A^-1, a = nominal query weights diag(G^T S_hat G), s = item variances in the basis).
    P0 (optional, trace-one psd): the adversary's first play (the family passes spectral_floor(S_hat, rho), as in the
    basis fixed point). Returns (bits, info) with the exact objective, the dual lower bound and the relative gap."""
    G, a, s = np.asarray(G, np.float64), np.asarray(a, np.float64), np.maximum(np.asarray(s, np.float64), 0)
    dl = dtable(deltas, bmax); d = len(a)
    b = allocate_bits(a * s, total, deltas, bmax)
    Cbar = np.zeros((d, d)); best = None; lower = -np.inf; hist = []
    plays = [qdiag(G, P0)] if (P0 is not None and rho > 0) else []       # diag(G^T P G) of the adversary's plays
    for t in range(iters + 1):
        D = s * dl[b]; Ct = c_matrix(G, D); lam = max(float(np.linalg.eigvalsh(Ct)[-1]), 0.0)
        nom = float((a * D).sum()); f = nom + rho * lam
        hist.append(float(f))
        if best is None or f < best[1] - 1e-12 * abs(best[1]): best = (b.copy(), f, nom, lam, t)
        if t == iters or rho == 0: break
        Cbar = (t * Cbar + Ct) / (t + 1)                         # fictitious play: answer the average past play
        if t >= 1 or not plays:
            w, V = np.linalg.eigh(Cbar); p, Vk = soft_top(w, V, beta); plays.append(((G.T @ Vk) ** 2) @ p)
        H = np.mean(plays, axis=0)                               # diag(G^T P_bar G), P_bar = average of the plays
        wt = s * (a + rho * H)
        b = allocate_bits(wt, total, deltas, bmax)              # exact minimiser of the linear (Lagrangian) model
        lower = max(lower, float((wt * dl[b]).sum()))
    if rho == 0: lower = best[1]
    bb, f, nom, lam, tb = best
    return bb, dict(obj=f, nominal=nom, lmax=lam, lower=lower, gap_rel=(f - lower) / f if f > 0 else None,
                    t_best=tb, iters=len(hist) - 1, history=hist, alloc_solver="fictitious_play")


# ------------------------------------------------------------------ (iii) robust basis fixed point
def spectral_floor(S_hat, rho):
    """Trace-one P such that S_hat + rho P raises the eigenvalues of S_hat below a level l to l, with nuclear mass rho
    (water-filling on the spectrum: sum_i (l - lambda_i)_+ = rho). It is the defender's optimum when C ~ theta Sigma^-1
    (the joint code's error is roughly isotropic in Sigma-whitened coordinates), and seeds the fixed point."""
    assert rho > 0
    lam, U = np.linalg.eigh(sym(S_hat)); d = len(lam); cs = np.cumsum(lam)
    for k in range(1, d + 1):
        lev = (rho + cs[k - 1]) / k
        if k == d or lev <= lam[k]: break
    w = np.maximum(lev - lam, 0.0)
    return (U * (w / w.sum())) @ U.T
def jfit(Sx, Sig):
    """Joint basis of (Sx, Sig) with the quantities the allocation needs: W, G = W^-1, s = diag(W Sx W^T)."""
    W, _ = joint_basis(Sx, Sig)
    G = np.linalg.inv(W)
    s = np.maximum(((W @ Sx) * W).sum(1), 0.0)
    return W, G, s


def qdiag(G, S):
    """diag(G^T S G)."""
    return np.maximum(((S @ G) * G).sum(0), 0.0)


def robust_basis_fp(Sx, S_hat, rho, total, deltas, bmax=8, iters=4, beta=BETA):
    """Fixed point Sigma_rho = S_hat + rho P_bar (see (iii)). Returns the best iterate under the exact robust objective
    with: W (basis), bits_both = water-filling of Sigma_rho (= joint_qaware(Sigma_rho)), bits_basis = water-filling of
    S_hat in the same basis (robust basis only), t_best (0 = plug-in, 1 = eigenvalue floor, >= 2 fictitious play),
    objective history, Sigma_rho, cond(Sigma_rho), rank of the chosen P."""
    Sx, S_hat = sym(Sx), sym(S_hat); d = len(S_hat); dl = dtable(deltas, bmax)
    P = np.zeros((d, d)); Cbar = np.zeros((d, d)); best = None; hist = []
    P1 = spectral_floor(S_hat, rho) if rho > 0 else P; R = [P1]          # first robust play: the eigenvalue floor
    for t in range(iters + 2):
        Sig = S_hat + rho * P
        W, G, s = jfit(Sx, Sig)
        a_sig, a_nom = qdiag(G, Sig), qdiag(G, S_hat)
        bits = allocate_bits(a_sig * s, total, deltas, bmax)
        D = s * dl[bits]; Ct = c_matrix(G, D); lam = max(float(np.linalg.eigvalsh(Ct)[-1]), 0.0)
        nom = float((a_nom * D).sum()); f = nom + rho * lam
        hist.append(float(f))
        if best is None or f < best["obj"] - 1e-12 * abs(best["obj"]):
            best = dict(obj=f, nominal=nom, lmax=lam, t_best=t, W=W, G=G, s=s, a_nom=a_nom, bits_both=bits, Sigma=Sig, P=P)
        if t == iters + 1 or rho == 0: break
        Cbar = (t * Cbar + Ct) / (t + 1)                         # fictitious play: answer the average past play
        if t >= 1:
            w, V = np.linalg.eigh(Cbar); p, Vk = soft_top(w, V, beta); R.append((Vk * p) @ Vk.T)
        P = np.mean(R, axis=0)                                   # P_bar = average of the plays (floor + answers)
    best["bits_basis"] = allocate_bits(best["a_nom"] * best["s"], total, deltas, bmax)
    ev = np.linalg.eigvalsh(best["Sigma"]); ev = np.maximum(ev, 1e-12 * ev[-1])
    best.update(history=hist, iters=len(hist) - 1, cond_sigma=float(ev[-1] / ev[0]),
                p_rank=int(np.sum(np.linalg.eigvalsh(best["P"]) > 1e-9)) if rho > 0 else 0)
    return best


# ------------------------------------------------------------------ (iv) rho calibration (calibration log only)
def rho_split_half(Q, nsplit=3, seed=0):
    """0.5 * mean over random half splits of ||S_a - S_b||_* (rows permuted first, rule A3). Returns (rho0, dists)."""
    m = len(Q); assert m >= 4, m
    rng = np.random.default_rng(seed); h = m // 2; ds = []
    for _ in range(nsplit):
        p = rng.permutation(m)
        ds.append(nuclear(second_moment(np.asarray(Q)[p[:h]]) - second_moment(np.asarray(Q)[p[h:2 * h]])))
    return 0.5 * float(np.mean(ds)), [float(x) for x in ds]


def rho_bootstrap(Q, nb=8, q=0.9, seed=0):
    """q-quantile over bootstrap resamples of ||S* - S_hat||_*."""
    m = len(Q); assert m >= 2, m
    rng = np.random.default_rng(seed); Q = np.asarray(Q); S = second_moment(Q)
    ds = [nuclear(second_moment(Q[rng.integers(0, m, m)]) - S) for _ in range(nb)]
    return float(np.quantile(ds, q)), [float(x) for x in ds]
