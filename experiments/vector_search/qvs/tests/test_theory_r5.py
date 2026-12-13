"""Numerical checks of every identity / proposition in research_plan/THEORY_R5.md (numpy/scipy only, < 30 s).

Each test name is cited next to the statement it checks in THEORY_R5.md. Self-contained reference implementations
(no dependence on qvs.objectives, which is developed in parallel); qvs.core.allocate_bits is imported only to check the
repository's greedy against brute force.
Run from the repo root:  python -m pytest -q experiments/vector_search/qvs/tests/test_theory_r5.py
"""
import itertools
import json
import os
import sys

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import norm, t as student_t, laplace

HERE = os.path.dirname(os.path.abspath(__file__))
VS = os.path.dirname(os.path.dirname(HERE))
if VS not in sys.path:
    sys.path.insert(0, VS)
from qvs.core import allocate_bits  # noqa: E402

CLIP = json.load(open(os.path.join(VS, "sa_runs", "clip_table.json")))
ALPHAS, DELTAS = np.asarray(CLIP["alphas"]), np.asarray(CLIP["deltas"])


# ---------------------------------------------------------------- reference quantisers
def uq(x, c, b):
    """Midrise uniform quantiser of qvs.core.uq / quantize_codes: 2^b levels on [-c, c], clipped (deterministic)."""
    L = 1 << b; st = 2.0 * c / L
    k = np.clip(np.floor(x / st) + L // 2, 0, L - 1)
    return (k - L // 2 + 0.5) * st


def uq_cols(Y, c, b):
    return np.stack([uq(Y[:, k], c[k], b[k]) if b[k] > 0 else np.zeros(len(Y)) for k in range(Y.shape[1])], 1)


def dither_cols(Y, c, b, rng):
    """Subtractive uniform dither: y_hat = Q(y + u) - u, u ~ U(-D/2, D/2) per entry (D = 2c / 2^b)."""
    D = 2.0 * c / (1 << b)
    U = (rng.random(Y.shape) - 0.5) * D
    return uq_cols(Y + U, c, b) - U


def rand_psd(d, rank, rng):
    G = rng.standard_normal((d, rank)); return G @ G.T


# ================================================================ §1 score-MSE identity
def _setup_items(rng, n=20000, d=6):
    """Correlated, skewed (non-Gaussian) code coordinates and a non-orthogonal transform."""
    Z = rng.exponential(size=(n, d)) - 1.0
    Y = Z @ rng.standard_normal((d, d)) * 0.5
    A = rng.standard_normal((d, d)) + 2 * np.eye(d)
    b = np.array([3, 2, 2, 1, 1, 0])[:d]
    c = ALPHAS[b] * Y.std(0)
    return Y, A, b, c


def test_identity_full_M_exact_empirical():
    """Thm 1.1 on empirical measures: mean over ALL (query, item) pairs of (q^T A^-1 e)^2 = tr(Sq A^-1 M A^-T), M = E ee^T
    (bias included); and the ranking-relevant part E_q Var_x = tr(Sq A^-1 Cov A^-T). Exact up to round-off."""
    rng = np.random.default_rng(0)
    Y, A, b, c = _setup_items(rng)
    E = uq_cols(Y, c, b) - Y
    Q = rng.standard_normal((300, Y.shape[1])) + 0.7          # non-centred queries
    Ai = np.linalg.inv(A)
    lhs = np.mean((Q @ Ai @ E.T) ** 2)
    Sq = Q.T @ Q / len(Q); M = E.T @ E / len(E)
    rhs = np.trace(Sq @ Ai @ M @ Ai.T)
    assert abs(lhs - rhs) / rhs < 1e-10
    bias = E.mean(0); Cov = M - np.outer(bias, bias)
    S = Q @ Ai @ E.T
    lhs_var = np.mean(S.var(1))                               # E_q Var_x(eta | q): item-constant shifts removed
    assert abs(lhs_var - np.trace(Sq @ Ai @ Cov @ Ai.T)) / lhs_var < 1e-10
    assert np.linalg.norm(bias) > 1e-3                         # the example does have a bias


def test_identity_population_mc():
    """Thm 1.1 in population form with independent (q, x) draws: Monte-Carlo mean of eta^2 within 4 standard errors of
    tr(Sq A^-1 M A^-T) with the population Sq = Cov + m m^T known in closed form."""
    rng = np.random.default_rng(1)
    Y, A, b, c = _setup_items(rng, n=200000)
    E = uq_cols(Y, c, b) - Y
    d = Y.shape[1]; L = rng.standard_normal((d, d)) * 0.5; mq = np.full(d, 0.7)
    Sq = L @ L.T + np.outer(mq, mq)
    Ai = np.linalg.inv(A)
    rhs = np.trace(Sq @ Ai @ (E.T @ E / len(E)) @ Ai.T)
    Q = rng.standard_normal((len(E), d)) @ L.T + mq          # one fresh query per item: independent pairs
    eta2 = ((Q @ Ai) * E).sum(1) ** 2
    assert abs(eta2.mean() - rhs) < 4 * eta2.std() / np.sqrt(len(eta2))


def test_diag_model_gap_and_offdiag_mechanisms():
    """§1.3: the diagonal model sum_k a_k M_kk is exact iff the off-diagonal terms vanish. Two mechanisms make them
    non-zero: (i) uncorrelated but dependent coordinates (skewed example), (ii) correlated Gaussian coordinates
    (what a random rotation inside an equal-bit block of unequal variances produces). Independent Gaussian coordinates:
    off-diagonal error correlation ~ 0."""
    rng = np.random.default_rng(2); n = 300000
    y1 = rng.exponential(size=n) - 1; y2 = y1 ** 2 - 1 - 2 * y1                 # Cov(y1, y2) = E y1^3 - 2 = 0
    Y = np.c_[y1, y2]
    assert abs(np.corrcoef(Y.T)[0, 1]) < 0.05
    for bb in (1, 2):
        E = uq_cols(Y, ALPHAS[[bb, bb]] * Y.std(0), np.array([bb, bb])) - Y
        M = E.T @ E / n
        assert M[0, 1] / np.sqrt(M[0, 0] * M[1, 1]) > 0.3                       # strongly correlated errors
    th = np.pi / 4; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Z = rng.standard_normal((n, 2)) * np.sqrt([4.0, 0.25])
    for Yg, rot in ((Z @ R.T, True), (Z, False)):
        E = uq_cols(Yg, ALPHAS[[2, 2]] * Yg.std(0), np.array([2, 2])) - Yg
        M = E.T @ E / n; r = M[0, 1] / np.sqrt(M[0, 0] * M[1, 1])
        if rot:
            assert r > 0.15
            q = np.array([1.0, 1.0])                                            # score-level gap of the diag model
            full, diag = q @ M @ q, q ** 2 @ np.diag(M)
            assert (full - diag) / full > 0.1
        else:
            assert abs(r) < 0.01


def test_gaussian_table_not_high_resolution_constant():
    """§1.3: delta(b) (Gaussian, MSE-optimal clip alpha_b, uniform midrise) reproduces Monte-Carlo, and delta(b) 4^b is
    NOT constant (grows ~linearly in b, the (ln N)/N^2 behaviour of optimally clipped uniform quantisers), so
    c 2^{-2b} with a fixed c is only an approximation of the table that the code actually uses."""
    rng = np.random.default_rng(3); z = rng.standard_normal(400000)
    for b in (1, 2, 3, 4):
        assert abs(np.mean((z - uq(z, ALPHAS[b], b)) ** 2) / DELTAS[b] - 1) < 0.02
    c = DELTAS[1:] * 4.0 ** np.arange(1, 9)
    assert np.all(np.diff(c) > 0) and c[-1] / c[0] > 3.5


def test_dither_error_uniform_independent_and_overload():
    """Prop 1.4: subtractive dither without overload => error ~ U(-D/2, D/2) independent of y (here: conditional means
    and variances in y-bins); deterministic quantiser => error depends on y. With overload the dither error is no
    longer uniform (variance above D^2/12)."""
    rng = np.random.default_rng(4); n = 400000; b = 2
    y = rng.uniform(-0.74, 0.74, n); c = 1.0; D = 2 * c / (1 << b)         # |y| <= c - D/2 = 0.75: no overload
    u = (rng.random(n) - 0.5) * D
    e_d = uq(y + u, c, b) - u - y
    e_q = uq(y, c, b) - y
    bins = np.digitize(y, np.linspace(-0.74, 0.74, 13))
    mu_d = np.array([e_d[bins == k].mean() for k in range(1, 13)])
    var_d = np.array([e_d[bins == k].var() for k in range(1, 13)])
    mu_q = np.array([e_q[bins == k].mean() for k in range(1, 13)])
    assert np.max(np.abs(mu_d)) < 0.01 * D and np.max(np.abs(var_d * 12 / D ** 2 - 1)) < 0.05
    assert abs(np.corrcoef(y, e_d)[0, 1]) < 0.01
    assert np.max(np.abs(mu_q)) > 0.1 * D                                    # deterministic: E[e|y] != 0
    yh = rng.standard_t(3, n) * 0.6                                         # heavy tail, overload
    u = (rng.random(n) - 0.5) * D
    e_o = uq(yh + u, c, b) - u - yh
    assert e_o.var() > 1.5 * D ** 2 / 12


def test_shared_dither_cross_covariance():
    """Remark 1.5: one dither vector shared by all items: Cov(e_i, e_j) = D^2 (1/12 - c(1-c)/2), c = frac((y_j-y_i)/D),
    so Var(e_i - e_j) = D^2 c (1 - c): errors of different items are NOT independent."""
    rng = np.random.default_rng(5); D = 0.5; b = 3; cc = 2.0
    u = (rng.random(400000) - 0.5) * D
    for frac in (0.0, 0.2, 0.5):
        yi, yj = 0.13, 0.13 + (1 + frac) * D
        ei = uq(yi + u, cc, b) - u - yi; ej = uq(yj + u, cc, b) - u - yj
        cov = np.mean((ei - ei.mean()) * (ej - ej.mean()))
        assert abs(cov - D ** 2 * (1 / 12 - frac * (1 - frac) / 2)) < 2e-3 * D ** 2 * 12


# ================================================================ §2 robust covariance
def nuc(M):
    return np.abs(np.linalg.eigvalsh((M + M.T) / 2)).sum()


def test_support_function_nuclear_ball():
    """Prop 2.1: sup_{S psd, ||S - S_hat||_* <= rho} tr(SC) = tr(S_hat C) + rho lambda_max(C), attained by
    S_hat + rho v v^T; also for singular S_hat and rank-deficient C; random feasible points never exceed it."""
    rng = np.random.default_rng(6)
    for trial in range(30):
        d = rng.integers(2, 7); Sh = rand_psd(d, rng.integers(1, d + 1), rng); C = rand_psd(d, rng.integers(1, d + 1), rng)
        rho = rng.uniform(0.1, 3)
        w, V = np.linalg.eigh(C); val = np.trace(Sh @ C) + rho * w[-1]
        Sstar = Sh + rho * np.outer(V[:, -1], V[:, -1])
        assert abs(np.trace(Sstar @ C) - val) < 1e-9 * max(1, val)
        assert nuc(Sstar - Sh) <= rho + 1e-9 and np.linalg.eigvalsh(Sstar).min() > -1e-9
        for _ in range(200):
            G = rng.standard_normal((d, d)); Dl = (G + G.T) / 2; Dl *= rng.uniform(0, rho) / nuc(Dl)
            assert np.trace((Sh + Dl) @ C) <= val + 1e-9                      # psd or not: the bound holds
        # every maximiser = S_hat + rho P, P psd, tr P = 1, range(P) in the top eigenspace (Prop 2.1 (b)):
        P = np.outer(V[:, 0], V[:, 0])                                     # bottom eigenvector: not a maximiser
        if w[-1] - w[0] > 1e-6:
            assert np.trace((Sh + rho * P) @ C) < val - 1e-9


def test_support_function_operator_ball_and_trace_constraint():
    """Prop 2.3: operator-norm ball => sup = tr(S_hat C) + rho tr(C) (attained at S_hat + rho I: the X17-type
    'S + rho I' shrinkage is the robust counterpart for that ball). Trace-preserving nuclear ball with S_hat >> 0:
    sup = tr(S_hat C) + (rho/2)(lambda_max - lambda_min), attained when S_hat - (rho/2) v_min v_min^T is psd."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        d = 4; Sh = rand_psd(d, d, rng) + 3 * np.eye(d); C = rand_psd(d, d, rng); rho = rng.uniform(0.1, 1.0)
        val_op = np.trace(Sh @ C) + rho * np.trace(C)
        assert abs(np.trace((Sh + rho * np.eye(d)) @ C) - val_op) < 1e-9 * val_op
        for _ in range(200):
            G = rng.standard_normal((d, d)); Dl = (G + G.T) / 2; Dl *= rho / np.abs(np.linalg.eigvalsh(Dl)).max()
            assert np.trace((Sh + Dl) @ C) <= val_op + 1e-9
        w, V = np.linalg.eigh(C); val_tr = np.trace(Sh @ C) + rho / 2 * (w[-1] - w[0])
        S2 = Sh + rho / 2 * (np.outer(V[:, -1], V[:, -1]) - np.outer(V[:, 0], V[:, 0]))
        assert np.linalg.eigvalsh(S2).min() > 0 and abs(np.trace(S2) - np.trace(Sh)) < 1e-9
        assert abs(np.trace(S2 @ C) - val_tr) < 1e-9 * val_tr
        for _ in range(200):
            G = rng.standard_normal((d, d)); Dl = (G + G.T) / 2; Dl -= np.trace(Dl) / d * np.eye(d)
            Dl *= rng.uniform(0, rho) / nuc(Dl)
            assert np.trace((Sh + Dl) @ C) <= val_tr + 1e-9


def test_mean_shift_inside_nuclear_ball():
    """Remark 2.4: ||m m^T - mh mh^T||_* <= ||m - mh|| (||m|| + ||mh||): a mean shift of radius r is inside the nuclear
    ball of radius r (2 ||mh|| + r); and sup over the mean ball <= (||C^1/2 mh|| + r sqrt(lambda_max))^2."""
    rng = np.random.default_rng(8)
    for _ in range(500):
        d = 5; m, mh = rng.standard_normal(d), rng.standard_normal(d)
        assert nuc(np.outer(m, m) - np.outer(mh, mh)) <= np.linalg.norm(m - mh) * (np.linalg.norm(m) + np.linalg.norm(mh)) + 1e-9
        C = rand_psd(d, 3, rng); r = np.linalg.norm(m - mh)
        assert m @ C @ m <= (np.sqrt(mh @ C @ mh) + r * np.sqrt(np.linalg.eigvalsh(C)[-1])) ** 2 + 1e-9


def _convex_tables(rng, d, bmax):
    """Random per-coordinate convex decreasing tables D_k(0..bmax) (positive)."""
    T = []
    for _ in range(d):
        g = np.sort(rng.uniform(0.01, 1, bmax))[::-1] * rng.uniform(0.2, 3)   # decreasing gains => convex
        T.append(np.r_[g.sum() + rng.uniform(0, .1), g.sum() + rng.uniform(0, .1) - np.cumsum(g)])
    return np.array(T)


def sweep_robust(a, T, budget, rho):
    """Prop 2.6: min sum a_k T_k(b_k) + rho max_k T_k(b_k) by threshold sweep + lower-bounded greedy (orthogonal A)."""
    d, nb = T.shape; best = (np.inf, None)
    for t in np.unique(T):
        lo = np.array([int(np.argmax(T[k] <= t + 1e-15)) if (T[k] <= t + 1e-15).any() else nb for k in range(d)])
        if (lo >= nb).any() or lo.sum() > budget:
            continue
        b = lo.copy()
        for _ in range(budget - lo.sum()):
            gains = [a[k] * (T[k, b[k]] - T[k, b[k] + 1]) if b[k] < nb - 1 else -np.inf for k in range(d)]
            k = int(np.argmax(gains))
            if not np.isfinite(gains[k]):
                break
            b[k] += 1
        if b.sum() != budget:
            continue
        obj = a @ T[np.arange(d), b] + rho * T[np.arange(d), b].max()
        if obj < best[0] - 1e-15:
            best = (obj, b)
    return best


def test_threshold_sweep_exact():
    """Prop 2.6: the threshold sweep with constrained greedy equals brute force (orthogonal A: lambda_max(C) = max_k D_k)."""
    rng = np.random.default_rng(9)
    for _ in range(150):
        d = rng.integers(2, 5); bmax = rng.integers(2, 5); T = _convex_tables(rng, d, bmax)
        a = rng.uniform(0, 2, d); budget = rng.integers(0, d * bmax + 1); rho = rng.uniform(0, 5)
        bf = min(a @ T[np.arange(d), np.array(c)] + rho * T[np.arange(d), np.array(c)].max()
                 for c in itertools.product(range(bmax + 1), repeat=d) if sum(c) == budget)
        sw = sweep_robust(a, T, budget, rho)[0]
        assert abs(sw - bf) < 1e-12 * max(1, bf)


def test_orthogonal_lambda_max_and_nonorthogonal_bounds():
    """Cor 2.5: A orthogonal => lambda_max(A^-1 D A^-T) = max_k D_k; general A: max D / ||A||^2 <= lambda_max <=
    ||A^-1||^2 max D; and lambda_max(A^-1 diag(D) A^-T) is convex and coordinatewise non-decreasing in D."""
    rng = np.random.default_rng(10)
    for _ in range(100):
        d = 5; Dv = rng.uniform(0.01, 2, d)
        O, _ = np.linalg.qr(rng.standard_normal((d, d)))
        assert abs(np.linalg.eigvalsh(O.T @ np.diag(Dv) @ O)[-1] - Dv.max()) < 1e-12
        A = rng.standard_normal((d, d)); Ai = np.linalg.inv(A)
        lam = lambda D: np.linalg.eigvalsh(Ai @ np.diag(D) @ Ai.T)[-1]
        l = lam(Dv); sa = np.linalg.svd(A, compute_uv=False)
        assert Dv.max() / sa[0] ** 2 <= l + 1e-9 and l <= Dv.max() / sa[-1] ** 2 + 1e-9
        D2 = rng.uniform(0.01, 2, d)
        assert lam((Dv + D2) / 2) <= (lam(Dv) + lam(D2)) / 2 + 1e-12
        assert lam(np.maximum(Dv, D2)) >= max(lam(Dv), lam(D2)) - 1e-12


def _diag_model(A, Sx, Sq, bits):
    """Repository diagonal model sum_k a_k s_k delta(b_k) for transform A (rows = axes)."""
    Ai = np.linalg.inv(A); s = np.diag(A @ Sx @ A.T); a = np.diag(Ai.T @ Sq @ Ai)
    return float(np.sum(a * s * DELTAS[bits]))


def test_scale_invariance_and_nonconvexity_in_A():
    """Prop 2.7: (a) the encoder with clip proportional to sigma_k is invariant to A -> Lambda A (positive diagonal):
    the reconstruction x_hat is unchanged, so are the exact score errors; (b) the diagonal-model objective is invariant
    too and is NOT convex in A (explicit midpoint violation)."""
    rng = np.random.default_rng(11); d = 4; n = 5000
    X = rng.standard_normal((n, d)) @ rng.standard_normal((d, d)); mu = X.mean(0)
    A = rng.standard_normal((d, d)); bits = np.array([3, 2, 1, 2]); Lam = np.diag(rng.uniform(0.2, 5, d))

    def recon(A):
        Y = (X - mu) @ A.T; c = ALPHAS[bits] * Y.std(0)
        return uq_cols(Y, c, bits) @ np.linalg.inv(A).T + mu
    assert np.max(np.abs(recon(A) - recon(Lam @ A))) < 1e-9
    Sx = np.cov(X.T); Sq = rand_psd(d, d, rng)
    assert abs(_diag_model(A, Sx, Sq, bits) - _diag_model(Lam @ A, Sx, Sq, bits)) < 1e-9 * _diag_model(A, Sx, Sq, bits)
    viol = 0
    for _ in range(200):
        A0, A1 = rng.standard_normal((d, d)), rng.standard_normal((d, d))
        f0, f1, fm = (_diag_model(M, Sx, Sq, bits) for M in (A0, A1, (A0 + A1) / 2))
        viol += fm > (f0 + f1) / 2 + 1e-9
    assert viol > 0


def test_matrix_bernstein_generalisation():
    """Prop 2.8: unit-norm queries (L = 1), ||Sigma_hat - Sigma||_op <= sqrt(2 L ||Sigma|| l / m) + 2 L l / (3m),
    l = log(2d/delta), with probability >= 1 - delta (here: in every one of 40 trials), and the uniform risk bound
    |tr((Sigma_hat - Sigma) C)| <= ||Sigma_hat - Sigma||_op tr C for psd C."""
    rng = np.random.default_rng(12); d, m, delta = 20, 400, 0.05
    Lc = rng.standard_normal((d, d)) * np.linspace(1, 0.1, d)

    def draw(k):
        Z = rng.standard_normal((k, d)) @ Lc.T + 0.5; return Z / np.linalg.norm(Z, axis=1, keepdims=True)
    P = draw(400000); Sig = P.T @ P / len(P)
    ln = np.log(2 * d / delta); s = np.linalg.eigvalsh(Sig)[-1]
    bound = np.sqrt(2 * s * ln / m) + 2 * ln / (3 * m)
    for _ in range(40):
        Q = draw(m); Dl = Q.T @ Q / m - Sig; dev = np.abs(np.linalg.eigvalsh(Dl)).max()
        assert dev <= bound
        C = rand_psd(d, 5, rng); assert abs(np.trace(Dl @ C)) <= dev * np.trace(C) + 1e-12


# ================================================================ §3 pair inversion
def test_pair_bound_gaussian_and_dither_sums():
    """Lemma 3.1 holds for Gaussian errors and for a weighted sum of independent uniform (dither) errors with
    v = variance (uniform is strictly sub-Gaussian: sinh(x)/x <= exp(x^2/6))."""
    xs = np.linspace(1e-3, 40, 4000)
    assert np.all(np.log(np.sinh(xs) / xs) <= xs ** 2 / 6 + 1e-12)
    rng = np.random.default_rng(13); N = 400000
    for x in (0.5, 1, 2, 3):
        assert ndtr(-x) <= np.exp(-x * x / 2)
    w = np.array([1.0, 0.7, 0.4, 0.2, 0.1])                                 # q'_k weights, 2 items
    U = (rng.random((N, 5)) - 0.5) @ w - (rng.random((N, 5)) - 0.5) @ w       # eta_i - eta_j, D = 1
    v = 2 * (w ** 2).sum() / 12
    for x in (0.5, 1, 1.5, 2, 2.5):
        p = np.mean(U <= -x * np.sqrt(v)); se = np.sqrt(p * (1 - p) / N) + 1 / N
        assert p <= np.exp(-x * x / 2) + 3 * se


def test_pair_bound_fails_heavy_tails():
    """Counterexamples (§3.5): Student-t(3) and Laplace errors scaled to variance v violate exp(-m^2/(2v)) at large
    m/sqrt(v) (they are not sub-Gaussian with proxy v; t3 is not sub-Gaussian at all)."""
    x = 4.0
    p_t3 = student_t.sf(x * np.sqrt(3.0), 3)                  # t3 has variance 3
    assert p_t3 > 5 * np.exp(-x * x / 2)
    x = 6.0
    p_lap = laplace.sf(x * np.sqrt(2.0))                      # Laplace(b=1): variance 2, m = x sqrt(2)
    assert abs(p_lap - 0.5 * np.exp(-x * np.sqrt(2.0))) < 1e-15
    assert p_lap > 5 * np.exp(-x * x / 2)


def test_correlated_errors_corrected_variance():
    """Lemma 3.3: with cross-correlated item errors the pair variance is q'^T (M_i + M_j - 2 M_ij) q'. Positively
    correlated errors: the naive v (independence) is valid but loose. Negatively correlated errors: the naive v is too
    small and the naive bound is violated, the corrected one is not."""
    rng = np.random.default_rng(14); N = 1_000_000
    for r in (0.6, -0.6):
        e = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], N); xi = e[:, 0] - e[:, 1]
        v_naive, v_corr = 2.0, 2.0 - 2 * r
        m = 6.0
        p = np.mean(xi <= -m); se = np.sqrt(p * (1 - p) / N) + 1 / N
        assert p <= np.exp(-m * m / (2 * v_corr)) + 3 * se
        if r < 0:
            assert p > np.exp(-m * m / (2 * v_naive)) * 1.5           # naive bound violated
        else:
            assert np.exp(-m * m / (2 * v_naive)) > 10 * p                 # naive bound loose


def _simulate_query(rng, n=3000, K=10, sigma=0.05, nrep=400, corr=0.0):
    s = np.sort(rng.standard_normal(n))[::-1] * 0.3
    lost = []
    for _ in range(nrep):
        e = sigma * (np.sqrt(1 - corr) * rng.standard_normal(n) + np.sqrt(corr) * rng.standard_normal())
        top = np.argpartition(-(s + e), K - 1)[:K]
        lost.append(K - np.sum(top < K))
    return s, np.mean(lost)


def pair_union(s, K, v):
    m = s[:K, None] - s[None, K:]
    return np.minimum(1, np.exp(-m * m / (2 * v)).sum(1)).sum()


def split_bound(s, K, v, grid=64):
    """Prop 3.4: P(i lost) <= min_u [exp(-u^2 / (2 v1)) + sum_j exp(-(m_ij - u)^2 / (2 v1))], v1 = v / 2 (per item)."""
    v1 = v / 2; tot = 0.0
    for i in range(K):
        m = s[i] - s[K:]; best = 1.0
        for u in np.linspace(0, m.min(), grid):
            best = min(best, np.exp(-u * u / (2 * v1)) + np.exp(-(m - u) ** 2 / (2 * v1)).sum())
        tot += best
    return tot


def cond_union(s, K, sigma, nodes=80):
    """Prop 3.5 (independent Gaussian item errors, sd sigma): P(i lost) <= E_Z[min(1, sum_j Phibar((m_ij + sigma Z)/sigma))]."""
    z, w = np.polynomial.hermite_e.hermegauss(nodes); w = w / w.sum(); tot = 0.0
    for i in range(K):
        m = s[i] - s[K:]
        tot += w @ np.minimum(1, ndtr(-(m[None, :] + sigma * z[:, None]) / sigma).sum(1))
    return tot


def test_union_split_conditional_bounds_hold():
    """Thm 3.2 / Prop 3.4 / Prop 3.5: E[#lost of top-K] <= capped pair-union bound and <= split bound (also with a shared
    error component: the split bound needs only marginal tails); <= the conditional union bound for independent
    Gaussian errors, which is much tighter than the pair-union bound when many competitors sit near the boundary."""
    rng = np.random.default_rng(15); K = 10
    for sigma, corr in ((0.02, 0.0), (0.05, 0.0), (0.05, 0.5)):
        s, act = _simulate_query(rng, sigma=sigma, corr=corr)
        v = 2 * sigma ** 2
        pu, sp = pair_union(s, K, v), split_bound(s, K, v)
        assert act <= pu + 0.05 and act <= sp + 0.05
        if corr == 0:
            cu = cond_union(s, K, sigma)
            assert act <= cu + 0.05 and cu <= pu + 1e-9
    s, act = _simulate_query(rng, n=20000, sigma=0.01, nrep=100)
    cu, pu = cond_union(s, K, 0.01), pair_union(s, K, 2e-4)
    assert act <= cu + 0.05 and cu < 0.6 * pu


def test_split_vs_pair_exponents():
    """§3.4: N competitors at the same margin m, per-item proxy 1 (pair proxy 2). Exponents: split (m^2 - 2 lnN)^2/(8 m^2)
    vs pair m^2/4 - ln N; the split bound is better only near the threshold m^2 ~ 4 ln N, where the capped pair-union
    bound is ~1 (here m^2 = 3.8 ln N: pair-union trivial, split < 1); for larger margins the pair-union bound wins."""
    N = 1000; lnN = np.log(N)
    def pair(m): return N * np.exp(-m * m / 4)
    def split(m): return min(np.exp(-u * u / 2) + N * np.exp(-(m - u) ** 2 / 2) for u in np.linspace(0, m, 4001))
    m_in = np.sqrt(3.8 * lnN); m_out = np.sqrt(6.0 * lnN)
    assert pair(m_in) > 1 > split(m_in) and split(m_out) > 2 * pair(m_out)


def test_dense_boundary_integrals():
    """§3.6: int_0^inf Phi(-x) dx = phi(0) = 1/sqrt(2 pi); int_0^inf exp(-x^2/2) dx = sqrt(pi/2) (ratio pi);
    int_0^inf u Phi(-u) du = 1/4."""
    from scipy.integrate import quad
    assert abs(quad(lambda x: ndtr(-x), 0, np.inf)[0] - 1 / np.sqrt(2 * np.pi)) < 1e-9
    assert abs(quad(lambda x: np.exp(-x * x / 2), 0, np.inf)[0] / quad(lambda x: ndtr(-x), 0, np.inf)[0] - np.pi) < 1e-7
    assert abs(quad(lambda x: x * ndtr(-x), 0, np.inf)[0] - 0.25) < 1e-9


# ================================================================ §4 MSRQ objective
def test_phi_curvature_in_v():
    """Lemma 4.1: f(v) = Phi(-m/sqrt v): f'(v) = phi(x) x / (2v), f''(v) = phi(x) x (x^2 - 3) / (4 v^2), x = m/sqrt v
    (convex for x > sqrt 3, concave for x < sqrt 3)."""
    m = 1.0
    for v in (0.05, 0.2, 1 / 3, 0.5, 2.0):
        x = m / np.sqrt(v); h = 1e-4 * v
        f = lambda vv: ndtr(-m / np.sqrt(vv))
        d1 = (f(v + h) - f(v - h)) / (2 * h); d2 = (f(v + h) - 2 * f(v) + f(v - h)) / h ** 2
        assert abs(d1 - norm.pdf(x) * x / (2 * v)) < 1e-6 * max(1, abs(d1))
        assert abs(d2 - norm.pdf(x) * x * (x * x - 3) / (4 * v * v)) < 1e-3 * max(1, abs(d2))


def _risk(Dvec, Qp, Mg):
    v = 2 * (Qp ** 2) @ Dvec
    return np.mean((ndtr(-Mg / np.sqrt(v)[:, None])).sum(1))


def test_gradient_is_reweighted_second_moment():
    """Prop 4.2: dL/dD_k = 2 E_q[g_q q'_k^2], g_q = sum_pairs phi(x) x / (2 v_q): the linearisation of L in D is
    2 E[g] * sum_k (Sigma_w)'_kk D_k with Sigma_w = E[g q q^T] / E[g] (here in code coordinates)."""
    rng = np.random.default_rng(16); d, nq = 5, 40
    Qp = rng.standard_normal((nq, d)); Mg = np.abs(rng.standard_normal((nq, 6))) * 0.5; Dv = rng.uniform(0.05, 0.5, d)
    v = 2 * (Qp ** 2) @ Dv; x = Mg / np.sqrt(v)[:, None]
    g = (norm.pdf(x) * x / (2 * v[:, None])).sum(1)
    grad = 2 * (g[:, None] * Qp ** 2).mean(0)
    for k in range(d):
        e = np.zeros(d); e[k] = 1e-6
        fd = (_risk(Dv + e, Qp, Mg) - _risk(Dv - e, Qp, Mg)) / 2e-6
        assert abs(fd - grad[k]) < 1e-5 * max(1, abs(fd))
    Sw = (g[:, None, None] * Qp[:, :, None] * Qp[:, None, :]).sum(0) / g.sum()
    assert np.allclose(grad, 2 * g.mean() * np.diag(Sw))


def greedy_w(w, total, delt, bmax):
    """Greedy marginal allocation on weights w (reference implementation of qvs.core.allocate_bits, ties: lowest k)."""
    b = np.zeros(len(w), int)
    for _ in range(total):
        gains = [w[i] * (delt[b[i]] - delt[b[i] + 1]) if b[i] < bmax else -np.inf for i in range(len(w))]
        b[int(np.argmax(gains))] += 1
    return b


def test_irls_counterexample_cycles_and_increases_loss():
    """Prop 4.4 (no guarantee, counterexample): d = 2, q' in {e1, e2}, one boundary pair per query with margins
    (0.8, 1.5), D(b) = 4^-b, 4 bits. Start (2,2) is the optimum; the undamped IRLS step moves to (4,0) and then
    cycles (4,0) <-> (0,4) with 12-24x the optimal loss."""
    delt = 4.0 ** -np.arange(9); M = np.array([0.8, 1.5])
    L = lambda b: float(ndtr(-M / np.sqrt(2 * delt[b])).sum() / 2)
    g = lambda b: norm.pdf(M / np.sqrt(2 * delt[b])) * (M / np.sqrt(2 * delt[b])) / (2 * 2 * delt[b])
    b = greedy_w(np.ones(2), 4, delt, 4); hist = [tuple(b)]
    for _ in range(4):
        b = greedy_w(g(b), 4, delt, 4); hist.append(tuple(int(t) for t in b))
    assert hist == [(2, 2), (4, 0), (0, 4), (4, 0), (0, 4)]
    best = min(L(np.array(c)) for c in itertools.product(range(5), repeat=2) if sum(c) == 4)
    assert abs(L(np.array([2, 2])) - best) < 1e-15 and L(np.array([4, 0])) > 10 * best


def test_irls_monotone_in_concave_regime():
    """Prop 4.3: if every boundary pair has m <= sqrt(3 v_q) on the whole feasible set, L is concave in D, the linearised
    problem is a majoriser and the exact (greedy) IRLS step never increases L."""
    rng = np.random.default_rng(17); delt = 4.0 ** -np.arange(5)
    checked = 0
    for _ in range(300):
        d, nq, tot = 3, 4, 5
        Qp = rng.standard_normal((nq, d)); s = np.exp(rng.standard_normal(d))
        vmin = 2 * (Qp ** 2) @ (s * delt[4])
        Mg = rng.uniform(0, 1, (nq, 3)) * np.sqrt(3 * vmin)[:, None]
        L = lambda b: _risk(s * delt[b], Qp, Mg)
        b = greedy_w((Qp ** 2).mean(0) * s, tot, delt, 4); prev = L(b)
        for _ in range(5):
            v = 2 * (Qp ** 2) @ (s * delt[b]); x = Mg / np.sqrt(v)[:, None]
            assert np.all(x <= np.sqrt(3) + 1e-12)
            g = (norm.pdf(x) * x / (2 * v[:, None])).sum(1)
            b = greedy_w((g[:, None] * Qp ** 2).mean(0) * s, tot, delt, 4); cur = L(b)
            assert cur <= prev + 1e-12; prev = cur; checked += 1
    assert checked > 0


def test_greedy_on_margin_risk_not_exact():
    """§4.4: L(b) is not separable; greedy marginal allocation applied to L directly is suboptimal on this instance
    (found by random search, fixed here)."""
    delt = 4.0 ** -np.arange(9)
    Qp = np.array([[-0.92639383, -0.16512676, -1.38339045], [0.66926727, 2.48688285, 0.45882325],
                   [-1.04290314, -0.27118551, -1.55543794]])
    Mg = np.array([[0.31435485, 0.42232436], [0.49064598, 0.85889636], [0.24903021, 0.96267664]])
    s = np.array([0.49619073, 0.42138852, 1.05592364])
    L = lambda b: _risk(s * delt[np.asarray(b)], Qp, Mg)
    b = np.zeros(3, int)
    for _ in range(6):
        cand = [(L(b + np.eye(3, dtype=int)[i]), i) for i in range(3) if b[i] < 4]
        b[min(cand)[1]] += 1
    best = min((L(np.array(c)), c) for c in itertools.product(range(5), repeat=3) if sum(c) == 6)
    assert tuple(b) == (1, 2, 3) and best[1] == (2, 1, 3) and L(b) > best[0] + 0.02


# ================================================================ §5 bit allocation
def brute(tables, total):
    d, nb = tables.shape
    return min(sum(tables[k, c[k]] for k in range(d)) for c in itertools.product(range(nb), repeat=d) if sum(c) == total)


def greedy_tables(tables, total):
    d, nb = tables.shape; b = np.zeros(d, int)
    for _ in range(total):
        gains = [tables[k, b[k]] - tables[k, b[k] + 1] if b[k] < nb - 1 else -np.inf for k in range(d)]
        b[int(np.argmax(gains))] += 1
    return b


def dp_tables(tables, total):
    """Exact DP over the budget for ANY separable tables (Remark 5.2)."""
    d, nb = tables.shape; INF = np.inf; F = np.full(total + 1, INF); F[0] = 0.0
    for k in range(d):
        G = np.full(total + 1, INF)
        for used in range(total + 1):
            if F[used] < INF:
                for c in range(min(nb - 1, total - used) + 1):
                    G[used + c] = min(G[used + c], F[used] + tables[k, c])
        F = G
    return F[total]


def test_greedy_exact_vs_bruteforce():
    """Thm 5.1: greedy marginal allocation is exact for separable convex decreasing tables (qvs.core.allocate_bits with
    w >= 0 and the convex delta table; and general per-coordinate convex tables); DP equals brute force too."""
    rng = np.random.default_rng(18)
    for _ in range(200):
        d = rng.integers(1, 5); bmax = rng.integers(1, 5); total = rng.integers(0, d * bmax + 1)
        w = rng.uniform(0, 3, d) * (rng.random(d) > 0.2)
        b = allocate_bits(w, total, DELTAS, bmax)
        tab = w[:, None] * DELTAS[None, :bmax + 1]
        assert b.sum() == total and abs(sum(tab[k, b[k]] for k in range(d)) - brute(tab, total)) < 1e-12
        T = _convex_tables(rng, d, bmax)
        bg = greedy_tables(T, total)
        assert abs(sum(T[k, bg[k]] for k in range(d)) - brute(T, total)) < 1e-12
        assert abs(dp_tables(T, total) - brute(T, total)) < 1e-12


def test_greedy_fails_nonconvex_and_repo_guard():
    """Remark 5.2: with a non-convex table greedy can be suboptimal (explicit instance); allocate_bits refuses such a
    table; DP stays exact."""
    T = np.array([[1.0, 0.95, 0.0], [1.0, 0.5, 0.45]])                         # coordinate 0: gains 0.05 then 0.95
    bg = greedy_tables(T, 2)
    assert sum(T[k, bg[k]] for k in range(2)) > brute(T, 2) + 0.4
    assert abs(dp_tables(T, 2) - brute(T, 2)) < 1e-12
    with pytest.raises(ValueError):
        allocate_bits(np.ones(2), 2, np.array([1.0, 0.95, 0.0]), 2)
