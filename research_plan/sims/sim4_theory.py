"""Numerical checks of the theory claims.
T1: min_{G>0} tr(G Sx) tr(G^-1 Sq) = (sum_i sqrt(mu_i))^2 = ||Sx^1/2 Sq^1/2||_*^2, attained at G = Sx^-1 # Sq.
T2 (high rate): for invertible A, prod_i a_i s_i >= det(Sx) det(Sq), equality iff A jointly diagonalises
    (Hadamard). So any joint-diagonalising basis is high-rate optimal; waterfilling adds the AM/GM gap.
T3 (Jensen/selection): for E[sigma^2] fixed, expected # false positives sum_j Phi((s_j - tau)/sigma_j) over items below
    threshold is minimised by equal sigma_j when (tau - s_j) > sqrt(3) sigma_j (convexity in sigma^2)."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
rng = np.random.default_rng(1); d = 12
def rpsd(d):
    A = rng.standard_normal((d, d)); return A @ A.T / d + 0.05 * np.eye(d)
def sqrtm(S, p=0.5):
    w, V = np.linalg.eigh(S); return (V * w ** p) @ V.T
Sx, Sq = rpsd(d), rpsd(d)
mu = np.linalg.eigvalsh(sqrtm(Sq) @ Sx @ sqrtm(Sq))
bound = np.sum(np.sqrt(mu)) ** 2
nuc = np.sum(np.linalg.svd(sqrtm(Sx) @ sqrtm(Sq), compute_uv=False)) ** 2
Six = np.linalg.inv(Sx); G = sqrtm(Six) @ sqrtm(sqrtm(Sx) @ Sq @ sqrtm(Sx)) @ sqrtm(Six)
f = lambda G: np.trace(G @ Sx) * np.trace(np.linalg.inv(G) @ Sq)
best = np.inf
for t in range(300):  # random local search around G
    P = rng.standard_normal((d, d)) * 0.05; Gp = G + (P + P.T)
    if np.all(np.linalg.eigvalsh(Gp) > 0): best = min(best, f(Gp))
print("T1 bound=%.6f nuclear^2=%.6f f(geomean)=%.6f min(perturbed)=%.6f identity=%.6f whiten(d*tr(SxSq))=%.6f"
      % (bound, nuc, f(G), best, f(np.eye(d)), d * np.trace(Sx @ Sq)))
# T2
def prod_as(A):
    Ai = np.linalg.inv(A); s = np.diag(A @ Sx @ A.T); a = np.diag(Ai.T @ Sq @ Ai); return np.prod(a * s)
dets = np.linalg.det(Sx) * np.linalg.det(Sq)
H = sqrtm(Sq); w, U = np.linalg.eigh(H @ Sx @ H); W = U.T @ H
vals = [prod_as(rng.standard_normal((d, d))) / dets for _ in range(2000)]
print("T2 joint basis ratio=%.6f ; random A ratios: min=%.4f median=%.3g (all>=1: %s)" % (prod_as(W) / dets, min(vals), np.median(vals), min(vals) >= 1 - 1e-9))
# T3: false positives below threshold, fixed mean variance
gaps = rng.exponential(3.0, 200_000) + 0.5  # tau - s_j > 0 for non-neighbours (units of base sigma)
s2 = 1.0
for spread in [0.0, 0.5, 1.0, 2.0]:
    v = rng.lognormal(0, spread, gaps.size); v = v / v.mean() * s2
    fp = norm.sf(gaps / np.sqrt(v)).sum()
    print("T3 heteroscedasticity lognormal sd=%.1f  E[sigma^2]=%.2f  expected false positives=%.1f" % (spread, v.mean(), fp))
