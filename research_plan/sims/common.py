import os, sys, numpy as np
# Point QVS_PATH at experiments/vector_search of the cpu-research branch.
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("QVS_PATH", os.path.join(_here, "..", "..", "experiments", "vector_search")))
from qvs.core import random_orthogonal, second_moment, gaussian_clip_table, allocate_bits, recall_at, Encoder, eig_desc
from qvs.methods import build, predicted_mse, joint_basis

def make_data(n=100_000, d=64, m_learn=20_000, m_test=1000, seed=0, a_x=1.0, a_q=1.5, overlap=0.3, lognorm=0.25):
    """Anisotropic base with norm heterogeneity; OOD queries with different covariance basis/spectrum."""
    rng = np.random.default_rng(seed)
    Ux = random_orthogonal(d, rng); Uq = random_orthogonal(d, rng)
    # queries' basis = mix of data basis and random basis (overlap=1 -> same basis)
    M = overlap * Ux + (1 - overlap) * Uq
    Qb, _ = np.linalg.qr(M.T); Uq = Qb.T
    lx = np.arange(1, d + 1, dtype=float) ** (-a_x)
    lq = np.arange(1, d + 1, dtype=float) ** (-a_q)
    X = (rng.standard_normal((n, d)) * np.sqrt(lx)) @ Ux
    X *= np.exp(lognorm * rng.standard_normal((n, 1)))
    X += 0.3 * np.sqrt(lx.sum() / d) * rng.standard_normal(d)  # common mean offset
    def q(m):
        Q = (rng.standard_normal((m, d)) * np.sqrt(lq)) @ Uq
        return Q
    return X.astype(np.float32), q(m_learn).astype(np.float32), q(m_test).astype(np.float32)

def exact_topk(Q, X, k):
    S = Q @ X.T
    p = np.argpartition(-S, k - 1, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(S, p, 1), 1)
    return np.take_along_axis(p, o, 1), S

def est_topk(S_hat, k):
    p = np.argpartition(-S_hat, k - 1, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(S_hat, p, 1), 1)
    return np.take_along_axis(p, o, 1)
