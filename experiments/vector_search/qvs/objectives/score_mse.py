"""Exact score-MSE identity of a linear code (HANDOFF_RESEARCH §1.3; THEORY_R5).

Code: y = (x - mu) A^T, y_hat = y + e, estimate s_hat = q^T mu + (A^-T q)^T y_hat, so s_hat - q^T x = q'^T e with
q' = A^-T q. Over any finite set of queries Q and items X (all pairs, uniform weights):
    E_{q,x}[(q^T x - s_hat)^2] = E_q q'^T M_e q' = tr(Sq A^-1 M_e A^-T) = sum_{kl} G_kl M_kl,
with Sq = E q q^T (uncentred, the same queries), M_e = E_x e e^T (FULL error second moment = cov + bias bias^T, the
same items) and G = Ainv^T Sq Ainv = E q' q'^T (Ainv = A^-1). The identity is exact (no independence assumption:
queries and items are crossed). The diagonal approximation keeps diag(M_e) only: sum_k G_kk M_kk.
"""
from __future__ import annotations
import numpy as np

F64 = np.float64


def query_metric(Sq, Ainv):
    """G = E q' q'^T = Ainv^T Sq Ainv (Ainv = enc.Ainv, q' = q @ Ainv)."""
    Ai = np.asarray(Ainv, F64); G = Ai.T @ np.asarray(Sq, F64) @ Ai
    return (G + G.T) / 2.0


def error_moments(Y, Yh, chunk=65536):
    """Full error moments of a code from true / decoded code coordinates (rows = items), chunked, float64:
    bias = E e, M = E e e^T (bias included), cov = M - bias bias^T, diag = diag(M)."""
    n, d = np.shape(Y)
    if n == 0:
        raise ValueError("no rows")
    M = np.zeros((d, d)); s = np.zeros(d)
    for a in range(0, n, chunk):
        E = np.asarray(Yh[a:a + chunk], F64) - np.asarray(Y[a:a + chunk], F64)
        M += E.T @ E; s += E.sum(0)
    M /= n; b = s / n
    return dict(bias=b, M=M, cov=M - np.outer(b, b), diag=np.diag(M).copy(), n=int(n))


def score_mse_identity(Sq, Ainv, M):
    """tr(Sq A^-1 M A^-T): full M (d, d) or diagonal M (d,) (the diagonal approximation)."""
    G = query_metric(Sq, Ainv); M = np.asarray(M, F64)
    return float(np.diag(G) @ M) if M.ndim == 1 else float((G * M).sum())


def score_mse_mc(Q, Ainv, Y, Yh, chunk=8192):
    """Direct mean over all (query, item) pairs of (q'^T e)^2 (float64): the left-hand side of the identity."""
    Qm = np.asarray(Q, F64) @ np.asarray(Ainv, F64); tot = 0.0; n = len(Y)
    for a in range(0, n, chunk):
        E = np.asarray(Yh[a:a + chunk], F64) - np.asarray(Y[a:a + chunk], F64)
        tot += float(((Qm @ E.T) ** 2).sum())
    return tot / (len(Qm) * n)


def offdiag_share(M):
    """||M - diag(M)||_F^2 / ||M||_F^2 (0 when M = 0)."""
    M = np.asarray(M, F64); f = float((M * M).sum())
    return float(f - (np.diag(M) ** 2).sum()) / f if f > 0 else 0.0


def decompose(Sq, Ainv, mom):
    """Score-level decomposition of the error: full identity, diagonal approximation, bias part (q'^T b)^2 averaged and
    the share of the off-diagonal terms 1 - diag / full (None when full <= 0, rule A2)."""
    G = query_metric(Sq, Ainv); full = float((G * mom["M"]).sum()); dg = float(np.diag(G) @ mom["diag"])
    bias = float(mom["bias"] @ G @ mom["bias"])
    ok = full > 1e-300
    return dict(mse_full=full, mse_diag=dg, mse_bias=bias, offdiag_score_share=(1.0 - dg / full) if ok else None,
                bias_score_share=(bias / full) if ok else None)
