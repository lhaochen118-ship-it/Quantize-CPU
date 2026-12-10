"""Unit tests for qvs.sa (run: python -m pytest experiments/vector_search/sa_runs/tests -q)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from qvs.core import second_moment, gaussian_clip_table
from qvs.methods import build
from qvs.sa import topk, recall_rows, gather_scores, scaled, build_any, boundary_sigma, tier_assign, decomposition, union_bounds

rng = np.random.default_rng(0)
X = rng.standard_normal((5000, 16)).astype(np.float32); Q = rng.standard_normal((300, 16)).astype(np.float32)


def test_topk_bruteforce():
    S = Q @ X.T; ref = np.argsort(-S, 1, kind="stable")[:, :50]
    I, V = topk(Q, X, 50, qchunk=64, xchunk=777)
    assert (recall_rows(I, ref, 50) == 50).all()
    assert np.allclose(V, np.take_along_axis(S, I, 1), atol=1e-5)
    I2, V2 = topk(Q, X, 50, off=np.ones(len(Q)))
    assert np.allclose(V2, V + 1, atol=1e-5)


def test_gather_scores():
    idx = rng.integers(0, len(X), (len(Q), 7))
    assert np.allclose(gather_scores(Q, X, idx), np.einsum("md,mld->ml", Q, X[idx]), atol=1e-4)


def test_kappa1_identical_and_scaling():
    mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Q); al, de = gaussian_clip_table(8, 200_000)
    for m in ("rand", "pca_qaware", "iso_identity"):
        a = build(m, Sx, Sq, mu, 3, al, de, np.random.default_rng(1)).encode(X)
        e = scaled(build_any(m, Sx, Sq, mu, 3, al, de, np.random.default_rng(1)), 1.0)
        assert np.array_equal(a, e.encode(X))
        e2 = scaled(build_any(m, Sx, Sq, mu, 3, al, de, np.random.default_rng(1)), 2.0)
        assert np.allclose(e2.scale, 2 * e.scale)


def test_ridge_and_jointbnd_build():
    mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Q); al, de = gaussian_clip_table(8, 200_000)
    e = build_any("iso_geomean_ridge", Sx, Sq, mu, 2, al, de, np.random.default_rng(0)); assert np.isfinite(e.encode(X)).all()
    e = build_any("joint_bnd", Sx, Sq, mu, 2, al, de, np.random.default_rng(0), {"joint_bnd_weights": lambda W: np.ones(16)})
    assert e.bits.sum() == 32


def test_boundary_sigma_pure_noise():
    s = -np.sort(-rng.standard_normal((400, 300)), 1); e = 0.1 * rng.standard_normal(s.shape)
    sb, beta, rs = boundary_sigma(s, e)
    assert abs(np.median(sb) - 0.1) < 0.01 and abs(np.median(beta)) < 0.05
    sb2, beta2, _ = boundary_sigma(s, e + 0.5 * s)                # linear shrinkage is removed and rescaled
    assert abs(np.median(beta2) - 0.5) < 0.05 and abs(np.median(sb2) - 0.1 / 1.5) < 0.01


def test_union_bounds_and_decomposition_run():
    s = -np.sort(-rng.standard_normal((50, 300)), 1).astype(np.float32); e = (0.05 * rng.standard_normal(s.shape)).astype(np.float32)
    ub = union_bounds(s, e); assert 0 <= ub["inversions_per_k"] and ub["cantelli"] <= 1 and ub["markov"] <= 1
    S = rng.standard_normal((40, 2000)).astype(np.float32)
    d = decomposition(S, S + 0.0, 10, np.random.default_rng(0)); assert d["r_act"] == 1.0 and d["r_perm"] == 1.0


def test_tier_assign():
    sc = rng.random(1000); b = tier_assign(sc, 1000, (1, 4, 0.25))
    assert b.mean() == 1 + 3 * 0.25 and (b[np.argsort(-sc)[:250]] == 4).all()


def test_cached_clip_table():
    from sa_runs.data import clip_table
    a, d = clip_table(); a2, d2 = gaussian_clip_table(8)
    assert np.allclose(a, a2) and np.allclose(d, d2)
