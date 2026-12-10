import numpy as np, itertools, sys
sys.path.insert(0, "/home/user/qvs")
from qvs.core import *
from qvs.methods import build, predicted_mse, leanvec_ood_projection

def test_uq_levels():
    for b in range(1, 6):
        x = np.linspace(-10, 10, 100001)
        y = uq(x, 2.0, b)
        assert len(np.unique(np.round(y, 9))) == 2 ** b
        assert np.all(np.abs(y) <= 2.0)
        inside = np.abs(x) < 2.0
        assert np.max(np.abs(x[inside] - y[inside])) <= 2 * 2.0 / 2 ** b / 2 + 1e-9

def test_quantize_codes_matches_uq():
    rng = np.random.default_rng(1)
    Y = rng.standard_normal((1000, 6)).astype(np.float32)
    bits = np.array([0, 1, 2, 3, 4, 8]); sc = np.array([0, 1.5, 2, 2.3, 2.7, 4.0])
    codes, Yh = quantize_codes(Y, bits, sc)
    for j, b in enumerate(bits):
        ref = np.zeros(1000) if b == 0 else uq(Y[:, j].astype(np.float64), sc[j], b)
        assert np.allclose(Yh[:, j], ref, atol=1e-5)
        assert codes[:, j].max() < max(2 ** b, 1)

def test_allocation_exact_small():
    deltas = np.array([1.0, 0.36, 0.12, 0.037, 0.0115])
    rng = np.random.default_rng(2)
    for _ in range(30):
        w = rng.exponential(size=4); tot = int(rng.integers(0, 17))
        b = allocate_bits(w, tot, deltas, 4)
        best = min((sum(w[i] * deltas[c[i]] for i in range(4)), c)
                   for c in itertools.product(range(5), repeat=4) if sum(c) == tot)
        assert abs(sum(w[i] * deltas[b[i]] for i in range(4)) - best[0]) < 1e-12

def test_orthogonal():
    T = random_orthogonal(50, np.random.default_rng(3))
    assert np.allclose(T @ T.T, np.eye(50), atol=1e-10)

def test_topk():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((5000, 16)).astype(np.float32); Q = rng.standard_normal((50, 16)).astype(np.float32)
    ref = np.argsort(-(Q @ X.T), 1)[:, :10]
    got = topk_ip(Q, X, 10, chunk_q=7, chunk_x=777)
    assert np.array_equal(ref, got)

def test_encoder_8bit_near_exact_and_prediction():
    rng = np.random.default_rng(5)
    d = 32; n = 20000
    A = rng.standard_normal((d, d)) * (np.arange(1, d + 1) ** -0.7)
    X = (rng.standard_normal((n, d)) @ A.T + 0.3).astype(np.float32)
    Q = (rng.standard_normal((500, d)) @ A.T * 0.5 + rng.standard_normal((500, d)) * 0.05).astype(np.float32)
    mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Q)
    alphas, deltas = gaussian_clip_table(8, 400_000)
    assert np.all(np.diff(deltas) < 0)
    for meth in ["rand", "pca_recon", "pca_sym", "pca_qaware", "leanvec_ood"]:
        enc = build(meth, Sx, Sq, mu, 3, alphas, deltas, np.random.default_rng(0))
        assert enc.bits.sum() == 3 * d, meth
        assert np.allclose(enc.T @ enc.T.T, np.eye(d), atol=1e-8)
        Yh = enc.encode(X)
        est = enc.scores(Q, Yh); true = Q @ X.T
        mse = np.mean((est - true) ** 2); pred = predicted_mse(enc, Sx, Sq, deltas)
        assert 0.5 < mse / pred < 2.0, (meth, mse, pred)
    enc = build("rand", Sx, Sq, mu, 8, alphas, deltas, np.random.default_rng(0))
    rel = np.mean((enc.scores(Q, enc.encode(X)) - Q @ X.T) ** 2) / np.mean((Q @ X.T) ** 2)
    assert rel < 1e-3

def test_leanvec_objective_beats_pca():
    rng = np.random.default_rng(6); d = 20
    Sx = np.diag(np.linspace(5, 0.1, d)); U = random_orthogonal(d, rng)
    Sq = U.T @ np.diag(np.linspace(0.1, 5, d)) @ U
    T, fP = leanvec_ood_projection(Sx, Sq, 5)
    Pp = np.diag([1.0] * 5 + [0.0] * 15)
    fpca = np.trace((np.eye(d) - Pp) @ Sx @ (np.eye(d) - Pp) @ Sq)
    assert fP <= fpca + 1e-9
    assert np.allclose(T @ T.T, np.eye(d), atol=1e-8)

def test_faiss_ranking_equals_estimator_ranking():
    import faiss
    rng = np.random.default_rng(7); d = 24
    X = rng.standard_normal((3000, d)).astype(np.float32) + 0.2; Q = rng.standard_normal((40, d)).astype(np.float32)
    mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Q)
    alphas, deltas = gaussian_clip_table(8, 200_000)
    enc = build("pca_qaware", Sx, Sq, mu, 2, alphas, deltas, np.random.default_rng(0))
    Yh = enc.encode(X)
    ref = np.argsort(-enc.scores(Q, Yh), 1, kind="stable")[:, :10]
    ix = faiss.IndexFlatIP(d); ix.add(Yh); _, got = ix.search(np.ascontiguousarray(Q @ enc.Tf), 10)
    sc = enc.scores(Q, Yh)
    assert np.allclose(np.take_along_axis(sc, ref, 1), np.take_along_axis(sc, got, 1), atol=1e-5)

def test_new_methods_and_identities():
    from qvs.methods import joint_basis, geomean, psd_sqrt
    rng = np.random.default_rng(8); d = 16
    M1 = rng.standard_normal((d, d)); Sx = M1 @ M1.T / d + 0.1 * np.eye(d)
    M2 = rng.standard_normal((d, d)); Sq = M2 @ M2.T / d + 0.1 * np.eye(d)
    W, mu_ = joint_basis(Sx, Sq); Wi = np.linalg.inv(W)
    Dx = W @ Sx @ W.T; Dq = Wi.T @ Sq @ Wi
    assert np.allclose(Dx, np.diag(np.diag(Dx)), atol=1e-8) and np.allclose(Dq, np.diag(np.diag(Dq)), atol=1e-8)
    assert np.allclose(np.diag(Dx) * np.diag(Dq), mu_, rtol=1e-6)
    G = geomean(np.linalg.inv(Sx), Sq)
    f = lambda G: np.trace(G @ Sx) * np.trace(np.linalg.inv(G) @ Sq)
    assert abs(f(G) - np.sum(np.sqrt(mu_)) ** 2) < 1e-6 * f(G)
    assert f(G) <= f(np.eye(d)) + 1e-9 and f(G) <= f(Sq) + 1e-9
    for _ in range(20):                       # random SPD G never beats the geometric mean
        M = rng.standard_normal((d, d)); assert f(M @ M.T + 1e-3 * np.eye(d)) >= f(G) * (1 - 1e-9)

def test_new_methods_encode_predict():
    rng = np.random.default_rng(9); d = 32; n = 20000
    A = rng.standard_normal((d, d)) * (np.arange(1, d + 1) ** -0.7)
    X = (rng.standard_normal((n, d)) @ A.T + 0.3).astype(np.float32)
    C = rng.standard_normal((d, d)) * (np.arange(d, 0, -1) ** -0.7)
    Q = (rng.standard_normal((500, d)) @ C.T).astype(np.float32)
    mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Q)
    alphas, deltas = gaussian_clip_table(8, 400_000)
    for meth in ["joint_qaware", "iso_identity", "iso_whiten", "iso_geomean"]:
        enc = build(meth, Sx, Sq, mu, 3, alphas, deltas, np.random.default_rng(0))
        assert enc.bits.sum() == 3 * d
        Yh = enc.encode(X); est = enc.scores(Q, Yh); true = Q @ X.T
        assert np.mean((est - true) ** 2) < 0.2 * np.mean((true - true.mean()) ** 2), meth
        if meth == "joint_qaware":
            r = np.mean((est - true) ** 2) / predicted_mse(enc, Sx, Sq, deltas)
            assert 0.5 < r < 2.0, r

def test_read_fbin_python_ints(tmp_path):
    p = tmp_path / "a.fbin"
    M = np.arange(24, dtype=np.float32).reshape(6, 4)
    with open(p, "wb") as f:
        np.array([6, 4], dtype=np.int32).tofile(f); M.tofile(f)
    assert np.array_equal(read_fbin(str(p)), M) and np.array_equal(read_fbin(str(p), 2, offset=3), M[3:5])
    import qvs.core as c, inspect
    assert "int(v) for v" in inspect.getsource(c.read_fbin)
