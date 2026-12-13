"""Parity tests of the C++ packed-code kernel (qvs/kernels) against the numpy reference (Encoder decode + dot).
Skipped when g++ is missing; a build failure with g++ present is a test FAILURE (no silent fallback).
Run: OMP_NUM_THREADS=1 python -m pytest experiments/vector_search/qvs/tests -q"""
import json
import os
import shutil
import sys

import numpy as np
import pytest

VS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, VS)

if shutil.which(os.environ.get("QVS_CXX", "g++")) is None:
    pytest.skip("g++ not found: C++ kernel tests skipped", allow_module_level=True)

from qvs.core import Encoder, quantize_codes, second_moment  # noqa: E402
from qvs.kernels import cpu  # noqa: E402
from qvs.methods import build as build_method  # noqa: E402

F32 = np.float32


@pytest.fixture(scope="module")
def isas():
    cpu.build()
    return cpu.isa_available()


def rand_index(rng, n, d, bits=None, D=None, iso=False):
    bits = rng.integers(0, 9, d) if bits is None else np.asarray(bits)
    codes = (rng.integers(0, 256, (n, d)) & ((1 << bits) - 1)).astype(np.uint8)
    D = d if D is None else D
    step = rng.uniform(0.05, 1.0, d).astype(F32)
    Qf = rng.standard_normal((D, d)).astype(F32); mu = rng.standard_normal(D).astype(F32)
    vf = rng.uniform(0.2, 3.0, n).astype(F32) if iso else None
    return cpu.PackedIndex(codes, bits, step, Qf, mu, vf), codes, bits, step, Qf, mu, vf


def ref_order(S, k):
    """Top-k of a full score matrix under (score desc, index asc)."""
    i = np.broadcast_to(np.arange(S.shape[1]), S.shape)
    o = cpu._order(S, i)[:, :k]
    return o, np.take_along_axis(S, o, 1)


CASES = [(1000, 37, None), (33, 3, None), (1, 1, None), (70, 97, None), (300, 200, 2), (257, 300, None), (40, 1536, 2),
         (64, 200, 3), (100, 50, 8)]


@pytest.mark.parametrize("n,d,ub", CASES)
@pytest.mark.parametrize("iso", [False, True])
def test_scores_scalar_vs_numpy_and_simd_vs_scalar(isas, n, d, ub, iso):
    rng = np.random.default_rng(n * 7 + d)
    ix, codes, bits, step, Qf, mu, vf = rand_index(rng, n, d, None if ub is None else np.full(d, ub), iso=iso)
    for nq in (1, 2, 3, 9, 17):
        Q = rng.standard_normal((nq, d)).astype(F32)
        W, a = ix.prepare_numpy(Q)
        Sr = cpu.reference_scores(codes, bits, step, Qf, mu, Q, vf)
        tol = ix.score_tol(Q)
        S0 = ix.scores(W, a, "scalar")
        assert np.isfinite(S0).all()
        assert (np.abs(S0 - Sr) <= tol[:, None]).all(), np.abs(S0 - Sr).max()
        for isa in isas:
            S = ix.scores(W, a, isa)
            assert (np.abs(S - S0) <= tol[:, None]).all(), isa
            # same operation order in every path (documented in qdot.cpp): bit-identical scores
            assert np.array_equal(S, S0), (isa, np.abs(S - S0).max())


@pytest.mark.parametrize("n,d,ub", CASES)
def test_topk_matches_reference_up_to_ties(isas, n, d, ub):
    rng = np.random.default_rng(n + 3 * d)
    ix, codes, bits, step, Qf, mu, vf = rand_index(rng, n, d, None if ub is None else np.full(d, ub))
    Q = rng.standard_normal((16, d)).astype(F32)
    W, a = ix.prepare_numpy(Q)
    k = 10
    Ir, Vr = cpu.reference_topk(codes, bits, step, Qf, mu, Q, k, chunk=97)
    tol = ix.score_tol(Q)
    for isa in isas:
        I, V = ix.scan(W, a, k, isa)
        # heap top-k == sort of the kernel's own scores (exact: same scores, same total order)
        Io, Vo = ref_order(ix.scores(W, a, isa), min(k, n))
        assert np.array_equal(I[:, :min(k, n)], Io) and np.array_equal(V[:, :min(k, n)], Vo)
        ref_of = lambda q, it: cpu.reference_scores(codes, bits, step, Qf, mu, Q[q:q + 1], rows=it)[0]
        r = cpu.topk_agree(I, Ir, ref_of, tol, k)
        assert r["n_unexplained"] == 0, r


def test_n_smaller_than_k(isas):
    rng = np.random.default_rng(1)
    ix, *_ = rand_index(rng, 5, 13)
    W, a = ix.prepare_numpy(rng.standard_normal((3, 13)).astype(F32))
    for isa in isas:
        for th in (1, 3):
            I, V = ix.scan(W, a, 8, isa, threads=th)
            assert (I[:, 5:] == -1).all() and np.isneginf(V[:, 5:]).all()
            assert sorted(I[0, :5].tolist()) == [0, 1, 2, 3, 4]


def test_parallel_equals_sequential(isas):
    rng = np.random.default_rng(2)
    ix, *_ = rand_index(rng, 3000, 41, iso=True)
    W, a = ix.prepare_numpy(rng.standard_normal((17, 41)).astype(F32))
    for isa in isas:
        I1, V1 = ix.scan(W, a, 25, isa, threads=1)
        for th in (2, 3, 4):
            I2, V2 = ix.scan(W, a, 25, isa, threads=th)
            assert np.array_equal(I1, I2) and np.array_equal(V1, V2), (isa, th)
        assert np.array_equal(ix.scores(W, a, isa, threads=3), ix.scores(W, a, isa, threads=1))


def test_ties_broken_by_index(isas):
    """Identical codes -> identical scores: the top-k must be the smallest indices."""
    codes = np.zeros((100, 6), np.uint8); bits = np.full(6, 2)
    ix = cpu.PackedIndex(codes, bits, np.ones(6, F32), np.eye(6, dtype=F32), np.zeros(6, F32))
    W, a = ix.prepare_numpy(np.ones((2, 6), F32))
    for isa in isas:
        for th in (1, 4):
            I, _ = ix.scan(W, a, 7, isa, threads=th)
            assert I.tolist() == [list(range(7))] * 2


def test_prepare_cpp_vs_numpy(isas):
    rng = np.random.default_rng(3)
    for D, d in ((7, 7), (200, 200), (300, 300)):
        ix, *_ = rand_index(rng, 10, d, D=D)
        Q = rng.standard_normal((5, D)).astype(F32)
        W1, a1 = ix.prepare(Q, threads=2); W2, a2 = ix.prepare_numpy(Q)
        bound = 2 * (D + 2) * cpu.U24 * (np.abs(Q) @ np.abs(ix.Qf[:, ix.tab["kidx"]])) * ix.step
        assert (np.abs(W1 - W2) <= bound + 1e-30).all()
        assert np.allclose(a1, a2, rtol=1e-5, atol=1e-5 * np.abs(Q).sum())


def test_all_zero_bits_and_empty(isas):
    rng = np.random.default_rng(4)
    ix, *_ = rand_index(rng, 20, 5, bits=np.zeros(5, int))
    Q = rng.standard_normal((2, 5)).astype(F32)
    W, a = ix.prepare_numpy(Q)
    I, V = ix.scan(W, a, 3)
    assert I.tolist() == [[0, 1, 2]] * 2 and np.allclose(V, (Q @ ix.muf)[:, None])
    ix0, *_ = rand_index(rng, 0, 5, bits=np.full(5, 3))
    I, V = ix0.scan(*ix0.prepare_numpy(Q), 3)
    assert (I == -1).all()
    ix1, *_ = rand_index(rng, 100, 5, bits=np.full(5, 3))         # empty query batch
    for isa in isas:
        I, V = ix1.scan(*ix1.prepare_numpy(Q[:0]), 3, isa)
        assert I.shape == (0, 3) and ix1.scores(*ix1.prepare_numpy(Q[:0]), isa).shape == (0, 100)


def test_bad_args_raise(isas):
    rng = np.random.default_rng(5)
    ix, *_ = rand_index(rng, 10, 4)
    W, a = ix.prepare_numpy(rng.standard_normal((1, 4)).astype(F32))
    with pytest.raises(ValueError):
        ix.scan(W, a, 3, "sse9")
    with pytest.raises(ValueError):
        ix.scan(W, a, 0)
    with pytest.raises(ValueError):
        ix.scan(W * np.nan, a, 3)
    for isa in ("avx2", "avx512"):
        if isa not in isas:
            with pytest.raises(RuntimeError):
                ix.scan(W, a, 3, isa)


# ------------------------------------------------------------------------------------------- real Encoder
def _clip():
    c = json.load(open(os.path.join(VS, "sa_runs", "clip_table.json")))
    return np.asarray(c["alphas"]), np.asarray(c["deltas"])


@pytest.mark.parametrize("method,B,d", [("rand", 2, 37), ("rand", 3, 24), ("joint_qaware", 2, 37), ("joint_qaware", 3, 97),
                                        ("pca_qaware", 4, 40), ("iso_geomean", 3, 31), ("iso_identity", 1, 16)])
def test_encoder_codes_decode_and_kernel(isas, method, B, d):
    rng = np.random.default_rng(d + B)
    lam = np.linspace(2.0, 0.1, d)
    X = (rng.standard_normal((1500, d)) * lam).astype(F32) + 0.3
    Q = (rng.standard_normal((400, d)) * lam[::-1]).astype(F32)
    mu = X.mean(0).astype(np.float64)
    al, de = _clip()
    enc = build_method(method, second_moment(X, mu), second_moment(Q), mu, B, al, de, np.random.default_rng(0))
    codes, vf = cpu.encode_codes(enc, X, chunk=700)
    step = cpu.encoder_step(enc)
    # codes of codes_of == codes of qvs.core.quantize_codes; decode == Encoder.encode bit for bit
    if not enc.isotropic:
        c2, _ = quantize_codes(enc.transform(X), enc.bits, enc.scale)
        assert np.array_equal(codes, c2)
    Yh = enc.encode(X)
    assert np.array_equal(cpu.decode(codes, enc.bits, step, vf), Yh)
    assert int(np.asarray(enc.bits).sum()) == B * d
    ix = cpu.PackedIndex(codes, enc.bits, step, enc.Qf, enc.muf, vf)
    assert np.array_equal(ix.unpacked(), codes)
    Qt = Q[:20]
    W, a = ix.prepare_numpy(Qt)
    S_enc = enc.scores(Qt, Yh)
    tol = ix.score_tol(Qt)
    for isa in isas:
        S = ix.scores(W, a, isa)
        assert (np.abs(S - S_enc) <= tol[:, None]).all(), (isa, float(np.abs(S - S_enc).max()))
        I, _ = ix.search(Qt, 10, isa, threads=2)          # end to end (C++ transform)
        Ir, _ = cpu.reference_topk(codes, enc.bits, step, enc.Qf, enc.muf, Qt, 10, vf)
        ref_of = lambda q, it: cpu.reference_scores(codes, enc.bits, step, enc.Qf, enc.muf, Qt[q:q + 1], vf, rows=it)[0]
        assert cpu.topk_agree(I, Ir, ref_of, tol, 10)["n_unexplained"] == 0
