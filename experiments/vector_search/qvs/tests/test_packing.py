"""Tests of qvs.quantizers.packing (run: python -m pytest experiments/vector_search/qvs/tests -q).
The reference packer below is an independent pure-Python bit loop (Python ints, no numpy bit tricks)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from qvs.quantizers import packing  # noqa: E402
from qvs.quantizers import ALIGNS, effective_bpe, make_meta, nbytes_formula, pack, unpack  # noqa: E402


# ------------------------------------------------------------------------------------------- independent reference
def ref_stream(row, bits):
    """List of 0/1 stream bits of one vector: coordinate after coordinate, LSB first."""
    out = []
    for c, b in zip(row, bits):
        for t in range(int(b)):
            out.append((int(c) >> t) & 1)
    return out


def bits_to_bytes(bl):
    out = []
    for i in range(0, len(bl), 8):
        v = 0
        for t, x in enumerate(bl[i:i + 8]):
            v |= x << t
        out.append(v)
    return out


def ref_pack(codes, bits, align):
    n = len(codes); W = int(sum(int(b) for b in bits))
    rows = [ref_stream(r, bits) for r in codes]
    if align == "none":
        flat = [x for r in rows for x in r]
        return bytes(bits_to_bytes(flat))
    if align in ("byte", "word64"):
        unit = 8 if align == "byte" else 64
        rb = -(-W // unit) * unit
        return bytes(x for r in rows for x in bits_to_bytes(r + [0] * (rb - W)))
    nw = -(-W // 32); nblk = -(-n // 32)
    words = []                                    # words[i][w] as Python ints
    for i in range(nblk * 32):
        r = rows[i] + [0] * (32 * nw - W) if i < n else [0] * (32 * nw)
        words.append([sum(r[32 * w + t] << t for t in range(32)) for w in range(nw)])
    out = []
    for k in range(nblk):
        for w in range(nw):
            for v in range(32):
                x = words[32 * k + v][w]
                out += [x & 255, (x >> 8) & 255, (x >> 16) & 255, (x >> 24) & 255]
    return bytes(out)


def rand_codes(rng, n, bits):
    hi = (1 << np.asarray(bits, np.int64))
    return (rng.integers(0, 1 << 30, (n, len(bits))) % hi).astype(np.uint8)


# ------------------------------------------------------------------------------------------- known answers
def test_known_answer_single_vector():
    codes = np.array([[1, 2, 3]], np.uint8); bits = [1, 2, 3]
    # stream: 1 | 0 1 | 1 1 0  -> bits 0..5 = 1,0,1,1,1,0 -> 1 + 4 + 8 + 16 = 29
    exp = {"none": [29], "byte": [29], "word64": [29] + [0] * 7, "block32": [29, 0, 0, 0] + [0] * 124}
    for a in ALIGNS:
        buf, m = pack(codes, bits, a)
        assert buf.tolist() == exp[a], a
        assert np.array_equal(unpack(buf, m), codes)


def test_known_answer_straddle_none():
    # two vectors of 3 x 3 bits (W = 9): codes 7,0,5 | 1,6,2
    codes = np.array([[7, 0, 5], [1, 6, 2]], np.uint8); bits = [3, 3, 3]
    # v0: 111 000 101 ; v1: 100 011 010  (LSB first) -> 18 bits
    s = [1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0]
    exp = bits_to_bytes(s)
    buf, m = pack(codes, bits, "none")
    assert buf.tolist() == exp == [0b01000111, 0b01100011, 0b01]
    assert np.array_equal(unpack(buf, m), codes)
    buf, _ = pack(codes, bits, "byte")            # each vector 2 bytes, padded
    assert buf.tolist() == [0b01000111, 0b1, 0b10110001, 0b0]


def test_known_answer_block32_lanes():
    # 33 vectors of one 8-bit code: block 0 holds codes 0..31 in lanes, block 1 holds code 32 then 31 zero lanes
    codes = np.arange(33, dtype=np.uint8)[:, None]
    buf, m = pack(codes, [8], "block32")
    u = buf.view("<u4")
    assert m.nbytes == 2 * 32 * 4 and u[:32].tolist() == list(range(32)) and u[32] == 32 and not u[33:].any()


# ------------------------------------------------------------------------------------------- properties
@pytest.mark.parametrize("d", [1, 3, 97, 200, 1536])
def test_random_vs_reference_all_aligns(d):
    rng = np.random.default_rng(d)
    nlist = [0, 1, 5, 33] if d >= 1536 else [0, 1, 31, 32, 33, 70]
    for mode in ("mixed", *range(9)):
        bits = rng.integers(0, 9, d) if mode == "mixed" else np.full(d, mode)
        for n in nlist:
            codes = rand_codes(rng, n, bits)
            for a in ALIGNS:
                buf, m = pack(codes, bits, a)
                assert buf.dtype == np.uint8 and buf.size == m.nbytes == nbytes_formula(a, n, int(bits.sum()))
                if d < 1536 or n <= 5:
                    assert bytes(buf) == ref_pack(codes.tolist(), bits.tolist(), a), (d, mode, n, a)
                assert np.array_equal(unpack(buf, m), codes), (d, mode, n, a)


def test_byte_count_formula_by_hand():
    for n, W in [(0, 5), (1, 0), (7, 9), (100, 30), (33, 64), (1000, 400)]:
        assert nbytes_formula("none", n, W) == (n * W + 7) // 8
        assert nbytes_formula("byte", n, W) == n * ((W + 7) // 8)
        assert nbytes_formula("word64", n, W) == n * 8 * ((W + 63) // 64)
        assert nbytes_formula("block32", n, W) == ((n + 31) // 32) * 32 * 4 * ((W + 31) // 32)
    with pytest.raises(ValueError):
        nbytes_formula("nibble", 1, 1)


def test_zero_bits_everywhere_and_empty():
    for a in ALIGNS:
        codes = np.zeros((10, 7), np.uint8)
        buf, m = pack(codes, np.zeros(7, int), a)
        assert buf.size == 0 and m.W == 0 and np.array_equal(unpack(buf, m), codes)
        buf, m = pack(np.zeros((0, 7), np.uint8), [1, 2, 3, 4, 5, 6, 7], a)
        assert buf.size == 0 and unpack(buf, m).shape == (0, 7)
        buf, m = pack(np.zeros((3, 0), np.uint8), [], a)
        assert buf.size == 0 and unpack(buf, m).shape == (3, 0)


def test_max_code_and_one_vector():
    rng = np.random.default_rng(5)
    bits = rng.integers(0, 9, 61)
    codes = ((1 << bits) - 1).astype(np.uint8)[None, :]
    for a in ALIGNS:
        buf, m = pack(codes, bits, a)
        assert bytes(buf) == ref_pack(codes.tolist(), bits.tolist(), a)
        assert np.array_equal(unpack(buf, m), codes)
        # all code bits set, padding zero: popcount = W
        assert int(np.unpackbits(buf).sum()) == int(bits.sum())


def test_zero_width_coords_take_no_bits():
    rng = np.random.default_rng(6)
    bits = np.array([0, 3, 0, 0, 5, 0, 8, 0])
    codes = rand_codes(rng, 40, bits)
    buf, m = pack(codes, bits, "none")
    dense, _ = pack(codes[:, bits > 0], bits[bits > 0], "none")
    assert np.array_equal(buf, dense) and m.W == 16


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        pack(np.array([[4]], np.uint8), [2])                   # code does not fit 2 bits
    with pytest.raises(ValueError):
        pack(np.array([[1]], np.uint8), [0])                   # 0 bits must hold code 0
    with pytest.raises(ValueError):
        pack(np.zeros((1, 1), np.uint8), [9])
    with pytest.raises(ValueError):
        pack(np.zeros((1, 2), np.uint8), [1])                  # len(bits) != d
    with pytest.raises(ValueError):
        pack(np.zeros((1, 1), np.uint8), [1], "nibble")
    buf, m = pack(np.ones((3, 2), np.uint8), [1, 1], "byte")
    with pytest.raises(ValueError):
        unpack(buf[:-1], m)


def test_chunk_boundaries(monkeypatch):
    """Force many small chunks: the result must equal the single-chunk result (none / block32 offsets)."""
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 9, 23); codes = rand_codes(rng, 2000, bits)
    ref = {a: pack(codes, bits, a)[0] for a in ALIGNS}
    monkeypatch.setattr(packing, "_CHUNK_BYTES", 1)          # -> 256-row chunks
    for a in ALIGNS:
        buf, m = pack(codes, bits, a)
        assert np.array_equal(buf, ref[a]), a
        assert np.array_equal(unpack(buf, m), codes), a


# ------------------------------------------------------------------------------------------- effective BPE
def test_effective_bpe_hand_count():
    n, d = 100, 10
    bits = np.full(d, 3)                                         # W = 30
    m = make_meta("byte", n, bits)                               # 4 bytes = 32 bits per vector
    g = d * d + 2 * d                                            # transform + mean + scales
    e = effective_bpe(m, n, d, per_vector_floats=1, global_floats=g, codebook_bits=4 * d, amortize=True)
    assert e["code_bits"] == 3000 and e["padding_bits"] == 200 and e["side_bits"] == 3200
    assert e["global_bits"] == 32 * 120 + 40
    assert e["total_bits"] == 3000 + 200 + 3200 + 3880
    assert e["bits_per_vector"] == pytest.approx(30 + 2 + 32 + 38.8)
    assert e["bpe"] == pytest.approx((30 + 2 + 32 + 38.8) / 10)
    e2 = effective_bpe(m, n, d, per_vector_floats=1, global_floats=g, codebook_bits=4 * d, amortize=False)
    assert e2["bits_per_vector"] == pytest.approx(64) and e2["bpe"] == pytest.approx(6.4) and e2["global_bits"] == 3880
    mb = make_meta("block32", n, bits)                           # 4 blocks = 128 stored vectors x 32 bits
    eb = effective_bpe(mb, n, d)
    assert eb["code_bits"] == 3000 and eb["padding_bits"] == 128 * 32 - 3000 and eb["bpe"] == pytest.approx(4096 / 100 / 10)
    mn = make_meta("none", n, bits)
    assert effective_bpe(mn, n, d)["padding_bits"] == 0 and effective_bpe(mn, n, d)["bpe"] == pytest.approx(3.0)


def test_effective_bpe_matches_buffer_and_empty():
    rng = np.random.default_rng(8)
    bits = rng.integers(0, 9, 97)
    for a in ALIGNS:
        buf, m = pack(rand_codes(rng, 45, bits), bits, a)
        e = effective_bpe(m, 45, 97)
        assert e["code_bits"] + e["padding_bits"] == 8 * buf.size
    e = effective_bpe(make_meta("byte", 0, bits), 0, 97, global_floats=10)
    assert e["evaluable"] is False and e["bpe"] is None and e["bits_per_vector"] is None
    with pytest.raises(ValueError):
        effective_bpe(make_meta("byte", 3, bits), 4, 97)
