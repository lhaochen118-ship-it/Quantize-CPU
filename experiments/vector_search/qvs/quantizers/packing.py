"""Variable-bit-width bitstream packing of per-coordinate scalar codes (reference implementation, numpy only).

Bitstream convention (every layout)
-----------------------------------
* The codes of one vector form one bitstream. Coordinate j occupies bits[j] consecutive stream bits starting at
  offset o_j = sum_{i<j} bits[i]; bit t of the code (t = 0 is the least significant bit) is stream bit o_j + t.
  Coordinates with bits[j] = 0 take no bits and unpack to code 0. W = sum(bits) = code bits per vector.
* Stream bit p is bit p % 8 of byte p // 8 (LSB first). Equivalently it is bit p % 32 (p % 64) of the little-endian
  32-bit (64-bit) word p // 32 (p // 64). A code may straddle a byte or word boundary (e.g. 3-bit codes).
* Codes must fit their width: codes[:, j] < 2**bits[j] (asserted; a larger code would corrupt its neighbours).
* Padding bits are zero. Widths are integers in 0..8 (uint8 codes).

Layouts (argument `align`)
--------------------------
none    one stream for the whole database: vector i starts at bit i*W.            nbytes = ceil(n W / 8)
byte    each vector padded to a whole byte (row stride ceil(W/8) bytes).          nbytes = n ceil(W / 8)
word64  each vector padded to a whole 64-bit word (stride 8 ceil(W/64) bytes).    nbytes = 8 n ceil(W / 64)
block32 each vector padded to nw = ceil(W/32) 32-bit words; vectors grouped in blocks of 32 (the last block is padded
        with all-zero vectors) and each block is stored word-major: 32-bit word w of lane v of block k is uint32
        element (k*nw + w)*32 + v (little-endian). One SIMD load then reads word w of 8/16 consecutive vectors.
        This is the layout read by qvs.kernels.                                   nbytes = 128 ceil(n/32) nw
Empty inputs (n = 0 or W = 0) give an empty buffer. The buffer is always a flat uint8 array.

Memory accounting (effective_bpe): every stored bit counts. code bits = n W; padding bits = 8 nbytes - n W (row
padding and, for block32, the zero vectors of the last block); side bits = 32 per float stored per vector; global
metadata (transform, mean, scales, codebooks) is either amortised over the n vectors or reported separately.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ALIGNS = ("none", "byte", "word64", "block32")
BLOCK = 32                      # vectors per block in the block32 layout
_CHUNK_BYTES = 1 << 25          # ~32 MB of uint64 temporaries per chunk


@dataclass(frozen=True)
class PackMeta:
    """Layout description returned by pack() and required by unpack().

    align     : one of ALIGNS
    n, d      : number of vectors and of coordinates (len(bits))
    bits      : per-coordinate widths (int64 array, values 0..8)
    W         : code bits per vector = bits.sum()
    row_bits  : bits reserved per stored vector (W for 'none'; W rounded up to 8 / 64 / 32 otherwise)
    n_stored  : stored vectors (n, or n rounded up to a multiple of 32 for block32)
    nbytes    : buffer size in bytes (equals nbytes_formula(align, n, W))
    nw32      : 32-bit words per vector in block32 (ceil(W/32)), else 0
    """
    align: str
    n: int
    d: int
    bits: np.ndarray = field(repr=False)
    W: int
    row_bits: int
    n_stored: int
    nbytes: int
    nw32: int

    @property
    def offsets(self):
        """Stream bit offset o_j of every coordinate."""
        return np.concatenate([[0], np.cumsum(self.bits)[:-1]]).astype(np.int64) if self.d else np.zeros(0, np.int64)


def _ceil(a, b):
    return -(-int(a) // int(b))


def nbytes_formula(align, n, W):
    """Exact buffer size in bytes of `pack` for n vectors of W code bits (the formulas of the module docstring)."""
    n, W = int(n), int(W)
    if align == "none":
        return _ceil(n * W, 8)
    if align == "byte":
        return n * _ceil(W, 8)
    if align == "word64":
        return 8 * n * _ceil(W, 64)
    if align == "block32":
        return 4 * BLOCK * _ceil(n, BLOCK) * _ceil(W, 32)
    raise ValueError(f"align must be one of {ALIGNS}, got {align!r}")


def _check_bits(bits, d=None):
    b = np.asarray(bits)
    if b.ndim != 1:
        raise ValueError("bits must be 1-D")
    if d is not None and len(b) != d:
        raise ValueError(f"len(bits)={len(b)} != d={d}")
    if b.size and (not np.issubdtype(b.dtype, np.integer) and not np.all(b == np.round(b))):
        raise ValueError("bits must be integers")
    b = b.astype(np.int64)
    if b.size and (b.min() < 0 or b.max() > 8):
        raise ValueError("bits must be in 0..8")
    return b


def make_meta(align, n, bits):
    """Layout metadata for n vectors with per-coordinate widths bits (no data needed)."""
    if align not in ALIGNS:
        raise ValueError(f"align must be one of {ALIGNS}, got {align!r}")
    bits = _check_bits(bits)
    n, W = int(n), int(bits.sum())
    row_bits = {"none": W, "byte": 8 * _ceil(W, 8), "word64": 64 * _ceil(W, 64), "block32": 32 * _ceil(W, 32)}[align]
    n_stored = BLOCK * _ceil(n, BLOCK) if align == "block32" else n
    return PackMeta(align, n, len(bits), bits, W, row_bits, n_stored, nbytes_formula(align, n, W),
                    _ceil(W, 32) if align == "block32" else 0)


# ------------------------------------------------------------------------------------------- word-level core
def _pairs(bits):
    """(coordinate, 64-bit word, shift, is_high_part) for every piece of every code, sorted by word.
    The low piece of coordinate j goes to word o_j // 64 shifted left by o_j % 64 (bits beyond 64 are dropped);
    if the code straddles into the next word, its high piece is the code shifted right by 64 - o_j % 64."""
    offs = np.concatenate([[0], np.cumsum(bits)[:-1]]).astype(np.int64)
    nz = np.nonzero(bits > 0)[0]
    j_lo, w_lo, s_lo = nz, offs[nz] // 64, offs[nz] % 64
    st = (s_lo + bits[nz]) > 64
    j_hi, w_hi, s_hi = nz[st], w_lo[st] + 1, 64 - s_lo[st]
    J = np.concatenate([j_lo, j_hi]); Wd = np.concatenate([w_lo, w_hi]); S = np.concatenate([s_lo, s_hi])
    H = np.concatenate([np.zeros(len(j_lo), bool), np.ones(len(j_hi), bool)])
    o = np.argsort(Wd, kind="stable")
    return J[o], Wd[o], S[o].astype(np.uint64), H[o]


def _codes_to_words(C, bits, pairs, nw64):
    """C (rows, d) uint8 -> (rows, nw64) uint64 words holding each row's stream (bits beyond W are zero)."""
    J, Wd, S, H = pairs
    P = C[:, J].astype(np.uint64)
    lo = ~H
    P[:, lo] <<= S[lo]
    P[:, H] >>= S[H]
    starts = np.concatenate([[0], np.nonzero(np.diff(Wd))[0] + 1])
    assert len(starts) == nw64, (len(starts), nw64)        # every word holds >= 1 code bit (dense stream)
    return np.bitwise_or.reduceat(P, starts, axis=1)


def _words_to_codes(Wds, bits):
    """Inverse of _codes_to_words: (rows, nw64) uint64 -> (rows, d) uint8."""
    rows, d = Wds.shape[0], len(bits)
    out = np.zeros((rows, d), np.uint8)
    nz = np.nonzero(bits > 0)[0]
    if len(nz) == 0 or rows == 0:
        return out
    offs = np.concatenate([[0], np.cumsum(bits)[:-1]]).astype(np.int64)
    w, s = offs[nz] // 64, (offs[nz] % 64).astype(np.uint64)
    V = Wds[:, w] >> s
    st = np.nonzero((offs[nz] % 64 + bits[nz]) > 64)[0]
    if len(st):
        V[:, st] |= Wds[:, w[st] + 1] << (np.uint64(64) - s[st])
    V &= ((np.uint64(1) << bits[nz].astype(np.uint64)) - np.uint64(1))
    out[:, nz] = V.astype(np.uint8)
    return out


def _chunk_rows(npieces):
    """Rows per chunk: a multiple of 256 (whole blocks of 32; whole bytes of the 'none' stream for any W)."""
    r = _CHUNK_BYTES // max(1, 8 * npieces)
    return max(256, (r // 256) * 256)


def _words_to_bytes_rows(Wds, row_bytes):
    """(rows, nw64) uint64 -> (rows, row_bytes) uint8 (little-endian; truncation drops only zero padding)."""
    B = np.ascontiguousarray(Wds.astype("<u8", copy=False)).view(np.uint8).reshape(Wds.shape[0], -1)
    return B[:, :row_bytes]


def _bytes_rows_to_words(Bt, nw64):
    """(rows, nb) uint8 (nb <= 8 nw64) -> (rows, nw64) uint64, zero-padded."""
    rows, nb = Bt.shape
    P = np.zeros((rows, 8 * nw64), np.uint8)
    P[:, :nb] = Bt
    return P.view("<u8").astype(np.uint64, copy=False).reshape(rows, nw64)


# ------------------------------------------------------------------------------------------- public API
def pack(codes, bits, align="byte"):
    """Pack codes (n, d) uint8 with per-coordinate widths bits (d,) in 0..8 into a flat uint8 buffer.

    Returns (buffer, PackMeta). Vectorised: Python loops run over coordinate pieces and row chunks, never over
    vectors. Raises ValueError if a code does not fit its width or a width is outside 0..8."""
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ValueError("codes must be (n, d)")
    n, d = codes.shape
    bits = _check_bits(bits, d)
    if codes.size and (codes.min() < 0 or codes.max() > 255):
        raise ValueError("codes must be in 0..255")
    codes = codes.astype(np.uint8, copy=False)
    if n and d:
        lim = (np.int64(1) << bits)
        bad = np.nonzero(codes.max(0).astype(np.int64) >= lim)[0]
        if len(bad):
            j = int(bad[0])
            raise ValueError(f"code {int(codes[:, j].max())} does not fit {int(bits[j])} bits (coordinate {j})")
    meta = make_meta(align, n, bits)
    out = np.zeros(meta.nbytes, np.uint8)
    if meta.nbytes == 0:
        return out, meta
    W = meta.W; nw64 = _ceil(W, 64); pairs = _pairs(bits)
    R = _chunk_rows(len(pairs[0]) + nw64)
    for s in range(0, n, R):
        t = min(n, s + R)
        Wds = _codes_to_words(codes[s:t], bits, pairs, nw64)
        if align == "word64":
            out[s * 8 * nw64:t * 8 * nw64] = _words_to_bytes_rows(Wds, 8 * nw64).reshape(-1)
        elif align == "byte":
            rb = _ceil(W, 8)
            out[s * rb:t * rb] = _words_to_bytes_rows(Wds, rb).reshape(-1)
        elif align == "block32":
            nw = meta.nw32; rows = t - s; nst = BLOCK * _ceil(rows, BLOCK)
            Wb = np.zeros((nst, 4 * nw), np.uint8)
            Wb[:rows] = _words_to_bytes_rows(Wds, 4 * nw)
            U = Wb.view("<u4").reshape(nst // BLOCK, BLOCK, nw).transpose(0, 2, 1)
            a = (s // BLOCK) * BLOCK * nw * 4                  # s is a multiple of 256: whole blocks
            out[a:a + nst * nw * 4] = np.ascontiguousarray(U).view(np.uint8).reshape(-1)
        else:  # none: concatenate rows of exactly W bits; chunk starts at bit s*W, a whole byte since 8 | s
            rb = _ceil(W, 8)
            bitsm = np.unpackbits(_words_to_bytes_rows(Wds, rb), axis=1, bitorder="little")[:, :W]
            pk = np.packbits(bitsm.reshape(-1), bitorder="little")
            a = (s * W) // 8
            out[a:a + len(pk)] = pk
    return out, meta


def unpack(buffer, meta):
    """Exact inverse of pack: returns codes (meta.n, meta.d) uint8 (coordinates with 0 bits are 0)."""
    buf = np.asarray(buffer, np.uint8).reshape(-1)
    if buf.size != meta.nbytes:
        raise ValueError(f"buffer has {buf.size} bytes, layout needs {meta.nbytes}")
    n, d, bits, W = meta.n, meta.d, np.asarray(meta.bits, np.int64), meta.W
    out = np.zeros((n, d), np.uint8)
    if n == 0 or W == 0:
        return out
    nw64 = _ceil(W, 64); R = _chunk_rows(d + nw64)
    for s in range(0, n, R):
        t = min(n, s + R); rows = t - s
        if meta.align == "word64":
            Bt = buf[s * 8 * nw64:t * 8 * nw64].reshape(rows, 8 * nw64)
        elif meta.align == "byte":
            rb = _ceil(W, 8); Bt = buf[s * rb:t * rb].reshape(rows, rb)
        elif meta.align == "block32":
            nw = meta.nw32; nst = BLOCK * _ceil(rows, BLOCK); a = (s // BLOCK) * BLOCK * nw * 4
            U = buf[a:a + nst * nw * 4].view("<u4").reshape(nst // BLOCK, nw, BLOCK).transpose(0, 2, 1)
            Bt = np.ascontiguousarray(U).reshape(nst, nw).view(np.uint8).reshape(nst, 4 * nw)[:rows]
        else:
            rb = _ceil(W, 8); a = (s * W) // 8; e = _ceil(t * W, 8)
            bitsm = np.unpackbits(buf[a:e], bitorder="little")[:rows * W].reshape(rows, W)
            Bt = np.packbits(bitsm, axis=1, bitorder="little")
            assert Bt.shape[1] == rb
        out[s:t] = _words_to_codes(_bytes_rows_to_words(Bt, nw64), bits)
    return out


def effective_bpe(meta, n, d, per_vector_floats=0, global_floats=0, codebook_bits=0, amortize=True):
    """Memory accounting of a packed database, in bits.

    Arguments
    ---------
    meta              : PackMeta of the packed codes (meta.n must equal n)
    n                 : number of database vectors (the amortisation denominator)
    d                 : dimension used to normalise (the ORIGINAL vector dimension, not the number of coded coords)
    per_vector_floats : float32 values stored per vector besides the codes (e.g. 1 for a norm); 32 bits each
    global_floats     : float32 values stored once (transform matrix d*d, mean d, per-coordinate scales d, ...)
    codebook_bits     : other global bits stored once (codebooks, the per-coordinate width table, ...)
    amortize          : True: global bits are divided over the n vectors and included in the total;
                        False: they are reported (global_bits) but excluded from total_bits / bpe

    Returns a dict: code_bits (n W), padding_bits (8 nbytes - n W), side_bits (32 per_vector_floats n),
    global_bits, global_bits_per_vector, total_bits, bits_per_vector, bpe = bits_per_vector / d, amortize, evaluable.
    With n = 0 or d = 0 the per-vector quantities are undefined: they are None and evaluable is False."""
    if int(n) != meta.n:
        raise ValueError(f"n={n} != meta.n={meta.n}")
    n, d = int(n), int(d)
    if per_vector_floats < 0 or global_floats < 0 or codebook_bits < 0:
        raise ValueError("counts must be >= 0")
    code = n * meta.W
    pad = 8 * meta.nbytes - code
    assert pad >= 0
    side = 32 * int(per_vector_floats) * n
    glob = 32 * int(global_floats) + int(codebook_bits)
    total = code + pad + side + (glob if amortize else 0)
    ok = n > 0 and d > 0
    bpv = total / n if ok else None
    return dict(code_bits=code, padding_bits=pad, side_bits=side, global_bits=glob,
                global_bits_per_vector=(glob / n if n > 0 else None), total_bits=total, bits_per_vector=bpv,
                bpe=(bpv / d if ok else None), amortize=bool(amortize), evaluable=ok)
