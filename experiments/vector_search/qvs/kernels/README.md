# qvs/kernels: packed-code inner-product kernels (CPU)

Scan of a database stored as **packed scalar codes** (`qvs.core.Encoder`), with no float copy of the database:
query transform, score of every item, top-k per query. Used by family CK (`sa_runs/dirs_ck.py`).

## Build

`cpu.build()` compiles `qdot.cpp` on first use:

```
g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 qdot.cpp -o $QVS_KERNEL_CACHE/qdot_<key>.so
```

- `QVS_KERNEL_CACHE` defaults to `/tmp/qvs_kernels`. `QVS_CXX` overrides `g++`.
- `<key>` = sha256 of (source, flags, compiler version, CPU model + ISA flags). A change in any of them makes a new build.
- The library is written to a temp file and renamed atomically, so concurrent jobs are safe.
- A failed build raises `RuntimeError`. There is no fallback, so no result can carry the label of a kernel that did not run.
- Kaggle ships the source, so the build happens at run time (about 1.5 s).

## ISA dispatch

| path | compiled when | used when |
|---|---|---|
| `scalar` | always (built with `no-tree-vectorize`: a real scalar reference) | always |
| `avx2` | `-march=native` defines `__AVX2__` and `__FMA__` | the CPU reports avx2 + fma |
| `avx512` | `-march=native` defines `__AVX512F__` | the CPU reports avx512f |

- `isa_available()` lists the paths that are both compiled and supported. The CPU support is checked in C++ with `__builtin_cpu_supports`.
- `best_isa()` returns the last entry of that list.
- Asking for a missing path raises.
- `build_info()` returns the columns recorded with every result: CPU model, cpu flags (avx2, fma, avx512f/bw/vl, vnni), compiler, flags, compiled and available ISAs.

## Layout

The layout is `qvs.quantizers.packing`, `align="block32"`:

- The codes of one vector form one little-endian bitstream. Coordinate j takes `bits[j]` bits at offset `sum(bits[:j])`, LSB first.
- Widths 0..8 can be mixed per coordinate. Width-0 coordinates take no bits.
- Each vector is padded to `nw = ceil(W/32)` 32-bit words.
- Vectors are grouped in blocks of 32 and stored word-major: word `w` of lane `v` of block `k` is at `(k*nw + w)*32 + v`.
- One SIMD load therefore reads the same word of 8 (AVX2) or 16 (AVX-512) vectors.
- Per kernel coordinate t, the kernel uses a small table: `lo, hi, sr, sl, mask, h`. It gives `code = ((word[lo] >> sr) | (word[hi] << sl)) & mask`, where `sl = 32` means the code does not straddle two words.
- Equal-width groups are not needed: the table handles any width sequence, including codes that straddle words (3, 5, 6, 7 bits).

Memory: `PackMeta.nbytes = 128 * ceil(n/32) * ceil(W/32)`. `effective_bpe` counts:
- code bits, padding bits and per-vector floats (32 bits each, e.g. the isotropic norm);
- the global query map `Qf` (D x d), the mean and the steps, with and without amortisation over n.

## Estimator (identical to the Encoder)

```
score(q, i) = <q, mu> + f_i * sum_{t: b_t > 0} w_t * (code_it - h_t)
w_t = float32((q @ Qf)_t * step_t),  step_t = float32(2 scale_t / 2^b_t),  h_t = 2^(b_t-1) - 1/2
f_i = ||y_i|| for isotropic encoders (iso_*), else 1
```

- This is the Encoder's `<q, mu> + (q @ Qf) . y_hat_i` with `y_hat_it = (code_it - h_t) * step_t [* f_i]`, rearranged.
- Every path accumulates `acc = fma(w_t, code_t - h_t, acc)` in the order t = 0..dk-1, then computes `score = a + acc` (or `fma(f_i, acc, a)`).
- Scalar, AVX2 and AVX-512 scores are therefore **bit-identical**. The tests assert this.
- Against the numpy reference the bound is `score_tol(Q) = 2 (D + dk + 8) 2^-24 M_q`, with `M_q` = the sum of absolute values of all products. This is the first-order worst case for float32 recursive summation, once per side.
- The observed error is about 1e-4 to 1e-3 of this bound.

## Kernel structure (why it is fast)

- **Batch <= 8 (AVX-512) or <= 2 (AVX2), fused path.** For each coordinate: load the word for 32 vectors, shift, mask, convert, subtract h, then one FMA per query. All accumulators stay in registers.
- **Larger batch, tiled path.** Decode a tile of 128 coordinates x 32 vectors (16 KB, stays in L1) once, then run a register-blocked micro-GEMM: 8 queries x 32 lanes on AVX-512, 2 x 32 on AVX2. Decoding is amortised over the batch, so the cost approaches 2 FMA ports x 16 lanes.
- **Why not a quantised LUT.** fast-scan-style `pshufb` LUTs quantise the LUT to 8 bits, so the scores would no longer equal the Encoder's estimator. The aim here is exact parity, so codes are unpacked in registers and multiplied with float weights.
- **Byte-LUT comparison.** A float byte-LUT (round 4, `dirs_ad.lp_byte`) is competitive at batch 1. The tiled path wins clearly from batch 16 up. CK02 measures both.
- **Query transform.** `q @ Qf` runs in C++ (`qdot_prepare`), once per query, and is included in the timed latency.
- **Threads.** OpenMP over contiguous block ranges with private top-k heaps, merged under the total order (score desc, index asc). Results do not depend on the thread count (tested).
- **Small work stays serial.** Tiny scans (< 16 blocks per thread) and tiny transforms (< 2^20 multiply-adds) do not start threads.

## API (Python)

```python
from qvs.kernels import cpu
ix, codes, info = cpu.PackedIndex.from_encoder(enc, X)      # codes as Encoder.encode, packed; info: encode_s, pack_s
I, S = ix.search(Q, k=10, isa="auto", threads=4)            # end to end (C++ transform + scan + top-k)
W, a = ix.prepare(Q, threads) / ix.prepare_numpy(Q)         # query weights (C++ / numpy)
I, S = ix.scan(W, a, k, isa, threads); S_all = ix.scores(W, a, isa, threads)
cpu.reference_topk(codes, bits, step, Qf, muf, Q, k, vf)    # numpy reference, chunked
```

## Tests

```
OMP_NUM_THREADS=1 python -m pytest experiments/vector_search/qvs/tests -q
```

- `test_packing.py` checks:
  - known answers, and an independent pure-Python bit loop;
  - every alignment, widths 0..8, mixed widths, d in {1, 3, 97, 200, 1536}, n = 0 / 1 / 31 / 32 / 33;
  - chunk boundaries, the byte-count formula, and effective BPE against a hand count.
- `test_kernel_parity.py` checks:
  - scalar C++ vs numpy reference, and SIMD vs scalar (within tolerance and bit-identical);
  - top-k vs reference, equal up to ties;
  - parallel vs sequential, n < k, ties broken by index, empty batch, all-zero widths, bad arguments;
  - real Encoders (rand, joint_qaware, pca_qaware, iso_geomean, iso_identity): codes equal `quantize_codes`, and decode equals `Encoder.encode` bit for bit.
- If g++ is missing, the kernel tests are skipped. A build failure is a test failure.
