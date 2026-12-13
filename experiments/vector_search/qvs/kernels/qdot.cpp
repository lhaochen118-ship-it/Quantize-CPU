// Packed-code inner-product scan for per-coordinate scalar codes (qvs.core.Encoder), CPU, no float copy of the data.
//
// Layout (qvs.quantizers.packing, align="block32"): the codes of one vector are a little-endian bitstream, coordinate
// j occupying bits[j] bits at offset o_j = sum_{i<j} bits[i] (LSB first); the stream is padded to nw 32-bit words;
// vectors are grouped in blocks of 32 stored word-major: word w of lane v of block k is codes[(k*nw + w)*32 + v].
// Any widths 0..8 are allowed, mixed per coordinate; coordinates with 0 bits are not in the kernel tables.
//
// Kernel coordinate t (only coordinates with bits > 0, stream order) is described by
//   lo[t] = o_t / 32, sr[t] = o_t % 32, mask[t] = 2^b_t - 1, and, if the code straddles two words,
//   hi[t] = lo[t] + 1, sl[t] = 32 - sr[t]; otherwise hi[t] = lo[t], sl[t] = 32 (no high piece).
//   code = ((word[lo] >> sr) | (word[hi] << sl)) & mask          (a shift by >= 32 contributes 0)
//
// Estimator (exactly the Encoder's decode, rearranged): Encoder decodes y_hat_t = (code_t - h_t) * step_t with
// h_t = 2^(b_t - 1) - 1/2, and scores <q, x> ~ <q, mu> + sum_t q'_t y_hat_t (non-isotropic) or
// <q, mu> + f_i * sum_t q'_t z_hat_t (isotropic: per-vector norm f_i = ||y_i||). With w_t = q'_t * step_t (float32)
// and v_t = float(code_t) - h_t (exact in float32), every path computes, in float32,
//     acc = 0; for t = 0..dk-1 in order: acc = fma(w_t, v_t, acc)          (one accumulator per (query, vector))
//     score = a + acc            (no per-vector factor)     or   score = fma(f_i, acc, a)
// where a = <q, mu>. Scalar, AVX2 and AVX-512 paths use the same operation order (and FMA when the compiler targets
// it), so their scores agree bit for bit; versus the numpy reference (q' @ y_hat with BLAS) they differ by float32
// rounding only (bound in qvs/kernels/cpu.py: score_tol).
//
// Top-k: per query, a bounded heap under the total order (score desc, index asc); threads scan contiguous block
// ranges with private heaps that are merged at the end, so the result does not depend on the thread count.
// Build: g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 (qvs/kernels/cpu.py compiles and caches it).
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int BLK = 32;   // vectors per block (layout)
constexpr int DC = 128;   // kernel coordinates decoded per tile (DC * 32 floats = 16 KB)
constexpr int64_t MIN_BLK_PER_THREAD = 16;  // 512 vectors
constexpr int FUSED_MAX[3] = {0, 2, 8};  // largest batch that uses the fused path (AVX2, AVX-512)

struct Lay {
  int32_t dk, nw;
  const int32_t *lo, *hi, *sr, *sl;
  const uint32_t* mask;
  const float* h;
};

struct Cand {
  float s;
  int64_t i;
};
inline bool better(const Cand& a, const Cand& b) { return a.s > b.s || (a.s == b.s && a.i < b.i); }
struct CmpBetter {
  bool operator()(const Cand& a, const Cand& b) const { return better(a, b); }
};

// Bounded heap: with comparator "better" the std heap keeps the WORST kept candidate at h[0].
struct TopK {
  Cand* h;
  int k, sz;
  inline void push(float s, int64_t i) {
    if (sz < k) {
      h[sz++] = Cand{s, i};
      std::push_heap(h, h + sz, CmpBetter());
    } else if (s >= h[0].s && better(Cand{s, i}, h[0])) {
      std::pop_heap(h, h + sz, CmpBetter());
      h[sz - 1] = Cand{s, i};
      std::push_heap(h, h + sz, CmpBetter());
    }
  }
};

inline float fma_f(float a, float b, float c) {
#ifdef __FMA__
  return std::fma(a, b, c);
#else
  return a * b + c;
#endif
}

// Final score of one (query, vector): shared by every path so the arithmetic is identical.
inline float finalize(float a, const float* vf, int64_t i, float acc) { return vf ? fma_f(vf[i], acc, a) : a + acc; }

struct Out {
  int nq, k;
  int64_t n;
  float* all;  // (nq, n) all scores, or nullptr
  std::vector<TopK>* heaps;  // per query (this thread), used when all == nullptr
};

inline void emit(const Out& o, int q, int64_t i, float s) {
  if (o.all)
    o.all[(int64_t)q * o.n + i] = s;
  else
    (*o.heaps)[q].push(s, i);
}

// ------------------------------------------------------------------ scalar reference (never auto-vectorised)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize")
void scan_scalar(const uint32_t* codes, int64_t n, const Lay& L, const float* vf, const float* W, const float* a, int nq,
                 int64_t b0, int64_t b1, const Out& o) {
  for (int64_t blk = b0; blk < b1; ++blk) {
    const uint32_t* base = codes + blk * (int64_t)L.nw * BLK;
    const int nv = (int)std::min<int64_t>(BLK, n - blk * BLK);
    for (int q = 0; q < nq; ++q) {
      const float* w = W + (int64_t)q * L.dk;
      for (int v = 0; v < nv; ++v) {
        float acc = 0.f;
        for (int t = 0; t < L.dk; ++t) {
          uint32_t x = base[L.lo[t] * BLK + v] >> L.sr[t];
          if (L.sl[t] < 32) x |= base[L.hi[t] * BLK + v] << L.sl[t];
          x &= L.mask[t];
          acc = fma_f(w[t], (float)(int32_t)x - L.h[t], acc);
        }
        const int64_t i = blk * BLK + v;
        emit(o, q, i, finalize(a[q], vf, i, acc));
      }
    }
  }
}
#pragma GCC pop_options

// Coordinates of each tile split into "no straddle" and "straddle" lists (branch-free decode loops).
struct Tiles {
  std::vector<int32_t> ns, st;      // kernel coordinates
  std::vector<int32_t> ns_off, st_off;  // tile c: ns[ns_off[c] .. ns_off[c+1])
  int ntile;
  explicit Tiles(const Lay& L) {
    ntile = (L.dk + DC - 1) / DC;
    ns_off.push_back(0);
    st_off.push_back(0);
    for (int c = 0; c < ntile; ++c) {
      for (int t = c * DC; t < std::min(L.dk, (c + 1) * DC); ++t) (L.sl[t] < 32 ? st : ns).push_back(t);
      ns_off.push_back((int32_t)ns.size());
      st_off.push_back((int32_t)st.size());
    }
  }
};

// ------------------------------------------------------------------ AVX-512 (16 lanes, 2 registers per block)
#if defined(__AVX512F__)
inline void decode512(const uint32_t* base, const Lay& L, const Tiles& T, int c, float* tile) {
  const int t0 = c * DC;
  for (int p = T.ns_off[c]; p < T.ns_off[c + 1]; ++p) {
    const int t = T.ns[p];
    const uint32_t* w = base + L.lo[t] * BLK;
    const __m128i cr = _mm_cvtsi32_si128(L.sr[t]);
    const __m512i m = _mm512_set1_epi32((int)L.mask[t]);
    const __m512 hh = _mm512_set1_ps(L.h[t]);
    float* dst = tile + (t - t0) * BLK;
    for (int g = 0; g < 2; ++g) {
      __m512i x = _mm512_and_si512(_mm512_srl_epi32(_mm512_loadu_si512(w + 16 * g), cr), m);
      _mm512_store_ps(dst + 16 * g, _mm512_sub_ps(_mm512_cvtepi32_ps(x), hh));
    }
  }
  for (int p = T.st_off[c]; p < T.st_off[c + 1]; ++p) {
    const int t = T.st[p];
    const uint32_t* wl = base + L.lo[t] * BLK;
    const uint32_t* wh = base + L.hi[t] * BLK;
    const __m128i cr = _mm_cvtsi32_si128(L.sr[t]), cl = _mm_cvtsi32_si128(L.sl[t]);
    const __m512i m = _mm512_set1_epi32((int)L.mask[t]);
    const __m512 hh = _mm512_set1_ps(L.h[t]);
    float* dst = tile + (t - t0) * BLK;
    for (int g = 0; g < 2; ++g) {
      __m512i x = _mm512_or_si512(_mm512_srl_epi32(_mm512_loadu_si512(wl + 16 * g), cr),
                                  _mm512_sll_epi32(_mm512_loadu_si512(wh + 16 * g), cl));
      x = _mm512_and_si512(x, m);
      _mm512_store_ps(dst + 16 * g, _mm512_sub_ps(_mm512_cvtepi32_ps(x), hh));
    }
  }
}

// acc[q][32] += sum_t tile[t][:] * Wt[t][q0 + q], NQ queries kept in registers.
template <int NQ>
inline void fma512(const float* tile, int nt, const float* Wt, int nqall, int q0, float* acc) {
  __m512 r[NQ][2];
#pragma GCC unroll 8
  for (int q = 0; q < NQ; ++q) {
    r[q][0] = _mm512_load_ps(acc + q * BLK);
    r[q][1] = _mm512_load_ps(acc + q * BLK + 16);
  }
  for (int t = 0; t < nt; ++t) {
    const __m512 x0 = _mm512_load_ps(tile + t * BLK), x1 = _mm512_load_ps(tile + t * BLK + 16);
    const float* w = Wt + (int64_t)t * nqall + q0;
#pragma GCC unroll 8
    for (int q = 0; q < NQ; ++q) {
      const __m512 b = _mm512_set1_ps(w[q]);
      r[q][0] = _mm512_fmadd_ps(b, x0, r[q][0]);
      r[q][1] = _mm512_fmadd_ps(b, x1, r[q][1]);
    }
  }
#pragma GCC unroll 8
  for (int q = 0; q < NQ; ++q) {
    _mm512_store_ps(acc + q * BLK, r[q][0]);
    _mm512_store_ps(acc + q * BLK + 16, r[q][1]);
  }
}

void fma512_any(int nqt, const float* tile, int nt, const float* Wt, int nqall, int q0, float* acc) {
  switch (nqt) {
    case 1: fma512<1>(tile, nt, Wt, nqall, q0, acc); break;
    case 2: fma512<2>(tile, nt, Wt, nqall, q0, acc); break;
    case 3: fma512<3>(tile, nt, Wt, nqall, q0, acc); break;
    case 4: fma512<4>(tile, nt, Wt, nqall, q0, acc); break;
    case 5: fma512<5>(tile, nt, Wt, nqall, q0, acc); break;
    case 6: fma512<6>(tile, nt, Wt, nqall, q0, acc); break;
    case 7: fma512<7>(tile, nt, Wt, nqall, q0, acc); break;
    default: fma512<8>(tile, nt, Wt, nqall, q0, acc); break;
  }
}

// Small batches: decode each coordinate into registers and use it at once (no tile round trip); same t order.
template <int NQ>
inline void fused512(const uint32_t* base, const Lay& L, const float* Wt, int nqall, int q0, float* acc) {
  __m512 r[NQ][2];
#pragma GCC unroll 8
  for (int q = 0; q < NQ; ++q) r[q][0] = r[q][1] = _mm512_setzero_ps();
  for (int t = 0; t < L.dk; ++t) {
    const uint32_t* wl = base + L.lo[t] * BLK;
    const __m128i cr = _mm_cvtsi32_si128(L.sr[t]);
    __m512i x0 = _mm512_srl_epi32(_mm512_loadu_si512(wl), cr), x1 = _mm512_srl_epi32(_mm512_loadu_si512(wl + 16), cr);
    if (L.sl[t] < 32) {
      const uint32_t* wh = base + L.hi[t] * BLK;
      const __m128i cl = _mm_cvtsi32_si128(L.sl[t]);
      x0 = _mm512_or_si512(x0, _mm512_sll_epi32(_mm512_loadu_si512(wh), cl));
      x1 = _mm512_or_si512(x1, _mm512_sll_epi32(_mm512_loadu_si512(wh + 16), cl));
    }
    const __m512i m = _mm512_set1_epi32((int)L.mask[t]);
    const __m512 hh = _mm512_set1_ps(L.h[t]);
    const __m512 f0 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(x0, m)), hh);
    const __m512 f1 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(x1, m)), hh);
    const float* w = Wt + (int64_t)t * nqall + q0;
#pragma GCC unroll 8
    for (int q = 0; q < NQ; ++q) {
      const __m512 b = _mm512_set1_ps(w[q]);
      r[q][0] = _mm512_fmadd_ps(b, f0, r[q][0]);
      r[q][1] = _mm512_fmadd_ps(b, f1, r[q][1]);
    }
  }
#pragma GCC unroll 8
  for (int q = 0; q < NQ; ++q) {
    _mm512_store_ps(acc + q * BLK, r[q][0]);
    _mm512_store_ps(acc + q * BLK + 16, r[q][1]);
  }
}

void fused512_any(int nqt, const uint32_t* base, const Lay& L, const float* Wt, int nqall, int q0, float* acc) {
  switch (nqt) {
    case 1: fused512<1>(base, L, Wt, nqall, q0, acc); break;
    case 2: fused512<2>(base, L, Wt, nqall, q0, acc); break;
    case 3: fused512<3>(base, L, Wt, nqall, q0, acc); break;
    case 4: fused512<4>(base, L, Wt, nqall, q0, acc); break;
    case 5: fused512<5>(base, L, Wt, nqall, q0, acc); break;
    case 6: fused512<6>(base, L, Wt, nqall, q0, acc); break;
    case 7: fused512<7>(base, L, Wt, nqall, q0, acc); break;
    default: fused512<8>(base, L, Wt, nqall, q0, acc); break;
  }
}
#endif

// ------------------------------------------------------------------ AVX2 (8 lanes, 4 registers per block)
#if defined(__AVX2__) && defined(__FMA__)
inline void decode256(const uint32_t* base, const Lay& L, const Tiles& T, int c, float* tile) {
  const int t0 = c * DC;
  for (int p = T.ns_off[c]; p < T.ns_off[c + 1]; ++p) {
    const int t = T.ns[p];
    const uint32_t* w = base + L.lo[t] * BLK;
    const __m128i cr = _mm_cvtsi32_si128(L.sr[t]);
    const __m256i m = _mm256_set1_epi32((int)L.mask[t]);
    const __m256 hh = _mm256_set1_ps(L.h[t]);
    float* dst = tile + (t - t0) * BLK;
    for (int g = 0; g < 4; ++g) {
      __m256i x = _mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256((const __m256i*)(w + 8 * g)), cr), m);
      _mm256_store_ps(dst + 8 * g, _mm256_sub_ps(_mm256_cvtepi32_ps(x), hh));
    }
  }
  for (int p = T.st_off[c]; p < T.st_off[c + 1]; ++p) {
    const int t = T.st[p];
    const uint32_t* wl = base + L.lo[t] * BLK;
    const uint32_t* wh = base + L.hi[t] * BLK;
    const __m128i cr = _mm_cvtsi32_si128(L.sr[t]), cl = _mm_cvtsi32_si128(L.sl[t]);
    const __m256i m = _mm256_set1_epi32((int)L.mask[t]);
    const __m256 hh = _mm256_set1_ps(L.h[t]);
    float* dst = tile + (t - t0) * BLK;
    for (int g = 0; g < 4; ++g) {
      __m256i x = _mm256_or_si256(_mm256_srl_epi32(_mm256_loadu_si256((const __m256i*)(wl + 8 * g)), cr),
                                  _mm256_sll_epi32(_mm256_loadu_si256((const __m256i*)(wh + 8 * g)), cl));
      x = _mm256_and_si256(x, m);
      _mm256_store_ps(dst + 8 * g, _mm256_sub_ps(_mm256_cvtepi32_ps(x), hh));
    }
  }
}

template <int NQ>
inline void fma256(const float* tile, int nt, const float* Wt, int nqall, int q0, float* acc) {
  __m256 r[NQ][4];
  for (int q = 0; q < NQ; ++q)
    for (int g = 0; g < 4; ++g) r[q][g] = _mm256_load_ps(acc + q * BLK + 8 * g);
  for (int t = 0; t < nt; ++t) {
    const float* w = Wt + (int64_t)t * nqall + q0;
    __m256 x[4];
    for (int g = 0; g < 4; ++g) x[g] = _mm256_load_ps(tile + t * BLK + 8 * g);
    for (int q = 0; q < NQ; ++q) {
      const __m256 b = _mm256_set1_ps(w[q]);
      for (int g = 0; g < 4; ++g) r[q][g] = _mm256_fmadd_ps(b, x[g], r[q][g]);
    }
  }
  for (int q = 0; q < NQ; ++q)
    for (int g = 0; g < 4; ++g) _mm256_store_ps(acc + q * BLK + 8 * g, r[q][g]);
}

template <int NQ>
inline void fused256(const uint32_t* base, const Lay& L, const float* Wt, int nqall, int q0, float* acc) {
  __m256 r[NQ][4];
  for (int q = 0; q < NQ; ++q)
    for (int g = 0; g < 4; ++g) r[q][g] = _mm256_setzero_ps();
  for (int t = 0; t < L.dk; ++t) {
    const uint32_t* wl = base + L.lo[t] * BLK;
    const __m128i cr = _mm_cvtsi32_si128(L.sr[t]);
    __m256i x[4];
    for (int g = 0; g < 4; ++g) x[g] = _mm256_srl_epi32(_mm256_loadu_si256((const __m256i*)(wl + 8 * g)), cr);
    if (L.sl[t] < 32) {
      const uint32_t* wh = base + L.hi[t] * BLK;
      const __m128i cl = _mm_cvtsi32_si128(L.sl[t]);
      for (int g = 0; g < 4; ++g)
        x[g] = _mm256_or_si256(x[g], _mm256_sll_epi32(_mm256_loadu_si256((const __m256i*)(wh + 8 * g)), cl));
    }
    const __m256i m = _mm256_set1_epi32((int)L.mask[t]);
    const __m256 hh = _mm256_set1_ps(L.h[t]);
    __m256 f[4];
    for (int g = 0; g < 4; ++g) f[g] = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(x[g], m)), hh);
    const float* w = Wt + (int64_t)t * nqall + q0;
    for (int q = 0; q < NQ; ++q) {
      const __m256 b = _mm256_set1_ps(w[q]);
      for (int g = 0; g < 4; ++g) r[q][g] = _mm256_fmadd_ps(b, f[g], r[q][g]);
    }
  }
  for (int q = 0; q < NQ; ++q)
    for (int g = 0; g < 4; ++g) _mm256_store_ps(acc + q * BLK + 8 * g, r[q][g]);
}
#endif

// ------------------------------------------------------------------ tiled scan (decode a tile once, reuse for all queries)
template <int ISA>
void scan_simd(const uint32_t* codes, int64_t n, const Lay& L, const Tiles& T, const float* vf, const float* Wt,
               const float* a, int nq, int64_t b0, int64_t b1, const Out& o) {
  float* tile = (float*)std::aligned_alloc(64, sizeof(float) * DC * BLK);
  float* acc = (float*)std::aligned_alloc(64, sizeof(float) * BLK * (size_t)nq);
  for (int64_t blk = b0; blk < b1; ++blk) {
    const uint32_t* base = codes + blk * (int64_t)L.nw * BLK;
    if (nq <= FUSED_MAX[ISA]) {   // small batch: fused decode + FMA, all queries in registers
#if defined(__AVX512F__)
      if (ISA == 2) fused512_any(nq, base, L, Wt, nq, 0, acc);
#endif
#if defined(__AVX2__) && defined(__FMA__)
      if (ISA == 1) {
        if (nq == 2) fused256<2>(base, L, Wt, nq, 0, acc);
        else fused256<1>(base, L, Wt, nq, 0, acc);
      }
#endif
    } else {  // larger batch: decode a tile of DC coordinates once, reuse it for every query
      std::memset(acc, 0, sizeof(float) * BLK * (size_t)nq);
      for (int c = 0; c < T.ntile; ++c) {
        const int t0 = c * DC, nt = std::min(L.dk, t0 + DC) - t0;
        const float* Wc = Wt + (int64_t)t0 * nq;
#if defined(__AVX512F__)
        if (ISA == 2) {
          decode512(base, L, T, c, tile);
          for (int q0 = 0; q0 < nq; q0 += 8) fma512_any(std::min(8, nq - q0), tile, nt, Wc, nq, q0, acc + q0 * BLK);
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (ISA == 1) {
          decode256(base, L, T, c, tile);
          int q0 = 0;
          for (; q0 + 2 <= nq; q0 += 2) fma256<2>(tile, nt, Wc, nq, q0, acc + q0 * BLK);
          if (q0 < nq) fma256<1>(tile, nt, Wc, nq, q0, acc + q0 * BLK);
        }
#endif
      }
    }
    const int nv = (int)std::min<int64_t>(BLK, n - blk * BLK);
    for (int q = 0; q < nq; ++q)
      for (int v = 0; v < nv; ++v) {
        const int64_t i = blk * BLK + v;
        emit(o, q, i, finalize(a[q], vf, i, acc[q * BLK + v]));
      }
  }
  std::free(tile);
  std::free(acc);
}

int compiled_mask() {
  int m = 1;
#if defined(__AVX2__) && defined(__FMA__)
  m |= 2;
#endif
#if defined(__AVX512F__)
  m |= 4;
#endif
  return m;
}

int runtime_mask() {
  __builtin_cpu_init();
  int m = 1;
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) m |= 2;
  if (__builtin_cpu_supports("avx512f")) m |= 4;
  return m;
}

}  // namespace

extern "C" {

// Bit masks: 1 = scalar, 2 = AVX2(+FMA) path, 4 = AVX-512F path.
int qdot_isa_compiled() { return compiled_mask(); }
int qdot_isa_runtime() { return runtime_mask(); }

// q' = Q @ Qf (Q: nq x D, Qf: D x dall, row-major), W[q, t] = q'[kidx[t]] * step[t], a[q] = Q[q] . mu (mu may be
// null -> 0). Float32 accumulation in k order. Parallel over (query, column block).
int qdot_prepare(const float* Q, int nq, int D, const float* Qf, int dall, const float* mu, const int32_t* kidx,
                 const float* step, int dk, int nthreads, float* W, float* a) {
  if (nq < 0 || D <= 0 || dall <= 0 || dk < 0 || nthreads < 1) return -1;
  const int CB = 256, ncb = (dall + CB - 1) / CB;
  std::vector<float> qp((size_t)nq * dall);
  // threads only when the transform is big enough to amortise a fork/join (~2^20 multiply-adds)
  const bool par = nthreads > 1 && (int64_t)nq * D * dall >= (int64_t(1) << 20);
#pragma omp parallel for collapse(2) schedule(static) num_threads(nthreads) if (par)
  for (int q = 0; q < nq; ++q)
    for (int cb = 0; cb < ncb; ++cb) {
      const int c0 = cb * CB, c1 = std::min(dall, c0 + CB);
      float* o = qp.data() + (size_t)q * dall;
      for (int c = c0; c < c1; ++c) o[c] = 0.f;
      for (int k = 0; k < D; ++k) {
        const float s = Q[(size_t)q * D + k];
        const float* r = Qf + (size_t)k * dall;
        for (int c = c0; c < c1; ++c) o[c] = fma_f(s, r[c], o[c]);
      }
    }
  for (int q = 0; q < nq; ++q) {
    for (int t = 0; t < dk; ++t) W[(size_t)q * dk + t] = qp[(size_t)q * dall + kidx[t]] * step[t];
    float s = 0.f;
    if (mu)
      for (int k = 0; k < D; ++k) s = fma_f(Q[(size_t)q * D + k], mu[k], s);
    a[q] = s;
  }
  return 0;
}

// Scan n packed vectors (block32 layout, nw words per vector) for nq queries with weights W (nq x dk) and offsets a.
// vf: per-vector factor (n floats) or null. isa: 0 scalar, 1 AVX2, 2 AVX-512. out_all (nq x n) non-null -> write
// every score; else top-k per query into out_idx / out_score (nq x k, best first; -1 / -inf when n < k).
// Returns 0, or -1 bad arguments, -2 ISA path not compiled, -3 ISA not supported by this CPU.
int qdot_scan(const uint32_t* codes, int64_t n, int nw, int dk, const int32_t* lo, const int32_t* hi, const int32_t* sr,
              const int32_t* sl, const uint32_t* mask, const float* h, const float* vf, const float* W, const float* a,
              int nq, int k, int isa, int nthreads, float* out_all, int64_t* out_idx, float* out_score) {
  if (n < 0 || nw < 0 || dk < 0 || nq < 0 || nthreads < 1 || isa < 0 || isa > 2) return -1;
  if (!out_all && (k < 1 || !out_idx || !out_score)) return -1;
  for (int t = 0; t < dk; ++t)
    if (lo[t] < 0 || lo[t] >= nw || hi[t] < lo[t] || hi[t] >= nw || sr[t] < 0 || sr[t] > 31 || sl[t] < 1 || sl[t] > 32)
      return -1;
  const int bit = 1 << isa;
  if (!(compiled_mask() & bit)) return -2;
  if (!(runtime_mask() & bit)) return -3;
  if (nq == 0) return 0;  // nothing to scan (the fused path assumes 1 <= nq)
  Lay L{dk, nw, lo, hi, sr, sl, mask, h};
  Tiles T(L);
  const int64_t nb = (n + BLK - 1) / BLK;
  std::vector<float> Wt((size_t)dk * nq);  // transposed weights (dk x nq) for the SIMD paths
  for (int q = 0; q < nq; ++q)
    for (int t = 0; t < dk; ++t) Wt[(size_t)t * nq + q] = W[(size_t)q * dk + t];
  const int kk = out_all ? 0 : k;
  // at least MIN_BLK_PER_THREAD blocks per thread (tiny scans run on fewer threads; results do not depend on it)
  const int nthr = (int)std::max<int64_t>(1, std::min<int64_t>(nthreads, nb / MIN_BLK_PER_THREAD));
  std::vector<std::vector<Cand>> res(nthr);  // per thread: nq consecutive runs of <= kk kept candidates
  std::vector<std::vector<int>> cnt(nthr);
  int used = 1;
#pragma omp parallel num_threads(nthr)
  {
    const int th = omp_get_thread_num(), nt = omp_get_num_threads();
#pragma omp single
    used = nt;
    const int64_t b0 = nb * th / nt, b1 = nb * (th + 1) / nt;
    // heaps allocated by the thread that uses them (no false sharing between threads)
    std::vector<Cand> store((size_t)nq * (kk > 0 ? kk : 1));
    std::vector<TopK> heaps(nq);
    for (int q = 0; q < nq; ++q) heaps[q] = TopK{store.data() + (size_t)q * (kk > 0 ? kk : 1), kk, 0};
    Out o{nq, kk, n, out_all, &heaps};
    if (isa == 0)
      scan_scalar(codes, n, L, vf, W, a, nq, b0, b1, o);
#if defined(__AVX2__) && defined(__FMA__)
    else if (isa == 1)
      scan_simd<1>(codes, n, L, T, vf, Wt.data(), a, nq, b0, b1, o);
#endif
#if defined(__AVX512F__)
    else if (isa == 2)
      scan_simd<2>(codes, n, L, T, vf, Wt.data(), a, nq, b0, b1, o);
#endif
    if (!out_all) {
      cnt[th].resize(nq);
      for (int q = 0; q < nq; ++q) {
        cnt[th][q] = heaps[q].sz;
        res[th].insert(res[th].end(), heaps[q].h, heaps[q].h + heaps[q].sz);
      }
    }
  }
  if (out_all) return 0;
  std::vector<Cand> all;
  std::vector<size_t> pos(used, 0);
  for (int q = 0; q < nq; ++q) {
    all.clear();
    for (int th = 0; th < used; ++th) {
      all.insert(all.end(), res[th].begin() + pos[th], res[th].begin() + pos[th] + cnt[th][q]);
      pos[th] += cnt[th][q];
    }
    const int m = std::min<int64_t>(k, (int64_t)all.size());
    std::partial_sort(all.begin(), all.begin() + m, all.end(), CmpBetter());
    for (int r = 0; r < k; ++r) {
      out_idx[(size_t)q * k + r] = r < m ? all[r].i : -1;
      out_score[(size_t)q * k + r] = r < m ? all[r].s : -INFINITY;
    }
  }
  return 0;
}

}  // extern "C"
