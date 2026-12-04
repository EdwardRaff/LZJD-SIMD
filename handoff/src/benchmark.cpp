#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <immintrin.h>
#include "intersection.h"

// METHOD MAP
// M0  naive_intersection / naive_count             scalar references
// M1  inoue_scalar_3x3                             scalar block baseline
// M2  inoue_simd_4x4                               SSSE3 hierarchical filter
// M3  inoue_sttni_8x8                              low-16 STTNI filter
// M4  rebased_sat16_8x8                            saturating-rebase experiment
// M5  pair_broadcast_count_*_sse                   SSE full-width matrices
// M6  pair_broadcast_count_*_avx2                  AVX2 full-width matrices
// M7  pair_broadcast_count_8x8                     AVX-512 pair matrix
// M8  conflict_count_8x8                           AVX-512CD conflict detection
// M9  odd_even_network_count_8x8                   Batcher merge/count network
// M10 fastpack_*                                    pinned upstream baselines
// M11 *_unroll2                                    deterministic look-ahead
//
// All cardinality-only kernels assume each input is independently sorted and
// contains no internal duplicates. See docs/CODE_MAP.md in the handoff bundle
// for the invariant, proof sketch, ISA requirements, and experiment mapping.

using u32 = std::uint32_t;
using IntersectionFn = std::size_t (*)(const u32 *, std::size_t,
                                       const u32 *, std::size_t, u32 *);

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

// M0: Conventional merge-based set intersection. Inputs must be sorted and
// unique. The materializing and count-only forms distinguish output-store cost
// from the comparison/control cost.
NOINLINE std::size_t naive_intersection(const u32 *a, std::size_t na,
                                        const u32 *b, std::size_t nb, u32 *out) {
  std::size_t ia = 0, ib = 0, nout = 0;
  while (ia < na && ib < nb) {
    const u32 av = a[ia];
    const u32 bv = b[ib];
    if (av < bv) {
      ++ia;
    } else if (bv < av) {
      ++ib;
    } else {
      out[nout++] = av;
      ++ia;
      ++ib;
    }
  }
  return nout;
}

// Same scalar walk when only the cardinality is required.
NOINLINE std::size_t naive_count(const u32 *a, std::size_t na,
                                 const u32 *b, std::size_t nb, u32 *) {
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia < na && ib < nb) {
    const u32 av = a[ia];
    const u32 bv = b[ib];
    if (av < bv) {
      ++ia;
    } else if (bv < av) {
      ++ib;
    } else {
      ++count;
      ++ia;
      ++ib;
    }
  }
  return count;
}

// M1: Inoue, Ohara, and Taura's scalar block algorithm for similarly sized,
// low-selectivity sets. Their model predicts S=3 as the best scalar block size.
NOINLINE std::size_t inoue_scalar_3x3(const u32 *a, std::size_t na,
                                     const u32 *b, std::size_t nb, u32 *out) {
  constexpr std::size_t S = 3;
  std::size_t ia = 0, ib = 0, nout = 0;
  while (ia + S <= na && ib + S <= nb) {
    for (std::size_t x = 0; x < S; ++x) {
      for (std::size_t y = 0; y < S; ++y) {
        if (a[ia + x] == b[ib + y]) out[nout++] = a[ia + x];
      }
    }
    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return nout + naive_intersection(a + ia, na - ia, b + ib, nb - ib,
                                   out + nout);
}

// M2: Paper-faithful 4x4 hierarchical filtering for 32-bit integers:
// compare the two low bytes of all 16 pairs with SSSE3, then run full scalar
// comparisons only when the 16-bit filter reports a possible match.
NOINLINE std::size_t inoue_simd_4x4(const u32 *a, std::size_t na,
                                   const u32 *b, std::size_t nb, u32 *out) {
  constexpr std::size_t S = 4;
  const __m128i a_byte0 = _mm_setr_epi8(
      0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
  const __m128i b_byte0 = _mm_setr_epi8(
      0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12);
  const __m128i ones = _mm_set1_epi8(1);
  const __m128i a_byte1 = _mm_add_epi8(a_byte0, ones);
  const __m128i b_byte1 = _mm_add_epi8(b_byte0, ones);

  std::size_t ia = 0, ib = 0, nout = 0;
  while (ia + S <= na && ib + S <= nb) {
    const __m128i va = _mm_loadu_si128(
        reinterpret_cast<const __m128i *>(a + ia));
    const __m128i vb = _mm_loadu_si128(
        reinterpret_cast<const __m128i *>(b + ib));

    const __m128i eq0 = _mm_cmpeq_epi8(_mm_shuffle_epi8(va, a_byte0),
                                       _mm_shuffle_epi8(vb, b_byte0));
    const __m128i eq1 = _mm_cmpeq_epi8(_mm_shuffle_epi8(va, a_byte1),
                                       _mm_shuffle_epi8(vb, b_byte1));
    const unsigned candidates = static_cast<unsigned>(
        _mm_movemask_epi8(_mm_and_si128(eq0, eq1)));

    if (candidates != 0) {
      unsigned mask = candidates;
      while (mask != 0) {
        const unsigned bit = std::countr_zero(mask);
        const std::size_t x = bit / S;
        const std::size_t y = bit % S;
        if (a[ia + x] == b[ib + y]) out[nout++] = a[ia + x];
        mask &= mask - 1;
      }
    }

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return nout + naive_intersection(a + ia, na - ia, b + ib, nb - ib,
                                   out + nout);
}

#ifdef __SSE4_2__
// M3: Intel STTNI variant from the paper: compare the low 16 bits of two 8-value
// blocks with PCMPESTRM, then check all full-width pairs only after a hit.
NOINLINE std::size_t inoue_sttni_8x8(const u32 *a, std::size_t na,
                                    const u32 *b, std::size_t nb, u32 *out) {
  constexpr std::size_t S = 8;
  const __m128i low16 = _mm_set1_epi32(0xffff);
  constexpr int mode =
      _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK;
  std::size_t ia = 0, ib = 0, nout = 0;
  while (ia + S <= na && ib + S <= nb) {
    const __m128i a0 = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + ia)), low16);
    const __m128i a1 = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + ia + 4)), low16);
    const __m128i b0 = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + ib)), low16);
    const __m128i b1 = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + ib + 4)), low16);
    const __m128i apacked = _mm_packus_epi32(a0, a1);
    const __m128i bpacked = _mm_packus_epi32(b0, b1);
    const __m128i candidates =
        _mm_cmpestrm(apacked, S, bpacked, S, mode);
    if (_mm_cvtsi128_si32(candidates) != 0) {
      for (std::size_t x = 0; x < S; ++x) {
        for (std::size_t y = 0; y < S; ++y) {
          if (a[ia + x] == b[ib + y]) out[nout++] = a[ia + x];
        }
      }
    }
    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return nout + naive_intersection(a + ia, na - ia, b + ib, nb - ib,
                                   out + nout);
}
#endif

#if defined(__AVX2__) && defined(__SSE4_2__)
inline __m128i pack_u32_to_sat_u16(__m256i values) {
  const __m256i capped =
      _mm256_min_epu32(values, _mm256_set1_epi32(0xffff));
  return _mm_packus_epi32(_mm256_castsi256_si128(capped),
                          _mm256_extracti128_si256(capped, 1));
}

// M4: Proposed experiment: subtract the minimum head, saturate eight differences
// from each block to 16 bits, mass-compare, then verify candidate B lanes at
// full width. Saturated 0xffff lanes must remain candidates for correctness.
NOINLINE std::size_t rebased_sat16_8x8(const u32 *a, std::size_t na,
                                      const u32 *b, std::size_t nb, u32 *out) {
  constexpr std::size_t S = 8;
  constexpr int mode =
      _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK;
  std::size_t ia = 0, ib = 0, nout = 0;
  while (ia + S <= na && ib + S <= nb) {
    const u32 base = std::min(a[ia], b[ib]);
    const __m256i basev = _mm256_set1_epi32(base);
    const __m256i va =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + ia));
    const __m256i vb =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + ib));
    const __m128i apacked =
        pack_u32_to_sat_u16(_mm256_sub_epi32(va, basev));
    const __m128i bpacked =
        pack_u32_to_sat_u16(_mm256_sub_epi32(vb, basev));
    unsigned candidates = static_cast<unsigned>(_mm_cvtsi128_si32(
                              _mm_cmpestrm(apacked, S, bpacked, S, mode))) &
                          0xffu;

    while (candidates != 0) {
      const unsigned y = std::countr_zero(candidates);
      const __m256i needle = _mm256_set1_epi32(b[ib + y]);
      const __m256i equal = _mm256_cmpeq_epi32(va, needle);
      if (!_mm256_testz_si256(equal, equal))
        out[nout++] = b[ib + y];
      candidates &= candidates - 1;
    }

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return nout + naive_intersection(a + ia, na - ia, b + ib, nb - ib,
                                   out + nout);
}
#endif

#ifdef __SSE2__
// M5a: Width-scaled complete equality circuit: all four pairs in one 128-bit
// comparison. Lanes are [A0,A1,A0,A1] and [B0,B0,B1,B1].
NOINLINE std::size_t pair_broadcast_count_2x2_sse(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 2;
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    const __m128i va =
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(a + ia));
    const __m128i vb =
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + ib));
    const __m128i doubled_a =
        _mm_shuffle_epi32(va, _MM_SHUFFLE(1, 0, 1, 0));
    const __m128i two_needles =
        _mm_shuffle_epi32(vb, _MM_SHUFFLE(1, 1, 0, 0));
    const __m128i equal = _mm_cmpeq_epi32(doubled_a, two_needles);
    const unsigned matched = static_cast<unsigned>(
        _mm_movemask_ps(_mm_castsi128_ps(equal)));
    count += static_cast<std::size_t>(std::popcount(matched));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return count + naive_count(a + ia, na - ia, b + ib, nb - ib, nullptr);
}

// M5b: Larger-block SSE alternative: four broadcasts cover the 4x4 matrix. It
// performs twice as many vector equality instructions overall as 2x2, but
// halves the number of loop-carried pointer decisions.
NOINLINE std::size_t pair_broadcast_count_4x4_sse(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 4;
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    const __m128i va =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + ia));
    unsigned matched = 0;
    for (std::size_t y = 0; y < S; ++y) {
      const __m128i needle = _mm_set1_epi32(static_cast<int>(b[ib + y]));
      const __m128i equal = _mm_cmpeq_epi32(va, needle);
      matched |= static_cast<unsigned>(
          _mm_movemask_ps(_mm_castsi128_ps(equal)));
    }
    count += static_cast<std::size_t>(std::popcount(matched));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return count + naive_count(a + ia, na - ia, b + ib, nb - ib, nullptr);
}
#endif

#ifdef __AVX2__
// M6 shared primitive: exact 8x8 equality matrix using eight AVX2 broadcasts.
inline unsigned pair_mask_8x8_avx2(const u32 *a, const u32 *b) {
  const __m256i va =
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a));
  unsigned matched = 0;
  for (std::size_t y = 0; y < 8; ++y) {
    const __m256i needle = _mm256_set1_epi32(static_cast<int>(b[y]));
    const __m256i equal = _mm256_cmpeq_epi32(va, needle);
    matched |= static_cast<unsigned>(
        _mm256_movemask_ps(_mm256_castsi256_ps(equal)));
  }
  return matched;
}

// M6a: Width-scaled complete equality circuit: two rounds cover all 16 pairs.
// Each round checks all four A values against two B values.
NOINLINE std::size_t pair_broadcast_count_4x4_avx2(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 4;
  const __m256i selectors[2] = {
      _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
      _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3)};
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    const __m128i va =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + ia));
    const __m128i vb =
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + ib));
    const __m256i doubled_a = _mm256_broadcastsi128_si256(va);
    const __m256i b_source = _mm256_broadcastsi128_si256(vb);

    unsigned matched = 0;
    for (const __m256i selector : selectors) {
      const __m256i two_needles =
          _mm256_permutevar8x32_epi32(b_source, selector);
      const __m256i equal = _mm256_cmpeq_epi32(doubled_a, two_needles);
      matched |= static_cast<unsigned>(
          _mm256_movemask_ps(_mm256_castsi256_ps(equal)));
    }
    count += static_cast<std::size_t>(std::popcount(matched));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return count + naive_count(a + ia, na - ia, b + ib, nb - ib, nullptr);
}


// M6b: Larger-block AVX2 alternative: eight broadcasts cover the 8x8 matrix while
// halving pointer-decision iterations relative to the 4x4 form.
NOINLINE std::size_t pair_broadcast_count_8x8_avx2(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 8;
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    const unsigned matched = pair_mask_8x8_avx2(a + ia, b + ib);
    count += static_cast<std::size_t>(std::popcount(matched));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return count + naive_count(a + ia, na - ia, b + ib, nb - ib, nullptr);
}

// M11a: Execute two known-successive block pairs together. The next pair is resolved
// from the current maxima before either equality mask is consumed, exposing two
// independent SIMD comparison chains and halving loop-control frequency.
NOINLINE std::size_t pair_broadcast_count_8x8_avx2_unroll2(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *out) {
  constexpr std::size_t S = 8;
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    const u32 amax0 = a[ia + S - 1];
    const u32 bmax0 = b[ib + S - 1];
    const std::size_t ia1 = ia + S * (amax0 <= bmax0);
    const std::size_t ib1 = ib + S * (bmax0 <= amax0);
    if (ia1 + S > na || ib1 + S > nb) break;

    const u32 amax1 = a[ia1 + S - 1];
    const u32 bmax1 = b[ib1 + S - 1];
    const std::size_t ia2 = ia1 + S * (amax1 <= bmax1);
    const std::size_t ib2 = ib1 + S * (bmax1 <= amax1);

    const unsigned matched0 = pair_mask_8x8_avx2(a + ia, b + ib);
    const unsigned matched1 = pair_mask_8x8_avx2(a + ia1, b + ib1);
    count += static_cast<std::size_t>(std::popcount(matched0));
    count += static_cast<std::size_t>(std::popcount(matched1));
    ia = ia2;
    ib = ib2;
  }
  return count + pair_broadcast_count_8x8_avx2(
                     a + ia, na - ia, b + ib, nb - ib, out);
}
#endif

#ifdef __AVX512F__
// M7 shared primitive: four 16-lane rounds cover all 64 pairs in an 8x8 block.
inline unsigned pair_mask_8x8_avx512(const u32 *a, const u32 *b) {
  const __m512i selectors[4] = {
      _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0,
                        1, 1, 1, 1, 1, 1, 1, 1),
      _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2,
                        3, 3, 3, 3, 3, 3, 3, 3),
      _mm512_setr_epi32(4, 4, 4, 4, 4, 4, 4, 4,
                        5, 5, 5, 5, 5, 5, 5, 5),
      _mm512_setr_epi32(6, 6, 6, 6, 6, 6, 6, 6,
                        7, 7, 7, 7, 7, 7, 7, 7)};
  const __m256i va =
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a));
    const __m512i doubled_a = _mm512_broadcast_i64x4(va);
    const __m512i b_source = _mm512_broadcast_i64x4(
      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b)));

  __mmask16 matched = 0;
  for (const __m512i selector : selectors) {
    const __m512i two_needles =
        _mm512_permutexvar_epi32(selector, b_source);
    matched |= _mm512_cmpeq_epu32_mask(doubled_a, two_needles);
  }
  return static_cast<unsigned>(matched);
}

NOINLINE std::size_t pair_broadcast_count_8x8(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 8;
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    const unsigned matched = pair_mask_8x8_avx512(a + ia, b + ib);
    count += static_cast<std::size_t>(
        std::popcount(matched));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }

  while (ia < na && ib < nb) {
    if (a[ia] < b[ib]) {
      ++ia;
    } else if (b[ib] < a[ia]) {
      ++ib;
    } else {
      ++count;
      ++ia;
      ++ib;
    }
  }
  return count;
}

// M11b: deterministic two-step look-ahead for M7. This was retained as a
// measured negative result for rotating inputs.
NOINLINE std::size_t pair_broadcast_count_8x8_avx512_unroll2(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *out) {
  constexpr std::size_t S = 8;
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    const u32 amax0 = a[ia + S - 1];
    const u32 bmax0 = b[ib + S - 1];
    const std::size_t ia1 = ia + S * (amax0 <= bmax0);
    const std::size_t ib1 = ib + S * (bmax0 <= amax0);
    if (ia1 + S > na || ib1 + S > nb) break;

    const u32 amax1 = a[ia1 + S - 1];
    const u32 bmax1 = b[ib1 + S - 1];
    const std::size_t ia2 = ia1 + S * (amax1 <= bmax1);
    const std::size_t ib2 = ib1 + S * (bmax1 <= amax1);

    const unsigned matched0 = pair_mask_8x8_avx512(a + ia, b + ib);
    const unsigned matched1 = pair_mask_8x8_avx512(a + ia1, b + ib1);
    count += static_cast<std::size_t>(std::popcount(matched0));
    count += static_cast<std::size_t>(std::popcount(matched1));
    ia = ia2;
    ib = ib2;
  }
  return count + pair_broadcast_count_8x8(
                     a + ia, na - ia, b + ib, nb - ib, out);
}
#endif

#ifdef __AVX512CD__
NOINLINE std::size_t conflict_count_8x8(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 8;
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    __m512i values = _mm512_castsi256_si512(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + ia)));
    values = _mm512_inserti64x4(
        values,
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + ib)), 1);

    // M8: Each input block is internally unique, so the only earlier-lane
    // conflicts are B values equal to a value in A.
    const __m512i conflicts = _mm512_conflict_epi32(values);
    const __mmask16 matched = _mm512_test_epi32_mask(conflicts, conflicts);
    count += static_cast<std::size_t>(
        std::popcount(static_cast<unsigned>(matched)));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }

  while (ia < na && ib < nb) {
    if (a[ia] < b[ib]) {
      ++ia;
    } else if (b[ib] < a[ia]) {
      ++ib;
    } else {
      ++count;
      ++ia;
      ++ib;
    }
  }
  return count;
}
#endif

#ifdef __AVX512F__
// M9 primitive: one sparse layer of Batcher's odd-even 8+8 merging network.
inline __m512i odd_even_stage(__m512i values, __m512i partners,
                              __mmask16 lower_lanes) {
  const __m512i paired = _mm512_permutexvar_epi32(partners, values);
  const __m512i lower = _mm512_min_epu32(values, paired);
  const __m512i upper = _mm512_max_epu32(values, paired);
  return _mm512_mask_blend_epi32(lower_lanes, upper, lower);
}

NOINLINE std::size_t odd_even_network_count_8x8(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 8;
  const __m512i adjacent =
      _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8,
                        9, 10, 11, 12, 13, 14, 15, 15);
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    __m512i merged = _mm512_castsi256_si512(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + ia)));
    merged = _mm512_inserti64x4(
        merged,
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + ib)), 1);

    merged = odd_even_stage(
        merged,
        _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15,
                          0, 1, 2, 3, 4, 5, 6, 7),
        0x00ff);
    merged = odd_even_stage(
        merged,
        _mm512_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11,
                          4, 5, 6, 7, 12, 13, 14, 15),
        0x00f0);
    merged = odd_even_stage(
        merged,
        _mm512_setr_epi32(0, 1, 4, 5, 2, 3, 8, 9,
                          6, 7, 12, 13, 10, 11, 14, 15),
        0x0ccc);
    merged = odd_even_stage(
        merged,
        _mm512_setr_epi32(0, 2, 1, 4, 3, 6, 5, 8,
                          7, 10, 9, 12, 11, 14, 13, 15),
        0x2aaa);

    const __m512i next = _mm512_permutexvar_epi32(adjacent, merged);
    const __mmask16 equal = _mm512_cmpeq_epu32_mask(merged, next) & 0x7fff;
    count += static_cast<std::size_t>(std::popcount(
        static_cast<unsigned>(equal)));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }

  while (ia < na && ib < nb) {
    if (a[ia] < b[ib]) {
      ++ia;
    } else if (b[ib] < a[ia]) {
      ++ib;
    } else {
      ++count;
      ++ia;
      ++ib;
    }
  }
  return count;
}
#endif

// M10: Thin wrappers around the pinned fast-pack uncompressed implementations.
NOINLINE std::size_t fastpack_scalar(const u32 *a, std::size_t na,
                                     const u32 *b, std::size_t nb, u32 *out) {
  return SIMDCompressionLib::scalar(a, na, b, nb, out);
}

NOINLINE std::size_t fastpack_simd_sse(const u32 *a, std::size_t na,
                                       const u32 *b, std::size_t nb, u32 *out) {
  return SIMDCompressionLib::SIMDintersection(a, na, b, nb, out);
}

#ifdef __AVX2__
NOINLINE std::size_t fastpack_simd_avx2(const u32 *a, std::size_t na,
                                        const u32 *b, std::size_t nb, u32 *out) {
  return SIMDCompressionLib::SIMDintersection_avx2(a, na, b, nb, out);
}
#endif

struct Algorithm {
  std::string_view name;
  IntersectionFn fn;
  bool cardinality_only = false;
};

struct Pair {
  std::vector<u32> a;
  std::vector<u32> b;
};

struct RebaseStats {
  std::uint64_t blocks = 0;
  std::uint64_t both_saturated = 0;
};

RebaseStats rebase_stats(std::span<const Pair> pairs) {
  constexpr std::size_t S = 8;
  RebaseStats stats;
  for (const Pair &p : pairs) {
    std::size_t ia = 0, ib = 0;
    while (ia + S <= p.a.size() && ib + S <= p.b.size()) {
      const u32 base = std::min(p.a[ia], p.b[ib]);
      ++stats.blocks;
      stats.both_saturated +=
          static_cast<std::uint64_t>(p.a[ia + S - 1] - base > 0xffffu &&
                                     p.b[ib + S - 1] - base > 0xffffu);
      const u32 amax = p.a[ia + S - 1];
      const u32 bmax = p.b[ib + S - 1];
      ia += S * (amax <= bmax);
      ib += S * (bmax <= amax);
    }
  }
  return stats;
}

std::vector<u32> random_unique_sorted(std::mt19937_64 &rng, std::size_t n) {
  std::vector<u32> values;
  values.reserve(n);
  while (values.size() < n) {
    const std::size_t missing = n - values.size();
    for (std::size_t i = 0; i < missing; ++i)
      values.push_back(static_cast<u32>(rng()));
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
  }
  return values;
}

Pair make_uniform_pair(std::mt19937_64 &rng, std::size_t n) {
  return {random_unique_sorted(rng, n), random_unique_sorted(rng, n)};
}

Pair make_overlap_pair(std::mt19937_64 &rng, std::size_t n,
                       std::size_t overlap) {
  if (overlap > n) throw std::invalid_argument("overlap > n");
  std::vector<u32> common = random_unique_sorted(rng, overlap);
  std::set<u32> aset(common.begin(), common.end());
  std::set<u32> bset(common.begin(), common.end());
  while (aset.size() < n) aset.insert(static_cast<u32>(rng()));
  while (bset.size() < n) bset.insert(static_cast<u32>(rng()));
  std::vector<u32> a(aset.begin(), aset.end());
  std::vector<u32> b(bset.begin(), bset.end());
  return {std::move(a), std::move(b)};
}

std::vector<u32> reference_intersection(const Pair &p) {
  std::vector<u32> out(std::min(p.a.size(), p.b.size()));
  const auto end = std::set_intersection(p.a.begin(), p.a.end(), p.b.begin(),
                                         p.b.end(), out.begin());
  out.resize(static_cast<std::size_t>(end - out.begin()));
  return out;
}

void verify(const std::vector<Algorithm> &algorithms) {
  std::mt19937_64 rng(0x6a09e667f3bcc909ULL);
  const std::array<std::size_t, 10> sizes = {0, 1, 2, 3, 4, 7, 31, 127, 1024,
                                             4096};
  for (const std::size_t n : sizes) {
    for (const double fraction : {0.0, 0.01, 0.10, 0.50, 1.0}) {
      Pair p = make_overlap_pair(rng, n,
                                 static_cast<std::size_t>(n * fraction));
      const std::vector<u32> expected = reference_intersection(p);
      for (const Algorithm &algorithm : algorithms) {
        std::vector<u32> actual(std::max<std::size_t>(1, n));
        const std::size_t got = algorithm.fn(p.a.data(), p.a.size(), p.b.data(),
                                             p.b.size(), actual.data());
        actual.resize(got);
        if (got != expected.size() ||
            (!algorithm.cardinality_only && actual != expected)) {
          throw std::runtime_error(std::string("correctness failure: ") +
                                   std::string(algorithm.name) + " at n=" +
                                   std::to_string(n));
        }
      }
    }
  }
}

volatile std::uint64_t benchmark_sink = 0;

double one_sample(const Algorithm &algorithm, std::span<const Pair> pairs,
                  std::size_t operations) {
  std::vector<u32> out(pairs.front().a.size());
  std::uint64_t checksum = 0;
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < operations; ++i) {
    const Pair &p = pairs[i % pairs.size()];
    const std::size_t count = algorithm.fn(p.a.data(), p.a.size(), p.b.data(),
                                           p.b.size(), out.data());
    checksum += count;
    if (count != 0 && !algorithm.cardinality_only)
      checksum ^= out[count - 1];
  }
  const auto stop = std::chrono::steady_clock::now();
  benchmark_sink = benchmark_sink ^ checksum;
  return std::chrono::duration<double, std::nano>(stop - start).count() /
         static_cast<double>(operations);
}

double benchmark(const Algorithm &algorithm, std::span<const Pair> pairs) {
  std::size_t operations = pairs.size();
  while (one_sample(algorithm, pairs, operations) * operations < 5.0e7) {
    operations *= 2;
  }
  std::array<double, 9> samples{};
  for (double &sample : samples) sample = one_sample(algorithm, pairs, operations);
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void run_suite(std::string_view label, std::span<const Pair> pairs,
               const std::vector<Algorithm> &algorithms, std::size_t n) {
  std::cout << "\n[" << label << "]\n";
  std::cout << std::left << std::setw(25) << "algorithm" << std::right
            << std::setw(14) << "ns/op" << std::setw(14) << "speedup"
            << std::setw(18) << "M input/s" << '\n';
  double baseline = 0.0;
  for (std::size_t i = 0; i < algorithms.size(); ++i) {
    const double ns = benchmark(algorithms[i], pairs);
    if (i == 0) baseline = ns;
    const double million_inputs_per_sec =
        (2.0 * static_cast<double>(n)) / (ns * 1.0e-3);
    std::cout << std::left << std::setw(25) << algorithms[i].name << std::right
              << std::fixed << std::setprecision(1) << std::setw(14) << ns
              << std::setprecision(2) << std::setw(14) << baseline / ns
              << std::setprecision(1) << std::setw(18)
              << million_inputs_per_sec << '\n';
  }
}

int main(int argc, char **argv) {
  const std::size_t n = argc > 1 ? std::stoull(argv[1]) : 4096;
  const std::size_t corpus_pairs = argc > 2 ? std::stoull(argv[2]) : 512;
  if (n == 0 || corpus_pairs == 0) {
    std::cerr << "n and corpus_pairs must be positive\n";
    return EXIT_FAILURE;
  }

  std::vector<Algorithm> algorithms = {
      {"naive two-pointer", naive_intersection},
      {"naive count only", naive_count, true},
      {"Inoue scalar 3x3", inoue_scalar_3x3},
      {"Inoue SIMD 4x4", inoue_simd_4x4},
#ifdef __SSE4_2__
      {"Inoue STTNI 8x8", inoue_sttni_8x8},
#endif
#if defined(__AVX2__) && defined(__SSE4_2__)
      {"Rebased sat16 8x8", rebased_sat16_8x8},
#endif
#ifdef __SSE2__
      {"Pair-count SSE 2x2", pair_broadcast_count_2x2_sse, true},
      {"Pair-count SSE 4x4", pair_broadcast_count_4x4_sse, true},
#endif
#ifdef __AVX2__
      {"Pair-count AVX2 4x4", pair_broadcast_count_4x4_avx2, true},
      {"Pair-count AVX2 8x8", pair_broadcast_count_8x8_avx2, true},
      {"Pair-count AVX2 8x8 u2", pair_broadcast_count_8x8_avx2_unroll2, true},
#endif
#ifdef __AVX512F__
      {"Odd-even count AVX512", odd_even_network_count_8x8, true},
      {"Pair-broadcast count AVX512", pair_broadcast_count_8x8, true},
      {"Pair-broadcast AVX512 u2",
       pair_broadcast_count_8x8_avx512_unroll2, true},
#endif
#ifdef __AVX512CD__
      {"Conflict count AVX512", conflict_count_8x8, true},
#endif
      {"fast-pack scalar", fastpack_scalar},
      {"fast-pack SIMD SSE", fastpack_simd_sse},
#ifdef __AVX2__
      {"fast-pack SIMD AVX2", fastpack_simd_avx2},
#endif
  };

  verify(algorithms);
  if (std::getenv("VERIFY_ONLY") != nullptr) {
    std::cout << "correctness: PASS\n" << std::flush;
    std::_Exit(EXIT_SUCCESS);
  }
  if (const char *selected = std::getenv("ALGORITHM")) {
    const std::string_view wanted(selected);
    std::erase_if(algorithms, [wanted](const Algorithm &algorithm) {
      return algorithm.name != wanted;
    });
    if (algorithms.empty()) {
      std::cerr << "unknown ALGORITHM: " << wanted << '\n';
      return EXIT_FAILURE;
    }
  }
  bool forced_overlap = false;
  double overlap_fraction = 0.0;
  if (const char *requested = std::getenv("OVERLAP")) {
    forced_overlap = true;
    overlap_fraction = std::stod(requested);
    if (overlap_fraction < 0.0 || overlap_fraction > 1.0) {
      std::cerr << "OVERLAP must be between 0 and 1\n";
      return EXIT_FAILURE;
    }
  }
  std::mt19937_64 rng(0xbb67ae8584caa73bULL);
  const auto make_benchmark_pair = [&] {
    if (forced_overlap) {
      return make_overlap_pair(
          rng, n, static_cast<std::size_t>(n * overlap_fraction));
    }
    return make_uniform_pair(rng, n);
  };
  std::vector<Pair> hot{make_benchmark_pair()};
  std::vector<Pair> corpus;
  corpus.reserve(corpus_pairs);
  for (std::size_t i = 0; i < corpus_pairs; ++i)
    corpus.push_back(make_benchmark_pair());

  double observed_intersections = 0.0;
  for (const Pair &p : corpus)
    observed_intersections += static_cast<double>(reference_intersection(p).size());
  observed_intersections /= static_cast<double>(corpus.size());
  const RebaseStats stats = rebase_stats(corpus);

  std::cout << "uint32 sorted-set intersection benchmark\n"
            << "elements per array: " << n << "\n"
            << "corpus pairs: " << corpus_pairs << "\n"
            << "requested overlap fraction: "
            << (forced_overlap ? overlap_fraction : -1.0) << "\n"
            << "expected intersection/pair: "
            << (forced_overlap
                    ? static_cast<double>(static_cast<std::size_t>(
                          static_cast<double>(n) * overlap_fraction))
                    : static_cast<double>(n) * static_cast<double>(n) /
                          4294967296.0)
            << "\nobserved intersection/pair: " << observed_intersections
            << "\nrebased blocks saturated on both sides: " << std::fixed
            << std::setprecision(2)
            << (stats.blocks == 0
                    ? 0.0
                    : 100.0 * static_cast<double>(stats.both_saturated) /
                          static_cast<double>(stats.blocks))
            << "%"
            << "\ncorrectness: PASS\n";

  run_suite("hot: one pair repeatedly", hot, algorithms, n);
  run_suite("streaming: rotating corpus", corpus, algorithms, n);
  std::cout << "\nsink: " << benchmark_sink << '\n';
}
