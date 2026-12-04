// Compile with the handoff src and third_party/fastpack/include directories on
// the include path, and link third_party/fastpack/src/intersection.cpp.
#define main lzjd_handoff_original_main
#include <benchmark.cpp>
#undef main

#include "lzjd_pair_format.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>

namespace {

#ifdef __AVX2__
struct Avx2Pair {
  __m256i low;
  __m256i high;
};

inline __m256i avx2_partner_vector(
    __m256i low, __m256i high, __m256i indices,
    __m256i select_high) {
  const __m256i from_low = _mm256_permutevar8x32_epi32(low, indices);
  const __m256i from_high = _mm256_permutevar8x32_epi32(high, indices);
  return _mm256_blendv_epi8(from_low, from_high, select_high);
}

inline __m256i avx2_network_half(
    __m256i values, __m256i partners,
    __m256i lower_endpoint_mask, __m256i paired_lane_mask) {
  const __m256i lower = _mm256_min_epu32(values, partners);
  const __m256i upper = _mm256_max_epu32(values, partners);
  const __m256i ordered =
      _mm256_blendv_epi8(upper, lower, lower_endpoint_mask);
  return _mm256_blendv_epi8(values, ordered, paired_lane_mask);
}

inline Avx2Pair avx2_network_stage(
    Avx2Pair values,
    __m256i low_indices, __m256i low_select_high,
    __m256i high_indices, __m256i high_select_high,
    __m256i low_lower, __m256i high_lower,
    __m256i low_paired, __m256i high_paired) {
  const __m256i low_partners = avx2_partner_vector(
      values.low, values.high, low_indices, low_select_high);
  const __m256i high_partners = avx2_partner_vector(
      values.low, values.high, high_indices, high_select_high);
  return {
      avx2_network_half(values.low, low_partners, low_lower, low_paired),
      avx2_network_half(values.high, high_partners, high_lower, high_paired),
  };
}

// Native two-register AVX2 realization of the same four-layer Batcher 8+8
// odd-even merge network used by the AVX-512 handoff baseline. Inputs have
// their sign bits flipped once by the loader, so unsigned min/max implements
// Java signed-int order. The network fully merges the blocks before adjacent
// duplicate counting; unlike the direct equality circuit, it preserves order.
NOINLINE std::size_t odd_even_network_count_8x8_avx2_split(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 8;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i all = _mm256_set1_epi32(-1);
  const __m256i next_indices = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    Avx2Pair merged = {
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + ia)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + ib)),
    };

    // Layer 1: (0,8), (1,9), ..., (7,15).
    merged = avx2_network_stage(
        merged,
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), all,
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), zero,
        all, zero, all, all);

    // Layer 2: (4,8), (5,9), (6,10), (7,11).
    merged = avx2_network_stage(
        merged,
        _mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3),
        _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1),
        _mm256_setr_epi32(4, 5, 6, 7, 4, 5, 6, 7),
        _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1),
        _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1), zero,
        _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1),
        _mm256_setr_epi32(-1, -1, -1, -1, 0, 0, 0, 0));

    // Layer 3: (2,4), (3,5), (6,8), (7,9), (10,12), (11,13).
    merged = avx2_network_stage(
        merged,
        _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 0, 1),
        _mm256_setr_epi32(0, 0, 0, 0, 0, 0, -1, -1),
        _mm256_setr_epi32(6, 7, 4, 5, 2, 3, 6, 7),
        _mm256_setr_epi32(0, 0, -1, -1, -1, -1, -1, -1),
        _mm256_setr_epi32(0, 0, -1, -1, 0, 0, -1, -1),
        _mm256_setr_epi32(0, 0, -1, -1, 0, 0, 0, 0),
        _mm256_setr_epi32(0, 0, -1, -1, -1, -1, -1, -1),
        _mm256_setr_epi32(-1, -1, -1, -1, -1, -1, 0, 0));

    // Layer 4: (1,2), (3,4), (5,6), (7,8), (9,10), (11,12), (13,14).
    merged = avx2_network_stage(
        merged,
        _mm256_setr_epi32(0, 2, 1, 4, 3, 6, 5, 0),
        _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, -1),
        _mm256_setr_epi32(7, 2, 1, 4, 3, 6, 5, 7),
        _mm256_setr_epi32(0, -1, -1, -1, -1, -1, -1, -1),
        _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1),
        _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, 0),
        _mm256_setr_epi32(0, -1, -1, -1, -1, -1, -1, -1),
        _mm256_setr_epi32(-1, -1, -1, -1, -1, -1, -1, 0));

    const __m256i low_next =
        _mm256_permutevar8x32_epi32(merged.low, next_indices);
    const __m256i high_next =
        _mm256_permutevar8x32_epi32(merged.high, next_indices);
    const unsigned low_equal = static_cast<unsigned>(_mm256_movemask_ps(
        _mm256_castsi256_ps(_mm256_cmpeq_epi32(merged.low, low_next)))) & 0x7fu;
    const unsigned high_equal = static_cast<unsigned>(_mm256_movemask_ps(
        _mm256_castsi256_ps(_mm256_cmpeq_epi32(merged.high, high_next)))) & 0x7fu;
    count += static_cast<std::size_t>(std::popcount(low_equal));
    count += static_cast<std::size_t>(std::popcount(high_equal));
    count += static_cast<std::size_t>(
        static_cast<u32>(_mm256_extract_epi32(merged.low, 7)) ==
        static_cast<u32>(_mm256_extract_epi32(merged.high, 0)));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return count + naive_count(a + ia, na - ia, b + ib, nb - ib, nullptr);
}
#endif

#ifdef __AVX512F__
// Full-width AVX-512 equality matrix. Unlike M7's 8x8 control, this consumes
// sixteen values from each input per block decision. The input sets are
// internally unique, so OR-ing the sixteen equality masks and counting the A
// lanes that matched gives the exact intersection cardinality for the block.
inline __mmask16 pair_mask_16x16_avx512(const u32 *a, const u32 *b) {
  const __m512i va =
      _mm512_loadu_si512(reinterpret_cast<const void *>(a));
  __mmask16 matched = 0;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 16
#endif
  for (std::size_t lane = 0; lane < 16; ++lane) {
    matched |= _mm512_cmpeq_epu32_mask(
        va, _mm512_set1_epi32(static_cast<int>(b[lane])));
  }
  return matched;
}

NOINLINE std::size_t pair_broadcast_count_16x16_avx512(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 16;
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    count += static_cast<std::size_t>(
        std::popcount(static_cast<unsigned>(
            pair_mask_16x16_avx512(a + ia, b + ib))));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return count + naive_count(a + ia, na - ia, b + ib, nb - ib, nullptr);
}

struct Avx512Pair {
  __m512i low;
  __m512i high;
};

inline __m512i avx512_network_half(
    __m512i values, __m512i partners,
    __mmask16 lower_endpoint_mask, __mmask16 paired_lane_mask) {
  const __m512i lower = _mm512_min_epu32(values, partners);
  const __m512i upper = _mm512_max_epu32(values, partners);
  const __m512i ordered =
      _mm512_mask_blend_epi32(lower_endpoint_mask, upper, lower);
  return _mm512_mask_blend_epi32(paired_lane_mask, values, ordered);
}

inline Avx512Pair avx512_network_stage(
    Avx512Pair values, __m512i low_indices, __m512i high_indices,
    __mmask16 low_lower, __mmask16 high_lower,
    __mmask16 low_paired, __mmask16 high_paired) {
  const __m512i low_partners =
      _mm512_permutex2var_epi32(values.low, low_indices, values.high);
  const __m512i high_partners =
      _mm512_permutex2var_epi32(values.low, high_indices, values.high);
  return {
      avx512_network_half(
          values.low, low_partners, low_lower, low_paired),
      avx512_network_half(
          values.high, high_partners, high_lower, high_paired),
  };
}

// Width-scaled Batcher odd-even merge: two sorted sixteen-value blocks are
// merged across two ZMM registers in five compare-exchange layers. This is the
// full 16+16 counterpart to the existing one-ZMM 8+8 control.
NOINLINE std::size_t odd_even_network_count_16x16_avx512(
    const u32 *a, std::size_t na, const u32 *b, std::size_t nb, u32 *) {
  constexpr std::size_t S = 16;
  const __m512i adjacent_low = _mm512_setr_epi32(
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
  const __m512i adjacent_high = _mm512_setr_epi32(
      17, 18, 19, 20, 21, 22, 23, 24,
      25, 26, 27, 28, 29, 30, 31, 31);
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia + S <= na && ib + S <= nb) {
    Avx512Pair merged = {
        _mm512_loadu_si512(reinterpret_cast<const void *>(a + ia)),
        _mm512_loadu_si512(reinterpret_cast<const void *>(b + ib)),
    };

    // Layer 1, distance 16: (0,16), ..., (15,31).
    merged = avx512_network_stage(
        merged,
        _mm512_setr_epi32(
            16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31),
        _mm512_setr_epi32(
            0, 1, 2, 3, 4, 5, 6, 7,
            8, 9, 10, 11, 12, 13, 14, 15),
        0xffff, 0x0000, 0xffff, 0xffff);

    // Layer 2, distance 8: (8,16), ..., (15,23).
    merged = avx512_network_stage(
        merged,
        _mm512_setr_epi32(
            0, 1, 2, 3, 4, 5, 6, 7,
            16, 17, 18, 19, 20, 21, 22, 23),
        _mm512_setr_epi32(
            8, 9, 10, 11, 12, 13, 14, 15,
            24, 25, 26, 27, 28, 29, 30, 31),
        0xff00, 0x0000, 0xff00, 0x00ff);

    // Layer 3, distance 4.
    merged = avx512_network_stage(
        merged,
        _mm512_setr_epi32(
            0, 1, 2, 3, 8, 9, 10, 11,
            4, 5, 6, 7, 16, 17, 18, 19),
        _mm512_setr_epi32(
            12, 13, 14, 15, 24, 25, 26, 27,
            20, 21, 22, 23, 28, 29, 30, 31),
        0xf0f0, 0x00f0, 0xfff0, 0x0fff);

    // Layer 4, distance 2.
    merged = avx512_network_stage(
        merged,
        _mm512_setr_epi32(
            0, 1, 4, 5, 2, 3, 8, 9,
            6, 7, 12, 13, 10, 11, 16, 17),
        _mm512_setr_epi32(
            14, 15, 20, 21, 18, 19, 24, 25,
            22, 23, 28, 29, 26, 27, 30, 31),
        0xcccc, 0x0ccc, 0xfffc, 0x3fff);

    // Layer 5, distance 1.
    merged = avx512_network_stage(
        merged,
        _mm512_setr_epi32(
            0, 2, 1, 4, 3, 6, 5, 8,
            7, 10, 9, 12, 11, 14, 13, 16),
        _mm512_setr_epi32(
            15, 18, 17, 20, 19, 22, 21, 24,
            23, 26, 25, 28, 27, 30, 29, 31),
        0xaaaa, 0x2aaa, 0xfffe, 0x7fff);

    const __m512i low_next = _mm512_permutex2var_epi32(
        merged.low, adjacent_low, merged.high);
    const __m512i high_next = _mm512_permutex2var_epi32(
        merged.low, adjacent_high, merged.high);
    const __mmask16 low_equal =
        _mm512_cmpeq_epu32_mask(merged.low, low_next);
    const __mmask16 high_equal =
        _mm512_cmpeq_epu32_mask(merged.high, high_next) & 0x7fff;
    count += static_cast<std::size_t>(
        std::popcount(static_cast<unsigned>(low_equal)));
    count += static_cast<std::size_t>(
        std::popcount(static_cast<unsigned>(high_equal)));

    const u32 amax = a[ia + S - 1];
    const u32 bmax = b[ib + S - 1];
    ia += S * (amax <= bmax);
    ib += S * (bmax <= amax);
  }
  return count + naive_count(a + ia, na - ia, b + ib, nb - ib, nullptr);
}
#endif

struct SavedPair {
  Pair values;
  std::uint32_t expected;
};

struct ComparisonMethod {
  std::string_view id;
  IntersectionFn fn;
  bool cardinality_only;
  std::string_view backend;
};

struct ScoreGroup {
  std::string name;
  std::uint32_t minimum;
  std::uint32_t maximum;
  std::vector<std::size_t> indices;
};

volatile std::uint64_t lzjd_comparison_sink = 0;

std::vector<SavedPair> load_saved_pairs(const std::filesystem::path &path) {
  if constexpr (std::endian::native != std::endian::little) {
    throw std::runtime_error("the saved pair format requires a little-endian host");
  }
  std::FILE *input = std::fopen(path.c_str(), "rb");
  if (input == nullptr) {
    throw std::runtime_error("cannot open pair file: " + path.string());
  }
  LzjdPairFileHeader header{};
  if (!lzjd_read_pair_header(input, &header) ||
      header.pair_count > std::numeric_limits<std::size_t>::max()) {
    std::fclose(input);
    throw std::runtime_error("invalid pair-file header");
  }

  std::vector<SavedPair> pairs;
  pairs.reserve(static_cast<std::size_t>(header.pair_count));
  for (std::uint64_t pair_index = 0; pair_index < header.pair_count;
       ++pair_index) {
    LzjdPairRecord record{};
    if (std::fread(&record, sizeof(record), 1, input) != 1) {
      std::fclose(input);
      throw std::runtime_error("truncated pair file at record " +
                               std::to_string(pair_index));
    }
    if (record.count_a > LZJD_DIGEST_CAPACITY ||
        record.count_b > LZJD_DIGEST_CAPACITY ||
        record.intersection > std::min(record.count_a, record.count_b)) {
      std::fclose(input);
      throw std::runtime_error("invalid metadata at record " +
                               std::to_string(pair_index));
    }
    Pair pair;
    pair.a.reserve(record.count_a);
    pair.b.reserve(record.count_b);
    // LZJD is sorted by Java signed int. Flipping the sign bit converts that
    // order to unsigned uint32 order without changing equality. The transform
    // happens once during loading and is outside every timed region.
    for (std::size_t i = 0; i < record.count_a; ++i)
      pair.a.push_back(record.a[i] ^ UINT32_C(0x80000000));
    for (std::size_t i = 0; i < record.count_b; ++i)
      pair.b.push_back(record.b[i] ^ UINT32_C(0x80000000));
    if (!std::is_sorted(pair.a.begin(), pair.a.end()) ||
        std::adjacent_find(pair.a.begin(), pair.a.end()) != pair.a.end() ||
        !std::is_sorted(pair.b.begin(), pair.b.end()) ||
        std::adjacent_find(pair.b.begin(), pair.b.end()) != pair.b.end()) {
      std::fclose(input);
      throw std::runtime_error("non-canonical signed ordering at record " +
                               std::to_string(pair_index));
    }
    const auto reference = reference_intersection(pair);
    if (reference.size() != record.intersection) {
      std::fclose(input);
      throw std::runtime_error("saved label mismatch at record " +
                               std::to_string(pair_index));
    }
    pairs.push_back({std::move(pair), record.intersection});
  }
  const int trailing = std::fgetc(input);
  if (trailing != EOF || std::fclose(input) != 0) {
    throw std::runtime_error("unexpected trailing data in pair file");
  }
  return pairs;
}

std::vector<ComparisonMethod> methods() {
  std::vector<ComparisonMethod> result = {
      {"M0_scalar_materialize", naive_intersection, false, "scalar"},
      {"M0_scalar_count", naive_count, true, "scalar"},
      {"M1_inoue_scalar_3x3", inoue_scalar_3x3, false, "scalar_blocks"},
      {"M2_inoue_hierarchical_4x4", inoue_simd_4x4, false, "x86_ssse3"},
#ifdef __SSE4_2__
      {"M3_inoue_sttni_8x8", inoue_sttni_8x8, false, "x86_sse4.2"},
#endif
#if defined(__AVX2__) && defined(__SSE4_2__)
      {"M4_rebased_sat16_8x8", rebased_sat16_8x8, false,
       "x86_avx2_sse4.2"},
#endif
#ifdef __SSE2__
      {"M5a_exact_sse_2x2", pair_broadcast_count_2x2_sse, true,
       "x86_sse2"},
      {"M5b_exact_sse_4x4", pair_broadcast_count_4x4_sse, true,
       "x86_sse2"},
#endif
#ifdef __AVX2__
      {"M6a_exact_avx2_4x4", pair_broadcast_count_4x4_avx2, true,
       "x86_avx2"},
      {"M6b_exact_avx2_8x8", pair_broadcast_count_8x8_avx2, true,
       "x86_avx2"},
      {"M9_odd_even_network_avx2_split_8x8",
       odd_even_network_count_8x8_avx2_split, true, "x86_avx2_split"},
      {"M11a_exact_avx2_8x8_u2", pair_broadcast_count_8x8_avx2_unroll2,
       true, "x86_avx2"},
#endif
#ifdef __AVX512F__
      {"M7_exact_avx512_8x8", pair_broadcast_count_8x8, true,
       "x86_avx512f"},
      {"M7b_exact_avx512_16x16", pair_broadcast_count_16x16_avx512, true,
       "x86_avx512f"},
      {"M9_odd_even_network_avx512_8x8", odd_even_network_count_8x8, true,
       "x86_avx512f"},
      {"M9b_odd_even_network_avx512_16x16",
       odd_even_network_count_16x16_avx512, true, "x86_avx512f"},
      {"M11b_exact_avx512_8x8_u2",
       pair_broadcast_count_8x8_avx512_unroll2, true, "x86_avx512f"},
#endif
#ifdef __AVX512CD__
      {"M8_conflict_avx512_8x8", conflict_count_8x8, true,
       "x86_avx512cd"},
#endif
      {"M10_fastpack_scalar", fastpack_scalar, false, "scalar"},
      {"M10_fastpack_sse", fastpack_simd_sse, false, "x86_sse"},
#ifdef __AVX2__
      {"M10_fastpack_avx2", fastpack_simd_avx2, false, "x86_avx2"},
#endif
  };
  return result;
}

void validate_methods(const std::vector<SavedPair> &pairs,
                      const std::vector<ComparisonMethod> &registered) {
  for (const ComparisonMethod &method : registered) {
    for (std::size_t pair_index = 0; pair_index < pairs.size(); ++pair_index) {
      const SavedPair &saved = pairs[pair_index];
      std::vector<u32> output(std::max<std::size_t>(1, std::min(
          saved.values.a.size(), saved.values.b.size())));
      const std::size_t actual = method.fn(
          saved.values.a.data(), saved.values.a.size(),
          saved.values.b.data(), saved.values.b.size(), output.data());
      if (actual != saved.expected) {
        throw std::runtime_error(std::string(method.id) +
                                 " count mismatch at pair " +
                                 std::to_string(pair_index));
      }
      if (!method.cardinality_only) {
        output.resize(actual);
        const auto expected = reference_intersection(saved.values);
        if (output != expected) {
          throw std::runtime_error(std::string(method.id) +
                                   " values mismatch at pair " +
                                   std::to_string(pair_index));
        }
      }
    }
  }
}

std::vector<ScoreGroup> make_groups(const std::vector<SavedPair> &pairs) {
  std::vector<ScoreGroup> groups = {{"all", 0, 1024, {}}};
  if (std::getenv("FINE_PERCENT_GROUPS") != nullptr) {
    for (std::size_t percent = 0; percent < 100; ++percent) {
      const std::size_t minimum = percent * LZJD_DIGEST_CAPACITY / 100;
      const std::size_t maximum =
          (percent + 1) * LZJD_DIGEST_CAPACITY / 100 - 1;
      char label[8];
      std::snprintf(label, sizeof(label), "p%03zu", percent);
      groups.push_back({
          label, static_cast<u32>(minimum), static_cast<u32>(maximum), {}});
    }
    groups.push_back({"p100", 1024, 1024, {}});
  } else {
    const ScoreGroup coarse_groups[] = {
        {"i0000", 0, 0, {}},
        {"i0001", 1, 1, {}},
        {"i0002_0003", 2, 3, {}},
        {"i0004_0007", 4, 7, {}},
        {"i0008_0015", 8, 15, {}},
        {"i0016_0031", 16, 31, {}},
        {"i0032_0063", 32, 63, {}},
        {"i0064_0127", 64, 127, {}},
        {"i0128_0255", 128, 255, {}},
        {"i0256_0511", 256, 511, {}},
        {"i0512_0767", 512, 767, {}},
        {"i0768_1023", 768, 1023, {}},
        {"i1024", 1024, 1024, {}},
    };
    groups.insert(
        groups.end(), std::begin(coarse_groups), std::end(coarse_groups));
  }
  for (std::size_t pair_index = 0; pair_index < pairs.size(); ++pair_index) {
    for (ScoreGroup &group : groups) {
      if (pairs[pair_index].expected >= group.minimum &&
          pairs[pair_index].expected <= group.maximum) {
        group.indices.push_back(pair_index);
      }
    }
  }
  return groups;
}

std::uint64_t run_group(const ComparisonMethod &method,
                        const ScoreGroup &group,
                        const std::vector<SavedPair> &pairs,
                        std::size_t loops) {
  std::array<u32, LZJD_DIGEST_CAPACITY> output{};
  std::uint64_t checksum = 0;
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t loop = 0; loop < loops; ++loop) {
    for (const std::size_t pair_index : group.indices) {
      const Pair &pair = pairs[pair_index].values;
      const std::size_t count = method.fn(
          pair.a.data(), pair.a.size(), pair.b.data(), pair.b.size(),
          output.data());
      checksum += count;
      if (!method.cardinality_only && count != 0)
        checksum ^= output[count - 1];
    }
  }
  const auto stop = std::chrono::steady_clock::now();
  lzjd_comparison_sink = lzjd_comparison_sink ^ checksum;
  return static_cast<std::uint64_t>(
      std::chrono::duration<double, std::nano>(stop - start).count());
}

std::size_t calibrate(const ComparisonMethod &method,
                      const ScoreGroup &group,
                      const std::vector<SavedPair> &pairs) {
  constexpr std::uint64_t target_ns = 30'000'000;
  std::size_t loops = 1;
  while (loops < (std::size_t{1} << 30)) {
    const std::uint64_t elapsed = run_group(method, group, pairs, loops);
    if (elapsed >= target_ns) return loops;
    std::uint64_t multiplier = elapsed == 0 ? 16 : target_ns / elapsed;
    multiplier = std::clamp<std::uint64_t>(multiplier, 2, 16);
    if (loops > std::numeric_limits<std::size_t>::max() / multiplier)
      return loops;
    loops *= static_cast<std::size_t>(multiplier);
  }
  return loops;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 5) {
      std::cerr << "usage: " << argv[0]
                << " PAIRS_BIN HOST_LABEL SAMPLE_SET OUTPUT_TSV\n";
      return EXIT_FAILURE;
    }
    const std::vector<SavedPair> pairs = load_saved_pairs(argv[1]);
    std::vector<ComparisonMethod> registered = methods();
    if (const char *selected = std::getenv("ALGORITHM")) {
      const std::string_view wanted(selected);
      std::erase_if(registered, [wanted](const ComparisonMethod &method) {
        return method.id != wanted;
      });
      if (registered.empty())
        throw std::runtime_error("unknown ALGORITHM: " + std::string(wanted));
    }
    validate_methods(pairs, registered);
    if (std::getenv("VERIFY_ONLY") != nullptr) {
      std::cerr << "PASS: validated " << registered.size()
                << " handoff methods on " << pairs.size()
                << " real LZJD pairs\n";
      return EXIT_SUCCESS;
    }
    if (std::getenv("REVERSE_ALGORITHMS") != nullptr)
      std::reverse(registered.begin(), registered.end());
    const std::vector<ScoreGroup> groups = make_groups(pairs);

    std::ofstream output(argv[4]);
    if (!output) throw std::runtime_error("cannot create output TSV");
    output << "host\tsample_set\talgorithm\tbackend\tstratum\t"
              "intersection_min\tintersection_max\tpair_count\tsample\t"
              "loops\tns_per_pair\n";
    output << std::setprecision(12);
    for (const ComparisonMethod &method : registered) {
      for (const ScoreGroup &group : groups) {
        if (group.indices.empty()) continue;
        const std::size_t loops = calibrate(method, group, pairs);
        for (std::size_t sample = 1; sample <= 9; ++sample) {
          const std::uint64_t elapsed = run_group(method, group, pairs, loops);
          const double operations =
              static_cast<double>(loops) * group.indices.size();
          output << argv[2] << '\t' << argv[3] << '\t' << method.id << '\t'
                 << method.backend << '\t' << group.name << '\t'
                 << group.minimum << '\t' << group.maximum << '\t'
                 << group.indices.size() << '\t' << sample << '\t' << loops
                 << '\t' << elapsed / operations << '\n';
          output.flush();
        }
      }
    }
    std::cerr << "PASS: validated " << registered.size()
              << " handoff methods and benchmarked " << pairs.size()
              << " real LZJD pairs; sink=" << lzjd_comparison_sink << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
