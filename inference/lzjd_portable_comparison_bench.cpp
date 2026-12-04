#include "lzjd_pair_format.h"
#include "lzjd_intersection.h"

#include <intersection.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Kernel = std::size_t (*)(const std::uint32_t *, std::size_t,
                               const std::uint32_t *, std::size_t,
                               std::uint32_t *);

enum class Representation { signed_order_bits, sign_bit_flipped_unsigned };

struct PairValues {
  std::vector<std::uint32_t> a;
  std::vector<std::uint32_t> b;
};

struct SavedPair {
  PairValues signed_values;
  PairValues unsigned_values;
  std::uint32_t expected;
};

struct Method {
  std::string_view id;
  Kernel function;
  bool cardinality_only;
  Representation representation;
  std::string_view backend;
};

struct Group {
  std::string name;
  std::uint32_t minimum;
  std::uint32_t maximum;
  std::vector<std::size_t> indices;
};

volatile std::uint64_t result_sink = 0;

#define LZJD_WRAP(name, target)                                                \
  std::size_t name(const std::uint32_t *a, std::size_t na,                    \
                   const std::uint32_t *b, std::size_t nb, std::uint32_t *) { \
    return target(a, na, b, nb);                                               \
  }

LZJD_WRAP(wrap_scalar, lzjd_intersection_scalar)
LZJD_WRAP(wrap_exact128_2x2, lzjd_intersection_exact2_simde128)
LZJD_WRAP(wrap_exact128_4x4, lzjd_intersection_simde128)
LZJD_WRAP(wrap_exact256_4x4, lzjd_intersection_exact4_simde256)
LZJD_WRAP(wrap_exact256_8x8, lzjd_intersection_simde256)
LZJD_WRAP(wrap_exact512_8x8, lzjd_intersection_simde512)
LZJD_WRAP(wrap_inoue_hierarchical,
          lzjd_intersection_inoue_hierarchical_simde128)
LZJD_WRAP(wrap_low16_filter, lzjd_intersection_low16_filter_simde128)
LZJD_WRAP(wrap_rebased, lzjd_intersection_rebased_sat16_simde)
LZJD_WRAP(wrap_odd_even, lzjd_intersection_odd_even_network_simde512)
LZJD_WRAP(wrap_conflict, lzjd_intersection_conflict_simde512)

#undef LZJD_WRAP

std::size_t wrap_fastpack_scalar(const std::uint32_t *a, std::size_t na,
                                 const std::uint32_t *b, std::size_t nb,
                                 std::uint32_t *out) {
  return SIMDCompressionLib::scalar(a, na, b, nb, out);
}

std::size_t wrap_fastpack_simd(const std::uint32_t *a, std::size_t na,
                               const std::uint32_t *b, std::size_t nb,
                               std::uint32_t *out) {
  return SIMDCompressionLib::SIMDintersection(a, na, b, nb, out);
}

const PairValues &values_for(const SavedPair &pair, Representation representation) {
  return representation == Representation::signed_order_bits
             ? pair.signed_values
             : pair.unsigned_values;
}

std::size_t scalar_unsigned(const PairValues &pair,
                            std::uint32_t *output = nullptr) {
  std::size_t ia = 0, ib = 0, count = 0;
  while (ia < pair.a.size() && ib < pair.b.size()) {
    if (pair.a[ia] < pair.b[ib]) {
      ++ia;
    } else if (pair.b[ib] < pair.a[ia]) {
      ++ib;
    } else {
      if (output != nullptr) output[count] = pair.a[ia];
      ++count;
      ++ia;
      ++ib;
    }
  }
  return count;
}

std::vector<SavedPair> load_pairs(const char *path) {
  if constexpr (std::endian::native != std::endian::little)
    throw std::runtime_error("pair format requires a little-endian host");
  std::FILE *input = std::fopen(path, "rb");
  if (input == nullptr) throw std::runtime_error("cannot open pair file");
  LzjdPairFileHeader header{};
  if (!lzjd_read_pair_header(input, &header) ||
      header.pair_count > std::numeric_limits<std::size_t>::max()) {
    std::fclose(input);
    throw std::runtime_error("invalid pair-file header");
  }
  std::vector<SavedPair> pairs;
  pairs.reserve(static_cast<std::size_t>(header.pair_count));
  for (std::uint64_t index = 0; index < header.pair_count; ++index) {
    LzjdPairRecord record{};
    if (std::fread(&record, sizeof(record), 1, input) != 1) {
      std::fclose(input);
      throw std::runtime_error("truncated pair record");
    }
    if (record.count_a > LZJD_DIGEST_CAPACITY ||
        record.count_b > LZJD_DIGEST_CAPACITY ||
        record.intersection > std::min(record.count_a, record.count_b)) {
      std::fclose(input);
      throw std::runtime_error("invalid pair metadata");
    }
    SavedPair pair;
    pair.expected = record.intersection;
    pair.signed_values.a.assign(record.a, record.a + record.count_a);
    pair.signed_values.b.assign(record.b, record.b + record.count_b);
    pair.unsigned_values.a.reserve(record.count_a);
    pair.unsigned_values.b.reserve(record.count_b);
    for (std::uint32_t value : pair.signed_values.a)
      pair.unsigned_values.a.push_back(value ^ UINT32_C(0x80000000));
    for (std::uint32_t value : pair.signed_values.b)
      pair.unsigned_values.b.push_back(value ^ UINT32_C(0x80000000));
    if (!lzjd_is_strictly_signed_sorted(pair.signed_values.a.data(),
                                         pair.signed_values.a.size()) ||
        !lzjd_is_strictly_signed_sorted(pair.signed_values.b.data(),
                                         pair.signed_values.b.size()) ||
        !std::is_sorted(pair.unsigned_values.a.begin(),
                        pair.unsigned_values.a.end()) ||
        !std::is_sorted(pair.unsigned_values.b.begin(),
                        pair.unsigned_values.b.end()) ||
        scalar_unsigned(pair.unsigned_values) != pair.expected) {
      std::fclose(input);
      throw std::runtime_error("pair ordering or label mismatch at " +
                               std::to_string(index));
    }
    pairs.push_back(std::move(pair));
  }
  if (std::fgetc(input) != EOF || std::fclose(input) != 0)
    throw std::runtime_error("unexpected trailing pair data");
  return pairs;
}

std::vector<Method> methods() {
  return {
      {"M0_scalar_count", wrap_scalar, true,
       Representation::signed_order_bits, "scalar"},
      {"M5a_exact_simde128_2x2", wrap_exact128_2x2, true,
       Representation::signed_order_bits, "arm_neon"},
      {"M5b_exact_simde128_4x4", wrap_exact128_4x4, true,
       Representation::signed_order_bits, "arm_neon"},
      {"M6a_exact_simde256_4x4", wrap_exact256_4x4, true,
       Representation::signed_order_bits, "arm_neon_split256"},
      {"M6b_exact_simde256_8x8", wrap_exact256_8x8, true,
       Representation::signed_order_bits, "arm_neon_split256"},
      {"M7_exact_simde512_8x8", wrap_exact512_8x8, true,
       Representation::signed_order_bits, "arm_neon_emulated512"},
      {"M2_inoue_hierarchical_simde128", wrap_inoue_hierarchical, true,
       Representation::signed_order_bits, "arm_neon"},
      {"M3_low16_filter_simde128", wrap_low16_filter, true,
       Representation::signed_order_bits, "arm_neon"},
      {"M4_rebased_sat16_simde", wrap_rebased, true,
       Representation::signed_order_bits, "arm_neon"},
      {"M9_odd_even_network_simde512", wrap_odd_even, true,
       Representation::signed_order_bits, "arm_neon_emulated512"},
      {"M8_conflict_simde512", wrap_conflict, true,
       Representation::signed_order_bits, "arm_neon_emulated512"},
      {"M10_fastpack_scalar", wrap_fastpack_scalar, false,
       Representation::sign_bit_flipped_unsigned, "scalar"},
      {"M10_fastpack_neon", wrap_fastpack_simd, false,
       Representation::sign_bit_flipped_unsigned, "arm_neon"},
  };
}

void validate(const std::vector<SavedPair> &pairs,
              const std::vector<Method> &registered) {
  std::array<std::uint32_t, LZJD_DIGEST_CAPACITY> output{};
  std::array<std::uint32_t, LZJD_DIGEST_CAPACITY> expected_output{};
  for (const Method &method : registered) {
    for (std::size_t index = 0; index < pairs.size(); ++index) {
      const SavedPair &saved = pairs[index];
      const PairValues &pair = values_for(saved, method.representation);
      const std::size_t actual = method.function(
          pair.a.data(), pair.a.size(), pair.b.data(), pair.b.size(),
          output.data());
      if (actual != saved.expected)
        throw std::runtime_error(std::string(method.id) +
                                 " count mismatch at pair " +
                                 std::to_string(index));
      if (!method.cardinality_only) {
        const std::size_t expected = scalar_unsigned(pair, expected_output.data());
        if (actual != expected || !std::equal(
                output.begin(), output.begin() + actual,
                expected_output.begin())) {
          throw std::runtime_error(std::string(method.id) +
                                   " output mismatch at pair " +
                                   std::to_string(index));
        }
      }
    }
  }
}

std::vector<Group> groups_for(const std::vector<SavedPair> &pairs,
                              bool exact_scores) {
  if (exact_scores) {
    std::vector<Group> groups = {{"all", 0, 1024, {}}};
    std::vector<std::uint32_t> scores;
    scores.reserve(pairs.size());
    for (const SavedPair &pair : pairs) scores.push_back(pair.expected);
    std::sort(scores.begin(), scores.end());
    scores.erase(std::unique(scores.begin(), scores.end()), scores.end());
    for (const std::uint32_t score : scores) {
      groups.push_back({"i" + std::to_string(score), score, score, {}});
    }
    for (std::size_t index = 0; index < pairs.size(); ++index) {
      groups.front().indices.push_back(index);
      for (std::size_t group_index = 1; group_index < groups.size();
           ++group_index) {
        if (pairs[index].expected == groups[group_index].minimum) {
          groups[group_index].indices.push_back(index);
          break;
        }
      }
    }
    return groups;
  }
  std::vector<Group> groups = {
      {"all", 0, 1024, {}}, {"i0000", 0, 0, {}},
      {"i0001", 1, 1, {}}, {"i0002_0003", 2, 3, {}},
      {"i0004_0007", 4, 7, {}}, {"i0008_0015", 8, 15, {}},
      {"i0016_0031", 16, 31, {}}, {"i0032_0063", 32, 63, {}},
      {"i0064_0127", 64, 127, {}}, {"i0128_0255", 128, 255, {}},
      {"i0256_0511", 256, 511, {}}, {"i0512_0767", 512, 767, {}},
      {"i0768_1023", 768, 1023, {}}, {"i1024", 1024, 1024, {}},
  };
  for (std::size_t index = 0; index < pairs.size(); ++index) {
    for (Group &group : groups) {
      if (pairs[index].expected >= group.minimum &&
          pairs[index].expected <= group.maximum)
        group.indices.push_back(index);
    }
  }
  return groups;
}

std::uint64_t run_group(const Method &method, const Group &group,
                        const std::vector<SavedPair> &pairs,
                        std::size_t loops) {
  std::array<std::uint32_t, LZJD_DIGEST_CAPACITY> output{};
  std::uint64_t checksum = 0;
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t loop = 0; loop < loops; ++loop) {
    for (std::size_t index : group.indices) {
      const PairValues &pair = values_for(pairs[index], method.representation);
      const std::size_t count = method.function(
          pair.a.data(), pair.a.size(), pair.b.data(), pair.b.size(),
          output.data());
      checksum += count;
      if (!method.cardinality_only && count != 0)
        checksum ^= output[count - 1];
    }
  }
  const auto stop = std::chrono::steady_clock::now();
  result_sink = result_sink ^ checksum;
  return static_cast<std::uint64_t>(
      std::chrono::duration<double, std::nano>(stop - start).count());
}

std::size_t calibrate(const Method &method, const Group &group,
                      const std::vector<SavedPair> &pairs) {
  constexpr std::uint64_t target_ns = 30'000'000;
  std::size_t loops = 1;
  while (loops < (std::size_t{1} << 30)) {
    const std::uint64_t elapsed = run_group(method, group, pairs, loops);
    if (elapsed >= target_ns) return loops;
    std::uint64_t multiplier = elapsed == 0 ? 16 : target_ns / elapsed;
    multiplier = std::clamp<std::uint64_t>(multiplier, 2, 16);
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
    const std::vector<SavedPair> pairs = load_pairs(argv[1]);
    std::vector<Method> registered = methods();
    validate(pairs, registered);
    if (std::getenv("VERIFY_ONLY") != nullptr) {
      std::cerr << "PASS: validated " << registered.size() << " methods on "
                << pairs.size() << " real LZJD pairs\n";
      return EXIT_SUCCESS;
    }
    if (std::getenv("REVERSE_ALGORITHMS") != nullptr)
      std::reverse(registered.begin(), registered.end());
    const std::string_view sample_set(argv[3]);
    const std::vector<Group> groups = groups_for(
        pairs, sample_set.starts_with("synthetic_overlap"));
    std::ofstream output(argv[4]);
    if (!output) throw std::runtime_error("cannot create output TSV");
    output << "host\tsample_set\talgorithm\tbackend\tstratum\t"
              "intersection_min\tintersection_max\tpair_count\tsample\t"
              "loops\tns_per_pair\n" << std::setprecision(12);
    for (const Method &method : registered) {
      for (const Group &group : groups) {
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
    std::cerr << "PASS: benchmarked " << registered.size() << " methods on "
              << pairs.size() << " real LZJD pairs; sink=" << result_sink
              << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
