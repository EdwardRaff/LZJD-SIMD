#define _POSIX_C_SOURCE 200809L

#include "lzjd_intersection.h"
#include "lzjd_pair_format.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const char *name;
    lzjd_intersection_fn function;
    const char *backend;
} Algorithm;

typedef struct {
    const char *name;
    uint32_t minimum;
    uint32_t maximum;
    size_t *indices;
    size_t count;
} Group;

static volatile uint64_t result_sink;

static uint64_t clock_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t) value.tv_sec * UINT64_C(1000000000) + (uint64_t) value.tv_nsec;
}

static const char *backend_128(void) {
#if defined(SIMDE_X86_SSE2_NATIVE)
    return "x86_sse2";
#elif defined(SIMDE_ARM_NEON_A64V8_NATIVE) || defined(SIMDE_ARM_NEON_A32V8_NATIVE) \
        || defined(SIMDE_ARM_NEON_A32V7_NATIVE)
    return "arm_neon";
#else
    return "portable_emulation";
#endif
}

static const char *backend_256(void) {
#if defined(SIMDE_X86_AVX2_NATIVE)
    return "x86_avx2";
#elif defined(SIMDE_ARM_NEON_A64V8_NATIVE) || defined(SIMDE_ARM_NEON_A32V8_NATIVE) \
        || defined(SIMDE_ARM_NEON_A32V7_NATIVE)
    return "arm_neon_split256";
#else
    return "portable_emulation";
#endif
}

static const char *backend_512(void) {
#if defined(SIMDE_X86_AVX512F_NATIVE)
    return "x86_avx512f";
#elif defined(SIMDE_X86_AVX2_NATIVE)
    return "x86_avx2_emulated512";
#elif defined(SIMDE_ARM_NEON_A64V8_NATIVE) || defined(SIMDE_ARM_NEON_A32V8_NATIVE) \
        || defined(SIMDE_ARM_NEON_A32V7_NATIVE)
    return "arm_neon_emulated512";
#else
    return "portable_emulation";
#endif
}

static LzjdPairRecord *load_pairs(const char *path, size_t *pair_count) {
    FILE *input = fopen(path, "rb");
    if (input == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    LzjdPairFileHeader header;
    if (!lzjd_read_pair_header(input, &header) || header.pair_count > SIZE_MAX) {
        fprintf(stderr, "invalid pair-file header in %s\n", path);
        fclose(input);
        return NULL;
    }
    size_t count = (size_t) header.pair_count;
    LzjdPairRecord *pairs = malloc(count * sizeof(*pairs));
    if (pairs == NULL || fread(pairs, sizeof(*pairs), count, input) != count) {
        fprintf(stderr, "cannot read %zu pair records from %s\n", count, path);
        free(pairs);
        fclose(input);
        return NULL;
    }
    int trailing = fgetc(input);
    if (trailing != EOF || fclose(input) != 0) {
        fprintf(stderr, "unexpected trailing data in %s\n", path);
        free(pairs);
        return NULL;
    }
    for (size_t i = 0; i < count; i++) {
        if (pairs[i].count_a > LZJD_DIGEST_CAPACITY
                || pairs[i].count_b > LZJD_DIGEST_CAPACITY
                || !lzjd_is_strictly_signed_sorted(pairs[i].a, pairs[i].count_a)
                || !lzjd_is_strictly_signed_sorted(pairs[i].b, pairs[i].count_b)) {
            fprintf(stderr, "invalid lengths or signed ordering in pair %zu\n", i);
            free(pairs);
            return NULL;
        }
        size_t expected = lzjd_intersection_scalar(
                pairs[i].a, pairs[i].count_a, pairs[i].b, pairs[i].count_b);
        if (expected != pairs[i].intersection) {
            fprintf(stderr, "pair %zu label is %u; scalar result is %zu\n",
                    i, pairs[i].intersection, expected);
            free(pairs);
            return NULL;
        }
    }
    *pair_count = count;
    return pairs;
}

static int validate_algorithms(const LzjdPairRecord *pairs, size_t pair_count,
                               const Algorithm *algorithms, size_t algorithm_count) {
    for (size_t a = 0; a < algorithm_count; a++) {
        for (size_t i = 0; i < pair_count; i++) {
            size_t actual = algorithms[a].function(
                    pairs[i].a, pairs[i].count_a, pairs[i].b, pairs[i].count_b);
            if (actual != pairs[i].intersection) {
                fprintf(stderr, "%s failed pair %zu: expected %u, got %zu\n",
                        algorithms[a].name, i, pairs[i].intersection, actual);
                return 0;
            }
        }
    }
    return 1;
}

static size_t build_groups(Group *groups, size_t group_count,
                           const LzjdPairRecord *pairs, size_t pair_count) {
    for (size_t g = 0; g < group_count; g++) {
        groups[g].indices = malloc(pair_count * sizeof(*groups[g].indices));
        if (groups[g].indices == NULL) return 0;
        groups[g].count = 0;
        for (size_t i = 0; i < pair_count; i++) {
            uint32_t score = pairs[i].intersection;
            if (score >= groups[g].minimum && score <= groups[g].maximum) {
                groups[g].indices[groups[g].count++] = i;
            }
        }
    }
    return 1;
}

static uint64_t run_group(const Algorithm *algorithm, const Group *group,
                          const LzjdPairRecord *pairs, size_t loops) {
    uint64_t checksum = 0;
    uint64_t start = clock_ns();
    for (size_t loop = 0; loop < loops; loop++) {
        for (size_t position = 0; position < group->count; position++) {
            const LzjdPairRecord *pair = &pairs[group->indices[position]];
            checksum += algorithm->function(
                    pair->a, pair->count_a, pair->b, pair->count_b);
        }
    }
    result_sink += checksum;
    return clock_ns() - start;
}

static size_t calibrated_loops(const Algorithm *algorithm, const Group *group,
                               const LzjdPairRecord *pairs) {
    const uint64_t target_ns = UINT64_C(30000000);
    size_t loops = 1;
    while (loops < (size_t) 1U << 30U) {
        uint64_t elapsed = run_group(algorithm, group, pairs, loops);
        if (elapsed >= target_ns) return loops;
        if (elapsed == 0U) loops *= 16U;
        else {
            uint64_t multiplier = target_ns / elapsed;
            if (multiplier < 2U) multiplier = 2U;
            if (multiplier > 16U) multiplier = 16U;
            if (loops > SIZE_MAX / multiplier) break;
            loops *= (size_t) multiplier;
        }
    }
    return loops;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s PAIRS_BIN HOST_LABEL SAMPLE_SET OUTPUT_TSV\n", argv[0]);
        return EXIT_FAILURE;
    }
    size_t pair_count = 0;
    LzjdPairRecord *pairs = load_pairs(argv[1], &pair_count);
    if (pairs == NULL) return EXIT_FAILURE;

    Algorithm algorithms[] = {
        {"scalar_merge", lzjd_intersection_scalar, "scalar"},
        {"simde128_exact4", lzjd_intersection_simde128, backend_128()},
        {"simde256_exact8", lzjd_intersection_simde256, backend_256()},
        {"simde512_exact8", lzjd_intersection_simde512, backend_512()},
    };
    const size_t algorithm_count = sizeof(algorithms) / sizeof(algorithms[0]);
    if (!validate_algorithms(pairs, pair_count, algorithms, algorithm_count)) {
        free(pairs);
        return EXIT_FAILURE;
    }

    Group groups[] = {
        {"all", 0, 1024, NULL, 0},
        {"i0000", 0, 0, NULL, 0},
        {"i0001", 1, 1, NULL, 0},
        {"i0002_0003", 2, 3, NULL, 0},
        {"i0004_0007", 4, 7, NULL, 0},
        {"i0008_0015", 8, 15, NULL, 0},
        {"i0016_0031", 16, 31, NULL, 0},
        {"i0032_0063", 32, 63, NULL, 0},
        {"i0064_0127", 64, 127, NULL, 0},
        {"i0128_0255", 128, 255, NULL, 0},
        {"i0256_0511", 256, 511, NULL, 0},
        {"i0512_0767", 512, 767, NULL, 0},
        {"i0768_1023", 768, 1023, NULL, 0},
        {"i1024", 1024, 1024, NULL, 0},
    };
    const size_t group_count = sizeof(groups) / sizeof(groups[0]);
    if (!build_groups(groups, group_count, pairs, pair_count)) {
        fprintf(stderr, "group allocation failed\n");
        free(pairs);
        return EXIT_FAILURE;
    }

    FILE *output = fopen(argv[4], "w");
    if (output == NULL) {
        fprintf(stderr, "cannot create %s: %s\n", argv[4], strerror(errno));
        free(pairs);
        return EXIT_FAILURE;
    }
    fprintf(output, "host\tsample_set\talgorithm\tbackend\tstratum\tintersection_min\t"
                    "intersection_max\tpair_count\tsample\tloops\tns_per_pair\n");
    for (size_t a = 0; a < algorithm_count; a++) {
        for (size_t g = 0; g < group_count; g++) {
            if (groups[g].count == 0U) continue;
            size_t loops = calibrated_loops(&algorithms[a], &groups[g], pairs);
            for (size_t sample = 1; sample <= 9; sample++) {
                uint64_t elapsed = run_group(&algorithms[a], &groups[g], pairs, loops);
                double operations = (double) loops * groups[g].count;
                fprintf(output, "%s\t%s\t%s\t%s\t%s\t%u\t%u\t%zu\t%zu\t%zu\t%.9f\n",
                        argv[2], argv[3], algorithms[a].name, algorithms[a].backend,
                        groups[g].name, groups[g].minimum, groups[g].maximum,
                        groups[g].count, sample, loops, elapsed / operations);
                fflush(output);
            }
        }
    }

    int ok = fclose(output) == 0;
    for (size_t g = 0; g < group_count; g++) free(groups[g].indices);
    free(pairs);
    fprintf(stderr, "PASS: validated and benchmarked %zu pairs; sink=%" PRIu64 "\n",
            pair_count, result_sink);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
