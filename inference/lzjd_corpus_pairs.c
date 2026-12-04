#define _POSIX_C_SOURCE 200809L

#include "lzjd_intersection.h"
#include "lzjd_pair_format.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t values[LZJD_DIGEST_CAPACITY];
} Digest;

typedef struct {
    uint32_t a;
    uint32_t b;
} PairId;

static int base64_value(unsigned char value) {
    if (value >= 'A' && value <= 'Z') return value - 'A';
    if (value >= 'a' && value <= 'z') return value - 'a' + 26;
    if (value >= '0' && value <= '9') return value - '0' + 52;
    if (value == '+') return 62;
    if (value == '/') return 63;
    if (value == '=') return -2;
    return -1;
}

static int decode_digest(const char *encoded, uint32_t *values) {
    const size_t output_size = LZJD_DIGEST_CAPACITY * sizeof(uint32_t);
    uint8_t bytes[LZJD_DIGEST_CAPACITY * sizeof(uint32_t)];
    size_t input_size = strcspn(encoded, "\r\n");
    size_t output = 0;
    if (input_size % 4U != 0U) return 0;

    for (size_t i = 0; i < input_size; i += 4U) {
        int a = base64_value((unsigned char) encoded[i]);
        int b = base64_value((unsigned char) encoded[i + 1U]);
        int c = base64_value((unsigned char) encoded[i + 2U]);
        int d = base64_value((unsigned char) encoded[i + 3U]);
        if (a < 0 || b < 0 || c == -1 || d == -1) return 0;
        uint32_t word = ((uint32_t) a << 18U) | ((uint32_t) b << 12U)
                | ((uint32_t) (c < 0 ? 0 : c) << 6U)
                | (uint32_t) (d < 0 ? 0 : d);
        if (output < output_size) bytes[output++] = (uint8_t) (word >> 16U);
        if (c != -2 && output < output_size) bytes[output++] = (uint8_t) (word >> 8U);
        if (d != -2 && output < output_size) bytes[output++] = (uint8_t) word;
    }
    if (output != output_size) return 0;
    for (size_t i = 0; i < LZJD_DIGEST_CAPACITY; i++) {
        values[i] = ((uint32_t) bytes[i * 4U] << 24U)
                | ((uint32_t) bytes[i * 4U + 1U] << 16U)
                | ((uint32_t) bytes[i * 4U + 2U] << 8U)
                | (uint32_t) bytes[i * 4U + 3U];
    }
    return lzjd_is_strictly_signed_sorted(values, LZJD_DIGEST_CAPACITY);
}

static Digest *load_digests(const char *path, size_t *digest_count,
                            int skip_invalid, size_t *skipped_count) {
    FILE *input = fopen(path, "r");
    if (input == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    size_t capacity = 1024;
    size_t count = 0;
    Digest *digests = malloc(capacity * sizeof(*digests));
    char *line = NULL;
    size_t line_capacity = 0;
    ssize_t line_size;
    while ((line_size = getline(&line, &line_capacity, input)) >= 0) {
        (void) line_size;
        if (count == capacity) {
            capacity *= 2U;
            Digest *larger = realloc(digests, capacity * sizeof(*digests));
            if (larger == NULL) {
                fprintf(stderr, "digest allocation failed\n");
                free(digests);
                free(line);
                fclose(input);
                return NULL;
            }
            digests = larger;
        }
        char *encoded = strrchr(line, ':');
        if (encoded == NULL || !decode_digest(encoded + 1, digests[count].values)) {
            if (skip_invalid) {
                (*skipped_count)++;
                continue;
            }
            fprintf(stderr, "invalid or non-signed-sorted digest on input line %zu\n",
                    count + *skipped_count + 1U);
            free(digests);
            free(line);
            fclose(input);
            return NULL;
        }
        count++;
    }
    free(line);
    if (ferror(input) || fclose(input) != 0 || count < 2U) {
        fprintf(stderr, "failed to read at least two digests from %s\n", path);
        free(digests);
        return NULL;
    }
    *digest_count = count;
    return digests;
}

static uint64_t rng_next(uint64_t *state) {
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * UINT64_C(0x2545f4914f6cdd1d);
}

static lzjd_intersection_fn choose_kernel(const char *name) {
    if (strcmp(name, "scalar") == 0) return lzjd_intersection_scalar;
    if (strcmp(name, "simde128") == 0) return lzjd_intersection_simde128;
    if (strcmp(name, "simde256") == 0) return lzjd_intersection_simde256;
    if (strcmp(name, "simde512") == 0) return lzjd_intersection_simde512;
    return NULL;
}

static int make_path(char *output, size_t size, const char *prefix, const char *suffix) {
    int used = snprintf(output, size, "%s%s", prefix, suffix);
    return used >= 0 && (size_t) used < size;
}

static int write_outputs(const char *prefix, const char *corpus_path,
                         const Digest *digests, size_t digest_count,
                         size_t skipped_count,
                         const uint64_t *histogram, const size_t *quota,
                         const size_t *offset, const PairId *samples,
                         size_t sample_count, const char *kernel_name,
                         const char *selection_description) {
    char binary_path[4096];
    char pairs_path[4096];
    char histogram_path[4096];
    char summary_path[4096];
    if (!make_path(binary_path, sizeof(binary_path), prefix, ".pairs.bin")
            || !make_path(pairs_path, sizeof(pairs_path), prefix, ".pairs.tsv")
            || !make_path(histogram_path, sizeof(histogram_path), prefix, ".histogram.tsv")
            || !make_path(summary_path, sizeof(summary_path), prefix, ".summary.txt")) {
        fprintf(stderr, "output prefix is too long\n");
        return 0;
    }
    FILE *binary = fopen(binary_path, "wb");
    FILE *pairs = fopen(pairs_path, "w");
    FILE *hist = fopen(histogram_path, "w");
    FILE *summary = fopen(summary_path, "w");
    if (binary == NULL || pairs == NULL || hist == NULL || summary == NULL) {
        fprintf(stderr, "cannot create output files for %s: %s\n", prefix, strerror(errno));
        if (binary != NULL) fclose(binary);
        if (pairs != NULL) fclose(pairs);
        if (hist != NULL) fclose(hist);
        if (summary != NULL) fclose(summary);
        return 0;
    }

    LzjdPairFileHeader header = lzjd_pair_header(sample_count);
    if (fwrite(&header, sizeof(header), 1, binary) != 1) return 0;
    fprintf(pairs, "pair_id\tdigest_a_id\tdigest_b_id\tcount_a\tcount_b\t"
                   "intersection\tunion\tjaccard_similarity\tjaccard_distance\t"
                   "corpus_pairs_at_score\n");
    size_t pair_id = 0;
    for (size_t score = 0; score <= LZJD_DIGEST_CAPACITY; score++) {
        for (size_t slot = 0; slot < quota[score]; slot++) {
            PairId selected = samples[offset[score] + slot];
            LzjdPairRecord record;
            memset(&record, 0, sizeof(record));
            record.digest_a_id = selected.a;
            record.digest_b_id = selected.b;
            record.count_a = LZJD_DIGEST_CAPACITY;
            record.count_b = LZJD_DIGEST_CAPACITY;
            record.intersection = (uint32_t) score;
            memcpy(record.a, digests[selected.a].values, sizeof(record.a));
            memcpy(record.b, digests[selected.b].values, sizeof(record.b));
            if (fwrite(&record, sizeof(record), 1, binary) != 1) return 0;
            size_t union_count = 2U * LZJD_DIGEST_CAPACITY - score;
            double similarity = union_count == 0U ? 1.0 : (double) score / union_count;
            fprintf(pairs, "%zu\t%u\t%u\t%u\t%u\t%zu\t%zu\t%.17g\t%.17g\t%" PRIu64 "\n",
                    pair_id++, selected.a, selected.b,
                    LZJD_DIGEST_CAPACITY, LZJD_DIGEST_CAPACITY,
                    score, union_count, similarity, 1.0 - similarity,
                    histogram[score]);
        }
    }

    fprintf(hist, "intersection\tunion\tjaccard_similarity\tjaccard_distance\tpair_count\tselected_count\n");
    uint64_t total_pairs = 0;
    size_t populated = 0;
    for (size_t score = 0; score <= LZJD_DIGEST_CAPACITY; score++) {
        if (histogram[score] == 0U) continue;
        size_t union_count = 2U * LZJD_DIGEST_CAPACITY - score;
        double similarity = (double) score / union_count;
        fprintf(hist, "%zu\t%zu\t%.17g\t%.17g\t%" PRIu64 "\t%zu\n",
                score, union_count, similarity, 1.0 - similarity,
                histogram[score], quota[score]);
        total_pairs += histogram[score];
        populated++;
    }
    fprintf(summary,
            "corpus=%s\n"
            "digest_count=%zu\n"
            "skipped_invalid_or_short_records=%zu\n"
            "digest_size=%u\n"
            "all_pair_count=%" PRIu64 "\n"
            "populated_intersection_scores=%zu\n"
            "selected_pair_count=%zu\n"
            "selection=%s\n"
            "counting_kernel=%s\n"
            "ordering=Java signed int32 ascending\n",
            corpus_path, digest_count, skipped_count,
            LZJD_DIGEST_CAPACITY, total_pairs,
            populated, sample_count, selection_description, kernel_name);

    int ok = fclose(binary) == 0 && fclose(pairs) == 0
            && fclose(hist) == 0 && fclose(summary) == 0;
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 7) {
        fprintf(stderr, "usage: %s DIGESTS_TXT OUTPUT_PREFIX [TARGET_PAIRS] [KERNEL] [equalized|natural] [strict|skip-invalid]\n",
                argv[0]);
        return EXIT_FAILURE;
    }
    size_t target = argc >= 4 ? (size_t) strtoull(argv[3], NULL, 10) : 2048U;
    const char *kernel_name = argc >= 5 ? argv[4] : "simde256";
    const char *sample_mode = argc >= 6 ? argv[5] : "equalized";
    const char *validation_mode = argc >= 7 ? argv[6] : "strict";
    lzjd_intersection_fn kernel = choose_kernel(kernel_name);
    if (target < 1000U || kernel == NULL
            || (strcmp(sample_mode, "equalized") != 0
                && strcmp(sample_mode, "natural") != 0)) {
        fprintf(stderr, "TARGET_PAIRS must be at least 1000; KERNEL must be scalar, simde128, simde256, or simde512; mode must be equalized or natural\n");
        return EXIT_FAILURE;
    }
    if (strcmp(validation_mode, "strict") != 0
            && strcmp(validation_mode, "skip-invalid") != 0) {
        fprintf(stderr, "validation mode must be strict or skip-invalid\n");
        return EXIT_FAILURE;
    }

    size_t digest_count = 0;
    size_t skipped_count = 0;
    Digest *digests = load_digests(
            argv[1], &digest_count,
            strcmp(validation_mode, "skip-invalid") == 0, &skipped_count);
    if (digests == NULL) return EXIT_FAILURE;
    uint64_t possible_pairs = (uint64_t) digest_count * (digest_count - 1U) / 2U;
    if ((uint64_t) target > possible_pairs) target = (size_t) possible_pairs;

    uint64_t histogram[LZJD_DIGEST_CAPACITY + 1U] = {0};
    for (size_t a = 0; a < digest_count; a++) {
        for (size_t b = a + 1U; b < digest_count; b++) {
            size_t intersection = kernel(
                    digests[a].values, LZJD_DIGEST_CAPACITY,
                    digests[b].values, LZJD_DIGEST_CAPACITY);
            if (intersection > LZJD_DIGEST_CAPACITY) {
                fprintf(stderr, "impossible intersection %zu for pair %zu,%zu\n",
                        intersection, a, b);
                free(digests);
                return EXIT_FAILURE;
            }
            histogram[intersection]++;
        }
    }

    size_t quota[LZJD_DIGEST_CAPACITY + 1U] = {0};
    size_t selected = 0;
    size_t populated = 0;
    for (size_t score = 0; score <= LZJD_DIGEST_CAPACITY; score++) {
        if (histogram[score] == 0U) continue;
        populated++;
        if (strcmp(sample_mode, "equalized") == 0) {
            quota[score] = histogram[score] < 4U ? (size_t) histogram[score] : 4U;
            selected += quota[score];
        }
    }
    if (strcmp(sample_mode, "equalized") == 0) {
        if (selected > target) target = selected;
        while (selected < target) {
            int progressed = 0;
            for (size_t score = 0;
                 score <= LZJD_DIGEST_CAPACITY && selected < target; score++) {
                if ((uint64_t) quota[score] < histogram[score]) {
                    quota[score]++;
                    selected++;
                    progressed = 1;
                }
            }
            if (!progressed) break;
        }
    } else {
        uint64_t remainder[LZJD_DIGEST_CAPACITY + 1U] = {0};
        for (size_t score = 0; score <= LZJD_DIGEST_CAPACITY; score++) {
            uint64_t product = (uint64_t) target * histogram[score];
            quota[score] = (size_t) (product / possible_pairs);
            remainder[score] = product % possible_pairs;
            selected += quota[score];
        }
        while (selected < target) {
            size_t best = 0;
            for (size_t score = 1; score <= LZJD_DIGEST_CAPACITY; score++) {
                if (remainder[score] > remainder[best]) best = score;
            }
            if (remainder[best] == 0U
                    || (uint64_t) quota[best] >= histogram[best]) break;
            quota[best]++;
            selected++;
            remainder[best] = 0;
        }
    }

    size_t offset[LZJD_DIGEST_CAPACITY + 2U];
    offset[0] = 0;
    for (size_t score = 0; score <= LZJD_DIGEST_CAPACITY; score++) {
        offset[score + 1U] = offset[score] + quota[score];
    }
    PairId *samples = calloc(selected, sizeof(*samples));
    uint64_t seen[LZJD_DIGEST_CAPACITY + 1U] = {0};
    uint64_t rng[LZJD_DIGEST_CAPACITY + 1U];
    for (size_t score = 0; score <= LZJD_DIGEST_CAPACITY; score++) {
        rng[score] = UINT64_C(0x9e3779b97f4a7c15) ^ ((uint64_t) score + 1U);
    }
    if (samples == NULL) {
        fprintf(stderr, "sample allocation failed\n");
        free(digests);
        return EXIT_FAILURE;
    }

    for (size_t a = 0; a < digest_count; a++) {
        for (size_t b = a + 1U; b < digest_count; b++) {
            size_t score = kernel(
                    digests[a].values, LZJD_DIGEST_CAPACITY,
                    digests[b].values, LZJD_DIGEST_CAPACITY);
            uint64_t occurrence = seen[score]++;
            size_t slot;
            if (occurrence < quota[score]) {
                slot = (size_t) occurrence;
            } else {
                uint64_t candidate = rng_next(&rng[score]) % (occurrence + 1U);
                if (candidate >= quota[score]) continue;
                slot = (size_t) candidate;
            }
            samples[offset[score] + slot] = (PairId) {(uint32_t) a, (uint32_t) b};
        }
    }

    const char *selection_description = strcmp(sample_mode, "equalized") == 0
            ? "equalized deterministic reservoir across every populated exact score"
            : "distribution-weighted deterministic reservoir";
    int ok = write_outputs(argv[2], argv[1], digests, digest_count, skipped_count,
                           histogram, quota, offset, samples, selected,
                           kernel_name, selection_description);
    if (ok) {
        printf("digests=%zu skipped=%zu all_pairs=%" PRIu64
               " populated_scores=%zu selected=%zu\n",
                digest_count, skipped_count, possible_pairs, populated, selected);
    }
    free(samples);
    free(digests);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
