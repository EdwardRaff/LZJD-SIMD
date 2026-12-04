#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define LZJD_PREFIX_SKIP_IMPLEMENTATION_ONLY
#include "lzjd_set_bucketed_quotient_prefix_skip.c"
#include "lzjd_trace_murmur.h"

enum {
    K3_SCOPE_ALL = 0,
    K3_SCOPE_AFTER_PREFIX2 = 1,
    K3_SCOPE_COUNT = 2,
    K3_ABSOLUTE_BINS = 64,
    K3_PROGRESS_BINS = 10,
    K3_IO_BUFFER_SIZE = 8 * 1024 * 1024,
    K3_MAX_STRATA = 64,
    K3_STRATUM_NAME_SIZE = 128
};

typedef struct {
    uint64_t accept;
    uint64_t reject;
} K3Counts;

typedef struct {
    char name[K3_STRATUM_NAME_SIZE];
    uint64_t files;
    uint64_t bytes;
    K3Counts scope[K3_SCOPE_COUNT];
} K3Stratum;

typedef struct {
    K3Counts absolute[K3_SCOPE_COUNT][K3_ABSOLUTE_BINS];
    K3Counts progress[K3_SCOPE_COUNT][K3_PROGRESS_BINS];
    uint64_t absolute_files[K3_SCOPE_COUNT][K3_ABSOLUTE_BINS];
    uint64_t progress_files[K3_SCOPE_COUNT][K3_PROGRESS_BINS];
    K3Stratum strata[K3_MAX_STRATA];
    size_t stratum_count;
    uint64_t files;
    uint64_t bytes;
} K3Aggregate;

typedef struct {
    K3Counts total[K3_SCOPE_COUNT];
    K3Counts absolute[K3_SCOPE_COUNT][K3_ABSOLUTE_BINS];
    K3Counts progress[K3_SCOPE_COUNT][K3_PROGRESS_BINS];
} K3FileCounts;

static const char *const k3_scope_names[K3_SCOPE_COUNT] = {
    "all_k3", "after_prefix2"
};

static uint64_t k3_clock_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &value) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t) value.tv_sec * UINT64_C(1000000000)
            + (uint64_t) value.tv_nsec;
}

static unsigned k3_absolute_bin(uint64_t byte_position) {
    return 63U - (unsigned) __builtin_clzll(byte_position);
}

static unsigned k3_progress_bin(uint64_t byte_position, uint64_t file_size) {
    unsigned bin = (unsigned) (((long double) (byte_position - 1U) * 10.0L)
            / (long double) file_size);
    return bin < K3_PROGRESS_BINS ? bin : K3_PROGRESS_BINS - 1U;
}

static double k3_rate(K3Counts counts) {
    uint64_t total = counts.accept + counts.reject;
    return total == 0U ? 0.0 : (double) counts.accept / (double) total;
}

static FILE *k3_open_output(const char *directory, const char *name) {
    char path[4096];
    int written = snprintf(path, sizeof(path), "%s/%s", directory, name);
    if (written < 0 || (size_t) written >= sizeof(path)) {
        fprintf(stderr, "output path is too long: %s/%s\n", directory, name);
        exit(EXIT_FAILURE);
    }
    FILE *output = fopen(path, "wx");
    if (output == NULL) {
        fprintf(stderr, "cannot create %s: %s\n", path, strerror(errno));
        exit(EXIT_FAILURE);
    }
    return output;
}

static size_t k3_find_stratum(K3Aggregate *aggregate, const char *name) {
    for (size_t i = 0; i < aggregate->stratum_count; i++) {
        if (strcmp(aggregate->strata[i].name, name) == 0) {
            return i;
        }
    }
    if (aggregate->stratum_count == K3_MAX_STRATA) {
        fprintf(stderr, "too many strata (maximum %d)\n", K3_MAX_STRATA);
        exit(EXIT_FAILURE);
    }
    size_t index = aggregate->stratum_count++;
    if (snprintf(aggregate->strata[index].name,
                sizeof(aggregate->strata[index].name), "%s", name)
            >= (int) sizeof(aggregate->strata[index].name)) {
        fprintf(stderr, "stratum name is too long: %s\n", name);
        exit(EXIT_FAILURE);
    }
    return index;
}

static void k3_record(K3FileCounts *file_counts, unsigned scope,
        unsigned absolute_bin, unsigned progress_bin, int inserted) {
    K3Counts *targets[] = {
        &file_counts->total[scope],
        &file_counts->absolute[scope][absolute_bin],
        &file_counts->progress[scope][progress_bin]
    };
    for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); i++) {
        if (inserted) {
            targets[i]->accept++;
        } else {
            targets[i]->reject++;
        }
    }
}

static int k3_process_file(const char *stratum, const char *path,
        LzjdSeenSet *seen, uint8_t *buffer, K3Aggregate *aggregate,
        FILE *per_file, FILE *per_file_absolute, FILE *per_file_progress) {
    struct stat attributes;
    if (stat(path, &attributes) != 0) {
        fprintf(stderr, "stat failed for %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (attributes.st_size < 0) {
        fprintf(stderr, "negative file size for %s\n", path);
        return -1;
    }
    uint64_t file_size = (uint64_t) attributes.st_size;
    FILE *input = fopen(path, "rb");
    if (input == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }

    lzjd_seen_prepare(seen, file_size);
    LzjdTraceMurmur32 murmur;
    lzjd_trace_murmur_reset(&murmur);
    K3FileCounts file_counts;
    memset(&file_counts, 0, sizeof(file_counts));
    uint64_t observed = 0;

    for (;;) {
        size_t amount = fread(buffer, 1, K3_IO_BUFFER_SIZE, input);
        for (size_t i = 0; i < amount; i++) {
            uint8_t byte = buffer[i];
            uint32_t hash = lzjd_trace_murmur_push_byte(&murmur, byte);
            uint32_t phrase_length = murmur.len;
            unsigned complete_before = seen->complete_prefix;
            int inserted = 0;
            if (phrase_length <= complete_before) {
                lzjd_prefix_skipped(seen);
            } else {
                inserted = lzjd_prefix_consider_hash(seen, byte, hash,
                        phrase_length, murmur.data[0]);
            }

            uint64_t byte_position = observed + (uint64_t) i + 1U;
            if (phrase_length == 3U) {
                unsigned absolute_bin = k3_absolute_bin(byte_position);
                unsigned progress_bin = k3_progress_bin(
                        byte_position, file_size);
                k3_record(&file_counts, K3_SCOPE_ALL,
                        absolute_bin, progress_bin, inserted);
                if (complete_before == 2U) {
                    k3_record(&file_counts, K3_SCOPE_AFTER_PREFIX2,
                            absolute_bin, progress_bin, inserted);
                }
            }
            if (inserted) {
                lzjd_trace_murmur_reset(&murmur);
            }
        }
        observed += amount;
        if (amount < K3_IO_BUFFER_SIZE) {
            if (ferror(input)) {
                fprintf(stderr, "read failed for %s: %s\n",
                        path, strerror(errno));
                fclose(input);
                return -1;
            }
            break;
        }
    }
    if (fclose(input) != 0) {
        fprintf(stderr, "close failed for %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (observed != file_size) {
        fprintf(stderr, "size changed while reading %s: expected %" PRIu64
                ", observed %" PRIu64 "\n", path, file_size, observed);
        return -1;
    }

    size_t stratum_index = k3_find_stratum(aggregate, stratum);
    K3Stratum *stratum_totals = &aggregate->strata[stratum_index];
    stratum_totals->files++;
    stratum_totals->bytes += file_size;
    aggregate->files++;
    aggregate->bytes += file_size;

    for (unsigned scope = 0; scope < K3_SCOPE_COUNT; scope++) {
        stratum_totals->scope[scope].accept += file_counts.total[scope].accept;
        stratum_totals->scope[scope].reject += file_counts.total[scope].reject;
        for (unsigned bin = 0; bin < K3_ABSOLUTE_BINS; bin++) {
            K3Counts count = file_counts.absolute[scope][bin];
            aggregate->absolute[scope][bin].accept += count.accept;
            aggregate->absolute[scope][bin].reject += count.reject;
            if (count.accept + count.reject != 0U) {
                aggregate->absolute_files[scope][bin]++;
                fprintf(per_file_absolute,
                        "%s\t%s\t%s\t%u\t%" PRIu64 "\t%" PRIu64
                        "\t%" PRIu64 "\t%.9f\n",
                        stratum, path, k3_scope_names[scope], bin,
                        UINT64_C(1) << bin, count.accept, count.reject,
                        k3_rate(count));
            }
        }
        for (unsigned bin = 0; bin < K3_PROGRESS_BINS; bin++) {
            K3Counts count = file_counts.progress[scope][bin];
            aggregate->progress[scope][bin].accept += count.accept;
            aggregate->progress[scope][bin].reject += count.reject;
            if (count.accept + count.reject != 0U) {
                aggregate->progress_files[scope][bin]++;
                fprintf(per_file_progress,
                        "%s\t%s\t%s\t%u\t%.1f\t%.1f\t%" PRIu64
                        "\t%" PRIu64 "\t%.9f\n",
                        stratum, path, k3_scope_names[scope], bin,
                        (double) bin / 10.0, (double) (bin + 1U) / 10.0,
                        count.accept, count.reject, k3_rate(count));
            }
        }
    }

    fprintf(per_file,
            "%s\t%s\t%" PRIu64 "\t%u\t%" PRIu64 "\t%" PRIu64
            "\t%" PRIu64 "\t%" PRIu64 "\t%.9f\t%" PRIu64
            "\t%" PRIu64 "\t%.9f\n",
            stratum, path, file_size, seen->complete_prefix,
            seen->complete_at_query[1], seen->complete_at_query[2],
            file_counts.total[K3_SCOPE_ALL].accept,
            file_counts.total[K3_SCOPE_ALL].reject,
            k3_rate(file_counts.total[K3_SCOPE_ALL]),
            file_counts.total[K3_SCOPE_AFTER_PREFIX2].accept,
            file_counts.total[K3_SCOPE_AFTER_PREFIX2].reject,
            k3_rate(file_counts.total[K3_SCOPE_AFTER_PREFIX2]));
    return 0;
}

static void k3_write_aggregate(FILE *output, K3Aggregate *aggregate,
        int progress) {
    fprintf(output, "scope\tbin\tlower\tupper_exclusive\tfiles\taccept"
            "\treject\ttotal\taccept_rate\treject_rate\n");
    unsigned bins = progress ? K3_PROGRESS_BINS : K3_ABSOLUTE_BINS;
    for (unsigned scope = 0; scope < K3_SCOPE_COUNT; scope++) {
        for (unsigned bin = 0; bin < bins; bin++) {
            K3Counts count = progress
                    ? aggregate->progress[scope][bin]
                    : aggregate->absolute[scope][bin];
            uint64_t files = progress
                    ? aggregate->progress_files[scope][bin]
                    : aggregate->absolute_files[scope][bin];
            uint64_t total = count.accept + count.reject;
            if (total == 0U) {
                continue;
            }
            if (progress) {
                fprintf(output, "%s\t%u\t%.1f\t%.1f\t%" PRIu64,
                        k3_scope_names[scope], bin, (double) bin / 10.0,
                        (double) (bin + 1U) / 10.0, files);
            } else {
                uint64_t lower = UINT64_C(1) << bin;
                fprintf(output, "%s\t%u\t%" PRIu64 "\t",
                        k3_scope_names[scope], bin, lower);
                if (bin == 63U) {
                    fprintf(output, "overflow\t%" PRIu64, files);
                } else {
                    fprintf(output, "%" PRIu64 "\t%" PRIu64,
                            UINT64_C(1) << (bin + 1U), files);
                }
            }
            double accept_rate = (double) count.accept / (double) total;
            fprintf(output, "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64
                    "\t%.9f\t%.9f\n", count.accept, count.reject, total,
                    accept_rate, 1.0 - accept_rate);
        }
    }
}

static void k3_write_strata(FILE *output, const K3Aggregate *aggregate) {
    fprintf(output, "stratum\tfiles\tbytes\tscope\taccept\treject\ttotal"
            "\taccept_rate\treject_rate\n");
    for (size_t i = 0; i < aggregate->stratum_count; i++) {
        const K3Stratum *stratum = &aggregate->strata[i];
        for (unsigned scope = 0; scope < K3_SCOPE_COUNT; scope++) {
            K3Counts count = stratum->scope[scope];
            uint64_t total = count.accept + count.reject;
            double accept_rate = total == 0U
                    ? 0.0 : (double) count.accept / (double) total;
            fprintf(output, "%s\t%" PRIu64 "\t%" PRIu64 "\t%s\t%" PRIu64
                    "\t%" PRIu64 "\t%" PRIu64 "\t%.9f\t%.9f\n",
                    stratum->name, stratum->files, stratum->bytes,
                    k3_scope_names[scope], count.accept, count.reject, total,
                    accept_rate, 1.0 - accept_rate);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MANIFEST.tsv OUTPUT_DIRECTORY\n", argv[0]);
        return EXIT_FAILURE;
    }
    FILE *manifest = fopen(argv[1], "r");
    if (manifest == NULL) {
        fprintf(stderr, "cannot open %s: %s\n", argv[1], strerror(errno));
        return EXIT_FAILURE;
    }
    FILE *per_file = k3_open_output(argv[2], "per_file.tsv");
    FILE *per_file_absolute = k3_open_output(
            argv[2], "per_file_absolute.tsv");
    FILE *per_file_progress = k3_open_output(
            argv[2], "per_file_progress.tsv");
    fprintf(per_file, "stratum\tpath\tsize_bytes\tcomplete_prefix"
            "\tk1_complete_query\tk2_complete_query\tk3_accept\tk3_reject"
            "\tk3_accept_rate\tk3_after2_accept\tk3_after2_reject"
            "\tk3_after2_accept_rate\n");
    fprintf(per_file_absolute, "stratum\tpath\tscope\tbin\tlower_bytes"
            "\taccept\treject\taccept_rate\n");
    fprintf(per_file_progress, "stratum\tpath\tscope\tbin\tlower_fraction"
            "\tupper_fraction\taccept\treject\taccept_rate\n");

    uint8_t *buffer = malloc(K3_IO_BUFFER_SIZE);
    if (buffer == NULL) {
        fprintf(stderr, "failed to allocate I/O buffer\n");
        return EXIT_FAILURE;
    }
    LzjdSeenSet seen;
    lzjd_seen_init(&seen);
    K3Aggregate aggregate;
    memset(&aggregate, 0, sizeof(aggregate));
    uint64_t start_ns = k3_clock_ns();
    char *line = NULL;
    size_t capacity = 0;
    ssize_t length;
    int failed = 0;

    while ((length = getline(&line, &capacity, manifest)) >= 0) {
        if (length > 0 && line[length - 1] == '\n') {
            line[--length] = '\0';
        }
        char *tab = strchr(line, '\t');
        if (tab == NULL || tab == line || tab[1] == '\0') {
            fprintf(stderr, "malformed manifest row: %s\n", line);
            failed = 1;
            break;
        }
        *tab = '\0';
        if (k3_process_file(line, tab + 1, &seen, buffer, &aggregate,
                    per_file, per_file_absolute, per_file_progress) != 0) {
            failed = 1;
            break;
        }
        if (aggregate.files % 100U == 0U) {
            double elapsed = (double) (k3_clock_ns() - start_ns) / 1.0e9;
            fprintf(stderr, "progress files=%" PRIu64 " bytes=%" PRIu64
                    " elapsed_seconds=%.3f\n",
                    aggregate.files, aggregate.bytes, elapsed);
            fflush(stderr);
        }
    }
    if (ferror(manifest)) {
        fprintf(stderr, "failed while reading manifest: %s\n", strerror(errno));
        failed = 1;
    }
    free(line);
    fclose(manifest);

    if (!failed) {
        FILE *absolute = k3_open_output(argv[2], "absolute_bins.tsv");
        FILE *progress = k3_open_output(argv[2], "progress_bins.tsv");
        FILE *strata = k3_open_output(argv[2], "strata.tsv");
        k3_write_aggregate(absolute, &aggregate, 0);
        k3_write_aggregate(progress, &aggregate, 1);
        k3_write_strata(strata, &aggregate);
        fclose(absolute);
        fclose(progress);
        fclose(strata);
        double elapsed = (double) (k3_clock_ns() - start_ns) / 1.0e9;
        fprintf(stderr, "complete files=%" PRIu64 " bytes=%" PRIu64
                " elapsed_seconds=%.3f\n",
                aggregate.files, aggregate.bytes, elapsed);
    }

    lzjd_seen_destroy(&seen);
    free(buffer);
    fclose(per_file);
    fclose(per_file_absolute);
    fclose(per_file_progress);
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
