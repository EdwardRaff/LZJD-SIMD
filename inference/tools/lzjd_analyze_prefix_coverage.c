#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "lzjd_sequence_format.h"

enum { LZJD_COVERAGE_TRACKED_K = 3 };

typedef struct {
    uint8_t *bits;
    uint64_t domain;
    uint64_t distinct;
    uint64_t successful_inserts;
    uint64_t complete_at_byte;
    uint64_t complete_at_insert;
} LzjdCoverage;

static int lzjd_trace_inserted(const uint8_t *bits, size_t index) {
    return (bits[index >> 3] >> (index & 7U)) & 1U;
}

static void lzjd_mark_coverage(LzjdCoverage *coverage,
        uint32_t code, uint64_t byte_offset, uint64_t insert_count) {
    size_t byte = (size_t) code >> 3;
    uint8_t mask = (uint8_t) (1U << (code & 7U));
    if ((coverage->bits[byte] & mask) == 0U) {
        coverage->bits[byte] |= mask;
        coverage->distinct++;
        if (coverage->distinct == coverage->domain) {
            coverage->complete_at_byte = byte_offset;
            coverage->complete_at_insert = insert_count;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s SOURCE TRACE.lzq\n", argv[0]);
        return EXIT_FAILURE;
    }
    int source_fd = open(argv[1], O_RDONLY);
    int trace_fd = open(argv[2], O_RDONLY);
    struct stat source_stat;
    struct stat trace_stat;
    if (source_fd < 0 || trace_fd < 0
            || fstat(source_fd, &source_stat) != 0
            || fstat(trace_fd, &trace_stat) != 0
            || source_stat.st_size < 0 || trace_stat.st_size < 0) {
        fprintf(stderr, "failed to open/stat inputs: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    size_t source_size = (size_t) source_stat.st_size;
    size_t trace_size = (size_t) trace_stat.st_size;
    if ((off_t) source_size != source_stat.st_size
            || (off_t) trace_size != trace_stat.st_size
            || trace_size < sizeof(LzjdSequenceHeader)) {
        fprintf(stderr, "invalid input sizes\n");
        return EXIT_FAILURE;
    }
    const uint8_t *source = (const uint8_t *) "";
    if (source_size != 0U) {
        source = mmap(NULL, source_size, PROT_READ, MAP_PRIVATE, source_fd, 0);
    }
    const uint8_t *trace = mmap(NULL, trace_size,
            PROT_READ, MAP_PRIVATE, trace_fd, 0);
    if ((source_size != 0U && source == MAP_FAILED) || trace == MAP_FAILED) {
        fprintf(stderr, "mmap failed: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    const LzjdSequenceHeader *header =
            (const LzjdSequenceHeader *) trace;
    size_t bit_bytes = (source_size + 7U) / 8U;
    if (!lzjd_sequence_has_magic(header)
            || header->source_size != source_size
            || header->bit_offset > trace_size
            || bit_bytes > trace_size - (size_t) header->bit_offset) {
        fprintf(stderr, "trace header does not match source\n");
        return EXIT_FAILURE;
    }
    const uint8_t *insert_bits = trace + header->bit_offset;

    LzjdCoverage coverage[LZJD_COVERAGE_TRACKED_K + 1U] = {0};
    uint64_t domain = 1U;
    for (unsigned k = 1; k <= LZJD_COVERAGE_TRACKED_K; k++) {
        domain *= 256U;
        coverage[k].domain = domain;
        size_t bytes = (size_t) ((domain + 7U) / 8U);
        coverage[k].bits = calloc(bytes, 1U);
        if (coverage[k].bits == NULL) {
            fprintf(stderr, "failed to allocate k=%u coverage bitmap\n", k);
            return EXIT_FAILURE;
        }
    }

    uint64_t insert_count = 0;
    unsigned phrase_length = 0;
    uint32_t prefix_code = 0;
    for (size_t i = 0; i < source_size; i++) {
        int inserted = lzjd_trace_inserted(insert_bits, i);
        phrase_length++;
        if (phrase_length <= LZJD_COVERAGE_TRACKED_K) {
            prefix_code = (prefix_code << 8) | source[i];
            lzjd_mark_coverage(&coverage[phrase_length], prefix_code,
                    (uint64_t) i + 1U, insert_count + (unsigned) inserted);
        }
        if (inserted) {
            insert_count++;
            if (phrase_length <= LZJD_COVERAGE_TRACKED_K) {
                coverage[phrase_length].successful_inserts++;
            }
            phrase_length = 0;
            prefix_code = 0;
        }
    }
    if (insert_count != header->insert_count) {
        fprintf(stderr, "insert count does not match trace\n");
        return EXIT_FAILURE;
    }

    printf("source\tsource_bytes\tinsert_count\tk\tdomain"
            "\tdistinct_queried\tcoverage\tsuccessful_inserts"
            "\tcomplete_at_byte\tcomplete_at_insert\n");
    for (unsigned k = 1; k <= 5U; k++) {
        uint64_t k_domain = UINT64_C(1) << (8U * k);
        if (k <= LZJD_COVERAGE_TRACKED_K) {
            LzjdCoverage *item = &coverage[k];
            printf("%s\t%zu\t%" PRIu64 "\t%u\t%" PRIu64
                    "\t%" PRIu64 "\t%.9f\t%" PRIu64 "\t%" PRIu64
                    "\t%" PRIu64 "\n",
                    argv[1], source_size, insert_count, k, item->domain,
                    item->distinct, (double) item->distinct / item->domain,
                    item->successful_inserts, item->complete_at_byte,
                    item->complete_at_insert);
        } else {
            printf("%s\t%zu\t%" PRIu64 "\t%u\t%" PRIu64
                    "\t0\t0\t0\t0\t0\n",
                    argv[1], source_size, insert_count, k, k_domain);
        }
    }

    for (unsigned k = 1; k <= LZJD_COVERAGE_TRACKED_K; k++) {
        free(coverage[k].bits);
    }
    if (source_size != 0U) {
        munmap((void *) source, source_size);
    }
    munmap((void *) trace, trace_size);
    close(source_fd);
    close(trace_fd);
    return EXIT_SUCCESS;
}
