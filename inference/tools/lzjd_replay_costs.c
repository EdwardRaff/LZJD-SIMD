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
#include <time.h>
#include <unistd.h>

#define LZJD_SET_IMPLEMENTATION_ONLY
#include "lzjd_set_bucketed_quotient.c"
#include "lzjd_sequence_format.h"
#include "lzjd_trace_murmur.h"

enum { LZJD_REPLAY_IO_SIZE = 8U << 20 };

typedef struct {
    uint8_t k1[256U / 8U];
    uint8_t k2[65536U / 8U];
    uint32_t distinct[3];
    uint8_t completed[3];
    unsigned complete_prefix;
} LzjdReplayPrefixCoverage;

static void lzjd_replay_prefix_mark(LzjdReplayPrefixCoverage *coverage,
        unsigned k, uint32_t code) {
    uint8_t *bits = k == 1U ? coverage->k1 : coverage->k2;
    uint32_t domain = k == 1U ? 256U : 65536U;
    size_t byte_index = (size_t) code >> 3;
    uint8_t bit = (uint8_t) (1U << (code & 7U));
    if ((bits[byte_index] & bit) != 0U) {
        return;
    }
    bits[byte_index] |= bit;
    coverage->distinct[k]++;
    if (coverage->distinct[k] == domain) {
        coverage->completed[k] = 1;
        while (coverage->complete_prefix < 2U
                && coverage->completed[coverage->complete_prefix + 1U]) {
            coverage->complete_prefix++;
        }
    }
}

static uint64_t lzjd_replay_clock_ns(void) {
    struct timespec timestamp;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &timestamp) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t) timestamp.tv_sec * UINT64_C(1000000000)
            + (uint64_t) timestamp.tv_nsec;
}

static uint64_t lzjd_source_fingerprint(
        const uint8_t *source, size_t size) {
    uint64_t value = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < size; i++) {
        value ^= source[i];
        value *= UINT64_C(1099511628211);
    }
    return value;
}

static uint32_t lzjd_trace_hash_at(const uint8_t *hashes, size_t index) {
    return lzjd_sequence_load_u32_le(hashes + 4U * index);
}

static int lzjd_trace_inserted(const uint8_t *bits, size_t index) {
    return (bits[index >> 3] >> (index & 7U)) & 1U;
}

static void lzjd_verify_trace(const uint8_t *source, const uint8_t *hashes,
        const uint8_t *bits, size_t size, const LzjdSequenceHeader *header) {
    LzjdTraceMurmur32 murmur = {0};
    lzjd_trace_murmur_reset(&murmur);
    uint64_t insert_count = 0;
    uint64_t hash_xor = 0;
    uint64_t insert_xor = 0;
    for (size_t i = 0; i < size; i++) {
        uint32_t hash = lzjd_trace_murmur_push_byte(&murmur, source[i]);
        if (hash != lzjd_trace_hash_at(hashes, i)) {
            fprintf(stderr, "trace hash mismatch at byte %zu\n", i);
            exit(EXIT_FAILURE);
        }
        hash_xor ^= hash;
        if (lzjd_trace_inserted(bits, i)) {
            insert_count++;
            insert_xor ^= hash;
            lzjd_trace_murmur_reset(&murmur);
        }
    }
    if (insert_count != header->insert_count
            || hash_xor != header->hash_xor
            || insert_xor != header->insert_xor) {
        fprintf(stderr, "trace summary mismatch\n");
        exit(EXIT_FAILURE);
    }
}

static void lzjd_verify_set_trace(LzjdSeenSet *set, const uint8_t *hashes,
        const uint8_t *bits, size_t size, uint64_t source_size) {
    lzjd_seen_prepare(set, source_size);
    for (size_t i = 0; i < size; i++) {
        int inserted = lzjd_seen_contains_or_insert(
                set, lzjd_trace_hash_at(hashes, i));
        if (inserted != lzjd_trace_inserted(bits, i)) {
            fprintf(stderr, "set replay mismatch at query %zu\n", i);
            exit(EXIT_FAILURE);
        }
    }
}

static void lzjd_print_row(const char *mode, unsigned repeat,
        uint64_t prepare_ns, uint64_t loop_ns, uint64_t queries,
        uint64_t inserts, uint64_t checksum) {
    printf("%s\t%u\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64
            "\t%" PRIu64 "\t%" PRIu64 "\n",
            mode, repeat, prepare_ns, loop_ns, queries, inserts, checksum);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s SOURCE TRACE.lzq REPEATS\n", argv[0]);
        return EXIT_FAILURE;
    }
    char *repeat_end = NULL;
    unsigned long repeat_value = strtoul(argv[3], &repeat_end, 10);
    if (repeat_end == argv[3] || *repeat_end != '\0'
            || repeat_value == 0U || repeat_value > 1000U) {
        fprintf(stderr, "invalid repetition count\n");
        return EXIT_FAILURE;
    }
    unsigned repeats = (unsigned) repeat_value;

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
        fprintf(stderr, "input is too large or trace is truncated\n");
        return EXIT_FAILURE;
    }

    const uint8_t *source = (const uint8_t *) "";
    if (source_size != 0U) {
        source = mmap(NULL, source_size,
                PROT_READ, MAP_PRIVATE, source_fd, 0);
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
            || header->query_count != source_size
            || source_size > (SIZE_MAX - sizeof(*header)) / 4U
            || header->hash_offset != sizeof(*header)
            || header->bit_offset != sizeof(*header) + 4U * source_size
            || header->bit_offset > trace_size
            || bit_bytes > trace_size - (size_t) header->bit_offset) {
        fprintf(stderr, "trace header does not match source\n");
        return EXIT_FAILURE;
    }
    const uint8_t *hashes = trace + header->hash_offset;
    const uint8_t *bits = trace + header->bit_offset;
    if (lzjd_source_fingerprint(source, source_size)
            != header->source_fingerprint) {
        fprintf(stderr, "source fingerprint mismatch\n");
        return EXIT_FAILURE;
    }
    lzjd_verify_trace(source, hashes, bits, source_size, header);

    LzjdSeenSet set;
    lzjd_seen_init(&set);
    lzjd_verify_set_trace(&set, hashes, bits, source_size, source_size);
    uint8_t *io_buffer = malloc(LZJD_REPLAY_IO_SIZE);
    if (io_buffer == NULL) {
        fprintf(stderr, "failed to allocate read buffer\n");
        return EXIT_FAILURE;
    }

    printf("mode\trepeat\tprepare_ns\tloop_ns\tqueries\tinserts\tchecksum\n");
    for (unsigned repeat = 1; repeat <= repeats; repeat++) {
        uint64_t start = lzjd_replay_clock_ns();
        uint64_t read_checksum = 0;
        off_t read_offset = 0;
        while ((uint64_t) read_offset < source_size) {
            size_t wanted = source_size - (size_t) read_offset;
            if (wanted > LZJD_REPLAY_IO_SIZE) {
                wanted = LZJD_REPLAY_IO_SIZE;
            }
            ssize_t got = pread(source_fd, io_buffer, wanted, read_offset);
            if (got <= 0) {
                fprintf(stderr, "cached read failed: %s\n", strerror(errno));
                return EXIT_FAILURE;
            }
            read_checksum ^= io_buffer[0];
            read_checksum ^= io_buffer[(size_t) got - 1U];
            read_offset += got;
        }
        uint64_t loop_ns = lzjd_replay_clock_ns() - start;
        lzjd_print_row("cached_read", repeat, 0, loop_ns,
                source_size, 0, read_checksum);

        start = lzjd_replay_clock_ns();
        uint64_t sequence_xor = 0;
        for (size_t i = 0; i < source_size; i++) {
            sequence_xor ^= lzjd_trace_hash_at(hashes, i);
        }
        loop_ns = lzjd_replay_clock_ns() - start;
        if (sequence_xor != header->hash_xor) {
            fprintf(stderr, "sequence scan mismatch\n");
            return EXIT_FAILURE;
        }
        lzjd_print_row("sequence_scan", repeat, 0, loop_ns,
                source_size, header->insert_count, sequence_xor);

        LzjdTraceMurmur32 murmur = {0};
        lzjd_trace_murmur_reset(&murmur);
        uint64_t calculated_xor = 0;
        start = lzjd_replay_clock_ns();
        for (size_t i = 0; i < source_size; i++) {
            uint32_t hash = lzjd_trace_murmur_push_byte(&murmur, source[i]);
            calculated_xor ^= hash;
            if (lzjd_trace_inserted(bits, i)) {
                lzjd_trace_murmur_reset(&murmur);
            }
        }
        loop_ns = lzjd_replay_clock_ns() - start;
        if (calculated_xor != header->hash_xor) {
            fprintf(stderr, "hash-only checksum mismatch\n");
            return EXIT_FAILURE;
        }
        lzjd_print_row("hash_precomputed_boundaries", repeat, 0, loop_ns,
                source_size, header->insert_count, calculated_xor);

        start = lzjd_replay_clock_ns();
        lzjd_seen_prepare(&set, source_size);
        uint64_t prepare_ns = lzjd_replay_clock_ns() - start;
        uint64_t inserted_count = 0;
        start = lzjd_replay_clock_ns();
        for (size_t i = 0; i < source_size; i++) {
            uint32_t hash = lzjd_trace_hash_at(hashes, i);
            if (lzjd_seen_contains_or_insert(&set, hash)) {
                inserted_count++;
            }
        }
        loop_ns = lzjd_replay_clock_ns() - start;
        if (inserted_count != header->insert_count) {
            fprintf(stderr, "set-only result mismatch\n");
            return EXIT_FAILURE;
        }
        lzjd_print_row("set_replay", repeat, prepare_ns, loop_ns,
                source_size, inserted_count, inserted_count);

        start = lzjd_replay_clock_ns();
        lzjd_seen_prepare(&set, source_size);
        LzjdReplayPrefixCoverage prefix_coverage = {0};
        prepare_ns = lzjd_replay_clock_ns() - start;
        inserted_count = 0;
        uint64_t skipped_count = 0;
        unsigned phrase_length = 0;
        uint8_t first_byte = 0;
        start = lzjd_replay_clock_ns();
        for (size_t i = 0; i < source_size; i++) {
            phrase_length++;
            if (phrase_length == 1U) {
                first_byte = source[i];
            }
            int inserted = 0;
            if (phrase_length <= prefix_coverage.complete_prefix) {
                skipped_count++;
            } else {
                uint32_t hash = lzjd_trace_hash_at(hashes, i);
                inserted = lzjd_seen_contains_or_insert(&set, hash);
                if (phrase_length == 1U) {
                    lzjd_replay_prefix_mark(
                            &prefix_coverage, 1U, source[i]);
                } else if (phrase_length == 2U) {
                    uint32_t code = ((uint32_t) first_byte << 8) | source[i];
                    lzjd_replay_prefix_mark(&prefix_coverage, 2U, code);
                }
            }
            if (inserted) {
                inserted_count++;
                phrase_length = 0;
            }
        }
        loop_ns = lzjd_replay_clock_ns() - start;
        if (inserted_count != header->insert_count) {
            fprintf(stderr, "prefix-skip set replay mismatch\n");
            return EXIT_FAILURE;
        }
        lzjd_print_row("set_replay_prefix_skip12", repeat,
                prepare_ns, loop_ns, source_size,
                inserted_count, skipped_count);

        start = lzjd_replay_clock_ns();
        lzjd_seen_prepare(&set, source_size);
        prepare_ns = lzjd_replay_clock_ns() - start;
        lzjd_trace_murmur_reset(&murmur);
        inserted_count = 0;
        start = lzjd_replay_clock_ns();
        for (size_t i = 0; i < source_size; i++) {
            uint32_t hash = lzjd_trace_murmur_push_byte(&murmur, source[i]);
            if (lzjd_seen_contains_or_insert(&set, hash)) {
                inserted_count++;
                lzjd_trace_murmur_reset(&murmur);
            }
        }
        loop_ns = lzjd_replay_clock_ns() - start;
        if (inserted_count != header->insert_count) {
            fprintf(stderr, "full-memory result mismatch\n");
            return EXIT_FAILURE;
        }
        lzjd_print_row("full_memory", repeat, prepare_ns, loop_ns,
                source_size, inserted_count, inserted_count);
    }

    free(io_buffer);
    lzjd_seen_destroy(&set);
    if (source_size != 0U) {
        munmap((void *) source, source_size);
    }
    munmap((void *) trace, trace_size);
    close(source_fd);
    close(trace_fd);
    return EXIT_SUCCESS;
}
