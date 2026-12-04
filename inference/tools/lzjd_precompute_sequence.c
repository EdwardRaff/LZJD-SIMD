#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define LZJD_SET_IMPLEMENTATION_ONLY
#include "lzjd_set_scalar_sentinel.c"
#include "lzjd_phrase_bound.h"
#include "lzjd_sequence_format.h"
#include "lzjd_trace_murmur.h"

enum { LZJD_TRACE_IO_SIZE = 1U << 20 };

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s SOURCE OUTPUT.lzq\n", argv[0]);
        return EXIT_FAILURE;
    }

    struct stat attributes;
    if (stat(argv[1], &attributes) != 0 || attributes.st_size < 0) {
        fprintf(stderr, "cannot stat %s: %s\n", argv[1], strerror(errno));
        return EXIT_FAILURE;
    }
    uint64_t source_size = (uint64_t) attributes.st_size;
    if (source_size > SIZE_MAX || source_size > (SIZE_MAX - 7U)
            || source_size > (SIZE_MAX - sizeof(LzjdSequenceHeader)) / 4U) {
        fprintf(stderr, "source is too large for this build\n");
        return EXIT_FAILURE;
    }
    size_t bit_bytes = ((size_t) source_size + 7U) / 8U;
    uint8_t *insert_bits = calloc(bit_bytes == 0U ? 1U : bit_bytes, 1U);
    uint8_t *input = malloc(LZJD_TRACE_IO_SIZE);
    uint8_t *encoded_hashes = malloc(4U * LZJD_TRACE_IO_SIZE);
    if (insert_bits == NULL || input == NULL || encoded_hashes == NULL) {
        fprintf(stderr, "failed to allocate sequence buffers\n");
        return EXIT_FAILURE;
    }

    FILE *source = fopen(argv[1], "rb");
    FILE *output = fopen(argv[2], "wbx");
    if (source == NULL || output == NULL) {
        fprintf(stderr, "failed to open source/output: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    LzjdSequenceHeader header = {0};
    if (fwrite(&header, sizeof(header), 1U, output) != 1U) {
        fprintf(stderr, "failed to reserve sequence header\n");
        return EXIT_FAILURE;
    }

    LzjdSeenSet seen;
    lzjd_seen_init(&seen);
    lzjd_seen_prepare(&seen, source_size);
    LzjdTraceMurmur32 murmur = {0};
    lzjd_trace_murmur_reset(&murmur);

    uint64_t offset = 0;
    uint64_t insert_count = 0;
    uint64_t source_fingerprint = UINT64_C(1469598103934665603);
    uint64_t hash_xor = 0;
    uint64_t insert_xor = 0;
    while (1) {
        size_t count = fread(input, 1U, LZJD_TRACE_IO_SIZE, source);
        if (count == 0U) {
            if (ferror(source)) {
                fprintf(stderr, "source read failed: %s\n", strerror(errno));
                return EXIT_FAILURE;
            }
            break;
        }
        for (size_t i = 0; i < count; i++) {
            uint8_t byte = input[i];
            source_fingerprint ^= byte;
            source_fingerprint *= UINT64_C(1099511628211);
            uint32_t hash = lzjd_trace_murmur_push_byte(&murmur, byte);
            lzjd_sequence_store_u32_le(encoded_hashes + 4U * i, hash);
            hash_xor ^= hash;
            if (lzjd_seen_contains_or_insert(&seen, hash)) {
                insert_bits[(size_t) offset >> 3]
                        |= (uint8_t) (1U << (offset & 7U));
                insert_count++;
                insert_xor ^= hash;
                lzjd_trace_murmur_reset(&murmur);
            }
            offset++;
        }
        if (fwrite(encoded_hashes, 4U, count, output) != count) {
            fprintf(stderr, "sequence hash write failed: %s\n", strerror(errno));
            return EXIT_FAILURE;
        }
    }
    if (offset != source_size) {
        fprintf(stderr, "source size changed during trace generation\n");
        return EXIT_FAILURE;
    }
    if (bit_bytes != 0U
            && fwrite(insert_bits, 1U, bit_bytes, output) != bit_bytes) {
        fprintf(stderr, "sequence bit write failed: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }

    memcpy(header.magic, LZJD_SEQUENCE_MAGIC, 8U);
    header.version = LZJD_SEQUENCE_VERSION;
    header.header_size = sizeof(header);
    header.source_size = source_size;
    header.query_count = source_size;
    header.insert_count = insert_count;
    header.hash_offset = sizeof(header);
    header.bit_offset = sizeof(header) + 4U * source_size;
    header.source_fingerprint = source_fingerprint;
    header.hash_xor = hash_xor;
    header.insert_xor = insert_xor;
    if (fseek(output, 0L, SEEK_SET) != 0
            || fwrite(&header, sizeof(header), 1U, output) != 1U) {
        fprintf(stderr, "sequence header write failed: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }

    fclose(source);
    fclose(output);
    lzjd_seen_destroy(&seen);
    free(insert_bits);
    free(input);
    free(encoded_hashes);
    fprintf(stderr,
            "source_bytes=%" PRIu64 " queries=%" PRIu64
            " inserted=%" PRIu64 " analytic_max=%" PRIu64 "\n",
            source_size, source_size, insert_count,
            lzjd_max_phrase_count(source_size));
    return EXIT_SUCCESS;
}
