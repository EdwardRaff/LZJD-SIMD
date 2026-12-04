#ifndef LZJD_SEQUENCE_FORMAT_H
#define LZJD_SEQUENCE_FORMAT_H

#include <stdint.h>
#include <string.h>

#define LZJD_SEQUENCE_MAGIC "LZJQSEQ1"
#define LZJD_SEQUENCE_VERSION 1U

typedef struct {
    uint8_t magic[8];
    uint32_t version;
    uint32_t header_size;
    uint64_t source_size;
    uint64_t query_count;
    uint64_t insert_count;
    uint64_t hash_offset;
    uint64_t bit_offset;
    uint64_t source_fingerprint;
    uint64_t hash_xor;
    uint64_t insert_xor;
} LzjdSequenceHeader;

_Static_assert(sizeof(LzjdSequenceHeader) == 80U,
        "unexpected sequence header layout");

static inline uint32_t lzjd_sequence_load_u32_le(const uint8_t *bytes) {
    return (uint32_t) bytes[0]
            | ((uint32_t) bytes[1] << 8)
            | ((uint32_t) bytes[2] << 16)
            | ((uint32_t) bytes[3] << 24);
}

static inline void lzjd_sequence_store_u32_le(
        uint8_t *bytes, uint32_t value) {
    bytes[0] = (uint8_t) value;
    bytes[1] = (uint8_t) (value >> 8);
    bytes[2] = (uint8_t) (value >> 16);
    bytes[3] = (uint8_t) (value >> 24);
}

static inline int lzjd_sequence_has_magic(const LzjdSequenceHeader *header) {
    return memcmp(header->magic, LZJD_SEQUENCE_MAGIC, 8U) == 0
            && header->version == LZJD_SEQUENCE_VERSION
            && header->header_size == sizeof(*header);
}

#endif
