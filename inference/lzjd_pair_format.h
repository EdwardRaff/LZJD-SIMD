#ifndef LZJD_PAIR_FORMAT_H
#define LZJD_PAIR_FORMAT_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {
    LZJD_PAIR_VERSION = 1,
    LZJD_DIGEST_CAPACITY = 1024
};

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t capacity;
    uint64_t pair_count;
} LzjdPairFileHeader;

typedef struct {
    uint32_t digest_a_id;
    uint32_t digest_b_id;
    uint32_t count_a;
    uint32_t count_b;
    uint32_t intersection;
    uint32_t reserved;
    uint32_t a[LZJD_DIGEST_CAPACITY];
    uint32_t b[LZJD_DIGEST_CAPACITY];
} LzjdPairRecord;

#if defined(__cplusplus)
static_assert(sizeof(LzjdPairFileHeader) == 24, "unexpected pair header layout");
static_assert(sizeof(LzjdPairRecord) == 8216, "unexpected pair record layout");
#else
_Static_assert(sizeof(LzjdPairFileHeader) == 24, "unexpected pair header layout");
_Static_assert(sizeof(LzjdPairRecord) == 8216, "unexpected pair record layout");
#endif

static inline LzjdPairFileHeader lzjd_pair_header(uint64_t pair_count) {
    LzjdPairFileHeader header;
    memcpy(header.magic, "LZJDPAR1", 8);
    header.version = LZJD_PAIR_VERSION;
    header.capacity = LZJD_DIGEST_CAPACITY;
    header.pair_count = pair_count;
    return header;
}

static inline int lzjd_pair_header_valid(const LzjdPairFileHeader *header) {
    return memcmp(header->magic, "LZJDPAR1", 8) == 0
            && header->version == LZJD_PAIR_VERSION
            && header->capacity == LZJD_DIGEST_CAPACITY;
}

static inline int lzjd_read_pair_header(FILE *input, LzjdPairFileHeader *header) {
    return fread(header, sizeof(*header), 1, input) == 1
            && lzjd_pair_header_valid(header);
}

#endif
