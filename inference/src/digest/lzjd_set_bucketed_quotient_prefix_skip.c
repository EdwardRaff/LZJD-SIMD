#define _GNU_SOURCE

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LZJD_SET_IMPLEMENTATION_ONLY
#define LzjdSeenSet LzjdQuotientBaseSet
#define lzjd_seen_init lzjd_quotient_base_init
#define lzjd_seen_destroy lzjd_quotient_base_destroy
#define lzjd_seen_prepare lzjd_quotient_base_prepare
#define lzjd_seen_contains_or_insert \
    lzjd_quotient_base_contains_or_insert
#ifndef LZJD_QUOTIENT_SOURCE
#define LZJD_QUOTIENT_SOURCE "lzjd_set_bucketed_quotient.c"
#endif
#include LZJD_QUOTIENT_SOURCE
#undef LZJD_SET_IMPLEMENTATION_ONLY
#undef lzjd_seen_contains_or_insert
#undef lzjd_seen_prepare
#undef lzjd_seen_destroy
#undef lzjd_seen_init
#undef LzjdSeenSet

typedef struct {
    LzjdQuotientBaseSet base;
    uint8_t successful_k1;
    uint16_t successful_k2;
    unsigned complete_prefix;
    uint64_t queries;
    uint64_t checked_queries;
    uint64_t skipped_queries;
    uint64_t complete_at_query[3];
    uint64_t complete_at_insert[3];
    uint64_t speculative_batches;
    uint64_t speculative_lanes;
    uint64_t speculative_accepts;
    uint64_t speculative_rejects;
} LzjdSeenSet;

static void lzjd_seen_init(LzjdSeenSet *set) {
    memset(set, 0, sizeof(*set));
    lzjd_quotient_base_init(&set->base);
}

static void lzjd_seen_destroy(LzjdSeenSet *set) {
    lzjd_quotient_base_destroy(&set->base);
}

static void lzjd_seen_prepare(LzjdSeenSet *set, uint64_t expected_size) {
    lzjd_quotient_base_prepare(&set->base, expected_size);
    set->successful_k1 = 0;
    set->successful_k2 = 0;
    memset(set->complete_at_query, 0, sizeof(set->complete_at_query));
    memset(set->complete_at_insert, 0, sizeof(set->complete_at_insert));
    set->complete_prefix = 0;
    set->queries = 0;
    set->checked_queries = 0;
    set->skipped_queries = 0;
    set->speculative_batches = 0;
    set->speculative_lanes = 0;
    set->speculative_accepts = 0;
    set->speculative_rejects = 0;
}

static inline void lzjd_prefix_record_success(
        LzjdSeenSet *set, unsigned k) {
    int completed = 0;
    if (k == 1U) {
        set->successful_k1++;
        completed = set->successful_k1 == 0U;
    } else {
        set->successful_k2++;
        completed = set->successful_k2 == 0U;
    }
    if (completed) {
        set->complete_at_query[k] = set->queries;
        set->complete_at_insert[k] = set->base.main_size
                + set->base.overflow_insertions;
        while (set->complete_prefix < 2U
                && set->complete_at_query[set->complete_prefix + 1U] != 0U) {
            set->complete_prefix++;
        }
    }
}

static inline void lzjd_prefix_skipped(LzjdSeenSet *set) {
    set->queries++;
    set->skipped_queries++;
}

/*
 * The native-width counters wrap after exactly 256^k successful insertions.
 * Since the set never removes values, the same byte sequence cannot insert
 * twice. Reaching that count therefore proves that every sequence at that
 * length has inserted and all corresponding hashes remain present.
 */
static inline int lzjd_prefix_consider_hash(LzjdSeenSet *set,
        uint8_t byte, uint32_t hash, uint32_t phrase_length,
        uint8_t first_byte) {
    set->queries++;
    set->checked_queries++;
    int inserted = lzjd_quotient_base_contains_or_insert(&set->base, hash);
    if (inserted && phrase_length <= 2U) {
        lzjd_prefix_record_success(set, phrase_length);
    }
    (void) byte;
    (void) first_byte;
    return inserted;
}

#ifndef LZJD_PREFIX_SKIP_IMPLEMENTATION_ONLY
#ifndef LZJD_PREFIX_SKIP_VARIANT_NAME
#define LZJD_PREFIX_SKIP_VARIANT_NAME "bucketed_quotient8_prefix_skip12"
#endif
#define LZJD_VARIANT_NAME LZJD_PREFIX_SKIP_VARIANT_NAME
#define LZJD_VARIANT_COMPLETE_PREFIX(set) ((set)->complete_prefix)
#define LZJD_VARIANT_SKIPPED_HASH(set) lzjd_prefix_skipped((set))
#define LZJD_VARIANT_CONSIDER_HASH(set, byte, hash, length, first_byte) \
    lzjd_prefix_consider_hash( \
            (set), (byte), (hash), (length), (first_byte))
#define LZJD_VARIANT_TIMING_HEADER \
    "\tphrase_upper_bound\tquotient_bits\tbucket_count\tmain_entries" \
    "\toverflow_entries\toverflow_queries\tcomplete_prefix" \
    "\tchecked_queries\tskipped_queries\tk1_complete_query" \
    "\tk2_complete_query\tspeculative_batches\tspeculative_lanes" \
    "\tspeculative_accepts\tspeculative_rejects"
#define LZJD_VARIANT_TIMING_FORMAT \
    "\t%zu\t%u\t%zu\t%zu\t%zu\t%zu\t%u\t%" PRIu64 "\t%" PRIu64 \
    "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 \
    "\t%" PRIu64 "\t%" PRIu64
#define LZJD_VARIANT_TIMING_VALUES(set) \
    , (set)->base.phrase_upper_bound, (set)->base.quotient_bits \
    , (set)->base.bucket_count, (set)->base.main_size \
    , (set)->base.overflow_insertions, (set)->base.overflow_queries \
    , (set)->complete_prefix, (set)->checked_queries, (set)->skipped_queries \
    , (set)->complete_at_query[1], (set)->complete_at_query[2] \
    , (set)->speculative_batches, (set)->speculative_lanes \
    , (set)->speculative_accepts, (set)->speculative_rejects
#include "lzjd_variant_runner.h"
#endif
