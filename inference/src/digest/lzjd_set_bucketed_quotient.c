#define _GNU_SOURCE

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(LZJD_QUOTIENT_USE_AVX2) \
        || defined(LZJD_QUOTIENT_GROUP_OVERFLOW)
#include <simde/x86/avx2.h>
#else
#include <simde/x86/sse2.h>
#endif

#include "lzjd_phrase_bound.h"

#ifndef LZJD_QUOTIENT_LANE_COUNT
#define LZJD_QUOTIENT_LANE_COUNT 8
#endif

#ifndef LZJD_QUOTIENT_TARGET_COUNT
#define LZJD_QUOTIENT_TARGET_COUNT 6
#endif

enum {
    LZJD_QUOTIENT_LANES = LZJD_QUOTIENT_LANE_COUNT,
    LZJD_QUOTIENT_MIN_Q = 6,
    LZJD_QUOTIENT_MAX_Q = 22,
    LZJD_QUOTIENT_TARGET_OCCUPANCY = LZJD_QUOTIENT_TARGET_COUNT
};

#if LZJD_QUOTIENT_LANE_COUNT != 8 && LZJD_QUOTIENT_LANE_COUNT != 16
#error "The quotient implementation supports 8 or 16 lanes"
#endif

#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
enum {
    LZJD_OVERFLOW_GROUP_WIDTH = 32,
    LZJD_OVERFLOW_EMPTY = 0x80
};
#endif

typedef struct {
    uint32_t *keys;
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    uint8_t *control;
#endif
    size_t capacity;
    size_t size;
#ifndef LZJD_QUOTIENT_GROUP_OVERFLOW
    int has_zero;
#endif
} LzjdOverflowSet;

typedef struct {
    void *remainders;
    uint8_t *counts;
    uint32_t *touched_buckets;
    size_t touched_size;
    size_t touched_capacity;
    size_t bucket_count;
    unsigned quotient_bits;
    size_t phrase_upper_bound;
    size_t main_size;
    size_t overflow_insertions;
    size_t overflow_queries;
    LzjdOverflowSet overflow;
} LzjdSeenSet;

static void lzjd_overflow_init(LzjdOverflowSet *set) {
    set->capacity = 1U << 10;
    set->keys = calloc(set->capacity, sizeof(*set->keys));
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    set->control = malloc(set->capacity * sizeof(*set->control));
    if (set->keys == NULL || set->control == NULL) {
#else
    if (set->keys == NULL) {
#endif
        fprintf(stderr, "failed to allocate quotient overflow set\n");
        exit(EXIT_FAILURE);
    }
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    memset(set->control, LZJD_OVERFLOW_EMPTY, set->capacity);
#else
    set->has_zero = 0;
#endif
    set->size = 0;
}

static void lzjd_overflow_clear(LzjdOverflowSet *set) {
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    memset(set->control, LZJD_OVERFLOW_EMPTY, set->capacity);
#else
    memset(set->keys, 0, set->capacity * sizeof(*set->keys));
    set->has_zero = 0;
#endif
    set->size = 0;
}

#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
static inline uint64_t lzjd_overflow_mix(uint32_t key) {
    uint64_t value = (uint64_t) key * UINT64_C(0x9e3779b97f4a7c15);
    value ^= value >> 29;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    return value ^ (value >> 32);
}

static inline uint8_t lzjd_overflow_tag(uint64_t mixed) {
    return (uint8_t) ((mixed >> 57) & 0x7fU);
}

static void lzjd_overflow_reinsert(LzjdOverflowSet *set, uint32_t key) {
    uint64_t mixed = lzjd_overflow_mix(key);
    uint8_t tag = lzjd_overflow_tag(mixed);
    size_t group_count = set->capacity / LZJD_OVERFLOW_GROUP_WIDTH;
    size_t group = (size_t) mixed & (group_count - 1U);
    for (;;) {
        size_t base = group * LZJD_OVERFLOW_GROUP_WIDTH;
        for (unsigned lane = 0; lane < LZJD_OVERFLOW_GROUP_WIDTH; lane++) {
            if (set->control[base + lane] == LZJD_OVERFLOW_EMPTY) {
                set->keys[base + lane] = key;
                set->control[base + lane] = tag;
                set->size++;
                return;
            }
        }
        group = (group + 1U) & (group_count - 1U);
    }
}
#else
static void lzjd_overflow_reinsert(LzjdOverflowSet *set, uint32_t key) {
    size_t index = (size_t) key & (set->capacity - 1U);
    while (set->keys[index] != 0U) {
        index = (index + 1U) & (set->capacity - 1U);
    }
    set->keys[index] = key;
    set->size++;
}
#endif

static void lzjd_overflow_grow(LzjdOverflowSet *set) {
    uint32_t *old_keys = set->keys;
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    uint8_t *old_control = set->control;
#endif
    size_t old_capacity = set->capacity;
    set->capacity *= 2U;
    set->keys = calloc(set->capacity, sizeof(*set->keys));
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    set->control = malloc(set->capacity * sizeof(*set->control));
    if (set->keys == NULL || set->control == NULL) {
#else
    if (set->keys == NULL) {
#endif
        fprintf(stderr, "failed to grow quotient overflow set\n");
        exit(EXIT_FAILURE);
    }
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    memset(set->control, LZJD_OVERFLOW_EMPTY, set->capacity);
    set->size = 0;
    for (size_t i = 0; i < old_capacity; i++) {
        if (old_control[i] != LZJD_OVERFLOW_EMPTY) {
            lzjd_overflow_reinsert(set, old_keys[i]);
        }
    }
    free(old_control);
#else
    set->size = set->has_zero ? 1U : 0U;
    for (size_t i = 0; i < old_capacity; i++) {
        if (old_keys[i] != 0U) {
            lzjd_overflow_reinsert(set, old_keys[i]);
        }
    }
#endif
    free(old_keys);
}

/* Returns one exactly when key was absent and has now been inserted. */
static int lzjd_overflow_contains_or_insert(
        LzjdOverflowSet *set, uint32_t key) {
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    for (;;) {
        uint64_t mixed = lzjd_overflow_mix(key);
        uint8_t tag = lzjd_overflow_tag(mixed);
        size_t group_count = set->capacity / LZJD_OVERFLOW_GROUP_WIDTH;
        size_t group = (size_t) mixed & (group_count - 1U);
        simde__m256i wanted = simde_mm256_set1_epi8((int8_t) tag);
        simde__m256i empty = simde_mm256_set1_epi8(
                (int8_t) LZJD_OVERFLOW_EMPTY);
        for (;;) {
            size_t base = group * LZJD_OVERFLOW_GROUP_WIDTH;
            simde__m256i controls = simde_mm256_loadu_si256(
                    (const simde__m256i *) (set->control + base));
            uint32_t matches = (uint32_t) simde_mm256_movemask_epi8(
                    simde_mm256_cmpeq_epi8(controls, wanted));
            while (matches != 0U) {
                unsigned lane = (unsigned) __builtin_ctz(matches);
                if (set->keys[base + lane] == key) {
                    return 0;
                }
                matches &= matches - 1U;
            }
            uint32_t empties = (uint32_t) simde_mm256_movemask_epi8(
                    simde_mm256_cmpeq_epi8(controls, empty));
            if (empties != 0U) {
                if ((set->size + 1U) * 8U >= set->capacity * 7U) {
                    lzjd_overflow_grow(set);
                    break;
                }
                unsigned lane = (unsigned) __builtin_ctz(empties);
                set->keys[base + lane] = key;
                set->control[base + lane] = tag;
                set->size++;
                return 1;
            }
            group = (group + 1U) & (group_count - 1U);
        }
    }
#else
    if (key == 0U) {
        if (set->has_zero) {
            return 0;
        }
        set->has_zero = 1;
        set->size++;
        return 1;
    }

    for (;;) {
        size_t index = (size_t) key & (set->capacity - 1U);
        while (set->keys[index] != 0U) {
            if (set->keys[index] == key) {
                return 0;
            }
            index = (index + 1U) & (set->capacity - 1U);
        }
        if ((set->size + 1U) * 10U >= set->capacity * 7U) {
            lzjd_overflow_grow(set);
            continue;
        }
        set->keys[index] = key;
        set->size++;
        return 1;
    }
#endif
}

static unsigned lzjd_ceil_log2_size(size_t value) {
    unsigned bits = 0;
    size_t power = 1;
    while (power < value && bits < 8U * sizeof(size_t) - 1U) {
        power <<= 1;
        bits++;
    }
    return bits;
}

static size_t lzjd_bounded_entries(uint64_t file_size) {
    uint64_t bound = lzjd_max_phrase_count(file_size);
    if (bound > (uint64_t) SIZE_MAX) {
        return SIZE_MAX;
    }
    return (size_t) bound;
}

static unsigned lzjd_desired_quotient_bits(size_t phrase_upper_bound) {
    size_t buckets = phrase_upper_bound / LZJD_QUOTIENT_TARGET_OCCUPANCY;
    if (phrase_upper_bound % LZJD_QUOTIENT_TARGET_OCCUPANCY != 0U) {
        buckets++;
    }
    if (buckets == 0U) {
        buckets = 1U;
    }
    unsigned q = lzjd_ceil_log2_size(buckets);
    if (q < LZJD_QUOTIENT_MIN_Q) {
        q = LZJD_QUOTIENT_MIN_Q;
    }
    if (q > LZJD_QUOTIENT_MAX_Q) {
        q = LZJD_QUOTIENT_MAX_Q;
    }
    return q;
}

static void lzjd_quotient_allocate(LzjdSeenSet *set, unsigned q) {
    size_t bucket_count = (size_t) 1U << q;
    size_t lane_bytes = q >= 16U ? sizeof(uint16_t) : sizeof(uint32_t);
    if (bucket_count > SIZE_MAX / (LZJD_QUOTIENT_LANES * lane_bytes)) {
        fprintf(stderr, "quotient allocation size overflow\n");
        exit(EXIT_FAILURE);
    }

    void *remainders = calloc(
            bucket_count * LZJD_QUOTIENT_LANES, lane_bytes);
    uint8_t *counts = calloc(bucket_count, sizeof(*counts));
    if (remainders == NULL || counts == NULL) {
        fprintf(stderr, "failed to allocate bucketed quotient set\n");
        exit(EXIT_FAILURE);
    }
    free(set->remainders);
    free(set->counts);
    set->remainders = remainders;
    set->counts = counts;
    set->bucket_count = bucket_count;
    set->quotient_bits = q;
    set->touched_size = 0;
}

static void lzjd_seen_init(LzjdSeenSet *set) {
    memset(set, 0, sizeof(*set));
    set->touched_capacity = 1U << 10;
    set->touched_buckets = malloc(
            set->touched_capacity * sizeof(*set->touched_buckets));
    if (set->touched_buckets == NULL) {
        fprintf(stderr, "failed to allocate touched-bucket list\n");
        exit(EXIT_FAILURE);
    }
    lzjd_overflow_init(&set->overflow);
}

static void lzjd_seen_destroy(LzjdSeenSet *set) {
    free(set->remainders);
    free(set->counts);
    free(set->touched_buckets);
    free(set->overflow.keys);
#ifdef LZJD_QUOTIENT_GROUP_OVERFLOW
    free(set->overflow.control);
#endif
}

static void lzjd_quotient_record_touched(
        LzjdSeenSet *set, uint32_t bucket) {
    if (set->touched_size == set->touched_capacity) {
        set->touched_capacity *= 2U;
        uint32_t *larger = realloc(set->touched_buckets,
                set->touched_capacity * sizeof(*set->touched_buckets));
        if (larger == NULL) {
            fprintf(stderr, "failed to grow touched-bucket list\n");
            exit(EXIT_FAILURE);
        }
        set->touched_buckets = larger;
    }
    set->touched_buckets[set->touched_size++] = bucket;
}

static void lzjd_seen_prepare(LzjdSeenSet *set, uint64_t expected_size) {
    for (size_t i = 0; i < set->touched_size; i++) {
        set->counts[set->touched_buckets[i]] = 0;
    }
    set->touched_size = 0;
    lzjd_overflow_clear(&set->overflow);

    set->phrase_upper_bound = lzjd_bounded_entries(expected_size);
    unsigned desired_q = lzjd_desired_quotient_bits(set->phrase_upper_bound);
    if (set->quotient_bits == 0U || desired_q > set->quotient_bits
            || desired_q + 3U < set->quotient_bits) {
        lzjd_quotient_allocate(set, desired_q);
    }
    set->main_size = 0;
    set->overflow_insertions = 0;
    set->overflow_queries = 0;
}

static inline uint32_t lzjd_low_mask(unsigned bits) {
    return bits >= 32U ? UINT32_MAX : (UINT32_C(1) << bits) - 1U;
}

static inline int lzjd_u16_bucket_contains(
        const uint16_t *lanes, unsigned count, uint16_t remainder) {
#if LZJD_QUOTIENT_LANE_COUNT == 16
    simde__m256i values = simde_mm256_loadu_si256(
            (const simde__m256i *) lanes);
    simde__m256i wanted = simde_mm256_set1_epi16((int16_t) remainder);
    uint32_t matches = (uint32_t) simde_mm256_movemask_epi8(
            simde_mm256_cmpeq_epi16(values, wanted));
#else
    simde__m128i values = simde_mm_loadu_si128(
            (const simde__m128i *) lanes);
    simde__m128i wanted = simde_mm_set1_epi16((int16_t) remainder);
    uint32_t matches = (uint32_t) simde_mm_movemask_epi8(
            simde_mm_cmpeq_epi16(values, wanted));
#endif
    return (matches & lzjd_low_mask(count * 2U)) != 0U;
}

static inline int lzjd_u32_bucket_contains(
        const uint32_t *lanes, unsigned count, uint32_t remainder) {
#if defined(LZJD_QUOTIENT_USE_AVX2)
    simde__m256i wanted = simde_mm256_set1_epi32((int32_t) remainder);
    unsigned first_count = count < 8U ? count : 8U;
    simde__m256i first = simde_mm256_loadu_si256(
            (const simde__m256i *) lanes);
    uint32_t first_matches = (uint32_t) simde_mm256_movemask_epi8(
            simde_mm256_cmpeq_epi32(first, wanted));
    if ((first_matches & lzjd_low_mask(first_count * 4U)) != 0U) {
        return 1;
    }
#if LZJD_QUOTIENT_LANE_COUNT == 16
    if (count <= 8U) {
        return 0;
    }
    simde__m256i second = simde_mm256_loadu_si256(
            (const simde__m256i *) (lanes + 8U));
    uint32_t second_matches = (uint32_t) simde_mm256_movemask_epi8(
            simde_mm256_cmpeq_epi32(second, wanted));
    return (second_matches & lzjd_low_mask((count - 8U) * 4U)) != 0U;
#else
    return 0;
#endif
#else
    simde__m128i wanted = simde_mm_set1_epi32((int32_t) remainder);
    unsigned first_count = count < 4U ? count : 4U;
    simde__m128i first = simde_mm_loadu_si128(
            (const simde__m128i *) lanes);
    unsigned first_matches = (unsigned) simde_mm_movemask_epi8(
            simde_mm_cmpeq_epi32(first, wanted));
    if ((first_matches & lzjd_low_mask(first_count * 4U)) != 0U) {
        return 1;
    }
    if (count <= 4U) {
        return 0;
    }
    simde__m128i second = simde_mm_loadu_si128(
            (const simde__m128i *) (lanes + 4U));
    unsigned second_matches = (unsigned) simde_mm_movemask_epi8(
            simde_mm_cmpeq_epi32(second, wanted));
    return (second_matches & lzjd_low_mask((count - 4U) * 4U)) != 0U;
#endif
}

/* Returns one exactly when key was absent and has now been inserted. */
static inline int lzjd_seen_contains_or_insert(
        LzjdSeenSet *set, uint32_t key) {
    unsigned q = set->quotient_bits;
    uint32_t bucket = key >> (32U - q);
    unsigned remainder_bits = 32U - q;
    uint32_t remainder_mask = (UINT32_C(1) << remainder_bits) - 1U;
    uint32_t remainder = key & remainder_mask;
    unsigned count = set->counts[bucket];
    size_t base = (size_t) bucket * LZJD_QUOTIENT_LANES;

    int found;
    if (q >= 16U) {
        uint16_t *lanes = (uint16_t *) set->remainders + base;
        found = lzjd_u16_bucket_contains(lanes, count, (uint16_t) remainder);
        if (found) {
            return 0;
        }
        if (count < LZJD_QUOTIENT_LANES) {
            if (count == 0U) {
                lzjd_quotient_record_touched(set, bucket);
            }
            lanes[count] = (uint16_t) remainder;
            set->counts[bucket] = (uint8_t) (count + 1U);
            set->main_size++;
            return 1;
        }
    } else {
        uint32_t *lanes = (uint32_t *) set->remainders + base;
        found = lzjd_u32_bucket_contains(lanes, count, remainder);
        if (found) {
            return 0;
        }
        if (count < LZJD_QUOTIENT_LANES) {
            if (count == 0U) {
                lzjd_quotient_record_touched(set, bucket);
            }
            lanes[count] = remainder;
            set->counts[bucket] = (uint8_t) (count + 1U);
            set->main_size++;
            return 1;
        }
    }

    set->overflow_queries++;
    int inserted = lzjd_overflow_contains_or_insert(&set->overflow, key);
    if (inserted) {
        set->overflow_insertions++;
    }
    return inserted;
}

#ifndef LZJD_SET_IMPLEMENTATION_ONLY
#ifndef LZJD_QUOTIENT_VARIANT_NAME
#define LZJD_QUOTIENT_VARIANT_NAME "bucketed_quotient8"
#endif
#define LZJD_VARIANT_NAME LZJD_QUOTIENT_VARIANT_NAME
#define LZJD_VARIANT_TIMING_HEADER \
    "\tphrase_upper_bound\tquotient_bits\tbucket_count\tmain_entries" \
    "\toverflow_entries\toverflow_queries"
#define LZJD_VARIANT_TIMING_FORMAT "\t%zu\t%u\t%zu\t%zu\t%zu\t%zu"
#define LZJD_VARIANT_TIMING_VALUES(set) \
    , (set)->phrase_upper_bound, (set)->quotient_bits, (set)->bucket_count \
    , (set)->main_size, (set)->overflow_insertions, (set)->overflow_queries
#include "lzjd_variant_runner.h"
#endif
