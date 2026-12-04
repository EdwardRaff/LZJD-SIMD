#define _GNU_SOURCE

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <simde/x86/sse2.h>

enum {
    LZJD_GROUP_WIDTH = 16,
    LZJD_GROUP_EMPTY = 0x80
};

/*
 * Exact insertion-only Swiss/F14-style set. One SIMDe comparison searches the
 * 7-bit fingerprints for all 16 slots; fingerprint hits are verified against
 * the full uint32_t keys. There are no tombstones because there are no erases.
 */
typedef struct {
    uint8_t *control;
    uint32_t *keys;
    size_t group_count;
    size_t size;
} LzjdSeenSet;

static void lzjd_group_allocate(LzjdSeenSet *set, size_t group_count) {
    size_t capacity = group_count * LZJD_GROUP_WIDTH;
    set->control = malloc(capacity * sizeof(*set->control));
    set->keys = malloc(capacity * sizeof(*set->keys));
    if (set->control == NULL || set->keys == NULL) {
        fprintf(stderr, "failed to allocate SIMDe group seen set\n");
        exit(EXIT_FAILURE);
    }
    memset(set->control, LZJD_GROUP_EMPTY,
            capacity * sizeof(*set->control));
    set->group_count = group_count;
    set->size = 0;
}

static void lzjd_seen_init(LzjdSeenSet *set) {
    lzjd_group_allocate(set, 1U << 12);
}

static void lzjd_seen_destroy(LzjdSeenSet *set) {
    free(set->control);
    free(set->keys);
}

static void lzjd_seen_prepare(LzjdSeenSet *set, uint64_t expected_size) {
    (void) expected_size;
    memset(set->control, LZJD_GROUP_EMPTY,
            set->group_count * LZJD_GROUP_WIDTH * sizeof(*set->control));
    set->size = 0;
}

static inline uint8_t lzjd_group_tag(uint32_t key) {
    return (uint8_t) (key >> 25);
}

static void lzjd_group_reinsert(LzjdSeenSet *set, uint32_t key) {
    uint8_t tag = lzjd_group_tag(key);
    size_t group = (size_t) key & (set->group_count - 1U);
    const simde__m128i empty_vector =
            simde_mm_set1_epi8((int8_t) LZJD_GROUP_EMPTY);
    while (1) {
        size_t base = group * LZJD_GROUP_WIDTH;
        simde__m128i controls = simde_mm_loadu_si128(
                (const simde__m128i *) (set->control + base));
        unsigned empty_mask = (unsigned) simde_mm_movemask_epi8(
                simde_mm_cmpeq_epi8(controls, empty_vector));
        if (empty_mask != 0U) {
            unsigned slot = (unsigned) __builtin_ctz(empty_mask);
            set->keys[base + slot] = key;
            set->control[base + slot] = tag;
            set->size++;
            return;
        }
        group = (group + 1U) & (set->group_count - 1U);
    }
}

static void lzjd_group_grow(LzjdSeenSet *set) {
    uint8_t *old_control = set->control;
    uint32_t *old_keys = set->keys;
    size_t old_group_count = set->group_count;
    lzjd_group_allocate(set, old_group_count * 2U);
    size_t old_capacity = old_group_count * LZJD_GROUP_WIDTH;
    for (size_t i = 0; i < old_capacity; i++) {
        if (old_control[i] != LZJD_GROUP_EMPTY) {
            lzjd_group_reinsert(set, old_keys[i]);
        }
    }
    free(old_control);
    free(old_keys);
}

/* Returns one exactly when key was absent and has now been inserted. */
static inline int lzjd_seen_contains_or_insert(
        LzjdSeenSet *set, uint32_t key) {
    const uint8_t tag = lzjd_group_tag(key);
    const simde__m128i tag_vector = simde_mm_set1_epi8((int8_t) tag);
    const simde__m128i empty_vector =
            simde_mm_set1_epi8((int8_t) LZJD_GROUP_EMPTY);

    for (;;) {
        size_t group = (size_t) key & (set->group_count - 1U);
        while (1) {
            size_t base = group * LZJD_GROUP_WIDTH;
            simde__m128i controls = simde_mm_loadu_si128(
                    (const simde__m128i *) (set->control + base));
            unsigned match_mask = (unsigned) simde_mm_movemask_epi8(
                    simde_mm_cmpeq_epi8(controls, tag_vector));
            while (match_mask != 0U) {
                unsigned slot = (unsigned) __builtin_ctz(match_mask);
                if (set->keys[base + slot] == key) {
                    return 0;
                }
                match_mask &= match_mask - 1U;
            }

            unsigned empty_mask = (unsigned) simde_mm_movemask_epi8(
                    simde_mm_cmpeq_epi8(controls, empty_vector));
            if (empty_mask != 0U) {
                size_t capacity = set->group_count * LZJD_GROUP_WIDTH;
                if ((set->size + 1U) * 4U >= capacity * 3U) {
                    lzjd_group_grow(set);
                    break;
                }
                unsigned slot = (unsigned) __builtin_ctz(empty_mask);
                set->keys[base + slot] = key;
                set->control[base + slot] = tag;
                set->size++;
                return 1;
            }
            group = (group + 1U) & (set->group_count - 1U);
        }
    }
}

#define LZJD_VARIANT_NAME "simde_group16"
#include "lzjd_variant_runner.h"
