#define _GNU_SOURCE

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    LZJD_BITMAP_WORD_BITS = 64,
    LZJD_BITMAP_WORD_COUNT = 1U << 26
};

/*
 * Exact direct-address set for the complete uint32_t universe. The 512 MiB
 * bitmap is allocated once. Only words changed by the preceding file are
 * cleared, using a compact list that records each nonzero word exactly once.
 */
typedef struct {
    uint64_t *words;
    uint32_t *touched;
    size_t touched_size;
    size_t touched_capacity;
} LzjdSeenSet;

static void lzjd_seen_init(LzjdSeenSet *set) {
    set->words = calloc((size_t) LZJD_BITMAP_WORD_COUNT,
            sizeof(*set->words));
    set->touched_capacity = 1U << 16;
    set->touched = malloc(set->touched_capacity * sizeof(*set->touched));
    if (set->words == NULL || set->touched == NULL) {
        fprintf(stderr, "failed to allocate direct bitmap seen set\n");
        exit(EXIT_FAILURE);
    }
    set->touched_size = 0;
}

static void lzjd_seen_destroy(LzjdSeenSet *set) {
    free(set->words);
    free(set->touched);
}

static void lzjd_seen_prepare(LzjdSeenSet *set, uint64_t expected_size) {
    (void) expected_size;
    for (size_t i = 0; i < set->touched_size; i++) {
        set->words[set->touched[i]] = 0;
    }
    set->touched_size = 0;
}

static void lzjd_bitmap_record_touched(LzjdSeenSet *set, uint32_t word_index) {
    if (set->touched_size == set->touched_capacity) {
        set->touched_capacity *= 2U;
        uint32_t *larger = realloc(set->touched,
                set->touched_capacity * sizeof(*set->touched));
        if (larger == NULL) {
            fprintf(stderr, "failed to grow touched-word list\n");
            exit(EXIT_FAILURE);
        }
        set->touched = larger;
    }
    set->touched[set->touched_size++] = word_index;
}

/* Returns one exactly when key was absent and has now been inserted. */
static inline int lzjd_seen_contains_or_insert(
        LzjdSeenSet *set, uint32_t key) {
    uint32_t word_index = key >> 6;
    uint64_t bit = UINT64_C(1) << (key & 63U);
    uint64_t old_word = set->words[word_index];
    if ((old_word & bit) != 0U) {
        return 0;
    }
    if (old_word == 0U) {
        lzjd_bitmap_record_touched(set, word_index);
    }
    set->words[word_index] = old_word | bit;
    return 1;
}

#define LZJD_VARIANT_NAME "direct_bitmap32"
#include "lzjd_variant_runner.h"
