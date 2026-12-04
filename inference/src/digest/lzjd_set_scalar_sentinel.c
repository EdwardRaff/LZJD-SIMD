#define _GNU_SOURCE

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Exact insertion-only uint32_t set using zero as the empty sentinel.
 * The legitimate key zero is handled out of band. The already-uniform LZJD
 * phrase hash is used directly as the initial table index.
 */
typedef struct {
    uint32_t *keys;
    size_t capacity;
    size_t size;
    int has_zero;
} LzjdSeenSet;

static void lzjd_seen_init(LzjdSeenSet *set) {
    set->capacity = 1U << 16;
    set->keys = calloc(set->capacity, sizeof(*set->keys));
    if (set->keys == NULL) {
        fprintf(stderr, "failed to allocate scalar seen set\n");
        exit(EXIT_FAILURE);
    }
    set->size = 0;
    set->has_zero = 0;
}

static void lzjd_seen_destroy(LzjdSeenSet *set) {
    free(set->keys);
}

static void lzjd_seen_prepare(LzjdSeenSet *set, uint64_t expected_size) {
    (void) expected_size;
    memset(set->keys, 0, set->capacity * sizeof(*set->keys));
    set->size = 0;
    set->has_zero = 0;
}

static void lzjd_scalar_reinsert(LzjdSeenSet *set, uint32_t key) {
    size_t index = (size_t) key & (set->capacity - 1U);
    while (set->keys[index] != 0U) {
        index = (index + 1U) & (set->capacity - 1U);
    }
    set->keys[index] = key;
    set->size++;
}

static void lzjd_scalar_grow(LzjdSeenSet *set) {
    uint32_t *old_keys = set->keys;
    size_t old_capacity = set->capacity;
    set->capacity *= 2U;
    set->keys = calloc(set->capacity, sizeof(*set->keys));
    if (set->keys == NULL) {
        fprintf(stderr, "failed to grow scalar seen set\n");
        exit(EXIT_FAILURE);
    }
    set->size = set->has_zero ? 1U : 0U;
    for (size_t i = 0; i < old_capacity; i++) {
        if (old_keys[i] != 0U) {
            lzjd_scalar_reinsert(set, old_keys[i]);
        }
    }
    free(old_keys);
}

/* Returns one exactly when key was absent and has now been inserted. */
static inline int lzjd_seen_contains_or_insert(
        LzjdSeenSet *set, uint32_t key) {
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
            lzjd_scalar_grow(set);
            continue;
        }
        set->keys[index] = key;
        set->size++;
        return 1;
    }
}

#define LZJD_VARIANT_NAME "scalar_sentinel"
#ifndef LZJD_SET_IMPLEMENTATION_ONLY
#include "lzjd_variant_runner.h"
#endif
