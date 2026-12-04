#ifndef LZJD_INTERSECTION_H
#define LZJD_INTERSECTION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Inputs are unique and strictly ordered as Java signed 32-bit integers. */
typedef size_t (*lzjd_intersection_fn)(
        const uint32_t *, size_t, const uint32_t *, size_t);

static inline int lzjd_signed_less(uint32_t left, uint32_t right) {
    return (int32_t) left < (int32_t) right;
}

static inline int lzjd_signed_less_equal(uint32_t left, uint32_t right) {
    return (int32_t) left <= (int32_t) right;
}

static inline size_t lzjd_popcount_u32(uint32_t value) {
#if defined(__GNUC__) || defined(__clang__)
    return (size_t) __builtin_popcount(value);
#else
    size_t count = 0;
    while (value != 0U) {
        value &= value - 1U;
        count++;
    }
    return count;
#endif
}

static inline int lzjd_is_strictly_signed_sorted(
        const uint32_t *values, size_t count) {
    for (size_t index = 1; index < count; index++) {
        if (!lzjd_signed_less(values[index - 1U], values[index])) return 0;
    }
    return 1;
}

size_t lzjd_intersection_scalar(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_exact2_simde128(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_simde128(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_exact4_simde256(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_simde256(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_simde512(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_inoue_hierarchical_simde128(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_low16_filter_simde128(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_rebased_sat16_simde(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_odd_even_network_simde512(
        const uint32_t *, size_t, const uint32_t *, size_t);
size_t lzjd_intersection_conflict_simde512(
        const uint32_t *, size_t, const uint32_t *, size_t);

lzjd_intersection_fn lzjd_intersection_by_name(const char *name);
lzjd_intersection_fn lzjd_intersection_native(void);
const char *lzjd_intersection_native_name(void);

#ifdef __cplusplus
}
#endif

#endif
