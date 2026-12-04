#include "lzjd_intersection.h"

#include <simde/x86/avx512.h>

static simde__m512i odd_even_stage(simde__m512i values,
        simde__m512i partners, simde__mmask16 lower_lanes) {
    simde__m512i paired = simde_mm512_permutexvar_epi32(partners, values);
    simde__m512i lower = simde_mm512_min_epi32(values, paired);
    simde__m512i upper = simde_mm512_max_epi32(values, paired);
    return simde_mm512_mask_blend_epi32(lower_lanes, upper, lower);
}

static simde__m512i concatenate(const uint32_t *a, const uint32_t *b) {
    return simde_mm512_setr_epi32(
            (int32_t) a[0], (int32_t) a[1], (int32_t) a[2], (int32_t) a[3],
            (int32_t) a[4], (int32_t) a[5], (int32_t) a[6], (int32_t) a[7],
            (int32_t) b[0], (int32_t) b[1], (int32_t) b[2], (int32_t) b[3],
            (int32_t) b[4], (int32_t) b[5], (int32_t) b[6], (int32_t) b[7]);
}

size_t lzjd_intersection_odd_even_network_simde512(
        const uint32_t *a, size_t na,
        const uint32_t *b, size_t nb) {
    const size_t width = 8;
    const simde__m512i adjacent = simde_mm512_setr_epi32(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15);
    size_t ia = 0, ib = 0, count = 0;
    while (ia + width <= na && ib + width <= nb) {
        simde__m512i merged = concatenate(a + ia, b + ib);
        merged = odd_even_stage(merged, simde_mm512_setr_epi32(
                8, 9, 10, 11, 12, 13, 14, 15,
                0, 1, 2, 3, 4, 5, 6, 7), UINT16_C(0x00ff));
        merged = odd_even_stage(merged, simde_mm512_setr_epi32(
                0, 1, 2, 3, 8, 9, 10, 11,
                4, 5, 6, 7, 12, 13, 14, 15), UINT16_C(0x00f0));
        merged = odd_even_stage(merged, simde_mm512_setr_epi32(
                0, 1, 4, 5, 2, 3, 8, 9,
                6, 7, 12, 13, 10, 11, 14, 15), UINT16_C(0x0ccc));
        merged = odd_even_stage(merged, simde_mm512_setr_epi32(
                0, 2, 1, 4, 3, 6, 5, 8,
                7, 10, 9, 12, 11, 14, 13, 15), UINT16_C(0x2aaa));
        simde__m512i next = simde_mm512_permutexvar_epi32(adjacent, merged);
        simde__mmask16 equal =
                simde_mm512_cmpeq_epi32_mask(merged, next) & UINT16_C(0x7fff);
        count += lzjd_popcount_u32((uint32_t) equal);
        uint32_t amax = a[ia + 7U], bmax = b[ib + 7U];
        ia += width * (size_t) lzjd_signed_less_equal(amax, bmax);
        ib += width * (size_t) lzjd_signed_less_equal(bmax, amax);
    }
    return count + lzjd_intersection_scalar(a + ia, na - ia, b + ib, nb - ib);
}
