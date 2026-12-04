#include "lzjd_intersection.h"

#include <simde/x86/avx2.h>

size_t lzjd_intersection_exact4_simde256(
        const uint32_t *a, size_t na,
        const uint32_t *b, size_t nb) {
    const size_t width = 4;
    size_t ia = 0, ib = 0, count = 0;
    while (ia + width <= na && ib + width <= nb) {
        simde__m256i av = simde_mm256_setr_epi32(
                (int32_t) a[ia], (int32_t) a[ia + 1U],
                (int32_t) a[ia + 2U], (int32_t) a[ia + 3U],
                (int32_t) a[ia], (int32_t) a[ia + 1U],
                (int32_t) a[ia + 2U], (int32_t) a[ia + 3U]);
        simde__m256i matched = simde_mm256_setzero_si256();
        for (size_t y = 0; y < width; y += 2) {
            simde__m256i needles = simde_mm256_setr_epi32(
                    (int32_t) b[ib + y], (int32_t) b[ib + y],
                    (int32_t) b[ib + y], (int32_t) b[ib + y],
                    (int32_t) b[ib + y + 1U], (int32_t) b[ib + y + 1U],
                    (int32_t) b[ib + y + 1U], (int32_t) b[ib + y + 1U]);
            matched = simde_mm256_or_si256(matched,
                    simde_mm256_cmpeq_epi32(av, needles));
        }
        uint32_t lanes[8];
        simde_mm256_storeu_si256((simde__m256i *) lanes, matched);
        for (size_t lane = 0; lane < 8; lane++) count += lanes[lane] != 0U;
        uint32_t amax = a[ia + 3U], bmax = b[ib + 3U];
        ia += width * (size_t) lzjd_signed_less_equal(amax, bmax);
        ib += width * (size_t) lzjd_signed_less_equal(bmax, amax);
    }
    return count + lzjd_intersection_scalar(a + ia, na - ia, b + ib, nb - ib);
}
