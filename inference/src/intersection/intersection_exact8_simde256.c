#include "lzjd_intersection.h"

#include <simde/x86/avx2.h>

size_t lzjd_intersection_simde256(
        const uint32_t *a, size_t na,
        const uint32_t *b, size_t nb) {
    const size_t width = 8;
    size_t ia = 0, ib = 0, count = 0;
    while (ia + width <= na && ib + width <= nb) {
        simde__m256i av = simde_mm256_loadu_si256(
                (const simde__m256i *) (a + ia));
        simde__m256i matched = simde_mm256_setzero_si256();
        for (size_t y = 0; y < width; y++) {
            matched = simde_mm256_or_si256(matched,
                    simde_mm256_cmpeq_epi32(av,
                            simde_mm256_set1_epi32((int32_t) b[ib + y])));
        }
        uint32_t lanes[8];
        simde_mm256_storeu_si256((simde__m256i *) lanes, matched);
        for (size_t lane = 0; lane < 8; lane++) count += lanes[lane] != 0U;
        uint32_t amax = a[ia + 7U], bmax = b[ib + 7U];
        ia += width * (size_t) lzjd_signed_less_equal(amax, bmax);
        ib += width * (size_t) lzjd_signed_less_equal(bmax, amax);
    }
    return count + lzjd_intersection_scalar(a + ia, na - ia, b + ib, nb - ib);
}
