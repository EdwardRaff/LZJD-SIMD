#include "lzjd_intersection.h"

#include <simde/x86/sse2.h>

size_t lzjd_intersection_simde128(
        const uint32_t *a, size_t na,
        const uint32_t *b, size_t nb) {
    const size_t width = 4;
    size_t ia = 0, ib = 0, count = 0;
    while (ia + width <= na && ib + width <= nb) {
        simde__m128i av = simde_mm_loadu_si128(
                (const simde__m128i *) (a + ia));
        simde__m128i matched = simde_mm_setzero_si128();
        for (size_t y = 0; y < width; y++) {
            matched = simde_mm_or_si128(matched,
                    simde_mm_cmpeq_epi32(av,
                            simde_mm_set1_epi32((int32_t) b[ib + y])));
        }
        uint32_t lanes[4];
        simde_mm_storeu_si128((simde__m128i *) lanes, matched);
        for (size_t lane = 0; lane < 4; lane++) count += lanes[lane] != 0U;
        uint32_t amax = a[ia + 3U], bmax = b[ib + 3U];
        ia += width * (size_t) lzjd_signed_less_equal(amax, bmax);
        ib += width * (size_t) lzjd_signed_less_equal(bmax, amax);
    }
    return count + lzjd_intersection_scalar(a + ia, na - ia, b + ib, nb - ib);
}
