#include "lzjd_intersection.h"

#include <simde/x86/avx512.h>

size_t lzjd_intersection_simde512(
        const uint32_t *a, size_t na,
        const uint32_t *b, size_t nb) {
    const size_t width = 8;
    size_t ia = 0, ib = 0, count = 0;
    while (ia + width <= na && ib + width <= nb) {
        simde__m512i doubled = simde_mm512_setr_epi32(
                (int32_t) a[ia], (int32_t) a[ia + 1U],
                (int32_t) a[ia + 2U], (int32_t) a[ia + 3U],
                (int32_t) a[ia + 4U], (int32_t) a[ia + 5U],
                (int32_t) a[ia + 6U], (int32_t) a[ia + 7U],
                (int32_t) a[ia], (int32_t) a[ia + 1U],
                (int32_t) a[ia + 2U], (int32_t) a[ia + 3U],
                (int32_t) a[ia + 4U], (int32_t) a[ia + 5U],
                (int32_t) a[ia + 6U], (int32_t) a[ia + 7U]);
        simde__mmask16 matched = 0;
        for (size_t y = 0; y < width; y += 2) {
            simde__m512i needles = simde_mm512_setr_epi32(
                    (int32_t) b[ib + y], (int32_t) b[ib + y],
                    (int32_t) b[ib + y], (int32_t) b[ib + y],
                    (int32_t) b[ib + y], (int32_t) b[ib + y],
                    (int32_t) b[ib + y], (int32_t) b[ib + y],
                    (int32_t) b[ib + y + 1U], (int32_t) b[ib + y + 1U],
                    (int32_t) b[ib + y + 1U], (int32_t) b[ib + y + 1U],
                    (int32_t) b[ib + y + 1U], (int32_t) b[ib + y + 1U],
                    (int32_t) b[ib + y + 1U], (int32_t) b[ib + y + 1U]);
            matched |= simde_mm512_cmpeq_epi32_mask(doubled, needles);
        }
        count += lzjd_popcount_u32((uint32_t) matched);
        uint32_t amax = a[ia + 7U], bmax = b[ib + 7U];
        ia += width * (size_t) lzjd_signed_less_equal(amax, bmax);
        ib += width * (size_t) lzjd_signed_less_equal(bmax, amax);
    }
    return count + lzjd_intersection_scalar(a + ia, na - ia, b + ib, nb - ib);
}
