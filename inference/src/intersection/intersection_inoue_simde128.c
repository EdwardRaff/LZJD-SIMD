#include "lzjd_intersection.h"

#include <simde/x86/ssse3.h>

size_t lzjd_intersection_inoue_hierarchical_simde128(
        const uint32_t *a, size_t na,
        const uint32_t *b, size_t nb) {
    const size_t width = 4;
    const simde__m128i a0 = simde_mm_setr_epi8(
            0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
    const simde__m128i b0 = simde_mm_setr_epi8(
            0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12);
    const simde__m128i ones = simde_mm_set1_epi8(1);
    const simde__m128i a1 = simde_mm_add_epi8(a0, ones);
    const simde__m128i b1 = simde_mm_add_epi8(b0, ones);
    size_t ia = 0, ib = 0, count = 0;
    while (ia + width <= na && ib + width <= nb) {
        simde__m128i av = simde_mm_loadu_si128((const simde__m128i *) (a + ia));
        simde__m128i bv = simde_mm_loadu_si128((const simde__m128i *) (b + ib));
        simde__m128i candidates = simde_mm_and_si128(
                simde_mm_cmpeq_epi8(simde_mm_shuffle_epi8(av, a0),
                        simde_mm_shuffle_epi8(bv, b0)),
                simde_mm_cmpeq_epi8(simde_mm_shuffle_epi8(av, a1),
                        simde_mm_shuffle_epi8(bv, b1)));
        uint8_t lanes[16];
        simde_mm_storeu_si128((simde__m128i *) lanes, candidates);
        for (size_t lane = 0; lane < 16; lane++) {
            if (lanes[lane] != 0U
                    && a[ia + lane / width] == b[ib + lane % width]) count++;
        }
        uint32_t amax = a[ia + 3U], bmax = b[ib + 3U];
        ia += width * (size_t) lzjd_signed_less_equal(amax, bmax);
        ib += width * (size_t) lzjd_signed_less_equal(bmax, amax);
    }
    return count + lzjd_intersection_scalar(a + ia, na - ia, b + ib, nb - ib);
}
