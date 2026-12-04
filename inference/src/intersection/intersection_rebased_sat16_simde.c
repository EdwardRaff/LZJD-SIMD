#include "lzjd_intersection.h"

#include <simde/x86/sse2.h>

static int has_rebased_candidate(const uint16_t a[8], const uint16_t b[8]) {
    simde__m128i av = simde_mm_loadu_si128((const simde__m128i *) a);
    simde__m128i matched = simde_mm_setzero_si128();
    for (size_t y = 0; y < 8; y++) {
        matched = simde_mm_or_si128(matched,
                simde_mm_cmpeq_epi16(av,
                        simde_mm_set1_epi16((int16_t) b[y])));
    }
    uint16_t lanes[8];
    simde_mm_storeu_si128((simde__m128i *) lanes, matched);
    for (size_t lane = 0; lane < 8; lane++) if (lanes[lane] != 0U) return 1;
    return 0;
}

size_t lzjd_intersection_rebased_sat16_simde(
        const uint32_t *a, size_t na,
        const uint32_t *b, size_t nb) {
    const size_t width = 8;
    size_t ia = 0, ib = 0, count = 0;
    while (ia + width <= na && ib + width <= nb) {
        uint32_t abase = a[ia] ^ UINT32_C(0x80000000);
        uint32_t bbase = b[ib] ^ UINT32_C(0x80000000);
        uint32_t base = abase < bbase ? abase : bbase;
        uint16_t apacked[8], bpacked[8];
        for (size_t lane = 0; lane < width; lane++) {
            uint32_t adiff = (a[ia + lane] ^ UINT32_C(0x80000000)) - base;
            uint32_t bdiff = (b[ib + lane] ^ UINT32_C(0x80000000)) - base;
            apacked[lane] = (uint16_t) (adiff > 65535U ? 65535U : adiff);
            bpacked[lane] = (uint16_t) (bdiff > 65535U ? 65535U : bdiff);
        }
        if (has_rebased_candidate(apacked, bpacked)) {
            for (size_t x = 0; x < width; x++) {
                for (size_t y = 0; y < width; y++)
                    count += a[ia + x] == b[ib + y];
            }
        }
        uint32_t amax = a[ia + 7U], bmax = b[ib + 7U];
        ia += width * (size_t) lzjd_signed_less_equal(amax, bmax);
        ib += width * (size_t) lzjd_signed_less_equal(bmax, amax);
    }
    return count + lzjd_intersection_scalar(a + ia, na - ia, b + ib, nb - ib);
}
