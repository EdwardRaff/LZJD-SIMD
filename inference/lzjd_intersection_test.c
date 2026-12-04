#include "lzjd_intersection.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t state = UINT64_C(0x6a09e667f3bcc909);

static uint32_t random_u32(void) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return (uint32_t) (state * UINT64_C(0x2545f4914f6cdd1d));
}

static int signed_compare(const void *left, const void *right) {
    int32_t a = (int32_t) *(const uint32_t *) left;
    int32_t b = (int32_t) *(const uint32_t *) right;
    return (a > b) - (a < b);
}

static size_t fill_unique(uint32_t *values, size_t count) {
    size_t used = 0;
    while (used < count) {
        uint32_t candidate = random_u32();
        int duplicate = 0;
        for (size_t i = 0; i < used; i++) {
            duplicate |= values[i] == candidate;
        }
        if (!duplicate) {
            values[used++] = candidate;
        }
    }
    qsort(values, used, sizeof(*values), signed_compare);
    return used;
}

static size_t brute_count(
        const uint32_t *a, size_t na, const uint32_t *b, size_t nb) {
    size_t count = 0;
    for (size_t i = 0; i < na; i++) {
        for (size_t j = 0; j < nb; j++) {
            count += a[i] == b[j];
        }
    }
    return count;
}

static int check_case(const uint32_t *a, size_t na,
                      const uint32_t *b, size_t nb, size_t case_id) {
    const struct {
        const char *name;
        lzjd_intersection_fn function;
    } algorithms[] = {
        {"scalar", lzjd_intersection_scalar},
        {"simde128_exact2", lzjd_intersection_exact2_simde128},
        {"simde128_exact4", lzjd_intersection_simde128},
        {"simde256_exact4", lzjd_intersection_exact4_simde256},
        {"simde256_exact8", lzjd_intersection_simde256},
        {"simde512_exact8", lzjd_intersection_simde512},
        {"inoue_hierarchical_simde128",
         lzjd_intersection_inoue_hierarchical_simde128},
        {"low16_filter_simde128", lzjd_intersection_low16_filter_simde128},
        {"rebased_sat16_simde", lzjd_intersection_rebased_sat16_simde},
        {"odd_even_network_simde512",
         lzjd_intersection_odd_even_network_simde512},
        {"conflict_simde512", lzjd_intersection_conflict_simde512},
    };
    size_t expected = brute_count(a, na, b, nb);
    for (size_t i = 0; i < sizeof(algorithms) / sizeof(algorithms[0]); i++) {
        size_t actual = algorithms[i].function(a, na, b, nb);
        if (actual != expected) {
            fprintf(stderr,
                    "case %zu: %s returned %zu; expected %zu (na=%zu nb=%zu)\n",
                    case_id, algorithms[i].name, actual, expected, na, nb);
            return 0;
        }
    }
    return 1;
}

int main(void) {
    uint32_t a[1024];
    uint32_t b[1024];
    size_t case_id = 0;

    const uint32_t crossing_a[] = {
        UINT32_C(0x80000000), UINT32_C(0x80000007), UINT32_C(0xffffffff),
        UINT32_C(0), UINT32_C(2), UINT32_C(0x7fffffff)
    };
    const uint32_t crossing_b[] = {
        UINT32_C(0x80000000), UINT32_C(0xfffffffe), UINT32_C(0xffffffff),
        UINT32_C(1), UINT32_C(2), UINT32_C(0x7fffffff)
    };
    if (!check_case(crossing_a, 6, crossing_b, 6, case_id++)) {
        return EXIT_FAILURE;
    }
    if (!check_case(a, 0, b, 0, case_id++)) {
        return EXIT_FAILURE;
    }

    for (size_t trial = 0; trial < 500; trial++) {
        size_t na = random_u32() % 128U;
        size_t nb = random_u32() % 128U;
        fill_unique(a, na);
        fill_unique(b, nb);
        if (trial % 5U == 0U) {
            size_t shared = na < nb ? na : nb;
            shared /= 2U;
            for (size_t i = 0; i < shared; i++) {
                b[i] = a[i];
            }
            qsort(b, nb, sizeof(*b), signed_compare);
            /* Refill the vanishingly rare duplicate introduced in B. */
            for (size_t i = 1; i < nb; i++) {
                if (b[i - 1U] == b[i]) {
                    do {
                        b[i] = random_u32();
                        qsort(b, nb, sizeof(*b), signed_compare);
                    } while (!lzjd_is_strictly_signed_sorted(b, nb));
                    break;
                }
            }
        }
        if (!lzjd_is_strictly_signed_sorted(a, na)
                || !lzjd_is_strictly_signed_sorted(b, nb)
                || !check_case(a, na, b, nb, case_id++)) {
            return EXIT_FAILURE;
        }
    }

    fill_unique(a, 1024);
    fill_unique(b, 1024);
    for (size_t i = 0; i < 512; i++) {
        b[i] = a[i];
    }
    qsort(b, 1024, sizeof(*b), signed_compare);
    if (!lzjd_is_strictly_signed_sorted(b, 1024)
            || !check_case(a, 1024, b, 1024, case_id++)) {
        return EXIT_FAILURE;
    }

    printf("PASS: %zu signed-order intersection cases\n", case_id);
    return EXIT_SUCCESS;
}
