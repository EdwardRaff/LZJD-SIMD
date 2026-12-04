#include "lzjd_intersection.h"

size_t lzjd_intersection_scalar(
        const uint32_t *a, size_t na,
        const uint32_t *b, size_t nb) {
    size_t ia = 0, ib = 0, count = 0;
    while (ia < na && ib < nb) {
        if (lzjd_signed_less(a[ia], b[ib])) ia++;
        else if (lzjd_signed_less(b[ib], a[ia])) ib++;
        else {
            count++;
            ia++;
            ib++;
        }
    }
    return count;
}
