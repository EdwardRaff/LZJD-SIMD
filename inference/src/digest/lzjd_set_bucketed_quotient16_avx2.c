/* Sixteen exact remainder lanes per bucket, compared with AVX2 vectors. */
#define LZJD_QUOTIENT_USE_AVX2
#define LZJD_QUOTIENT_LANE_COUNT 16
#define LZJD_QUOTIENT_VARIANT_NAME "bucketed_quotient16_avx2"
#include "lzjd_set_bucketed_quotient.c"
