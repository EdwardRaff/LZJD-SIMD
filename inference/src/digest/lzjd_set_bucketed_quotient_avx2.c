/* Eight exact remainder lanes; use one AVX2 vector for eight uint32_t lanes. */
#define LZJD_QUOTIENT_USE_AVX2
#define LZJD_QUOTIENT_VARIANT_NAME "bucketed_quotient8_avx2"
#include "lzjd_set_bucketed_quotient.c"
