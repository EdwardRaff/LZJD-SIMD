/* Eight quotient lanes plus a 32-control-byte exact grouped overflow set. */
#define LZJD_QUOTIENT_USE_AVX2
#define LZJD_QUOTIENT_GROUP_OVERFLOW
#define LZJD_QUOTIENT_VARIANT_NAME "bucketed_quotient8_avx2_group_overflow"
#include "lzjd_set_bucketed_quotient.c"
