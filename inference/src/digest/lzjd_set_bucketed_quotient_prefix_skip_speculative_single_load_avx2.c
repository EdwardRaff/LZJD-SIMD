#define LZJD_QUOTIENT_SOURCE "lzjd_set_bucketed_quotient_avx2.c"
#define LZJD_PREFIX_SKIP_VARIANT_NAME \
    "bucketed_quotient8_prefix_skip12_speculative_murmur3_single_load_avx2"
#define LZJD_SPECULATIVE_SINGLE_YMM_LOAD
#define LZJD_VARIANT_BATCH_HEADER "lzjd_speculative_murmur3_avx2.h"
#include "lzjd_set_bucketed_quotient_prefix_skip.c"
