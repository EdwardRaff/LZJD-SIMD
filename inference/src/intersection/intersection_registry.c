#include "lzjd_intersection.h"

#include <string.h>

#ifndef LZJD_CONFIGURED_INTERSECTION
#define LZJD_CONFIGURED_INTERSECTION "native"
#endif

typedef struct {
    const char *name;
    lzjd_intersection_fn function;
} Kernel;

static const Kernel kernels[] = {
    {"scalar", lzjd_intersection_scalar},
    {"exact2_simde128", lzjd_intersection_exact2_simde128},
    {"exact4_simde128", lzjd_intersection_simde128},
    {"exact4_simde256", lzjd_intersection_exact4_simde256},
    {"exact8_simde256", lzjd_intersection_simde256},
    {"exact8_simde512", lzjd_intersection_simde512},
    {"inoue_simde128", lzjd_intersection_inoue_hierarchical_simde128},
    {"low16_simde128", lzjd_intersection_low16_filter_simde128},
    {"rebased_sat16_simde", lzjd_intersection_rebased_sat16_simde},
    {"odd_even_simde512", lzjd_intersection_odd_even_network_simde512},
    {"conflict_simde512", lzjd_intersection_conflict_simde512},
};

static const char *platform_native_name(void) {
#if defined(__AVX512F__)
    return "exact8_simde512";
#elif defined(__AVX2__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
    return "exact8_simde256";
#elif defined(__SSE2__)
    return "exact4_simde128";
#else
    return "scalar";
#endif
}

const char *lzjd_intersection_native_name(void) {
    return strcmp(LZJD_CONFIGURED_INTERSECTION, "native") == 0
            ? platform_native_name() : LZJD_CONFIGURED_INTERSECTION;
}

lzjd_intersection_fn lzjd_intersection_by_name(const char *name) {
    if (name == NULL || strcmp(name, "native") == 0)
        name = lzjd_intersection_native_name();
    if (strcmp(name, "simde128") == 0) name = "exact4_simde128";
    if (strcmp(name, "simde256") == 0) name = "exact8_simde256";
    if (strcmp(name, "simde512") == 0) name = "exact8_simde512";
    for (size_t index = 0; index < sizeof(kernels) / sizeof(kernels[0]); index++) {
        if (strcmp(name, kernels[index].name) == 0) return kernels[index].function;
    }
    return NULL;
}

lzjd_intersection_fn lzjd_intersection_native(void) {
    return lzjd_intersection_by_name(lzjd_intersection_native_name());
}
