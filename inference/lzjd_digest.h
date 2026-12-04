#ifndef LZJD_DIGEST_H
#define LZJD_DIGEST_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

const char *lzjd_digest_variant_name(void);

int lzjd_digest_paths_to_file(
        const char *const *paths, size_t path_count,
        unsigned workers, const char *digest_path);

int lzjd_digest_benchmark(
        unsigned workers, const char *manifest_path,
        const char *digest_path, const char *timing_path);

#ifdef __cplusplus
}
#endif

#endif
