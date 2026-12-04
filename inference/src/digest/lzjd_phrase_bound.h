#ifndef LZJD_PHRASE_BOUND_H
#define LZJD_PHRASE_BOUND_H

#include <stdint.h>

/*
 * Exact analytic upper bound on the number of phrases LZJD can emit from
 * byte_count bytes. Emitted phrases have distinct 32-bit hashes and therefore
 * distinct byte strings. At most 256^length strings have a given length. To
 * maximize phrase count for a fixed input length, consume every available
 * shorter string before using longer strings. Hash collisions can only lower
 * the attainable count, never raise this bound.
 */
static inline uint64_t lzjd_max_phrase_count(uint64_t byte_count) {
    const uint64_t hash_universe = UINT64_C(1) << 32;
    uint64_t remaining_bytes = byte_count;
    uint64_t remaining_hashes = hash_universe;
    uint64_t strings_at_length = 256U;
    uint64_t phrases = 0;

    for (uint64_t length = 1;
            remaining_bytes >= length && remaining_hashes != 0U;
            length++) {
        uint64_t available = strings_at_length < remaining_hashes
                ? strings_at_length : remaining_hashes;
        uint64_t affordable = remaining_bytes / length;
        uint64_t take = available < affordable ? available : affordable;
        phrases += take;
        remaining_bytes -= take * length;
        remaining_hashes -= take;
        if (take != available) {
            break;
        }

        if (strings_at_length > hash_universe / 256U) {
            strings_at_length = hash_universe;
        } else {
            strings_at_length *= 256U;
        }
    }
    return phrases;
}

#endif
