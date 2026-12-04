#ifndef LZJD_TRACE_MURMUR_H
#define LZJD_TRACE_MURMUR_H

#include <stdint.h>

typedef struct {
    uint32_t len;
    uint32_t h1;
    uint8_t data[4];
} LzjdTraceMurmur32;

static inline uint32_t lzjd_trace_rotl32(uint32_t value, unsigned amount) {
    return (value << amount) | (value >> (32U - amount));
}

static inline uint32_t lzjd_trace_fmix32(uint32_t value) {
    value ^= value >> 16;
    value *= UINT32_C(0x85ebca6b);
    value ^= value >> 13;
    value *= UINT32_C(0xc2b2ae35);
    value ^= value >> 16;
    return value;
}

static inline void lzjd_trace_murmur_reset(LzjdTraceMurmur32 *state) {
    state->len = 0;
    state->h1 = 0;
}

/* Bit-for-bit equivalent to com.edwardraff.jlzjd.MurmurHash3.pushByte. */
static inline uint32_t lzjd_trace_murmur_push_byte(
        LzjdTraceMurmur32 *state, uint8_t byte) {
    const uint32_t c1 = UINT32_C(0xcc9e2d51);
    const uint32_t c2 = UINT32_C(0x1b873593);
    state->data[state->len & 3U] = byte;
    state->len++;

    uint32_t output;
    if ((state->len & 3U) == 0U) {
        uint32_t k1 = (uint32_t) state->data[0]
                | ((uint32_t) state->data[1] << 8)
                | ((uint32_t) state->data[2] << 16)
                | ((uint32_t) state->data[3] << 24);
        k1 *= c1;
        k1 = lzjd_trace_rotl32(k1, 15);
        k1 *= c2;
        state->h1 ^= k1;
        state->h1 = lzjd_trace_rotl32(state->h1, 13);
        state->h1 = state->h1 * 5U + UINT32_C(0xe6546b64);
        output = lzjd_trace_fmix32(state->h1 ^ state->len);
    } else {
        uint32_t k1 = 0;
        switch (state->len & 3U) {
            case 3U:
                k1 ^= (uint32_t) state->data[2] << 16;
                /* fall through */
            case 2U:
                k1 ^= (uint32_t) state->data[1] << 8;
                /* fall through */
            case 1U:
                k1 ^= state->data[0];
                k1 *= c1;
                k1 = lzjd_trace_rotl32(k1, 15);
                k1 *= c2;
                break;
            default:
                break;
        }
        output = lzjd_trace_fmix32((state->h1 ^ k1) ^ state->len);
    }
    return output;
}

#endif
