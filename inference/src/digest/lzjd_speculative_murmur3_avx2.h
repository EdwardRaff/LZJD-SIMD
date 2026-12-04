#ifndef LZJD_SPECULATIVE_MURMUR3_AVX2_H
#define LZJD_SPECULATIVE_MURMUR3_AVX2_H

#include <simde/x86/avx2.h>

enum {
    LZJD_SPECULATIVE_MURMUR3_LANES = 8,
    LZJD_SPECULATIVE_MURMUR3_BYTES = 24
};

static inline simde__m256i lzjd_speculative_fmix32(simde__m256i value) {
    value = simde_mm256_xor_si256(value, simde_mm256_srli_epi32(value, 16));
    value = simde_mm256_mullo_epi32(
            value, simde_mm256_set1_epi32((int32_t) UINT32_C(0x85ebca6b)));
    value = simde_mm256_xor_si256(value, simde_mm256_srli_epi32(value, 13));
    value = simde_mm256_mullo_epi32(
            value, simde_mm256_set1_epi32((int32_t) UINT32_C(0xc2b2ae35)));
    return simde_mm256_xor_si256(
            value, simde_mm256_srli_epi32(value, 16));
}

/* Hash eight independent three-byte Murmur3 messages in parallel. */
static inline void lzjd_speculative_hash8_murmur3(
        const uint8_t *input, uint32_t output[8]) {
#ifdef LZJD_SPECULATIVE_SCALAR_PACK
    uint32_t packed[8];
    for (unsigned lane = 0; lane < 8U; lane++) {
        const uint8_t *phrase = input + lane * 3U;
        packed[lane] = (uint32_t) phrase[0]
                | ((uint32_t) phrase[1] << 8)
                | ((uint32_t) phrase[2] << 16);
    }
    simde__m256i values = simde_mm256_loadu_si256(
            (const simde__m256i *) packed);
#else
    const simde__m128i low_shuffle = simde_mm_setr_epi8(
            0, 1, 2, -1,
            3, 4, 5, -1,
            6, 7, 8, -1,
            9, 10, 11, -1);
#ifdef LZJD_SPECULATIVE_SINGLE_YMM_LOAD
    /*
     * One 32-byte load followed by an explicit cross-lane realignment.
     * aligned_high contains input[12..27], so both halves use low_shuffle.
     */
    simde__m256i bytes = simde_mm256_loadu_si256(
            (const simde__m256i *) input);
    simde__m128i low_bytes = simde_mm256_castsi256_si128(bytes);
    simde__m128i upper_bytes = simde_mm256_extracti128_si256(bytes, 1);
    simde__m128i aligned_high = simde_mm_alignr_epi8(
            upper_bytes, low_bytes, 12);
    simde__m128i low_words = simde_mm_shuffle_epi8(
            low_bytes, low_shuffle);
    simde__m128i high_words = simde_mm_shuffle_epi8(
            aligned_high, low_shuffle);
#else
    const simde__m128i high_shuffle = simde_mm_setr_epi8(
            4, 5, 6, -1,
            7, 8, 9, -1,
            10, 11, 12, -1,
            13, 14, 15, -1);
    /* Two overlapping loads cover exactly input[0..23], without overread. */
    simde__m128i low_bytes = simde_mm_loadu_si128(
            (const simde__m128i *) input);
    simde__m128i high_bytes = simde_mm_loadu_si128(
            (const simde__m128i *) (input + 8));
    simde__m128i low_words = simde_mm_shuffle_epi8(
            low_bytes, low_shuffle);
    simde__m128i high_words = simde_mm_shuffle_epi8(
            high_bytes, high_shuffle);
#endif
    simde__m256i values = simde_mm256_castsi128_si256(low_words);
    values = simde_mm256_inserti128_si256(values, high_words, 1);
#endif

    values = simde_mm256_mullo_epi32(
            values, simde_mm256_set1_epi32((int32_t) UINT32_C(0xcc9e2d51)));
    values = simde_mm256_or_si256(
            simde_mm256_slli_epi32(values, 15),
            simde_mm256_srli_epi32(values, 17));
    values = simde_mm256_mullo_epi32(
            values, simde_mm256_set1_epi32((int32_t) UINT32_C(0x1b873593)));
    values = simde_mm256_xor_si256(values, simde_mm256_set1_epi32(3));
    values = lzjd_speculative_fmix32(values);
    simde_mm256_storeu_si256((simde__m256i *) output, values);
}

/*
 * Enter only at a phrase boundary after k=1 and k=2 are complete. Hash eight
 * adjacent three-byte phrases under the speculation that each will insert.
 * Set updates are still committed in byte order. At the first rejection,
 * retain that phrase's scalar Murmur state and leave every later byte
 * untouched for the ordinary exact loop.
 */
static inline size_t lzjd_speculative_murmur3_batch(LzjdSeenSet *set,
        LzjdMurmur32Stream *murmur, const uint8_t *input, size_t remaining,
        LzjdSignedMaxHeap *heap) {
    size_t required = LZJD_SPECULATIVE_MURMUR3_BYTES;
#if defined(LZJD_SPECULATIVE_SINGLE_YMM_LOAD)
    required = 32U;
#endif
    if (murmur->len != 0U || set->complete_prefix != 2U
            || remaining < required) {
        return 0;
    }

    uint32_t hashes[LZJD_SPECULATIVE_MURMUR3_LANES];
    lzjd_speculative_hash8_murmur3(input, hashes);
    set->speculative_batches++;

    for (unsigned lane = 0; lane < LZJD_SPECULATIVE_MURMUR3_LANES; lane++) {
        const uint8_t *phrase = input + lane * 3U;
        LZJD_VARIANT_SKIPPED_HASH(set);
        LZJD_VARIANT_SKIPPED_HASH(set);
        set->speculative_lanes++;
        int inserted = LZJD_VARIANT_CONSIDER_HASH(
                set, phrase[2], hashes[lane], 3U, phrase[0]);
        if (inserted) {
            set->speculative_accepts++;
            lzjd_heap_consider(heap, hashes[lane]);
            continue;
        }

        set->speculative_rejects++;
        murmur->len = 3U;
        murmur->h1 = 0U;
        murmur->data[0] = phrase[0];
        murmur->data[1] = phrase[1];
        murmur->data[2] = phrase[2];
        return (size_t) (lane + 1U) * 3U;
    }

    lzjd_murmur_reset(murmur);
    return LZJD_SPECULATIVE_MURMUR3_BYTES;
}

#define LZJD_VARIANT_TRY_BATCH(set, murmur, input, remaining, heap) \
    lzjd_speculative_murmur3_batch( \
            (set), (murmur), (input), (remaining), (heap))

#endif
