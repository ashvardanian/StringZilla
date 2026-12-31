/**
 *  @file include/stringzilla/hash/icelake.h
 *  @author Ash Vardanian
 *  @date December 1, 2024
 *  @brief Ice Lake (AVX-512 + VAES) backend for string hashing and checksums.
 *
 *  @sa c/stringzilla/hash.h
 */
#ifndef STRINGZILLA_HASH_ICELAKE_H_
#define STRINGZILLA_HASH_ICELAKE_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_ICELAKE_

#include "stringzilla/hash/serial.h"   // `sz_hash_state_aligned_t`
#include "stringzilla/hash/westmere.h" // `sz_hash_state_short_update_aligned_westmere_`
#include "stringzilla/hash/skylake.h"  // `sz_hash_state_init_skylake_`
#include "stringzilla/hash/goldmont.h" // `sz_sha256_state_update_goldmont_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__) && STRINGZILLA_HAS_CLANG_EVEX512_
#pragma clang attribute push(                                                                                   \
    __attribute__((                                                                                             \
        target("avx,avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vnni,bmi,bmi2,aes,vaes,sha,evex512"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                                      \
    __attribute__((target("avx,avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vnni,bmi,bmi2,aes,vaes,sha"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512vbmi", "avx512vnni", "bmi", "bmi2", \
                   "aes", "vaes", "sha")
#endif

STRINGZILLA_INLINE sz_u64_t sz_bytesum_icelake_(sz_cptr_t text, sz_size_t length) {
    // The naive implementation of this function is very simple.
    // It assumes the CPU is great at handling unaligned "loads".
    //
    // A typical AWS Sapphire Rapids instance can have 48 KB x 2 blocks of L1 data cache per core,
    // 2 MB x 2 blocks of L2 cache per core, and one shared 60 MB buffer of L3 cache.
    // With two strings, we may consider the overall workload huge, if each exceeds 1 MB in length.
    // It also keeps the saturating 32-bit `VPDPBUSDS` lanes far from their overflow, near 134 MB.
    int const is_huge = length >= 1ull * 1024ull * 1024ull;
    sz_u512_vec_t text_vec, sums_vec;

    // When the buffer is small, there isn't much to innovate.
    // Separately handling even smaller payloads doesn't increase performance even on synthetic benchmarks.
    if (length <= 16) {
        __mmask16 mask_m16 = sz_u16_mask_until_(length);
        text_vec.xmms[0] = _mm_maskz_loadu_epi8(mask_m16, text);
        sums_vec.xmms[0] = _mm_sad_epu8(text_vec.xmms[0], _mm_setzero_si128());
        sz_u64_t low = (sz_u64_t)_mm_cvtsi128_si64(sums_vec.xmms[0]);
        sz_u64_t high = (sz_u64_t)_mm_extract_epi64(sums_vec.xmms[0], 1);
        return low + high;
    }
    else if (length <= 32) {
        __mmask32 mask_m32 = sz_u32_mask_until_(length);
        text_vec.ymms[0] = _mm256_maskz_loadu_epi8(mask_m32, text);
        sums_vec.ymms[0] = _mm256_sad_epu8(text_vec.ymms[0], _mm256_setzero_si256());
        // Accumulating 256 bits is harder, as we need to extract the 128-bit sums first.
        __m128i low_u64x2 = _mm256_castsi256_si128(sums_vec.ymms[0]);
        __m128i high_u64x2 = _mm256_extracti128_si256(sums_vec.ymms[0], 1);
        __m128i sums_u64x2 = _mm_add_epi64(low_u64x2, high_u64x2);
        sz_u64_t low = (sz_u64_t)_mm_cvtsi128_si64(sums_u64x2);
        sz_u64_t high = (sz_u64_t)_mm_extract_epi64(sums_u64x2, 1);
        return low + high;
    }
    else if (length <= 64) {
        __mmask64 mask_m64 = sz_u64_mask_until_(length);
        text_vec.zmm = _mm512_maskz_loadu_epi8(mask_m64, text);
        sums_vec.zmm = _mm512_sad_epu8(text_vec.zmm, _mm512_setzero_si512());
        return _mm512_reduce_add_epi64(sums_vec.zmm);
    }
    // For large buffers, fitting into L1 cache sizes, there are other tricks we can use.
    //
    // 1. Moving in both directions to maximize the throughput, when fetching from multiple
    //    memory pages. Also helps with cache set-associativity issues, as we won't always
    //    be fetching the same buckets in the lookup table.
    // 2. Port-level parallelism, can be used to hide the latency of expensive SIMD instructions.
    //    - `VPSADBW (ZMM, ZMM, ZMM)` combination with `VPADDQ (ZMM, ZMM, ZMM)`:
    //        - On Ice Lake, the `VPSADBW` is 3 cycles on port 5; the `VPADDQ` is 1 cycle on ports 0/5.
    //        - On Zen 4, the `VPSADBW` is 3 cycles on ports 0/1; the `VPADDQ` is 1 cycle on ports 0/1/2/3.
    //    - `VPDPBUSDS (ZMM, ZMM, ZMM)`:
    //        - On Ice Lake, the `VPDPBUSDS` is 5 cycles on port 0.
    //        - On Zen 4, the `VPDPBUSDS` is 4 cycles on ports 0/1.
    //
    // Bidirectional traversal generally adds about 10% to such algorithms.
    // Port level parallelism can yield more, but remember that one of the instructions accumulates
    // with 32-bit integers and the other one will be using 64-bit integers.
    else if (!is_huge) {
        sz_size_t head_length = (64 - ((sz_size_t)text % 64)) % 64; // 63 or less.
        sz_size_t tail_length = (sz_size_t)(text + length) % 64;    // 63 or less.
        sz_size_t body_length = length - head_length - tail_length; // Multiple of 64.
        sz_assert_(body_length % 64 == 0 && head_length < 64 && tail_length < 64);
        __mmask64 head_mask_m64 = sz_u64_mask_until_(head_length);
        __mmask64 tail_mask_m64 = sz_u64_mask_until_(tail_length);

        sz_u512_vec_t zeros_vec, ones_vec;
        zeros_vec.zmm = _mm512_setzero_si512();
        ones_vec.zmm = _mm512_set1_epi8(1);

        // Take care of the unaligned head and tail!
        sz_u512_vec_t text_reversed_vec, sums_reversed_vec;
        text_vec.zmm = _mm512_maskz_loadu_epi8(head_mask_m64, text);
        sums_vec.zmm = _mm512_sad_epu8(text_vec.zmm, zeros_vec.zmm);
        text_reversed_vec.zmm = _mm512_maskz_loadu_epi8(tail_mask_m64, text + head_length + body_length);
        sums_reversed_vec.zmm = _mm512_dpbusds_epi32(zeros_vec.zmm, text_reversed_vec.zmm, ones_vec.zmm);

        // Now in the main loop, we can use aligned loads, performing the operation in both directions.
        for (text += head_length; body_length >= 128; text += 64, body_length -= 128) {
            text_reversed_vec.zmm = _mm512_load_si512((__m512i *)(text + body_length - 64));
            sums_reversed_vec.zmm = _mm512_dpbusds_epi32(sums_reversed_vec.zmm, text_reversed_vec.zmm, ones_vec.zmm);
            text_vec.zmm = _mm512_load_si512((__m512i *)(text));
            sums_vec.zmm = _mm512_add_epi64(sums_vec.zmm, _mm512_sad_epu8(text_vec.zmm, zeros_vec.zmm));
        }
        // There may be an aligned chunk of 64 bytes left.
        if (body_length >= 64) {
            sz_assert_(body_length == 64);
            text_vec.zmm = _mm512_load_si512((__m512i *)(text));
            sums_vec.zmm = _mm512_add_epi64(sums_vec.zmm, _mm512_sad_epu8(text_vec.zmm, zeros_vec.zmm));
        }

        return _mm512_reduce_add_epi64(sums_vec.zmm) + _mm512_reduce_add_epi32(sums_reversed_vec.zmm);
    }
    // For gigantic buffers, exceeding typical L1 cache sizes, there are other tricks we can use.
    //
    // 1. Using non-temporal loads to avoid polluting the cache.
    // 2. Prefetching the next cache line, to avoid stalling the CPU. This generally useless
    //    for predictable patterns, so disregard this advice.
    //
    // Bidirectional traversal generally adds about 10% to such algorithms.
    else {
        sz_u512_vec_t text_reversed_vec, sums_reversed_vec;
        sz_size_t head_length = (64 - ((sz_size_t)text % 64)) % 64;
        sz_size_t tail_length = (sz_size_t)(text + length) % 64;
        sz_size_t body_length = length - head_length - tail_length;
        __mmask64 head_mask_m64 = sz_u64_mask_until_(head_length);
        __mmask64 tail_mask_m64 = sz_u64_mask_until_(tail_length);

        text_vec.zmm = _mm512_maskz_loadu_epi8(head_mask_m64, text);
        sums_vec.zmm = _mm512_sad_epu8(text_vec.zmm, _mm512_setzero_si512());
        text_reversed_vec.zmm = _mm512_maskz_loadu_epi8(tail_mask_m64, text + head_length + body_length);
        sums_reversed_vec.zmm = _mm512_sad_epu8(text_reversed_vec.zmm, _mm512_setzero_si512());

        // Now in the main loop, we can use non-temporal loads, performing the operation in both directions.
        for (text += head_length; body_length >= 128; text += 64, body_length -= 128) {
            text_vec.zmm = _mm512_stream_load_si512((__m512i *)(text));
            sums_vec.zmm = _mm512_add_epi64(sums_vec.zmm, _mm512_sad_epu8(text_vec.zmm, _mm512_setzero_si512()));
            text_reversed_vec.zmm = _mm512_stream_load_si512((__m512i *)(text + body_length - 64));
            sums_reversed_vec.zmm = _mm512_add_epi64(sums_reversed_vec.zmm,
                                                     _mm512_sad_epu8(text_reversed_vec.zmm, _mm512_setzero_si512()));
        }
        if (body_length >= 64) {
            text_vec.zmm = _mm512_stream_load_si512((__m512i *)(text));
            sums_vec.zmm = _mm512_add_epi64(sums_vec.zmm, _mm512_sad_epu8(text_vec.zmm, _mm512_setzero_si512()));
        }

        return _mm512_reduce_add_epi64(_mm512_add_epi64(sums_vec.zmm, sums_reversed_vec.zmm));
    }
}

#if STRINGZILLA_TARGET_ICELAKE

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_bytesum_icelake(sz_cptr_t text, sz_size_t length, sz_u64_t *checksum,
                                               sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *checksum = sz_bytesum_icelake_(text, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

STRINGZILLA_INLINE STRINGZILLA_NO_STACK_PROTECTOR_ sz_u64_t sz_hash_icelake_(sz_cptr_t start, sz_size_t length,
                                                                             sz_u64_t seed) {

    // For short strings the "masked loads" are identical to Skylake-X and
    // the "logic" is identical to Haswell.
    if (length <= 16) {
        // Initialize the AES block with a given seed
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_aligned_westmere_(&state, seed);

        // Load the data and update the state
        sz_u128_vec_t data_vec;
        data_vec.xmm = _mm_maskz_loadu_epi8(sz_u16_mask_until_(length), start);

        // Shuffle with the same mask
        __m128i const order_u8x16 = _mm_load_si128((__m128i const *)sz_hash_shuffle_u8x16x4_());
        sz_hash_state_short_update_aligned_westmere_(&state, data_vec.xmm, order_u8x16);
        return sz_hash_state_short_finalize_aligned_westmere_(&state, length);
    }
    else if (length <= 32) {
        // Initialize the AES block with a given seed
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_aligned_westmere_(&state, seed);

        // Load the data and update the state
        sz_u128_vec_t data0_vec, data1_vec;
        data0_vec.xmm = _mm_lddqu_si128((__m128i const *)(start));
        data1_vec.xmm = _mm_maskz_loadu_epi8(sz_u16_mask_until_(length - 16), start + 16);

        // Shuffle with the same mask
        __m128i const order_u8x16 = _mm_load_si128((__m128i const *)sz_hash_shuffle_u8x16x4_());
        sz_hash_state_short_update_aligned_westmere_(&state, data0_vec.xmm, order_u8x16);
        sz_hash_state_short_update_aligned_westmere_(&state, data1_vec.xmm, order_u8x16);
        return sz_hash_state_short_finalize_aligned_westmere_(&state, length);
    }
    else if (length <= 48) {
        // Initialize the AES block with a given seed
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_aligned_westmere_(&state, seed);

        // Load the data and update the state
        sz_u128_vec_t data0_vec, data1_vec, data2_vec;
        data0_vec.xmm = _mm_lddqu_si128((__m128i const *)(start));
        data1_vec.xmm = _mm_lddqu_si128((__m128i const *)(start + 16));
        data2_vec.xmm = _mm_maskz_loadu_epi8(sz_u16_mask_until_(length - 32), start + 32);

        // Shuffle with the same mask
        __m128i const order_u8x16 = _mm_load_si128((__m128i const *)sz_hash_shuffle_u8x16x4_());
        sz_hash_state_short_update_aligned_westmere_(&state, data0_vec.xmm, order_u8x16);
        sz_hash_state_short_update_aligned_westmere_(&state, data1_vec.xmm, order_u8x16);
        sz_hash_state_short_update_aligned_westmere_(&state, data2_vec.xmm, order_u8x16);
        return sz_hash_state_short_finalize_aligned_westmere_(&state, length);
    }
    else if (length <= 64) {
        // Initialize the AES block with a given seed
        sz_align_(16) sz_hash_state_aligned_for_short_t state;
        sz_hash_state_short_init_aligned_westmere_(&state, seed);

        // Load the data and update the state
        sz_u128_vec_t data0_vec, data1_vec, data2_vec, data3_vec;
        data0_vec.xmm = _mm_lddqu_si128((__m128i const *)(start));
        data1_vec.xmm = _mm_lddqu_si128((__m128i const *)(start + 16));
        data2_vec.xmm = _mm_lddqu_si128((__m128i const *)(start + 32));
        data3_vec.xmm = _mm_maskz_loadu_epi8(sz_u16_mask_until_(length - 48), start + 48);

        // Shuffle with the same mask
        __m128i const order_u8x16 = _mm_load_si128((__m128i const *)sz_hash_shuffle_u8x16x4_());
        sz_hash_state_short_update_aligned_westmere_(&state, data0_vec.xmm, order_u8x16);
        sz_hash_state_short_update_aligned_westmere_(&state, data1_vec.xmm, order_u8x16);
        sz_hash_state_short_update_aligned_westmere_(&state, data2_vec.xmm, order_u8x16);
        sz_hash_state_short_update_aligned_westmere_(&state, data3_vec.xmm, order_u8x16);
        return sz_hash_state_short_finalize_aligned_westmere_(&state, length);
    }
    // This is where the logic differs from Skylake-X and other pre-Ice Lake CPUs:
    else {
        sz_align_(64) sz_hash_state_aligned_t state;
        sz_hash_state_init_skylake_((sz_hash_state_t *)&state, seed);

        // Absorb every full 64-byte block except the last; the final block (a full 64 or a partial
        // tail) stays buffered in `ins` for `sz_hash_state_finalize_westmere_` to fold - the same
        // deferral the streaming path uses.
        __m512i const order_u8x64 = _mm512_load_si512((__m512i const *)sz_hash_shuffle_u8x16x4_());
        for (; state.ins_length + 64 < length; state.ins_length += 64) {
            state.ins.zmm = _mm512_loadu_epi8(start + state.ins_length);
            state.aes.zmm = _mm512_aesenc_epi128(state.aes.zmm, state.ins.zmm);
            state.sum.zmm = _mm512_add_epi64(_mm512_shuffle_epi8(state.sum.zmm, order_u8x64), state.ins.zmm);
        }
        // Stage the final [ins_length, length) bytes (1..64) into a zero-padded buffer; finalize folds them.
        state.ins.zmm = _mm512_maskz_loadu_epi8(sz_u64_mask_until_(length - state.ins_length),
                                                start + state.ins_length);
        state.ins_length = length;
        return sz_hash_state_finalize_westmere_(&state);
    }
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API STRINGZILLA_NO_STACK_PROTECTOR_ sz_status_t sz_hash_icelake(sz_cptr_t start, sz_size_t length,
                                                                            sz_u64_t seed, sz_u64_t *hash,
                                                                            sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *hash = sz_hash_icelake_(start, length, seed);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_init_icelake(sz_hash_state_t *state, sz_u64_t seed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_hash_state_init_skylake_(state, seed);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

/** Loads the packed public state into the aligned twin (one @c _mm512_loadu_si512
 *  per 64-byte field). */
STRINGZILLA_INLINE sz_hash_state_aligned_t sz_hash_state_load_icelake_(sz_hash_state_t const *packed) {
    sz_hash_state_aligned_t state;
    state.aes.zmm = _mm512_loadu_si512((__m512i const *)packed->aes);
    state.sum.zmm = _mm512_loadu_si512((__m512i const *)packed->sum);
    state.ins.zmm = _mm512_loadu_si512((__m512i const *)packed->ins);
    state.key.xmm = _mm_lddqu_si128((__m128i const *)packed->key);
    state.ins_length = packed->ins_length;
    return state;
}

/** Stores the aligned twin back into the packed public state (one
 *  @c _mm512_storeu_si512 per field). */
STRINGZILLA_INLINE void sz_hash_state_store_icelake_(sz_hash_state_t *packed, sz_hash_state_aligned_t const *state) {
    _mm512_storeu_si512((__m512i *)packed->aes, state->aes.zmm);
    _mm512_storeu_si512((__m512i *)packed->sum, state->sum.zmm);
    _mm512_storeu_si512((__m512i *)packed->ins, state->ins.zmm);
    _mm_storeu_si128((__m128i *)packed->key, state->key.xmm);
    packed->ins_length = state->ins_length;
}

/** Absorbs the buffered 64-byte block into the aligned state with a single VAES @c VAESENC
 *  over four lanes. */
STRINGZILLA_INLINE void sz_hash_state_absorb_icelake_(sz_hash_state_aligned_t *state) {
    __m512i const order_u8x64 = _mm512_load_si512((__m512i const *)sz_hash_shuffle_u8x16x4_());
    state->aes.zmm = _mm512_aesenc_epi128(state->aes.zmm, state->ins.zmm);
    state->sum.zmm = _mm512_add_epi64(_mm512_shuffle_epi8(state->sum.zmm, order_u8x64), state->ins.zmm);
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_hash_state_update_icelake(sz_hash_state_t *state_ptr, sz_cptr_t text, sz_size_t length,
                                                         sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);

    // Load the packed public state (any alignment) into an aligned twin once, buffer/absorb on it, then store back.
    // `ins` is exactly one 64-byte block (one ZMM), so buffering is just: track how many bytes it holds, absorb
    // it only once it becomes interior (more bytes arrive - the deferral `digest` needs to choose minimal/full by
    // total length), and append incoming bytes. The deferred trailing block reads back as
    // `ins_length % 64 == 0 && ins_length != 0`; treat that as `buffered == 64`. Re-zeroing `ins` after each absorb
    // keeps the high lanes zero-padded for `finalize` to fold.
    sz_hash_state_aligned_t state = sz_hash_state_load_icelake_(state_ptr);
    sz_size_t buffered = state.ins_length % 64;
    if (buffered == 0 && state.ins_length) buffered = 64;
    //  Per-lane identity {0, 1, ..., 63} used to slide incoming bytes to the buffer offset entirely in-register.
    sz_align_(64) static sz_u8_t const lane_iota[64] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                                        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                                        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                                        48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    __m512i const lane_iota_u8x64 = _mm512_load_si512((__m512i const *)lane_iota);
    while (length) {
        if (buffered == 64) { // the deferred block is now interior - absorb it and re-zero the buffer
            sz_hash_state_absorb_icelake_(&state);
            state.ins.zmm = _mm512_setzero_si512();
            buffered = 0;
        }
        sz_size_t const to_copy = sz_min_of_two(length, (sz_size_t)64 - buffered);
        //  Merge `to_copy` incoming bytes into `ins` at lane offset `buffered` without a stack
        //  round-trip: poking individual bytes into the just-written `ins` ZMM stalls on
        //  store-forwarding (~12 cy) every cross-call merge - the dominant cost for short streamed
        //  tokens. `vpermb` slides the masked-loaded bytes to the offset and `vpblendmb` drops them
        //  into place; bit-identical digest to the per-byte copy.
        __mmask64 const copy_mask_m64 = _cvtu64_mask64(sz_u64_mask_until_(to_copy));
        __m512i const incoming_u8x64 = _mm512_maskz_loadu_epi8(copy_mask_m64, text);
        __m512i const slide_u8x64 = _mm512_sub_epi8(lane_iota_u8x64, _mm512_set1_epi8((char)buffered));
        __m512i const shifted_u8x64 = _mm512_permutexvar_epi8(slide_u8x64, incoming_u8x64);
        state.ins.zmm = _mm512_mask_blend_epi8(_cvtu64_mask64(sz_u64_mask_until_(to_copy) << buffered), state.ins.zmm,
                                               shifted_u8x64);
        buffered += to_copy, text += to_copy, length -= to_copy, state.ins_length += to_copy;
    }
    sz_hash_state_store_icelake_(state_ptr, &state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_state_digest_icelake(sz_hash_state_t const *state, sz_u64_t *hash,
                                                         sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // ? We don't know a better way to fold the state on Ice Lake, than to use the Haswell implementation.
    *hash = sz_hash_state_digest_westmere_(state);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_fill_random_icelake(sz_ptr_t target, sz_size_t length, sz_u64_t nonce,
                                                   sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    if (length <= 16) {
        __m128i input_u8x16 = _mm_set1_epi64x(nonce);
        __m128i pi_u8x16 = _mm_load_si128((__m128i const *)sz_hash_pi_constants_());
        __m128i key_u8x16 = _mm_xor_si128(_mm_set1_epi64x(nonce), pi_u8x16);
        __m128i generated_u8x16 = _mm_aesenc_si128(input_u8x16, key_u8x16);
        __mmask16 store_mask_m16 = sz_u16_mask_until_(length);
        _mm_mask_storeu_epi8((void *)target, store_mask_m16, generated_u8x16);
    }
    // Assuming the YMM register contains two 128-bit blocks, the input to the generator
    // will be more complex, containing the sum of the nonce and the block number.
    else if (length <= 32) {
        __m256i input_u8x32 = _mm256_set_epi64x(nonce + 1, nonce + 1, nonce, nonce);
        __m256i pi_u8x32 = _mm256_load_si256((__m256i const *)sz_hash_pi_constants_());
        __m256i key_u8x32 = _mm256_xor_si256(_mm256_set1_epi64x(nonce), pi_u8x32);
        __m256i generated_u8x32 = _mm256_aesenc_epi128(input_u8x32, key_u8x32);
        __mmask32 store_mask_m32 = sz_u32_mask_until_(length);
        _mm256_mask_storeu_epi8((void *)target, store_mask_m32, generated_u8x32);
    }
    // The last special case we handle outside of the primary loop is for buffers up to 64 bytes long.
    else if (length <= 64) {
        __m512i input_u8x64 = _mm512_set_epi64(         //
            nonce + 3, nonce + 3, nonce + 2, nonce + 2, //
            nonce + 1, nonce + 1, nonce, nonce);
        __m512i pi_u8x64 = _mm512_load_si512((__m512i const *)sz_hash_pi_constants_());
        __m512i key_u8x64 = _mm512_xor_si512(_mm512_set1_epi64(nonce), pi_u8x64);
        __m512i generated_u8x64 = _mm512_aesenc_epi128(input_u8x64, key_u8x64);
        __mmask64 store_mask_m64 = sz_u64_mask_until_(length);
        _mm512_mask_storeu_epi8((void *)target, store_mask_m64, generated_u8x64);
    }
    // The final part of the function is the primary loop, which processes the buffer in 64-byte chunks.
    else {
        __m512i const increment_u64x8 = _mm512_set1_epi64(4);
        __m512i input_u8x64 = _mm512_set_epi64(         //
            nonce + 3, nonce + 3, nonce + 2, nonce + 2, //
            nonce + 1, nonce + 1, nonce, nonce);
        __m512i const pi_u8x64 = _mm512_load_si512((__m512i const *)sz_hash_pi_constants_());
        __m512i const key_u8x64 = _mm512_xor_si512(_mm512_set1_epi64(nonce), pi_u8x64);

        // Produce the output, fixing the key and enumerating input chunks.
        sz_size_t byte_index = 0;
        for (; byte_index + 64 <= length; byte_index += 64) {
            __m512i generated_u8x64 = _mm512_aesenc_epi128(input_u8x64, key_u8x64);
            _mm512_storeu_epi8((void *)(target + byte_index), generated_u8x64);
            input_u8x64 = _mm512_add_epi64(input_u8x64, increment_u64x8);
        }

        // Handle the tail of the buffer.
        __m512i generated_u8x64 = _mm512_aesenc_epi128(input_u8x64, key_u8x64);
        __mmask64 store_mask_m64 = sz_u64_mask_until_(length - byte_index);
        _mm512_mask_storeu_epi8((void *)(target + byte_index), store_mask_m64, generated_u8x64);
    }
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

/** A wider parallel analog of @c sz_hash_state_aligned_for_short_t, which is not used for computing
 *  individual hashes, but for parallel hashing of @b short 4x separate strings under 16 bytes long.
 *  Useful for higher-level Database and Machine Learning operations. */
typedef struct sz_hash_state_aligned_for_short_x4_t {
    sz_u512_vec_t aes_vec;
    sz_u512_vec_t sum_vec;
    sz_u512_vec_t key_vec;
} sz_hash_state_aligned_for_short_x4_t;

/**
 *  @brief Initializes the 4-wide parallel minimal hash state using VAES and AVX-512 intrinsics.
 *  @param[out] state Pointer to the 4-wide minimal hash state to initialize.
 *  @param[in] seed 64-bit seed XOR-ed with Pi constants replicated across all four 128-bit lanes.
 */
STRINGZILLA_INLINE void sz_hash_state_short_x4_init_icelake_(sz_hash_state_aligned_for_short_x4_t *state,
                                                             sz_u64_t seed) {

    // The key is made from the seed and half of it will be mixed with the length in the end
    __m512i seed_u64x8 = _mm512_set1_epi64(seed);
    state->key_vec.zmm = seed_u64x8; //! This will definitely be aligned

    // XOR the user-supplied keys with the two "pi" constants
    sz_u64_t const *pi = sz_hash_pi_constants_();
    __m512i pi0_u8x64 = _mm512_load_si512((__m512i const *)(pi));
    __m512i pi1_u8x64 = _mm512_load_si512((__m512i const *)(pi + 8));
    // We will load the entire 512-bit values, but will only use the first 128 bits,
    // replicating it 4x times across the register. The `_mm512_shuffle_i64x2` is supposed to
    // be faster than `_mm512_broadcast_i64x2` on Ice Lake.
    pi0_u8x64 = _mm512_shuffle_i64x2(pi0_u8x64, pi0_u8x64, 0);
    pi1_u8x64 = _mm512_shuffle_i64x2(pi1_u8x64, pi1_u8x64, 0);
    __m512i aes_state_key_u8x64 = _mm512_xor_si512(seed_u64x8, pi0_u8x64);
    __m512i sum_state_key_u8x64 = _mm512_xor_si512(seed_u64x8, pi1_u8x64);

    // The first 128 bits of the "sum" and "AES" blocks are the same for the "minimal" and full state
    state->aes_vec.zmm = aes_state_key_u8x64;
    state->sum_vec.zmm = sum_state_key_u8x64;
}

/**
 *  @brief Finalizes the 4-wide parallel minimal hash state, returning four 64-bit digests packed in
 *      a 256-bit vector.
 *  @param[in] state Pointer to the (const) 4-wide minimal hash state.
 *  @param[in] length0 Total byte count for the first 128-bit lane.
 *  @param[in] length1 Total byte count for the second 128-bit lane.
 *  @param[in] length2 Total byte count for the third 128-bit lane.
 *  @param[in] length3 Total byte count for the fourth 128-bit lane.
 *  @return 256-bit vector containing four 64-bit hash values (one per lane).
 */
STRINGZILLA_INLINE __m256i sz_hash_state_short_x4_finalize_icelake_(
    sz_hash_state_aligned_for_short_x4_t const *state, //
    sz_size_t length0, sz_size_t length1, sz_size_t length2, sz_size_t length3) {
    __m512i const padded_lengths_u64x8 = _mm512_set_epi64(0, length3, 0, length2, 0, length1, 0, length0);
    // Mix the length into the key
    __m512i key_with_length_u64x8 = _mm512_add_epi64(state->key_vec.zmm, padded_lengths_u64x8);
    // Combine the "sum" and the "AES" blocks
    __m512i mixed_u8x64 = _mm512_aesenc_epi128(state->sum_vec.zmm, state->aes_vec.zmm);
    // Make sure the "key" mixes enough with the state,
    // as with less than 2 rounds - SMHasher fails
    __m512i mixed_in_register_u8x64 = _mm512_aesenc_epi128(_mm512_aesenc_epi128(mixed_u8x64, key_with_length_u64x8),
                                                           mixed_u8x64);
    // Extract the low 64 bits from each 128-bit lane - weirdly using the `permutexvar` instruction
    // is cheaper than compressing instructions like `_mm512_maskz_compress_epi64`.
    return _mm512_castsi512_si256(
        _mm512_permutexvar_epi64(_mm512_set_epi64(0, 0, 0, 0, 6, 4, 2, 0), mixed_in_register_u8x64));
}

/**
 *  @brief Absorbs four 128-bit blocks (one per hash lane) into the 4-wide minimal hash state.
 *  @param[in,out] state Pointer to the 4-wide minimal hash state.
 *  @param[in] blocks_u8x64 512-bit register containing four 128-bit data blocks, one per lane.
 */
STRINGZILLA_INLINE void sz_hash_state_short_x4_update_icelake_(sz_hash_state_aligned_for_short_x4_t *state,
                                                               __m512i blocks_u8x64) {
    __m512i const order_u8x64 = _mm512_load_si512((__m512i const *)sz_hash_shuffle_u8x16x4_());
    state->aes_vec.zmm = _mm512_aesenc_epi128(state->aes_vec.zmm, blocks_u8x64);
    state->sum_vec.zmm = _mm512_add_epi64(_mm512_shuffle_epi8(state->sum_vec.zmm, order_u8x64), blocks_u8x64);
}

/**
 *  @brief Initializes the 4-wide parallel minimal state with four @b distinct seeds, one per lane.
 *
 *  Unlike @c sz_hash_state_short_x4_init_icelake_, which seeds all four lanes identically to hash
 *  four different strings, this seeds each lane differently to hash one string under four seeds.
 *
 *  @param[out] state Pointer to the 4-wide minimal hash state to initialize.
 *  @param[in] seeds_u64x8 Four seeds spread as <tt>[s0,s0,s1,s1,s2,s2,s3,s3]</tt> across the register.
 */
STRINGZILLA_INLINE void sz_hash_multiseed_x4_init_icelake_(sz_hash_state_aligned_for_short_x4_t *state,
                                                           __m512i seeds_u64x8) {
    state->key_vec.zmm = seeds_u64x8;
    // Replicate the first 128 bits of each Pi half across all four lanes, then XOR the per-lane seeds.
    sz_u64_t const *pi = sz_hash_pi_constants_();
    __m512i pi0_u8x64 = _mm512_shuffle_i64x2(_mm512_load_si512((__m512i const *)(pi)), //
                                             _mm512_load_si512((__m512i const *)(pi)), 0);
    __m512i pi1_u8x64 = _mm512_shuffle_i64x2(_mm512_load_si512((__m512i const *)(pi + 8)), //
                                             _mm512_load_si512((__m512i const *)(pi + 8)), 0);
    state->aes_vec.zmm = _mm512_xor_si512(seeds_u64x8, pi0_u8x64);
    state->sum_vec.zmm = _mm512_xor_si512(seeds_u64x8, pi1_u8x64);
}

/**
 *  @brief Finalizes the 4-wide parallel minimal state, folding in the input length.
 *  @param[in] state Pointer to the (const) 4-wide minimal hash state.
 *  @param[in] lengths_u64x8 The length addend broadcast into each seed-lane's key low half, i.e.
 *      <tt>[0, length, 0, length, 0, length, 0, length]</tt>. Seed-independent, so the caller builds it
 *      once and reuses it across all seed groups.
 *  @return 256-bit vector with four 64-bit hashes, one per lane.
 */
STRINGZILLA_INLINE __m256i sz_hash_multiseed_x4_finalize_icelake_(sz_hash_state_aligned_for_short_x4_t const *state,
                                                                  __m512i lengths_u64x8) {
    __m512i key_with_length_u64x8 = _mm512_add_epi64(state->key_vec.zmm, lengths_u64x8);
    __m512i mixed_u8x64 = _mm512_aesenc_epi128(state->sum_vec.zmm, state->aes_vec.zmm);
    __m512i mixed_in_register_u8x64 = _mm512_aesenc_epi128(_mm512_aesenc_epi128(mixed_u8x64, key_with_length_u64x8),
                                                           mixed_u8x64);
    return _mm512_castsi512_si256(
        _mm512_permutexvar_epi64(_mm512_set_epi64(0, 0, 0, 0, 6, 4, 2, 0), mixed_in_register_u8x64));
}

/**
 *  @brief Hashes up to 4 strings of @p strings from row @p row on, @p keys of them, one per 128-bit
 *      lane, all within the 128 bytes from @p window that @p low_u8x64 and @p high_u8x64 hold,
 *      exactly as @c sz_hash_icelake_ does.
 *
 *  Every key absorbs @p blocks blocks from registers, and those past its end leave its lane as it
 *  is. Every first block meets the same seeded state, so @p aes_u8x64 and @p sum_u8x64 hold that
 *  state with its own rounds already applied, leaving one XOR and one addition.
 */
STRINGZILLA_INLINE __m256i sz_hash_window_keys_icelake_(sz_strings_view_t const *strings, sz_size_t row, sz_size_t keys,
                                                        sz_size_t window, __m512i low_u8x64, __m512i high_u8x64,
                                                        sz_size_t blocks, __m512i aes_u8x64, __m512i sum_u8x64,
                                                        __m512i key_u64x8) {
    static sz_u8_t const iota[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    sz_u64_t const spread = 0x0101010101010101ull;
    sz_size_t starts[4], lengths[4];
    for (sz_size_t lane = 0; lane != 4; ++lane) {
        sz_size_t const start = lane < keys ? sz_strings_view_offset_(strings, row + lane) - window : 0;
        starts[lane] = start,
        lengths[lane] = lane < keys ? sz_strings_view_offset_(strings, row + lane + 1) - window - start : 0;
    }
    __m512i const order_u8x64 = _mm512_load_si512((__m512i const *)sz_hash_shuffle_u8x16x4_());
    __m512i const iota_u8x64 = _mm512_broadcast_i32x4(_mm_loadu_si128((__m128i const *)iota));
    __m512i const starts_u8x64 = _mm512_set_epi64((long long)(starts[3] * spread), (long long)(starts[3] * spread),
                                                  (long long)(starts[2] * spread), (long long)(starts[2] * spread),
                                                  (long long)(starts[1] * spread), (long long)(starts[1] * spread),
                                                  (long long)(starts[0] * spread), (long long)(starts[0] * spread));
    __m512i const lengths_u8x64 = _mm512_set_epi64((long long)(lengths[3] * spread), (long long)(lengths[3] * spread),
                                                   (long long)(lengths[2] * spread), (long long)(lengths[2] * spread),
                                                   (long long)(lengths[1] * spread), (long long)(lengths[1] * spread),
                                                   (long long)(lengths[0] * spread), (long long)(lengths[0] * spread));
    __m512i const first_u8x64 = _mm512_maskz_permutex2var_epi8(_mm512_cmplt_epu8_mask(iota_u8x64, lengths_u8x64),
                                                               low_u8x64, _mm512_add_epi8(iota_u8x64, starts_u8x64),
                                                               high_u8x64);
    __m512i aes_state_u8x64 = _mm512_xor_si512(aes_u8x64, first_u8x64);
    __m512i sum_state_u8x64 = _mm512_add_epi64(sum_u8x64, first_u8x64);
    for (sz_size_t block = 1; block != blocks; ++block) {
        __m512i const offsets_u8x64 = _mm512_add_epi8(iota_u8x64, _mm512_set1_epi8((char)(block * 16)));
        __m512i const data_u8x64 = _mm512_maskz_permutex2var_epi8(
            _mm512_cmplt_epu8_mask(offsets_u8x64, lengths_u8x64), low_u8x64,
            _mm512_add_epi8(offsets_u8x64, starts_u8x64), high_u8x64);
        __mmask64 const live_m64 = _mm512_cmplt_epu8_mask(_mm512_set1_epi8((char)(block * 16)), lengths_u8x64);
        __m512i const summed_u8x64 = _mm512_add_epi64(_mm512_shuffle_epi8(sum_state_u8x64, order_u8x64), data_u8x64);
        aes_state_u8x64 = _mm512_mask_mov_epi8(aes_state_u8x64, live_m64,
                                               _mm512_aesenc_epi128(aes_state_u8x64, data_u8x64));
        sum_state_u8x64 = _mm512_mask_mov_epi8(sum_state_u8x64, live_m64, summed_u8x64);
    }
    __m512i const lengths_u64x8 = _mm512_set_epi64(0, (long long)lengths[3], 0, (long long)lengths[2], 0,
                                                   (long long)lengths[1], 0, (long long)lengths[0]);
    __m512i const mixed_u8x64 = _mm512_aesenc_epi128(sum_state_u8x64, aes_state_u8x64);
    __m512i const final_u8x64 = _mm512_aesenc_epi128(
        _mm512_aesenc_epi128(mixed_u8x64, _mm512_add_epi64(key_u64x8, lengths_u64x8)), mixed_u8x64);
    return _mm512_castsi512_si256(_mm512_permutexvar_epi64(_mm512_set_epi64(0, 0, 0, 0, 6, 4, 2, 0), final_u8x64));
}

#if STRINGZILLA_FAMILY_HASH
STRINGZILLA_API sz_status_t sz_hash_strings_icelake(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_u64_t seed, sz_u64_t *hashes,
                                                    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Orders and accessors hash string by string.
    sz_bool_t const by_row = (sz_bool_t)(order || strings->layout == sz_strings_accessor_k);
    // Views arrive a block at a time, as an accessor costs one indirect call per batch.
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t row = 0; by_row && row != count; ++row) {
        if (row % sz_strings_block_views_k == 0 && order)
            sz_strings_get_(strings, order + row, sz_min_of_two(count - row, (sz_size_t)sz_strings_block_views_k),
                            views);
        if (row % sz_strings_block_views_k == 0 && !order) sz_strings_get_block_(strings, row, views);
        hashes[row] = sz_hash_icelake_(views[row % sz_strings_block_views_k].start,
                                       views[row % sz_strings_block_views_k].length, seed);
    }
    if (by_row || !count) return sz_success_k;

    sz_u8_t const *const data = (sz_u8_t const *)sz_strings_view_data_(strings);
    sz_size_t const first = sz_strings_view_offset_(strings, 0), end = sz_strings_view_offset_(strings, count);
    // Windows within 128 bytes of the payload's end read a zero-padded copy.
    sz_size_t const copied_from = end - first < 128 ? first : end - 128;
    sz_u8_t tail[256] = {0};
    if (end != copied_from) memcpy(tail, data + copied_from, end - copied_from);
    // Every key's first block meets the same seeded state, whose own rounds are applied once here.
    sz_hash_state_aligned_for_short_x4_t state;
    sz_hash_state_short_x4_init_icelake_(&state, seed);
    __m512i const aes_u8x64 = _mm512_aesenc_epi128(state.aes_vec.zmm, _mm512_setzero_si512());
    __m512i const sum_u8x64 = _mm512_shuffle_epi8(state.sum_vec.zmm,
                                                  _mm512_load_si512((__m512i const *)sz_hash_shuffle_u8x16x4_()));
    // Each window starts at the first key not hashed yet and takes every key of up to 64 bytes that
    // ends within its 128.
    for (sz_size_t row = 0; row != count;) {
        sz_size_t const window = sz_strings_view_offset_(strings, row);
        sz_size_t keys = 0, longest = 0;
        for (sz_size_t key_start = window, key_end;
             row + keys != count && (key_end = sz_strings_view_offset_(strings, row + keys + 1)) - window <= 128 &&
             key_end - key_start <= 64;
             ++keys, key_start = key_end)
            longest = sz_max_of_two(longest, key_end - key_start);
        // A key longer than 64 bytes hashes alone.
        if (!keys)
            hashes[row] = sz_hash_icelake_((sz_cptr_t)data + window, sz_strings_view_offset_(strings, row + 1) - window,
                                           seed);
        sz_u8_t const *const source = window < copied_from ? data + window : tail + (window - copied_from);
        __m512i const low_u8x64 = _mm512_loadu_si512(source), high_u8x64 = _mm512_loadu_si512(source + 64);
        // The window's longest key sets the blocks every key in it absorbs, 4 keys at a time.
        switch (sz_max_of_two(sz_size_divide_round_up(longest, 16), (sz_size_t)1)) {
        case 1:
            for (sz_size_t key = row; key < row + keys; key += 4)
                _mm256_mask_storeu_epi64(
                    hashes + key, sz_u8_mask_until_(sz_min_of_two(row + keys - key, (sz_size_t)4)),
                    sz_hash_window_keys_icelake_(strings, key, row + keys - key, window, low_u8x64, high_u8x64, 1,
                                                 aes_u8x64, sum_u8x64, state.key_vec.zmm));
            break;
        case 2:
            for (sz_size_t key = row; key < row + keys; key += 4)
                _mm256_mask_storeu_epi64(
                    hashes + key, sz_u8_mask_until_(sz_min_of_two(row + keys - key, (sz_size_t)4)),
                    sz_hash_window_keys_icelake_(strings, key, row + keys - key, window, low_u8x64, high_u8x64, 2,
                                                 aes_u8x64, sum_u8x64, state.key_vec.zmm));
            break;
        case 3:
            for (sz_size_t key = row; key < row + keys; key += 4)
                _mm256_mask_storeu_epi64(
                    hashes + key, sz_u8_mask_until_(sz_min_of_two(row + keys - key, (sz_size_t)4)),
                    sz_hash_window_keys_icelake_(strings, key, row + keys - key, window, low_u8x64, high_u8x64, 3,
                                                 aes_u8x64, sum_u8x64, state.key_vec.zmm));
            break;
        default:
            for (sz_size_t key = row; key < row + keys; key += 4)
                _mm256_mask_storeu_epi64(
                    hashes + key, sz_u8_mask_until_(sz_min_of_two(row + keys - key, (sz_size_t)4)),
                    sz_hash_window_keys_icelake_(strings, key, row + keys - key, window, low_u8x64, high_u8x64, 4,
                                                 aes_u8x64, sum_u8x64, state.key_vec.zmm));
            break;
        }
        row += keys + !keys;
    }
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_hash_multiseed_icelake(sz_cptr_t text, sz_size_t length,             //
                                                      sz_u64_t const *seeds, sz_size_t seeds_count, //
                                                      sz_u64_t *hashes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    // Trivial counts don't benefit from sharing a normalization pass - go straight to the single-shot.
    if (seeds_count == 0) return sz_success_k;
    if (seeds_count == 1) {
        hashes[0] = sz_hash_icelake_(text, length, seeds[0]);
        return sz_success_k;
    }
    // Long strings gain nothing from seed-packing - the AES work scales with the byte count regardless.
    if (length > 64) {
        for (sz_size_t seed_index = 0; seed_index < seeds_count; ++seed_index)
            hashes[seed_index] = sz_hash_icelake_(text, length, seeds[seed_index]);
        return sz_success_k;
    }

    // One branchless masked load pulls the whole <= 64 byte input into a single ZMM; its four
    // 128-bit halves are the de-interleaved text-lanes (each up to 16 contiguous, low-justified,
    // zero-padded bytes), so no scalar normalization is needed. Each text-lane is then broadcast to
    // all four @b seed-lanes of a ZMM, so a single `VAESENC` advances four seeds at once; the
    // text-lanes are consumed one after another, never as a single 512-bit value.
    sz_u512_vec_t text_lanes_vec;
    text_lanes_vec.zmm = _mm512_maskz_loadu_epi8(sz_u64_mask_until_(length), text);
    sz_size_t const text_lanes_count = length <= 16 ? 1 : sz_size_divide_round_up(length, 16);
    __m512i broadcast_text_lanes_u8x64[4];
    for (sz_size_t lane_index = 0; lane_index < text_lanes_count; ++lane_index)
        broadcast_text_lanes_u8x64[lane_index] = _mm512_broadcast_i32x4(text_lanes_vec.xmms[lane_index]);

    // Both addends below are seed-independent, so hoist them out of the per-group loop:
    // - `lengths_u64x8` folds the input length into each seed-lane's key half at finalization;
    // - `seed_spread_u64x8` turns a contiguous `[s0,s1,s2,s3]` load into per-seed-lane `[s0,s0,s1,s1,s2,s2,s3,s3]`.
    __m512i const lengths_u64x8 = _mm512_set_epi64(0, (sz_i64_t)length, 0, (sz_i64_t)length, //
                                                   0, (sz_i64_t)length, 0, (sz_i64_t)length);
    __m512i const seed_spread_u64x8 = _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0);

    sz_size_t seed_index = 0;
    for (; seed_index + 4 <= seeds_count; seed_index += 4) {
        sz_hash_state_aligned_for_short_x4_t state;
        __m512i const seeds_u64x8 = _mm512_permutexvar_epi64(
            seed_spread_u64x8, _mm512_castsi256_si512(_mm256_loadu_si256((__m256i const *)(seeds + seed_index))));
        sz_hash_multiseed_x4_init_icelake_(&state, seeds_u64x8);
        for (sz_size_t lane_index = 0; lane_index < text_lanes_count; ++lane_index)
            sz_hash_state_short_x4_update_icelake_(&state, broadcast_text_lanes_u8x64[lane_index]);
        _mm256_storeu_si256((__m256i *)(hashes + seed_index),
                            sz_hash_multiseed_x4_finalize_icelake_(&state, lengths_u64x8));
    }

    // Tail: a final partial group of 1..3 seeds, masked so we never read or write past the arrays
    // and stay entirely within VAES instead of dropping to a scalar AES-NI loop.
    if (seed_index < seeds_count) {
        __mmask8 const seed_mask_m8 = (__mmask8)((1u << (seeds_count - seed_index)) - 1);
        sz_hash_state_aligned_for_short_x4_t state;
        __m512i const seeds_u64x8 = _mm512_permutexvar_epi64(
            seed_spread_u64x8, _mm512_castsi256_si512(_mm256_maskz_loadu_epi64(seed_mask_m8, seeds + seed_index)));
        sz_hash_multiseed_x4_init_icelake_(&state, seeds_u64x8);
        for (sz_size_t lane_index = 0; lane_index < text_lanes_count; ++lane_index)
            sz_hash_state_short_x4_update_icelake_(&state, broadcast_text_lanes_u8x64[lane_index]);
        _mm256_mask_storeu_epi64(hashes + seed_index, seed_mask_m8,
                                 sz_hash_multiseed_x4_finalize_icelake_(&state, lengths_u64x8));
    }
    return sz_success_k;
}

/*  A 16-lane group costs the same however few lanes it holds, and SHA-NI hashes a message in about
 *  an eighth of that, so fewer than 8 leftover messages go to it one by one. */

STRINGZILLA_API sz_status_t sz_sha256_multistate_update_icelake(sz_sha256_state_t *states,
                                                                sz_strings_view_t const *texts, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_size_t first_lane_index = 0;
    for (; first_lane_index + 8 <= texts->count; first_lane_index += 16)
        sz_sha256_multistate_update_lanes_skylake_(states, texts, first_lane_index,
                                                   sz_min_of_two(texts->count - first_lane_index, 16));
    if (first_lane_index >= texts->count) return sz_success_k;

    sz_string_view_t views[sz_strings_block_views_k];
    sz_size_t const leftover_count = sz_strings_get_block_(texts, first_lane_index, views);
    // SHA-NI has no VEX form, and Clang leaves the wide registers dirty, which slows it 30 times
    _mm256_zeroupper();
    for (sz_size_t position = 0; position != leftover_count; ++position)
        sz_sha256_state_update_goldmont_(&states[first_lane_index + position], views[position].start,
                                         views[position].length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_sha256_multistate_digest_icelake(sz_sha256_state_t const *states, sz_size_t states_count,
                                                                sz_u8_t *digests, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_size_t first_lane_index = 0;
    for (; first_lane_index + 8 <= states_count; first_lane_index += 16)
        sz_sha256_multistate_digest_lanes_skylake_(&states[first_lane_index],
                                                   sz_min_of_two(states_count - first_lane_index, 16),
                                                   &digests[first_lane_index * STRINGZILLA_SHA256_DIGEST_LENGTH]);
    // SHA-NI has no VEX form, and Clang leaves the wide registers dirty, which slows it 30 times
    _mm256_zeroupper();
    for (; first_lane_index < states_count; ++first_lane_index)
        sz_sha256_state_digest_goldmont_(&states[first_lane_index],
                                         &digests[first_lane_index * STRINGZILLA_SHA256_DIGEST_LENGTH]);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_HASH

#endif // STRINGZILLA_TARGET_ICELAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_ICELAKE_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_HASH_ICELAKE_H_
