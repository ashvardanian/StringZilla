/**
 *  @file include/stringzilla/compare/westmere.h
 *  @author Ash Vardanian
 *  @date October 2, 2025
 *  @brief Westmere (SSE4.2) backend for string comparison utilities.
 *
 *  @sa c/stringzilla/compare.h
 */
#ifndef STRINGZILLA_COMPARE_WESTMERE_H_
#define STRINGZILLA_COMPARE_WESTMERE_H_

#include "stringzilla/types.h" // `sz_u64_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_WESTMERE_

#include "stringzilla/compare/serial.h" // `sz_order_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse4.2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("sse4.2")
#endif

/** The @p length bytes, at most a lane, of @p text, zeros past them, from overlapping reads inside
 *  it, as a byte loop would stall on store forwarding. */
STRINGZILLA_INLINE __m128i sz_load_short_westmere_(sz_cptr_t text, sz_size_t length) {
    sz_u64_t low = 0, high = 0;
    if (length >= 8) {
        // Two half shifts, as a span of eight bytes shifts the whole word out.
        sz_size_t const passed = 16 - length;
        low = sz_u64_load(text).u64;
        high = (sz_u64_load(text + length - 8).u64 >> (passed * 4)) >> (passed * 4);
    }
    else if (length >= 4) {
        low = (sz_u64_t)sz_u32_load(text).u32 | ((sz_u64_t)sz_u32_load(text + length - 4).u32 << ((length - 4) * 8));
    }
    else if (length) {
        sz_size_t const middle = length / 2;
        low = (sz_u64_t)(sz_u8_t)text[0] | ((sz_u64_t)(sz_u8_t)text[middle] << (middle * 8)) |
              ((sz_u64_t)(sz_u8_t)text[length - 1] << ((length - 1) * 8));
    }
    return _mm_set_epi64x((long long)high, (long long)low);
}

/** Loads the @p length bytes, at most 64, of @p text into 4 lanes, zeros past them. */
STRINGZILLA_INLINE void sz_load_block_westmere_(sz_cptr_t text, sz_size_t length,
                                                __m128i quarters_u8x16[sz_at_least_(4)]) {
    for (sz_size_t quarter = 0; quarter != 4; ++quarter) {
        sz_size_t const quarter_length = sz_min_of_two(length, 16);
        quarters_u8x16[quarter] = quarter_length == 16 ? _mm_loadu_si128((__m128i const *)text)
                                                       : sz_load_short_westmere_(text, quarter_length);
        text += quarter_length, length -= quarter_length;
    }
}

STRINGZILLA_INLINE sz_ordering_t sz_order_westmere_(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length) {
    //! Before optimizing this, read the "Operations Not Worth Optimizing" in Contributions Guide:
    //! https://github.com/ashvardanian/StringZilla/blob/main/CONTRIBUTING.md#general-performance-observations
    return sz_order_serial_(a, a_length, b, b_length);
}

STRINGZILLA_INLINE sz_bool_t sz_equal_westmere_(sz_cptr_t a, sz_cptr_t b, sz_size_t length) {
    if (length < 8) {
        sz_cptr_t const a_end = a + length;
        while (a != a_end && *a == *b) a++, b++;
        return (sz_bool_t)(a_end == a);
    }
    // We can use 2x 64-bit interleaving loads for each string, and then compare them for equality.
    // The same approach is used in GLibC and was suggest by Denis Yaroshevskiy.
    // https://codebrowser.dev/glibc/glibc/sysdeps/x86_64/multiarch/memcmp-sse4.1.S.html#518
    // It shouldn't improve performance on microbenchmarks, but should be better in practice.
    else if (length <= 16) {
        sz_u64_t a_first_word = sz_u64_load(a).u64;
        sz_u64_t b_first_word = sz_u64_load(b).u64;
        sz_u64_t a_second_word = sz_u64_load(a + length - 8).u64;
        sz_u64_t b_second_word = sz_u64_load(b + length - 8).u64;
        return (sz_bool_t)((a_first_word == b_first_word) & (a_second_word == b_second_word));
    }
    // We can use 2x 128-bit interleaving loads for each string, and then compare them for equality.
    else if (length <= 32) {
        sz_u128_vec_t a_first_vec, b_first_vec, a_second_vec, b_second_vec;
        a_first_vec.xmm = _mm_lddqu_si128((__m128i const *)(a));
        b_first_vec.xmm = _mm_lddqu_si128((__m128i const *)(b));
        a_second_vec.xmm = _mm_lddqu_si128((__m128i const *)(a + length - 16));
        b_second_vec.xmm = _mm_lddqu_si128((__m128i const *)(b + length - 16));
        return (sz_bool_t)(_mm_movemask_epi8(_mm_and_si128( //
                               _mm_cmpeq_epi8(a_first_vec.xmm, b_first_vec.xmm),
                               _mm_cmpeq_epi8(a_second_vec.xmm, b_second_vec.xmm))) == 0xFFFF);
    }
    else {
        sz_size_t byte_index = 0;
        sz_u128_vec_t a_vec, b_vec;
        // Past 128 bytes one `ptest` covers 64 bytes, after one register for what differs early.
        if (length >= 128) {
            a_vec.xmm = _mm_lddqu_si128((__m128i const *)a);
            b_vec.xmm = _mm_lddqu_si128((__m128i const *)b);
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(a_vec.xmm, b_vec.xmm)) != 0xFFFF) return sz_false_k;
            for (byte_index = 16; byte_index + 64 + 16 <= length; byte_index += 64) {
                __m128i const first_u8x16 = _mm_xor_si128(_mm_lddqu_si128((__m128i const *)(a + byte_index + 0)),
                                                          _mm_lddqu_si128((__m128i const *)(b + byte_index + 0)));
                __m128i const second_u8x16 = _mm_xor_si128(_mm_lddqu_si128((__m128i const *)(a + byte_index + 16)),
                                                           _mm_lddqu_si128((__m128i const *)(b + byte_index + 16)));
                __m128i const third_u8x16 = _mm_xor_si128(_mm_lddqu_si128((__m128i const *)(a + byte_index + 32)),
                                                          _mm_lddqu_si128((__m128i const *)(b + byte_index + 32)));
                __m128i const fourth_u8x16 = _mm_xor_si128(_mm_lddqu_si128((__m128i const *)(a + byte_index + 48)),
                                                           _mm_lddqu_si128((__m128i const *)(b + byte_index + 48)));
                __m128i const any_u8x16 = _mm_or_si128(_mm_or_si128(first_u8x16, second_u8x16),
                                                       _mm_or_si128(third_u8x16, fourth_u8x16));
                if (!_mm_testz_si128(any_u8x16, any_u8x16)) return sz_false_k;
            }
        }
        do {
            a_vec.xmm = _mm_lddqu_si128((__m128i const *)(a + byte_index));
            b_vec.xmm = _mm_lddqu_si128((__m128i const *)(b + byte_index));
            // One approach can be to use "movemasks", but we could also use a bitwise
            // matching like `_mm_testnzc_si128`.
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(a_vec.xmm, b_vec.xmm)) != 0xFFFF) return sz_false_k;
            byte_index += 16;
        } while (byte_index + 16 <= length);
        a_vec.xmm = _mm_lddqu_si128((__m128i const *)(a + length - 16));
        b_vec.xmm = _mm_lddqu_si128((__m128i const *)(b + length - 16));
        return (sz_bool_t)(_mm_movemask_epi8(_mm_cmpeq_epi8(a_vec.xmm, b_vec.xmm)) == 0xFFFF);
    }
}

#if STRINGZILLA_TARGET_WESTMERE
#if STRINGZILLA_FAMILY_COMPARE

STRINGZILLA_API sz_status_t sz_order_westmere(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length,
                                              sz_ordering_t *ordering, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *ordering = sz_order_westmere_(a, a_length, b, b_length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_equal_westmere(sz_cptr_t a, sz_cptr_t b, sz_size_t length, sz_bool_t *equal,
                                              sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *equal = sz_equal_westmere_(a, b, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_COMPARE

#endif // STRINGZILLA_TARGET_WESTMERE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_WESTMERE_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_COMPARE_WESTMERE_H_
