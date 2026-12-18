/**
 *  @file include/stringzilla/compare/haswell.h
 *  @author Ash Vardanian
 *  @date October 1, 2024
 *  @brief Haswell (AVX2) backend for string comparison utilities.
 *
 *  @sa c/stringzilla/compare.h
 */
#ifndef STRINGZILLA_COMPARE_HASWELL_H_
#define STRINGZILLA_COMPARE_HASWELL_H_

#include "stringzilla/types.h" // `sz_cptr_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#include "stringzilla/compare/serial.h" // `sz_order_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2")
#endif

STRINGZILLA_INLINE sz_ordering_t sz_order_haswell_(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length) {
    //! Before optimizing this, read the "Operations Not Worth Optimizing" in Contributions Guide:
    //! https://github.com/ashvardanian/StringZilla/blob/main/CONTRIBUTING.md#general-performance-observations
    return sz_order_serial_(a, a_length, b, b_length);
}

STRINGZILLA_INLINE sz_bool_t sz_equal_haswell_(sz_cptr_t a, sz_cptr_t b, sz_size_t length) {

    if (length < 8) {
        sz_cptr_t const a_end = a + length;
        while (a != a_end && *a == *b) a++, b++;
        return (sz_bool_t)(a_end == a);
    }
    // We can use 2x 64-bit interleaving loads for each string, and then compare them for equality.
    // The same approach is used in GLibC and was suggest by Denis Yaroshevskiy.
    // https://codebrowser.dev/glibc/glibc/sysdeps/x86_64/multiarch/memcmp-avx2-movbe.S.html#518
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
    // We can use 2x 256-bit interleaving loads for each string, and then compare them for equality.
    else if (length <= 64) {
        sz_u256_vec_t a_first_vec, b_first_vec, a_second_vec, b_second_vec;
        a_first_vec.ymm = _mm256_lddqu_si256((__m256i const *)(a));
        b_first_vec.ymm = _mm256_lddqu_si256((__m256i const *)(b));
        a_second_vec.ymm = _mm256_lddqu_si256((__m256i const *)(a + length - 32));
        b_second_vec.ymm = _mm256_lddqu_si256((__m256i const *)(b + length - 32));
        return (sz_bool_t)(_mm256_movemask_epi8(_mm256_and_si256( //
                               _mm256_cmpeq_epi8(a_first_vec.ymm, b_first_vec.ymm),
                               _mm256_cmpeq_epi8(a_second_vec.ymm, b_second_vec.ymm))) == (int)0xFFFFFFFF);
    }
    else {
        sz_size_t byte_index = 0;
        sz_u256_vec_t a_vec, b_vec;
        // Past 256 bytes one `vptest` covers 128 bytes, after one register for what differs early.
        if (length >= 256) {
            a_vec.ymm = _mm256_lddqu_si256((__m256i const *)a);
            b_vec.ymm = _mm256_lddqu_si256((__m256i const *)b);
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(a_vec.ymm, b_vec.ymm)) != (int)0xFFFFFFFF) return sz_false_k;
            for (byte_index = 32; byte_index + 128 + 32 <= length; byte_index += 128) {
                __m256i const first_u8x32 = _mm256_xor_si256(_mm256_lddqu_si256((__m256i const *)(a + byte_index + 0)),
                                                             _mm256_lddqu_si256((__m256i const *)(b + byte_index + 0)));
                __m256i const second_u8x32 = _mm256_xor_si256(
                    _mm256_lddqu_si256((__m256i const *)(a + byte_index + 32)),
                    _mm256_lddqu_si256((__m256i const *)(b + byte_index + 32)));
                __m256i const third_u8x32 = _mm256_xor_si256(
                    _mm256_lddqu_si256((__m256i const *)(a + byte_index + 64)),
                    _mm256_lddqu_si256((__m256i const *)(b + byte_index + 64)));
                __m256i const fourth_u8x32 = _mm256_xor_si256(
                    _mm256_lddqu_si256((__m256i const *)(a + byte_index + 96)),
                    _mm256_lddqu_si256((__m256i const *)(b + byte_index + 96)));
                __m256i const any_u8x32 = _mm256_or_si256(_mm256_or_si256(first_u8x32, second_u8x32),
                                                          _mm256_or_si256(third_u8x32, fourth_u8x32));
                if (!_mm256_testz_si256(any_u8x32, any_u8x32)) return sz_false_k;
            }
        }
        do {
            a_vec.ymm = _mm256_lddqu_si256((__m256i const *)(a + byte_index));
            b_vec.ymm = _mm256_lddqu_si256((__m256i const *)(b + byte_index));
            // One approach can be to use "movemasks", but we could also use a bitwise
            // matching like `_mm256_testnzc_si256`.
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(a_vec.ymm, b_vec.ymm)) != (int)0xFFFFFFFF) return sz_false_k;
            byte_index += 32;
        } while (byte_index + 32 <= length);
        a_vec.ymm = _mm256_lddqu_si256((__m256i const *)(a + length - 32));
        b_vec.ymm = _mm256_lddqu_si256((__m256i const *)(b + length - 32));
        return (sz_bool_t)(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a_vec.ymm, b_vec.ymm)) == (int)0xFFFFFFFF);
    }
}

#if STRINGZILLA_TARGET_HASWELL
#if STRINGZILLA_FAMILY_COMPARE

STRINGZILLA_API sz_status_t sz_order_haswell(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length,
                                             sz_ordering_t *ordering, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *ordering = sz_order_haswell_(a, a_length, b, b_length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_equal_haswell(sz_cptr_t a, sz_cptr_t b, sz_size_t length, sz_bool_t *equal,
                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *equal = sz_equal_haswell_(a, b, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_COMPARE

#endif // STRINGZILLA_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_COMPARE_HASWELL_H_
