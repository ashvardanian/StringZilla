/**
 *  @file include/stringzilla/find/westmere.h
 *  @author Ash Vardanian
 *  @date October 2, 2025
 *  @brief Westmere (SSE4.2) backend for substring & byte-set search.
 *
 *  @sa c/stringzilla/find.h
 */
#ifndef STRINGZILLA_FIND_WESTMERE_H_
#define STRINGZILLA_FIND_WESTMERE_H_

#include "stringzilla/types.h" // `sz_cptr_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_WESTMERE_

#include "stringzilla/compare/westmere.h" // `sz_equal_westmere_`
#include "stringzilla/find/serial.h"      // `sz_locate_needle_anomalies_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  SSE implementation of the string search algorithms for Westmere processors and newer.
 *  Very minimalistic compared to AVX-512, but still faster than the serial implementation.
 *
 *  Bit scans are @c bsf and @c bsr: before Haswell @c lzcnt decodes as @c bsr and miscounts, and a
 *  @c bmi target would let the compiler emit @c blsr or @c andn, which these parts lack. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sse4.2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("sse4.2")
#endif

/** Trailing zeros of a nonzero @p x through @c bsf. */
STRINGZILLA_INLINE int sz_u32_ctz_westmere_(sz_u32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long index;
    _BitScanForward(&index, x);
    return (int)index;
#else
    return _bit_scan_forward((int)x);
#endif
}

/** Leading zeros of a nonzero @p x through @c bsr. */
STRINGZILLA_INLINE int sz_u32_clz_westmere_(sz_u32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long index;
    _BitScanReverse(&index, x);
    return 31 - (int)index;
#else
    return 31 - _bit_scan_reverse((int)x);
#endif
}

STRINGZILLA_INLINE sz_cptr_t sz_find_byte_westmere_(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle) {
    int matches_mask;
    sz_u128_vec_t haystack_vec, needle_vec;
    needle_vec.xmm = _mm_set1_epi8(needle[0]);

    while (haystack_length >= 16) {
        haystack_vec.xmm = _mm_lddqu_si128((__m128i const *)haystack);
        matches_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(haystack_vec.xmm, needle_vec.xmm));
        if (matches_mask) return haystack + sz_u32_ctz_westmere_(matches_mask);
        haystack += 16, haystack_length -= 16;
    }

    return sz_find_byte_serial_(haystack, haystack_length, needle);
}

STRINGZILLA_INLINE sz_cptr_t sz_rfind_byte_westmere_(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle) {
    int matches_mask;
    sz_u128_vec_t haystack_vec, needle_vec;
    needle_vec.xmm = _mm_set1_epi8(needle[0]);

    while (haystack_length >= 16) {
        haystack_vec.xmm = _mm_lddqu_si128((__m128i const *)(haystack + haystack_length - 16));
        matches_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(haystack_vec.xmm, needle_vec.xmm));
        if (matches_mask) return haystack + haystack_length - 1 - (sz_u32_clz_westmere_(matches_mask) - 16);
        haystack_length -= 16;
    }

    return sz_rfind_byte_serial_(haystack, haystack_length, needle);
}

STRINGZILLA_INLINE sz_cptr_t sz_find_westmere_(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                               sz_size_t needle_length) {

    // Empty needle matches at the start, like `strstr`.
    if (!needle_length) return haystack;
    if (haystack_length < needle_length) return STRINGZILLA_NULL_CHAR;
    if (needle_length == 1) return sz_find_byte_westmere_(haystack, haystack_length, needle);

    // Pick the parts of the needle that are worth comparing.
    sz_size_t offset_first, offset_mid, offset_last;
    sz_locate_needle_anomalies_(needle, needle_length, &offset_first, &offset_mid, &offset_last);

    // Broadcast those characters into XMM registers.
    sz_u32_vec_t matches_vec;
    sz_u128_vec_t h_first_vec, h_mid_vec, h_last_vec, n_first_vec, n_mid_vec, n_last_vec;
    n_first_vec.xmm = _mm_set1_epi8(needle[offset_first]);
    n_mid_vec.xmm = _mm_set1_epi8(needle[offset_mid]);
    n_last_vec.xmm = _mm_set1_epi8(needle[offset_last]);

    // Scan through the string.
    for (; haystack_length >= needle_length + 16; haystack += 16, haystack_length -= 16) {
        h_first_vec.xmm = _mm_lddqu_si128((__m128i const *)(haystack + offset_first));
        h_mid_vec.xmm = _mm_lddqu_si128((__m128i const *)(haystack + offset_mid));
        h_last_vec.xmm = _mm_lddqu_si128((__m128i const *)(haystack + offset_last));
        matches_vec.i32 = //
            _mm_movemask_epi8(_mm_cmpeq_epi8(h_first_vec.xmm, n_first_vec.xmm)) &
            _mm_movemask_epi8(_mm_cmpeq_epi8(h_mid_vec.xmm, n_mid_vec.xmm)) &
            _mm_movemask_epi8(_mm_cmpeq_epi8(h_last_vec.xmm, n_last_vec.xmm));
        while (matches_vec.u32) {
            int potential_offset = sz_u32_ctz_westmere_(matches_vec.u32);
            if (sz_equal_westmere_(haystack + potential_offset, needle, needle_length))
                return haystack + potential_offset;
            matches_vec.u32 &= matches_vec.u32 - 1;
        }
    }

    return sz_find_serial_(haystack, haystack_length, needle, needle_length);
}

STRINGZILLA_INLINE sz_cptr_t sz_rfind_westmere_(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                                sz_size_t needle_length) {
    // Empty needle matches at the end.
    if (!needle_length) return haystack + haystack_length;
    if (haystack_length < needle_length) return STRINGZILLA_NULL_CHAR;
    // if (needle_length == 1) return sz_rfind_byte_westmere(haystack, haystack_length, needle);
    //
    // Pick the parts of the needle that are worth comparing.
    sz_size_t offset_first, offset_mid, offset_last;
    sz_locate_needle_anomalies_(needle, needle_length, &offset_first, &offset_mid, &offset_last);

    // Broadcast those characters into XMM registers.
    sz_u32_vec_t matches_vec;
    sz_u128_vec_t h_first_vec, h_mid_vec, h_last_vec, n_first_vec, n_mid_vec, n_last_vec;
    n_first_vec.xmm = _mm_set1_epi8(needle[offset_first]);
    n_mid_vec.xmm = _mm_set1_epi8(needle[offset_mid]);
    n_last_vec.xmm = _mm_set1_epi8(needle[offset_last]);

    // Scan through the string.
    sz_cptr_t haystack_cursor;
    for (; haystack_length >= needle_length + 16; haystack_length -= 16) {
        haystack_cursor = haystack + haystack_length - needle_length - 16 + 1;
        h_first_vec.xmm = _mm_lddqu_si128((__m128i const *)(haystack_cursor + offset_first));
        h_mid_vec.xmm = _mm_lddqu_si128((__m128i const *)(haystack_cursor + offset_mid));
        h_last_vec.xmm = _mm_lddqu_si128((__m128i const *)(haystack_cursor + offset_last));
        matches_vec.i32 = //
            _mm_movemask_epi8(_mm_cmpeq_epi8(h_first_vec.xmm, n_first_vec.xmm)) &
            _mm_movemask_epi8(_mm_cmpeq_epi8(h_mid_vec.xmm, n_mid_vec.xmm)) &
            _mm_movemask_epi8(_mm_cmpeq_epi8(h_last_vec.xmm, n_last_vec.xmm));
        while (matches_vec.u32) {
            int potential_offset = sz_u32_clz_westmere_(matches_vec.u32) - 16;
            if (sz_equal_westmere_(haystack + haystack_length - needle_length - potential_offset, needle,
                                   needle_length))
                return haystack + haystack_length - needle_length - potential_offset;
            matches_vec.u32 &= ~(1u << (15 - potential_offset));
        }
    }

    return sz_rfind_serial_(haystack, haystack_length, needle, needle_length);
}

#if STRINGZILLA_TARGET_WESTMERE
#if STRINGZILLA_FAMILY_FIND

STRINGZILLA_API sz_status_t sz_find_byte_westmere(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                                  sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_find_byte_westmere_(haystack, haystack_length, needle);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_rfind_byte_westmere(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                                   sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_rfind_byte_westmere_(haystack, haystack_length, needle);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_find_westmere(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                             sz_size_t needle_length, sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_find_westmere_(haystack, haystack_length, needle, needle_length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_rfind_westmere(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                              sz_size_t needle_length, sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_rfind_westmere_(haystack, haystack_length, needle, needle_length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_FIND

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

#endif // STRINGZILLA_FIND_WESTMERE_H_
