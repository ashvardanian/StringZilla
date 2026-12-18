/**
 *  @file include/stringzilla/compare/skylake.h
 *  @author Ash Vardanian
 *  @date December 11, 2023
 *  @brief Skylake (AVX-512) backend for string comparison utilities.
 *
 *  @sa c/stringzilla/compare.h
 */
#ifndef STRINGZILLA_COMPARE_SKYLAKE_H_
#define STRINGZILLA_COMPARE_SKYLAKE_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_SKYLAKE_

#include "stringzilla/compare/serial.h" // `sz_equal_serial`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__) && STRINGZILLA_HAS_CLANG_EVEX512_
#pragma clang attribute push(__attribute__((target("avx,avx512f,avx512vl,avx512bw,bmi,bmi2,evex512"))), \
                             apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx,avx512f,avx512vl,avx512bw,bmi,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx", "avx512f", "avx512vl", "avx512bw", "bmi", "bmi2")
#endif

STRINGZILLA_INLINE sz_ordering_t sz_order_skylake_(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length) {
    sz_u512_vec_t a_vec, b_vec;

    // Pointer arithmetic is cheap, fetching memory is not!
    // So we can use the masked loads to fetch at most one cache-line for each string,
    // compare the prefixes, and only then move forward.
    sz_size_t a_head_length = 64 - ((sz_size_t)a % 64); // 63 or less.
    sz_size_t b_head_length = 64 - ((sz_size_t)b % 64); // 63 or less.
    a_head_length = a_head_length < a_length ? a_head_length : a_length;
    b_head_length = b_head_length < b_length ? b_head_length : b_length;
    sz_size_t head_length = a_head_length < b_head_length ? a_head_length : b_head_length;
    __mmask64 head_mask_m64 = sz_u64_mask_until_(head_length);
    a_vec.zmm = _mm512_maskz_loadu_epi8(head_mask_m64, a);
    b_vec.zmm = _mm512_maskz_loadu_epi8(head_mask_m64, b);
    __mmask64 mask_not_equal_m64 = _mm512_cmpneq_epi8_mask(a_vec.zmm, b_vec.zmm);
    if (mask_not_equal_m64 != 0) {
        // Reload from original memory (L1 cached) to avoid ZMM-to-stack spill.
        unsigned long long first_diff = _tzcnt_u64(mask_not_equal_m64);
        return sz_order_scalars_((sz_u8_t)a[first_diff], (sz_u8_t)b[first_diff]);
    }
    else if (head_length == a_length && head_length == b_length) { return sz_equal_k; }
    else { a += head_length, b += head_length, a_length -= head_length, b_length -= head_length; }

    // The rare case, when both string are very long.
    __mmask64 a_mask_m64, b_mask_m64;
    while ((a_length >= 64) & (b_length >= 64)) {
        a_vec.zmm = _mm512_loadu_si512(a);
        b_vec.zmm = _mm512_loadu_si512(b);
        mask_not_equal_m64 = _mm512_cmpneq_epi8_mask(a_vec.zmm, b_vec.zmm);
        if (mask_not_equal_m64 != 0) {
            // Reload from original memory (L1 cached) to avoid ZMM-to-stack spill.
            unsigned long long first_diff = _tzcnt_u64(mask_not_equal_m64);
            return sz_order_scalars_((sz_u8_t)a[first_diff], (sz_u8_t)b[first_diff]);
        }
        a += 64, b += 64, a_length -= 64, b_length -= 64;
    }

    // In most common scenarios at least one of the strings is under 64 bytes.
    if (a_length | b_length) {
        a_mask_m64 = sz_u64_clamp_mask_until_(a_length);
        b_mask_m64 = sz_u64_clamp_mask_until_(b_length);
        a_vec.zmm = _mm512_maskz_loadu_epi8(a_mask_m64, a);
        b_vec.zmm = _mm512_maskz_loadu_epi8(b_mask_m64, b);
        // Restrict the comparison to bytes valid in both strings. The masked loads zero out lanes
        // past each string's end, so an unmasked compare would see spurious mismatches against
        // those zeros in the longer string's tail and read out of bounds for the shorter one
        // (e.g. `sz_order_skylake_("\0baa", 4, "", 0)` would dereference `b[1]`).
        __mmask64 const common_mask_m64 = a_mask_m64 & b_mask_m64;
        mask_not_equal_m64 = _mm512_mask_cmpneq_epi8_mask(common_mask_m64, a_vec.zmm, b_vec.zmm);
        if (mask_not_equal_m64 != 0) {
            // Reload from original memory (L1 cached) to avoid ZMM-to-stack spill.
            unsigned long long first_diff = _tzcnt_u64(mask_not_equal_m64);
            return sz_order_scalars_((sz_u8_t)a[first_diff], (sz_u8_t)b[first_diff]);
        }
        // From logic perspective, the hardest cases are "abc\0" and "abc".
        // The result must be `sz_greater_k`, as the latter is shorter.
        else { return sz_order_scalars_(a_length, b_length); }
    }

    return sz_equal_k;
}

STRINGZILLA_INLINE sz_bool_t sz_equal_skylake_(sz_cptr_t a, sz_cptr_t b, sz_size_t length) {
    __mmask64 mask_m64;
    sz_u512_vec_t a_vec, b_vec;

    while (length >= 64) {
        a_vec.zmm = _mm512_loadu_si512(a);
        b_vec.zmm = _mm512_loadu_si512(b);
        mask_m64 = _mm512_cmpneq_epi8_mask(a_vec.zmm, b_vec.zmm);
        if (mask_m64 != 0) return sz_false_k;
        a += 64, b += 64, length -= 64;
    }

    if (length) {
        mask_m64 = sz_u64_mask_until_(length);
        a_vec.zmm = _mm512_maskz_loadu_epi8(mask_m64, a);
        b_vec.zmm = _mm512_maskz_loadu_epi8(mask_m64, b);
        // Reuse the same `mask_m64` variable to find the bit that doesn't match
        mask_m64 = _mm512_mask_cmpneq_epi8_mask(mask_m64, a_vec.zmm, b_vec.zmm);
        return (sz_bool_t)(mask_m64 == 0);
    }

    return sz_true_k;
}

#if STRINGZILLA_TARGET_SKYLAKE
#if STRINGZILLA_FAMILY_COMPARE

STRINGZILLA_API sz_status_t sz_order_skylake(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length,
                                             sz_ordering_t *ordering, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *ordering = sz_order_skylake_(a, a_length, b, b_length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_equal_skylake(sz_cptr_t a, sz_cptr_t b, sz_size_t length, sz_bool_t *equal,
                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *equal = sz_equal_skylake_(a, b, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_COMPARE

#endif // STRINGZILLA_TARGET_SKYLAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_SKYLAKE_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_COMPARE_SKYLAKE_H_
