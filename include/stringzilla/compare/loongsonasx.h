/**
 *  @file include/stringzilla/compare/loongsonasx.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief LoongArch LASX (256-bit) backend for compare.
 *
 *  @sa c/stringzilla/compare.h
 */
#ifndef STRINGZILLA_COMPARE_LOONGSONASX_H_
#define STRINGZILLA_COMPARE_LOONGSONASX_H_

#include "stringzilla/types.h"

#if STRINGZILLA_ARCH_LOONGARCH64_
#if STRINGZILLA_ARCH_LOONGARCH64_LOONGSONASX_

#include "stringzilla/compare/serial.h"

#if defined(__cplusplus)
extern "C" {
#endif

/*  LASX has no single "movemask" instruction. @c __lasx_xvmskltz_b collects the sign bit of
 *  every byte into a per-128-bit-lane 16-bit mask, deposited into word 0 for the low lane and
 *  word 4 for the high one. Recombining them yields the same 32-bit mask @c _mm256_movemask_epi8
 *  of AVX2 would produce, so the byte order matches and @c ctz and @c clz index bytes
 *  identically to the Haswell backend. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

STRINGZILLA_INLINE sz_u32_t sz_xvmovemask_b_compare_loongsonasx_(__m256i sign_extended) {
    __m256i collected_u8x32 = __lasx_xvmskltz_b(sign_extended);
    unsigned int low = __lasx_xvpickve2gr_wu(collected_u8x32, 0);
    unsigned int high = __lasx_xvpickve2gr_wu(collected_u8x32, 4);
    return (low & 0xFFFFu) | ((high & 0xFFFFu) << 16);
}

/*  The 128-bit LSX analog: @c __lsx_vmskltz_b packs the 16 byte sign bits into the low 16 bits of
 *  element 0, so a single GPR extraction yields the SSE-style 16-bit @c _mm_movemask_epi8 value.
 *  LSX is the natural fit for sub-32-byte inputs, where a 256-bit LASX register would be half-empty
 *  and a serial byte loop wastes the wide datapath the Loongson cores expose. */
STRINGZILLA_INLINE sz_u32_t sz_vmovemask_b_compare_lsx_(__m128i sign_extended) {
    return (unsigned int)__lsx_vpickve2gr_wu(__lsx_vmskltz_b(sign_extended), 0) & 0xFFFFu;
}

STRINGZILLA_INLINE sz_ordering_t sz_order_loongsonasx_(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b,
                                                       sz_size_t b_length) {
    //! Before optimizing this, read the "Operations Not Worth Optimizing" in Contributions Guide:
    //! https://github.com/ashvardanian/StringZilla/blob/main/CONTRIBUTING.md#general-performance-observations
    return sz_order_serial_(a, a_length, b, b_length);
}

#if STRINGZILLA_TARGET_LOONGSONASX

#if STRINGZILLA_FAMILY_COMPARE
STRINGZILLA_API sz_status_t sz_order_loongsonasx(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length,
                                                 sz_ordering_t *ordering, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *ordering = sz_order_loongsonasx_(a, a_length, b, b_length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_COMPARE

STRINGZILLA_INLINE sz_bool_t sz_equal_loongsonasx_(sz_cptr_t a, sz_cptr_t b, sz_size_t length) {

    if (length < 8) {
        sz_cptr_t const a_end = a + length;
        while (a != a_end && *a == *b) a++, b++;
        return (sz_bool_t)(a_end == a);
    }
    // Two overlapping 64-bit words cover everything in [8, 16] without a branch.
    else if (length <= 16) {
        sz_u64_t a_first_word = sz_u64_load(a).u64, b_first_word = sz_u64_load(b).u64;
        sz_u64_t a_second_word = sz_u64_load(a + length - 8).u64, b_second_word = sz_u64_load(b + length - 8).u64;
        return (sz_bool_t)((a_first_word == b_first_word) & (a_second_word == b_second_word));
    }
    // Two overlapping 128-bit LSX loads cover [17, 32]; LSX keeps the whole register busy on short
    // inputs instead of leaving half of a 256-bit LASX register idle.
    else if (length <= 32) {
        sz_u128_vec_t a_first_vec, b_first_vec, a_second_vec, b_second_vec;
        a_first_vec.lsx = __lsx_vld(a, 0);
        b_first_vec.lsx = __lsx_vld(b, 0);
        a_second_vec.lsx = __lsx_vld(a + length - 16, 0);
        b_second_vec.lsx = __lsx_vld(b + length - 16, 0);
        __m128i first_matches_u8x16 = __lsx_vseq_b(a_first_vec.lsx, b_first_vec.lsx);
        __m128i second_matches_u8x16 = __lsx_vseq_b(a_second_vec.lsx, b_second_vec.lsx);
        __m128i both_matches_u8x16 = __lsx_vand_v(first_matches_u8x16, second_matches_u8x16);
        return (sz_bool_t)(sz_vmovemask_b_compare_lsx_(both_matches_u8x16) == 0xFFFFu);
    }
    // Two interleaving 256-bit loads, as in the AVX2 backend, handle up to 64 bytes.
    else if (length <= 64) {
        sz_u256_vec_t a_first_vec, b_first_vec, a_second_vec, b_second_vec;
        a_first_vec.lasx = __lasx_xvld(a, 0);
        b_first_vec.lasx = __lasx_xvld(b, 0);
        a_second_vec.lasx = __lasx_xvld(a + length - 32, 0);
        b_second_vec.lasx = __lasx_xvld(b + length - 32, 0);
        __m256i first_matches_u8x32 = __lasx_xvseq_b(a_first_vec.lasx, b_first_vec.lasx);
        __m256i second_matches_u8x32 = __lasx_xvseq_b(a_second_vec.lasx, b_second_vec.lasx);
        __m256i both_matches_u8x32 = __lasx_xvand_v(first_matches_u8x32, second_matches_u8x32);
        return (sz_bool_t)(sz_xvmovemask_b_compare_loongsonasx_(both_matches_u8x32) == 0xFFFFFFFFu);
    }
    else {
        sz_size_t byte_index = 0;
        sz_u256_vec_t a_vec, b_vec;
        do {
            a_vec.lasx = __lasx_xvld(a + byte_index, 0);
            b_vec.lasx = __lasx_xvld(b + byte_index, 0);
            if (sz_xvmovemask_b_compare_loongsonasx_(__lasx_xvseq_b(a_vec.lasx, b_vec.lasx)) != 0xFFFFFFFFu)
                return sz_false_k;
            byte_index += 32;
        } while (byte_index + 32 <= length);
        a_vec.lasx = __lasx_xvld(a + length - 32, 0);
        b_vec.lasx = __lasx_xvld(b + length - 32, 0);
        return (sz_bool_t)(sz_xvmovemask_b_compare_loongsonasx_(__lasx_xvseq_b(a_vec.lasx, b_vec.lasx)) == 0xFFFFFFFFu);
    }
}

#if STRINGZILLA_FAMILY_COMPARE
STRINGZILLA_API sz_status_t sz_equal_loongsonasx(sz_cptr_t a, sz_cptr_t b, sz_size_t length, sz_bool_t *equal,
                                                 sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *equal = sz_equal_loongsonasx_(a, b, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_COMPARE

#endif // STRINGZILLA_TARGET_LOONGSONASX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_LOONGARCH64_LOONGSONASX_
#endif // STRINGZILLA_ARCH_LOONGARCH64_

#endif // STRINGZILLA_COMPARE_LOONGSONASX_H_
