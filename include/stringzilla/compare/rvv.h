/**
 *  @file include/stringzilla/compare/rvv.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief RISC-V Vector (RVV 1.0) backend for compare.
 *
 *  @sa c/stringzilla/compare.h
 */
#ifndef STRINGZILLA_COMPARE_RVV_H_
#define STRINGZILLA_COMPARE_RVV_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_RISCV64_
#if STRINGZILLA_ARCH_RISCV64_RVV_

#include "stringzilla/compare/serial.h" // `sz_equal_serial`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

STRINGZILLA_INLINE sz_bool_t sz_equal_rvv_(sz_cptr_t a, sz_cptr_t b, sz_size_t length) {
    sz_u8_t const *a_u8 = (sz_u8_t const *)a;
    sz_u8_t const *b_u8 = (sz_u8_t const *)b;
    while (length) {
        sz_size_t vector_length = __riscv_vsetvl_e8m8(length);
        vuint8m8_t a_u8m8 = __riscv_vle8_v_u8m8(a_u8, vector_length);
        vuint8m8_t b_u8m8 = __riscv_vle8_v_u8m8(b_u8, vector_length);
        vbool1_t not_equal_mask_b1 = __riscv_vmsne_vv_u8m8_b1(a_u8m8, b_u8m8, vector_length);
        // `vfirst` returns the index of the first set bit, or -1 if none is set.
        if (__riscv_vfirst_m_b1(not_equal_mask_b1, vector_length) >= 0) return sz_false_k;
        a_u8 += vector_length, b_u8 += vector_length, length -= vector_length;
    }
    return sz_true_k;
}

STRINGZILLA_INLINE sz_ordering_t sz_order_rvv_(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length) {
    sz_u8_t const *a_u8 = (sz_u8_t const *)a;
    sz_u8_t const *b_u8 = (sz_u8_t const *)b;
    // Scan the common prefix in `e8m8` strips; `vmsne` + `vfirst` locate the first differing byte natively, and
    // `vsetvl` folds the tail with no scalar remainder (mirrors `sz_equal_rvv` and the Skylake order).
    sz_size_t remaining = a_length < b_length ? a_length : b_length;
    while (remaining) {
        sz_size_t vector_length = __riscv_vsetvl_e8m8(remaining);
        vuint8m8_t a_u8m8 = __riscv_vle8_v_u8m8(a_u8, vector_length);
        vuint8m8_t b_u8m8 = __riscv_vle8_v_u8m8(b_u8, vector_length);
        vbool1_t not_equal_mask_b1 = __riscv_vmsne_vv_u8m8_b1(a_u8m8, b_u8m8, vector_length);
        long const first_difference = __riscv_vfirst_m_b1(not_equal_mask_b1, vector_length);
        // Order the two differing bytes, read back from the just-loaded (hot) cache line, as the Skylake order does.
        if (first_difference >= 0) return sz_order_scalars_(a_u8[first_difference], b_u8[first_difference]);
        a_u8 += vector_length, b_u8 += vector_length, remaining -= vector_length;
    }
    // Common prefix equal: the shorter string is the smaller one.
    return sz_order_scalars_(a_length, b_length);
}

#if STRINGZILLA_TARGET_RVV
#if STRINGZILLA_FAMILY_COMPARE

STRINGZILLA_API sz_status_t sz_equal_rvv(sz_cptr_t a, sz_cptr_t b, sz_size_t length, sz_bool_t *equal,
                                         sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *equal = sz_equal_rvv_(a, b, length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_order_rvv(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length,
                                         sz_ordering_t *ordering, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *ordering = sz_order_rvv_(a, a_length, b, b_length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_COMPARE

#endif // STRINGZILLA_TARGET_RVV

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_RISCV64_RVV_
#endif // STRINGZILLA_ARCH_RISCV64_

#endif // STRINGZILLA_COMPARE_RVV_H_
