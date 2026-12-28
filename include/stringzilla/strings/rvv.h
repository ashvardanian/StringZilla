/**
 *  @file include/stringzilla/strings/rvv.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief RISC-V Vector (RVV 1.0) backend for collections of strings.
 *
 *  @sa c/stringzilla/strings.h
 */
#ifndef STRINGZILLA_STRINGS_RVV_H_
#define STRINGZILLA_STRINGS_RVV_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_RISCV64_
#if STRINGZILLA_ARCH_RISCV64_RVV_

#include "stringzilla/find/rvv.h"           // `sz_find_byteset_rvv_`
#include "stringzilla/utf8_normalize/rvv.h" // `sz_utf8_normalize_rvv`, `sz_utf8_find_denormalized_rvv`
#include "stringzilla/strings/serial.h"     // `sz_strings_walks_t`

#if defined(__cplusplus)
extern "C" {
#endif

/*  The lookup gathers `lut[index[i]]` from memory with @c vluxei8, so every byte is a valid index
 *  at any @c VLEN, and the @c vsetvl loop covers every tail, leaving no serial path. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

STRINGZILLA_INLINE void sz_strings_lookup_bytes_rvv_(sz_ptr_t target, sz_cptr_t source, sz_size_t length,
                                                     char const lut[sz_at_least_(256)]) {
    sz_assert_no_overlap_(target, length, source, length);
    sz_u8_t *target_cursor = (sz_u8_t *)target;
    sz_u8_t const *source_cursor = (sz_u8_t const *)source;
    sz_u8_t const *lut_u8 = (sz_u8_t const *)lut;
    while (length) {
        sz_size_t vector_length = __riscv_vsetvl_e8m8(length);
        vuint8m8_t index_u8m8 = __riscv_vle8_v_u8m8(source_cursor, vector_length);
        vuint8m8_t result_u8m8 = __riscv_vluxei8_v_u8m8(lut_u8, index_u8m8, vector_length);
        __riscv_vse8_v_u8m8(target_cursor, result_u8m8, vector_length);
        target_cursor += vector_length, source_cursor += vector_length, length -= vector_length;
    }
}

/** The RVV stages. */
STRINGZILLA_INLINE sz_strings_walks_t sz_strings_walks_rvv_(void) {
    sz_strings_walks_t walks;
    walks.find_byteset = &sz_find_byteset_rvv_;
    walks.lookup_bytes = &sz_strings_lookup_bytes_rvv_;
    return walks;
}

#if STRINGZILLA_TARGET_RVV
#if STRINGZILLA_FAMILY_STRINGS

STRINGZILLA_API sz_status_t sz_strings_to_tape_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    return sz_strings_to_tape_with_(strings, order, count, tape, workspace, workspace_bytes);
}

STRINGZILLA_API sz_status_t sz_strings_to_rows_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                   sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    return sz_strings_to_rows_with_(strings, order, count, rows, longest);
}

STRINGZILLA_API sz_status_t sz_strings_escape_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                  sz_size_t count, sz_escape_kind_t kind, sz_strings_span_t const *tape,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_strings_walks_t const walks = sz_strings_walks_rvv_();
    return sz_strings_escape_with_(strings, order, count, kind, tape, workspace, workspace_bytes, &walks);
}

STRINGZILLA_API sz_status_t sz_strings_unescape_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_escape_kind_t kind,
                                                    sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_strings_walks_t const walks = sz_strings_walks_rvv_();
    return sz_strings_unescape_with_(strings, order, count, kind, tape, malformed_index, workspace, workspace_bytes,
                                     &walks);
}

STRINGZILLA_API sz_status_t sz_strings_lookup_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                  sz_size_t count, char const lut[sz_at_least_(256)],
                                                  sz_strings_span_t const *tape, void *workspace,
                                                  sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_strings_walks_t const walks = sz_strings_walks_rvv_();
    return sz_strings_lookup_with_(strings, order, count, lut, tape, workspace, workspace_bytes, &walks);
}

STRINGZILLA_API sz_status_t sz_strings_normalize_rvv(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_normal_form_t form,
                                                     sz_strings_span_t const *tape, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    return sz_strings_normalize_with_(strings, order, count, form, tape, workspace, workspace_bytes,
                                      &sz_utf8_normalize_rvv);
}
#endif // STRINGZILLA_FAMILY_STRINGS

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

#endif // STRINGZILLA_STRINGS_RVV_H_
