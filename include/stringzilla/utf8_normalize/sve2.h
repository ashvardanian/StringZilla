/**
 *  @file include/stringzilla/utf8_normalize/sve2.h
 *  @author Ash Vardanian
 *  @date June 15, 2026
 *  @brief SVE2 backend for the single-pass Unicode normalizer (NFD / NFC / NFKD / NFKC).
 *
 *  The normalizer scanner is a 64-entry table lookup behind an ASCII/inert gate. SVE2's headline
 *  instruction @c svmatch matches against a 16-byte set, which does not help a 64-entry LUT
 *  scanner: there is no scalable equivalent that subsumes the four @c svtbl_u8 quadrants. So the
 *  SVE2 scan primitive @c sz_utf8_normalize_classify_sve2_ simply reuses the proven,
 *  vector-length-agnostic SVE body @c sz_utf8_normalize_classify_sve_. The two public entry points
 *  exist so SVE2-tier dispatch resolves to named @c _sve2 symbols, while the hot loop stays
 *  byte-for-byte identical to the SVE one.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_SVE2_H_
#define STRINGZILLA_UTF8_NORMALIZE_SVE2_H_

#include "stringzilla/types.h" // `sz_cptr_t`

#if STRINGZILLA_ARCH_ARM64_
#if STRINGZILLA_ARCH_ARM64_SVE2_

#include "stringzilla/utf8_normalize/serial.h"  // `sz_cptr_t`
#include "stringzilla/utf8_normalize/sve.h"     // `sz_utf8_normalize_classify_sve_`
#include "stringzilla/utf8_uncased_fold/sve2.h" // `sz_utf8_uncased_fold_sve2_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("+sve2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+sve2")
#endif

/**
 *  @brief SVE2 scan primitive: finds the first byte starting a non-inert codepoint for @p form.
 *
 *  Reuses the SVE kernel verbatim, because @c svmatch does not subsume the 64-entry LUT lookup.
 *
 *  @return The first such byte, or NULL.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_sve2_(sz_cptr_t text, sz_size_t length,
                                                                sz_normal_form_t form) {
    return sz_utf8_normalize_classify_sve_(text, length, form);
}

#if STRINGZILLA_TARGET_SVE2
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_sve2(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                   sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target, &sz_utf8_normalize_classify_sve2_,
                                               &sz_utf8_uncased_fold_sve2_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_sve2(sz_cptr_t source, sz_size_t source_length,
                                                           sz_normal_form_t form, sz_cptr_t *match,
                                                           sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_sve2_,
                                               &sz_utf8_uncased_fold_sve2_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

#endif // STRINGZILLA_TARGET_SVE2

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_ARM64_SVE2_
#endif // STRINGZILLA_ARCH_ARM64_

#endif // STRINGZILLA_UTF8_NORMALIZE_SVE2_H_
