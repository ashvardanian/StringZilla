/**
 *  @file include/stringzilla/utf8_normalize/icelake.h
 *  @author Ash Vardanian
 *  @date June 14, 2026
 *  @brief Ice Lake (AVX-512 VBMI/VBMI2/GFNI) backend for the single-pass Unicode normalizer.
 *
 *  Ice Lake reuses the Skylake scan skeleton, @c sz_utf8_normalize_scan_skylake_, and overrides
 *  only the lead classifier: a single AVX-512 VBMI @c _mm512_permutexvar_epi8 reads the 64-byte
 *  @c sz_utf8_normalize_lead_lut_ verbatim, replacing Skylake's four @c vpshufb + select. The
 *  scanner returns the first non-inert byte without compaction, so VBMI2 @c vpcompressb is unused;
 *  a GFNI affine classifier is a possible future micro-optimization, but a true 64-entry table is
 *  not affine, so @c vpermb is the right primitive.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_ICELAKE_H_
#define STRINGZILLA_UTF8_NORMALIZE_ICELAKE_H_

#include "stringzilla/types.h" // `sz_cptr_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_ICELAKE_

#include "stringzilla/utf8_normalize/serial.h"     // `sz_cptr_t`
#include "stringzilla/utf8_normalize/skylake.h"    // `sz_utf8_normalize_scan_skylake_`
#include "stringzilla/utf8_uncased_fold/icelake.h" // `sz_utf8_uncased_fold_icelake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__) && STRINGZILLA_HAS_CLANG_EVEX512_
#pragma clang attribute push(                                                                                  \
    __attribute__((target("avx,avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vbmi2,bmi,bmi2,evex512"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                          \
    __attribute__((target("avx,avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vbmi2,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512vbmi", "avx512vbmi2", "bmi", "bmi2")
#endif

/** 64-entry lead lookup in one AVX-512 VBMI @c vpermb, reading the shared LUT verbatim. */
STRINGZILLA_OUTLINED __mmask64 sz_utf8_normalize_lead_classify_vbmi_icelake_(__m512i bytes_u8x64, __mmask64 is_lead_m64,
                                                                             sz_u8_t form_flag) {
    __m512i index_u8x64 = _mm512_and_si512(bytes_u8x64, _mm512_set1_epi8(0x3F));
    __m512i table_u8x64 = _mm512_loadu_si512((void const *)sz_utf8_normalize_lead_lut_);
    __m512i families_u8x64 = _mm512_permutexvar_epi8(index_u8x64, table_u8x64);
    __mmask64 has_flag_m64 = _mm512_test_epi8_mask(families_u8x64, _mm512_set1_epi8((char)form_flag));
    return is_lead_m64 & has_flag_m64;
}

/** Ice Lake scan primitive: the Skylake skeleton with the single @c vpermb lead classifier. */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_icelake_(sz_cptr_t text, sz_size_t length,
                                                                   sz_normal_form_t form) {
    return sz_utf8_normalize_scan_skylake_(text, length, form, &sz_utf8_normalize_lead_classify_vbmi_icelake_);
}

#if STRINGZILLA_TARGET_ICELAKE
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_icelake(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                      sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target,
                                               &sz_utf8_normalize_classify_icelake_, &sz_utf8_uncased_fold_icelake_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_icelake(sz_cptr_t source, sz_size_t source_length,
                                                              sz_normal_form_t form, sz_cptr_t *match,
                                                              sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_icelake_,
                                               &sz_utf8_uncased_fold_icelake_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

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

#endif // STRINGZILLA_UTF8_NORMALIZE_ICELAKE_H_
