/**
 *  @file include/stringzilla/utf8_normalize/skylake.h
 *  @author Ash Vardanian
 *  @date June 14, 2026
 *  @brief Skylake-X (AVX-512 F/BW/VL baseline) backend for the single-pass Unicode normalizer.
 *
 *  This is the AVX-512 baseline that Ice Lake reuses, never the reverse. It overrides exactly the
 *  scan primitive: a 64-byte all-ASCII gate via @c _mm512_movepi8_mask plus a lead-byte classify
 *  over the shared @c sz_utf8_normalize_lead_lut_, then the shared cold per-codepoint verify,
 *  @c sz_utf8_normalize_verify_block_.
 *
 *  The scanner skeleton @c sz_utf8_normalize_scan_skylake_ is parameterized over the lead-classify
 *  step via a force-inlined function pointer, the same devirtualization idiom the engines use.
 *  Skylake instantiates it with the @c vpshufb based 64-entry lookup, because Skylake lacks the
 *  AVX-512 VBMI @c vpermb; Ice Lake re-instantiates the same skeleton with a single @c vpermb. The
 *  scanner never compacts, returning the first non-inert byte instead, so AVX-512 VBMI2
 *  @c vpcompressb is irrelevant here.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_SKYLAKE_H_
#define STRINGZILLA_UTF8_NORMALIZE_SKYLAKE_H_

#include "stringzilla/types.h" // `sz_cptr_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_SKYLAKE_

#include "stringzilla/utf8_normalize/serial.h"     // `sz_cptr_t`
#include "stringzilla/utf8_uncased_fold/haswell.h" // `sz_utf8_uncased_fold_haswell_`, Skylake has none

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

/** Per-tier lead classifier: given a 64-byte vector, the lead mask, and the form flag, returns the
 *  mask of lanes that begin a candidate non-inert lead. It is the only step Ice Lake overrides. */
typedef __mmask64 (*sz_utf8_normalize_lead_classify_avx512_t_)(__m512i, __mmask64, sz_u8_t);

/** 64-entry lead lookup without AVX-512 VBMI: four per-128-lane @c vpshufb over the
 *  broadcast LUT quadrants, selected by the high two index bits, then <tt>families & flag</tt>
 *  picks out the requested form. */
STRINGZILLA_OUTLINED __mmask64 sz_utf8_normalize_lead_classify_shuffle_skylake_(__m512i bytes_u8x64,
                                                                                __mmask64 is_lead_m64,
                                                                                sz_u8_t form_flag) {
    __m512i index_u8x64 = _mm512_and_si512(bytes_u8x64, _mm512_set1_epi8(0x3F));
    __m512i low_nibble_u8x64 = _mm512_and_si512(index_u8x64, _mm512_set1_epi8(0x0F));
    // `srli_epi16` leaks the neighbouring byte's low bits into bits 4..7; index is in [0,63] so the
    // high two bits live in bits 0..1, and masking with 0x03 recovers `index >> 4` per byte.
    __m512i quadrant_u8x64 = _mm512_and_si512(_mm512_srli_epi16(index_u8x64, 4), _mm512_set1_epi8(0x03));
    __m512i table0_u8x64 = _mm512_broadcast_i32x4(_mm_loadu_si128((__m128i const *)(sz_utf8_normalize_lead_lut_ + 0)));
    __m512i table1_u8x64 = _mm512_broadcast_i32x4(_mm_loadu_si128((__m128i const *)(sz_utf8_normalize_lead_lut_ + 16)));
    __m512i table2_u8x64 = _mm512_broadcast_i32x4(_mm_loadu_si128((__m128i const *)(sz_utf8_normalize_lead_lut_ + 32)));
    __m512i table3_u8x64 = _mm512_broadcast_i32x4(_mm_loadu_si128((__m128i const *)(sz_utf8_normalize_lead_lut_ + 48)));
    __m512i families_u8x64 = _mm512_shuffle_epi8(table0_u8x64, low_nibble_u8x64);
    families_u8x64 = _mm512_mask_mov_epi8(families_u8x64, _mm512_cmpeq_epi8_mask(quadrant_u8x64, _mm512_set1_epi8(1)),
                                          _mm512_shuffle_epi8(table1_u8x64, low_nibble_u8x64));
    families_u8x64 = _mm512_mask_mov_epi8(families_u8x64, _mm512_cmpeq_epi8_mask(quadrant_u8x64, _mm512_set1_epi8(2)),
                                          _mm512_shuffle_epi8(table2_u8x64, low_nibble_u8x64));
    families_u8x64 = _mm512_mask_mov_epi8(families_u8x64, _mm512_cmpeq_epi8_mask(quadrant_u8x64, _mm512_set1_epi8(3)),
                                          _mm512_shuffle_epi8(table3_u8x64, low_nibble_u8x64));
    __mmask64 has_flag_m64 = _mm512_test_epi8_mask(families_u8x64, _mm512_set1_epi8((char)form_flag));
    return is_lead_m64 & has_flag_m64;
}

/** Shared AVX-512 scan skeleton: a 64-byte all-ASCII gate, lead-classify via @p classify, then the
 *  shared scalar verify on any block that survives the gate. Ice Lake reuses this verbatim. */
STRINGZILLA_INLINE sz_cptr_t sz_utf8_normalize_scan_skylake_(sz_cptr_t text, sz_size_t length, sz_normal_form_t form,
                                                             sz_utf8_normalize_lead_classify_avx512_t_ classify) {
    sz_u8_t const *position = (sz_u8_t const *)text;
    sz_u8_t const *const end = position + length;
    sz_u8_t const form_flag = sz_utf8_normalize_form_flag_(form);
    sz_u8_t previous_canonical_combining_class = 0;

    while (position + 64 <= end) {
        __m512i bytes_u8x64 = _mm512_loadu_si512((void const *)position);
        __mmask64 non_ascii_m64 = _mm512_movepi8_mask(bytes_u8x64);
        if (non_ascii_m64 == 0) { // all 64 bytes ASCII: inert
            position += 64, previous_canonical_combining_class = 0;
            continue;
        }
        __mmask64 continuation_m64 = _mm512_cmpeq_epi8_mask(_mm512_and_si512(bytes_u8x64, _mm512_set1_epi8((char)0xC0)),
                                                            _mm512_set1_epi8((char)0x80));
        __mmask64 is_lead_m64 = non_ascii_m64 & ~continuation_m64;
        __mmask64 flagged_m64 = classify(bytes_u8x64, is_lead_m64, form_flag);
        if (flagged_m64 == 0) { // 64 bytes inert for the form: skip, then realign onto a codepoint boundary
            position += 64, previous_canonical_combining_class = 0;
            while (position < end && sz_utf8_is_continuation_(*position)) ++position;
            continue;
        }
        sz_cptr_t violation = sz_utf8_normalize_verify_block_(&position, position + 64, end, form_flag,
                                                              &previous_canonical_combining_class);
        if (violation) return violation;
    }
    // Tail (< 64 bytes): the shared scalar verify carries the combining class across
    // the final boundary.
    return sz_utf8_normalize_verify_block_(&position, end, end, form_flag, &previous_canonical_combining_class);
}

/** Skylake scan primitive: the first byte beginning a non-inert codepoint for
 *  @p form, else NULL. */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_skylake_(sz_cptr_t text, sz_size_t length,
                                                                   sz_normal_form_t form) {
    return sz_utf8_normalize_scan_skylake_(text, length, form, &sz_utf8_normalize_lead_classify_shuffle_skylake_);
}

#if STRINGZILLA_TARGET_SKYLAKE
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_skylake(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                      sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target,
                                               &sz_utf8_normalize_classify_skylake_, &sz_utf8_uncased_fold_haswell_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_skylake(sz_cptr_t source, sz_size_t source_length,
                                                              sz_normal_form_t form, sz_cptr_t *match,
                                                              sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_skylake_,
                                               &sz_utf8_uncased_fold_haswell_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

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

#endif // STRINGZILLA_UTF8_NORMALIZE_SKYLAKE_H_
