/**
 *  @file include/stringzilla/utf8_normalize/neon.h
 *  @author Ash Vardanian
 *  @date June 14, 2026
 *  @brief NEON backend for the single-pass Unicode normalizer (NFD / NFC / NFKD / NFKC).
 *
 *  This backend overrides exactly one point of the shared engine: the scan primitive
 *  @c sz_utf8_normalize_classify_neon_, which locates the first non-inert byte for a form. The two
 *  public entry points, @c sz_utf8_normalize_neon and @c sz_utf8_find_denormalized_neon, reuse the
 *  force-inlined engines from <tt>serial.h</tt>, passing this scanner as the constant function address
 *  that devirtualizes the call.
 *
 *  The scanner is a clean port of the proven <tt>utf8_tokens/sz_utf8_find_denormalized_neon</tt> hot loop,
 *  a @c vqtbl4q_u8 lead-classify behind a 64-byte ASCII/inert gate with a cold per-codepoint exact
 *  verify, reading the unified <tt>utf8_normalize/tables.h</tt> record set in place of the legacy
 *  denormalization tables.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_NEON_H_
#define STRINGZILLA_UTF8_NORMALIZE_NEON_H_

#include "stringzilla/types.h" // `sz_cptr_t`

#if STRINGZILLA_ARCH_ARM64_
#if STRINGZILLA_ARCH_ARM64_NEON_

#include "stringzilla/utf8_normalize/serial.h"  // `sz_cptr_t`
#include "stringzilla/utf8_uncased_fold/neon.h" // `sz_utf8_uncased_fold_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+simd")
#endif

/**
 *  @brief NEON scan primitive: finds the first byte starting a non-inert codepoint for @p form.
 *
 *  Matches @c sz_utf8_normalize_classify_serial_ semantics, computed from the unified props trie.
 *  The hot loop uses a 64-byte superchunk gate plus a @c vqtbl4q_u8 lead-classify; the cold
 *  per-codepoint verify carries the combining class across chunks and reports each order or
 *  quick-check violation exactly.
 *
 *  @return The first such byte, or NULL.
 */
STRINGZILLA_INLINE uint8x16_t sz_utf8_normalize_classify_lead_neon_(uint8x16_t v_u8x16, uint8x16x4_t lut_u8x16x4,
                                                                    uint8x16_t flag_vec_u8x16) {
    uint8x16_t non_ascii_u8x16 = vcgeq_u8(v_u8x16, vdupq_n_u8(0x80));
    uint8x16_t continuation_u8x16 = vcltq_u8(vsubq_u8(v_u8x16, vdupq_n_u8(0x80)), vdupq_n_u8(0x40));
    uint8x16_t is_lead_u8x16 = vbicq_u8(non_ascii_u8x16, continuation_u8x16);
    uint8x16_t families_u8x16 = vqtbl4q_u8(lut_u8x16x4, vandq_u8(v_u8x16, vdupq_n_u8(0x3F)));
    return vandq_u8(vandq_u8(families_u8x16, flag_vec_u8x16), is_lead_u8x16);
}

/**
 *  @brief NEON scan primitive: finds the first byte starting a non-inert codepoint for @p form.
 *
 *  Matches @c sz_utf8_normalize_classify_serial_ semantics, computed from the unified props trie.
 *  The hot loop uses a 64-byte superchunk gate plus a @c vqtbl4q_u8 lead-classify, and the cold
 *  per-codepoint verify carries the combining class across chunks, reporting any order or
 *  quick-check violation exactly.
 *
 *  @return The first such byte, or NULL.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_neon_(sz_cptr_t text, sz_size_t length,
                                                                sz_normal_form_t form) {
    sz_u8_t const *ptr = (sz_u8_t const *)text;
    sz_u8_t const *const end = ptr + length;
    sz_u8_t const flag = sz_utf8_normalize_form_flag_(form);

    uint8x16x4_t lut_u8x16x4;
    lut_u8x16x4.val[0] = vld1q_u8(sz_utf8_normalize_lead_lut_ + 0);
    lut_u8x16x4.val[1] = vld1q_u8(sz_utf8_normalize_lead_lut_ + 16);
    lut_u8x16x4.val[2] = vld1q_u8(sz_utf8_normalize_lead_lut_ + 32);
    lut_u8x16x4.val[3] = vld1q_u8(sz_utf8_normalize_lead_lut_ + 48);
    uint8x16_t const flag_vec_u8x16 = vdupq_n_u8(flag);
    sz_u8_t previous_canonical_combining_class = 0;

    // 64-byte superchunk gate: one horizontal reduction per 64B for the (overwhelmingly
    // common) inert case. All-ASCII blocks skip with zero LUT work; otherwise the flagged-lead
    // OR is reduced once.
    while (ptr + 64 <= end) {
        uint8x16_t v0_u8x16 = vld1q_u8(ptr), v1_u8x16 = vld1q_u8(ptr + 16);
        uint8x16_t v2_u8x16 = vld1q_u8(ptr + 32), v3_u8x16 = vld1q_u8(ptr + 48);
        uint8x16_t any_u8x16 = vorrq_u8(vorrq_u8(v0_u8x16, v1_u8x16), vorrq_u8(v2_u8x16, v3_u8x16));
        if (vmaxvq_u8(any_u8x16) < 0x80) {
            ptr += 64, previous_canonical_combining_class = 0;
            continue;
        } // all 64 bytes ASCII: inert
        uint8x16_t flagged_u8x16 = vorrq_u8(
            vorrq_u8(sz_utf8_normalize_classify_lead_neon_(v0_u8x16, lut_u8x16x4, flag_vec_u8x16),
                     sz_utf8_normalize_classify_lead_neon_(v1_u8x16, lut_u8x16x4, flag_vec_u8x16)),
            vorrq_u8(sz_utf8_normalize_classify_lead_neon_(v2_u8x16, lut_u8x16x4, flag_vec_u8x16),
                     sz_utf8_normalize_classify_lead_neon_(v3_u8x16, lut_u8x16x4, flag_vec_u8x16)));
        if (vmaxvq_u8(flagged_u8x16) == 0) { // 64 bytes inert for the form
            ptr += 64, previous_canonical_combining_class = 0;
            while (ptr < end && sz_utf8_is_continuation_(*ptr)) ++ptr;
            continue;
        }
        // A candidate lead is somewhere in the block; verify exactly, codepoint by codepoint.
        sz_cptr_t violation = sz_utf8_normalize_verify_block_(&ptr, ptr + 64, end, flag,
                                                              &previous_canonical_combining_class);
        if (violation) return violation;
    }

    while (ptr + 16 <= end) {
        uint8x16_t v_u8x16 = vld1q_u8(ptr);
        // After a skip, realign to a codepoint boundary - a 16-byte step can land mid-sequence, and
        // the straddling codepoint's lead was already classified inert in the chunk we are leaving.
        if (vmaxvq_u8(v_u8x16) < 0x80) {
            ptr += 16, previous_canonical_combining_class = 0;
            while (ptr < end && sz_utf8_is_continuation_(*ptr)) ++ptr;
            continue; // all-ASCII: inert
        }
        // Lead bytes only (non-ASCII and not a 10xxxxxx continuation), classified via
        // the 64-entry LUT.
        uint8x16_t non_ascii_u8x16 = vcgeq_u8(v_u8x16, vdupq_n_u8(0x80));
        uint8x16_t continuation_u8x16 = vcltq_u8(vsubq_u8(v_u8x16, vdupq_n_u8(0x80)), vdupq_n_u8(0x40));
        uint8x16_t is_lead_u8x16 = vbicq_u8(non_ascii_u8x16, continuation_u8x16);
        uint8x16_t families_u8x16 = vqtbl4q_u8(lut_u8x16x4, vandq_u8(v_u8x16, vdupq_n_u8(0x3F)));
        uint8x16_t flagged_u8x16 = vandq_u8(vandq_u8(families_u8x16, flag_vec_u8x16), is_lead_u8x16);
        if (vmaxvq_u8(flagged_u8x16) == 0) { // no flagged lead: inert for form
            ptr += 16, previous_canonical_combining_class = 0;
            while (ptr < end && sz_utf8_is_continuation_(*ptr)) ++ptr;
            continue;
        }

        // The chunk has a possibly-non-inert lead; verify exactly, codepoint by codepoint.
        sz_cptr_t violation = sz_utf8_normalize_verify_block_(&ptr, ptr + 16, end, flag,
                                                              &previous_canonical_combining_class);
        if (violation) return violation;
    }

    // Tail (< 16 bytes), carrying the canonical combining class across the last chunk boundary.
    return sz_utf8_normalize_verify_block_(&ptr, end, end, flag, &previous_canonical_combining_class);
}

#if STRINGZILLA_TARGET_NEON
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_neon(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                   sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target, &sz_utf8_normalize_classify_neon_,
                                               &sz_utf8_uncased_fold_neon_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_neon(sz_cptr_t source, sz_size_t source_length,
                                                           sz_normal_form_t form, sz_cptr_t *match,
                                                           sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_neon_,
                                               &sz_utf8_uncased_fold_neon_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

#endif // STRINGZILLA_TARGET_NEON

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_ARM64_NEON_
#endif // STRINGZILLA_ARCH_ARM64_

#endif // STRINGZILLA_UTF8_NORMALIZE_NEON_H_
