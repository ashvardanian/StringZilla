/**
 *  @file include/stringzilla/utf8_normalize/v128.h
 *  @author Ash Vardanian
 *  @date June 15, 2026
 *  @brief WebAssembly SIMD128 backend for the single-pass normalizer, NFD / NFC / NFKD / NFKC.
 *
 *  This backend overrides exactly one point of the shared engine: the scan primitive
 *  @c sz_utf8_normalize_classify_v128_, which locates the first non-inert byte for a form. The two
 *  public entry points, @c sz_utf8_normalize_v128 and @c sz_utf8_find_denormalized_v128, reuse the
 *  force-inlined engines from <tt>serial.h</tt>, passing this scanner as the constant function address
 *  that devirtualizes the call.
 *
 *  WASM SIMD128 is 16 bytes wide like NEON, but it has only a 16-entry @c wasm_i8x16_swizzle, so
 *  the 64-entry @c sz_utf8_normalize_lead_lut_ is split into 4x16 sub-tables selected by the high
 *  two bits of the index, via the @c sz_utf8_gather64_v128_ helper that the case-folding backend
 *  already uses. The hot loop runs an all-ASCII gate plus this lead-classify over one 16-byte
 *  window; any window that survives the gate is resolved by the shared cold per-codepoint verify,
 *  @c sz_utf8_normalize_verify_block_.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_V128_H_
#define STRINGZILLA_UTF8_NORMALIZE_V128_H_

#include "stringzilla/types.h" // `sz_cptr_t`

#if STRINGZILLA_ARCH_WASM_
#if STRINGZILLA_ARCH_WASM_V128_

#include "stringzilla/utf8_uncased_fold/v128.h" // `sz_utf8_gather64_v128_`, `sz_utf8_uncased_fold_v128_`
#include "stringzilla/utf8_normalize/serial.h"  // `sz_cptr_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif

#pragma region simd128

/**
 *  @brief SIMD128 scan primitive: finds the first byte starting a non-inert codepoint for @p form.
 *
 *  Matches @c sz_utf8_normalize_classify_serial_ semantics, computed from the unified props trie.
 *  The hot loop uses a 16-byte all-ASCII gate plus a 4x16-swizzle lead-classify; the cold
 *  per-codepoint verify carries the canonical combining class across windows and reports order or
 *  quick-check violations exactly.
 *
 *  @return The first such byte, or NULL.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_v128_(sz_cptr_t text, sz_size_t length,
                                                                sz_normal_form_t form) {
    sz_u8_t const *position = (sz_u8_t const *)text;
    sz_u8_t const *const end = position + length;
    sz_u8_t const form_flag = sz_utf8_normalize_form_flag_(form);
    sz_u8_t previous_canonical_combining_class = 0;

    v128_t const lut0_u8x16 = wasm_v128_load(sz_utf8_normalize_lead_lut_ + 0);
    v128_t const lut1_u8x16 = wasm_v128_load(sz_utf8_normalize_lead_lut_ + 16);
    v128_t const lut2_u8x16 = wasm_v128_load(sz_utf8_normalize_lead_lut_ + 32);
    v128_t const lut3_u8x16 = wasm_v128_load(sz_utf8_normalize_lead_lut_ + 48);
    v128_t const high_bit_u8x16 = wasm_u8x16_splat(0x80);
    v128_t const continuation_span_u8x16 = wasm_u8x16_splat(0x40);
    v128_t const low6_mask_u8x16 = wasm_u8x16_splat(0x3F);
    v128_t const flag_vector_u8x16 = wasm_u8x16_splat(form_flag);
    v128_t const zero_u8x16 = wasm_u8x16_splat(0);

    while (position + 16 <= end) {
        v128_t bytes_u8x16 = wasm_v128_load(position);

        // 16-byte all-ASCII gate: an inert window of single-byte runes skips with zero LUT work.
        v128_t non_ascii_u8x16 = wasm_u8x16_ge(bytes_u8x16, high_bit_u8x16);
        if (!wasm_v128_any_true(non_ascii_u8x16)) {
            position += 16, previous_canonical_combining_class = 0;
            continue;
        }

        // Lead bytes only (non-ASCII and not a 10xxxxxx continuation), classified via
        // the 64-entry LUT.
        v128_t continuation_u8x16 = wasm_u8x16_lt(wasm_i8x16_sub(bytes_u8x16, high_bit_u8x16), continuation_span_u8x16);
        v128_t is_lead_u8x16 = wasm_v128_andnot(non_ascii_u8x16, continuation_u8x16);
        v128_t index_u8x16 = wasm_v128_and(bytes_u8x16, low6_mask_u8x16);
        v128_t families_u8x16 = sz_utf8_gather64_v128_(lut0_u8x16, lut1_u8x16, lut2_u8x16, lut3_u8x16, index_u8x16);
        v128_t flagged_u8x16 = wasm_v128_and(
            is_lead_u8x16, wasm_i8x16_ne(wasm_v128_and(families_u8x16, flag_vector_u8x16), zero_u8x16));

        if (!wasm_v128_any_true(flagged_u8x16)) { // no flagged lead: inert for the form
            // After the skip, realign to a codepoint boundary - a 16-byte step can land
            // mid-sequence, and the straddling codepoint's lead was already classified inert in the
            // window we are leaving.
            position += 16, previous_canonical_combining_class = 0;
            while (position < end && sz_utf8_is_continuation_(*position)) ++position;
            continue;
        }

        // The window has a possibly-non-inert lead; verify exactly, codepoint by codepoint.
        sz_cptr_t violation = sz_utf8_normalize_verify_block_(&position, position + 16, end, form_flag,
                                                              &previous_canonical_combining_class);
        if (violation) return violation;
    }

    // Tail (< 16 bytes), carrying the canonical combining class across the last window boundary.
    return sz_utf8_normalize_verify_block_(&position, end, end, form_flag, &previous_canonical_combining_class);
}

#pragma endregion simd128

#if STRINGZILLA_TARGET_V128
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_v128(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                   sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target, &sz_utf8_normalize_classify_v128_,
                                               &sz_utf8_uncased_fold_v128_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_v128(sz_cptr_t source, sz_size_t source_length,
                                                           sz_normal_form_t form, sz_cptr_t *match,
                                                           sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_v128_,
                                               &sz_utf8_uncased_fold_v128_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

#endif // STRINGZILLA_TARGET_V128

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_WASM_V128_
#endif // STRINGZILLA_ARCH_WASM_

#endif // STRINGZILLA_UTF8_NORMALIZE_V128_H_
