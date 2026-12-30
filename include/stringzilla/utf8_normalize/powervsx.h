/**
 *  @file include/stringzilla/utf8_normalize/powervsx.h
 *  @author Ash Vardanian
 *  @date June 15, 2026
 *  @brief IBM Power VSX 128-bit backend for the single-pass normalizer, NFD / NFC / NFKD / NFKC.
 *
 *  This backend overrides exactly one point of the shared engine: the scan primitive
 *  @c sz_utf8_normalize_classify_powervsx_, which locates the first non-inert byte for a form. The
 *  two public entry points, @c sz_utf8_normalize_powervsx and
 *  @c sz_utf8_find_denormalized_powervsx, reuse the force-inlined engines from <tt>serial.h</tt>, passing
 *  this scanner as the constant function address that devirtualizes the call.
 *
 *  The scanner mirrors the NEON and Skylake scanners over a 16-byte window: an all-ASCII gate
 *  behind one horizontal reduction, a lead-byte classify over the shared
 *  @c sz_utf8_normalize_lead_lut_, then the shared cold per-codepoint verify,
 *  @c sz_utf8_normalize_verify_block_, on any block that survives the gate. VSX has no 256-entry
 *  shuffle, so the 64-entry lookup is covered by two @c vec_perm selections, over lut[0..31] and
 *  lut[32..63], merged with @c vec_sel on bit 5 of the index. The LUT bytes load naturally:
 *  ppc64le is little-endian and @c vec_xl handles the load, so neither the table nor the window
 *  needs endian fixups.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_POWERVSX_H_
#define STRINGZILLA_UTF8_NORMALIZE_POWERVSX_H_

#include "stringzilla/types.h" // `sz_cptr_t`

#if STRINGZILLA_ARCH_PPC64_
#if STRINGZILLA_ARCH_PPC64_POWERVSX_

#include "stringzilla/utf8_normalize/serial.h" // `sz_cptr_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

/**
 *  @brief Power VSX scan primitive: the first byte starting a non-inert codepoint for @p form.
 *
 *  Matches @c sz_utf8_normalize_classify_serial_ semantics, computed from the unified props trie.
 *  The hot loop uses a 16-byte all-ASCII gate plus a @c vec_perm lead-classify, and the cold
 *  per-codepoint verify carries the combining class across chunks, reporting any order or
 *  quick-check violation exactly.
 *
 *  @return The first such byte, or NULL.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_powervsx_(sz_cptr_t text, sz_size_t length,
                                                                    sz_normal_form_t form) {
    sz_u8_t const *position = (sz_u8_t const *)text;
    sz_u8_t const *const end = position + length;
    sz_u8_t const form_flag = sz_utf8_normalize_form_flag_(form);
    sz_u8_t previous_canonical_combining_class = 0;

    __vector unsigned char const table_low_0_u8x16 = vec_xl(0, sz_utf8_normalize_lead_lut_ + 0);   // entries [0,15]
    __vector unsigned char const table_low_1_u8x16 = vec_xl(0, sz_utf8_normalize_lead_lut_ + 16);  // entries [16,31]
    __vector unsigned char const table_high_0_u8x16 = vec_xl(0, sz_utf8_normalize_lead_lut_ + 32); // entries [32,47]
    __vector unsigned char const table_high_1_u8x16 = vec_xl(0, sz_utf8_normalize_lead_lut_ + 48); // entries [48,63]
    __vector unsigned char const high_bit_u8x16 = vec_splats((unsigned char)0x80);
    __vector unsigned char const continuation_mask_u8x16 = vec_splats((unsigned char)0xC0);
    __vector unsigned char const continuation_pattern_u8x16 = vec_splats((unsigned char)0x80);
    __vector unsigned char const low_six_bits_u8x16 = vec_splats((unsigned char)0x3F);
    __vector unsigned char const quadrant_select_u8x16 = vec_splats((unsigned char)32);
    __vector unsigned char const form_flag_u8x16 = vec_splats((unsigned char)form_flag);
    __vector unsigned char const zero_u8x16 = vec_splats((unsigned char)0);

    while (position + 16 <= end) {
        __vector unsigned char bytes_u8x16 = vec_xl(0, position);
        // All-ASCII gate: one horizontal reduction per 16B for the (overwhelmingly
        // common) inert case.
        if (!vec_any_ge(bytes_u8x16, high_bit_u8x16)) {
            position += 16, previous_canonical_combining_class = 0;
            continue;
        }
        // Lead bytes only (non-ASCII and not a 10xxxxxx continuation), classified via
        // the 64-entry LUT.
        __vector unsigned char non_ascii_u8x16 = (__vector unsigned char)vec_cmpge(bytes_u8x16, high_bit_u8x16);
        __vector unsigned char continuation_u8x16 = (__vector unsigned char)vec_cmpeq(
            vec_and(bytes_u8x16, continuation_mask_u8x16), continuation_pattern_u8x16);
        __vector unsigned char is_lead_u8x16 = vec_andc(non_ascii_u8x16, continuation_u8x16);
        // 64-entry lookup: `vec_perm` selects from the 32-byte concatenation of its two table
        // operands by the low 5 bits of each index, so cover [0,31] and [32,63] with two `vec_perm`
        // over adjacent 16-entry quarters and merge on the index's bit 5 (>= 32) via `vec_sel`.
        __vector unsigned char index_u8x16 = vec_and(bytes_u8x16, low_six_bits_u8x16);
        __vector unsigned char families_low_u8x16 = vec_perm(table_low_0_u8x16, table_low_1_u8x16, index_u8x16);
        __vector unsigned char families_high_u8x16 = vec_perm(table_high_0_u8x16, table_high_1_u8x16, index_u8x16);
        __vector unsigned char select_high_u8x16 = (__vector unsigned char)vec_cmpge(index_u8x16,
                                                                                     quadrant_select_u8x16);
        __vector unsigned char families_u8x16 = vec_sel(families_low_u8x16, families_high_u8x16, select_high_u8x16);
        __vector unsigned char flagged_u8x16 = vec_and(
            is_lead_u8x16, (__vector unsigned char)vec_cmpgt(vec_and(families_u8x16, form_flag_u8x16), zero_u8x16));
        if (!vec_any_ne(flagged_u8x16, zero_u8x16)) { // 16 bytes inert for the form
            position += 16, previous_canonical_combining_class = 0;
            // Realign onto a codepoint boundary: a 16-byte step can land mid-sequence, and the
            // straddling codepoint's lead was already classified inert in the chunk we are leaving.
            while (position < end && sz_utf8_is_continuation_(*position)) ++position;
            continue;
        }
        // The chunk has a possibly-non-inert lead; verify exactly, codepoint by codepoint.
        sz_cptr_t violation = sz_utf8_normalize_verify_block_(&position, position + 16, end, form_flag,
                                                              &previous_canonical_combining_class);
        if (violation) return violation;
    }

    // Tail (< 16 bytes): the shared scalar verify carries the combining class across
    // the final boundary.
    return sz_utf8_normalize_verify_block_(&position, end, end, form_flag, &previous_canonical_combining_class);
}

#if STRINGZILLA_TARGET_POWERVSX
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_powervsx(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                       sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target,
                                               &sz_utf8_normalize_classify_powervsx_, &sz_utf8_uncased_fold_serial_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_powervsx(sz_cptr_t source, sz_size_t source_length,
                                                               sz_normal_form_t form, sz_cptr_t *match,
                                                               sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_powervsx_,
                                               &sz_utf8_uncased_fold_serial_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

#endif // STRINGZILLA_TARGET_POWERVSX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_PPC64_POWERVSX_
#endif // STRINGZILLA_ARCH_PPC64_

#endif // STRINGZILLA_UTF8_NORMALIZE_POWERVSX_H_
