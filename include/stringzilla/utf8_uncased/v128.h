/**
 *  @file include/stringzilla/utf8_uncased/v128.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief WebAssembly SIMD128 uncased UTF-8 search, comparison & invariance backend.
 *
 *  @sa c/stringzilla/utf8_uncased.h
 */
#ifndef STRINGZILLA_UTF8_UNCASED_V128_H_
#define STRINGZILLA_UTF8_UNCASED_V128_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_WASM_
#if STRINGZILLA_ARCH_WASM_V128_

#include "stringzilla/find/v128.h"              // `sz_find_v128_`
#include "stringzilla/utf8_uncased_fold/v128.h" // `sz_ascii_fold_v128_`, `sz_utf8_in_range_v128_`
#include "stringzilla/utf8_uncased/serial.h"    // `sz_utf8_uncased_rune_safe_western_europe_k`

#if defined(__cplusplus)
extern "C" {
#endif

/*  The uncased substring search mirrors the NEON/RVV port: a scripted driver walks the haystack in
 *  32-byte chunks; each script supplies a @c fold callback, which case-folds a length-preserving
 *  chunk in place with one folded byte per source byte, and an @c alarm callback, which flags
 *  length-changing folds like ß → ss, ligatures, and Kelvin. Clean chunks are folded and
 *  probe-filtered: four needle bytes are broadcast and compared at their offsets, AND-ed, and
 *  walked low-to-high; each survivor re-checks its folded window and defers to the value-exact
 *  serial @ref sz_utf8_uncased_verify_match_. Alarmed chunks and the sub-window tail go to the
 *  serial danger-zone scanner. The fold math is the length-preserving subset of
 *  `utf8_uncased_fold/v128.h`; the cross-chunk predecessor and successor are read straight from the
 *  padded chunk buffer, so every byte folds with its real neighbours. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif

#pragma region Helpers

/** Slide-up carrying a real predecessor across windows: <tt>result[0] = carry</tt> and
 *  <tt>result[i] = vector[i - 1]</tt>. */
STRINGZILLA_INLINE v128_t sz_utf8_uncased_previous_u8x16_v128_(v128_t vector_u8x16, sz_u8_t carry) {
    return wasm_i8x16_shuffle(vector_u8x16, wasm_i8x16_splat((sz_i8_t)carry), 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                              12, 13, 14);
}

/** 0/1 byte (not 0xFF): 1 where <tt>bytes == value</tt>. */
STRINGZILLA_INLINE v128_t sz_utf8_uncased_equals_u8x16_v128_(v128_t bytes_u8x16, sz_u8_t value) {
    return wasm_v128_and(wasm_i8x16_eq(bytes_u8x16, wasm_i8x16_splat((sz_i8_t)value)), wasm_i8x16_splat(1));
}

/** 0/1 byte: 1 where @p bytes_u8x16 lies in <tt>[start, start + length)</tt>. */
STRINGZILLA_INLINE v128_t sz_utf8_uncased_in_range_u8x16_v128_(v128_t bytes_u8x16, sz_u8_t start, sz_u8_t length) {
    return wasm_v128_and(sz_utf8_in_range_v128_(bytes_u8x16, start, length), wasm_i8x16_splat(1));
}

/** Zero a scratch buffer then copy @p length bytes, so folds and alarms can read one byte past. */
STRINGZILLA_INLINE sz_u8_t const *sz_utf8_uncased_load_padded_u8x16_v128_(sz_cptr_t source, sz_size_t length,
                                                                          sz_u8_t *buffer, sz_size_t buffer_capacity) {
    for (sz_size_t byte_index = 0; byte_index < buffer_capacity; ++byte_index) buffer[byte_index] = 0;
    for (sz_size_t byte_index = 0; byte_index < length; ++byte_index) buffer[byte_index] = (sz_u8_t)source[byte_index];
    return buffer;
}

/** C4/C5/C6 +1 parity delta for the continuation byte's low 6 bits, irregular flag kept. */
STRINGZILLA_INLINE v128_t sz_utf8_uncased_latin_delta_u8x16_v128_(v128_t source_u8x16, v128_t after_c4_u8x16,
                                                                  v128_t after_c5_u8x16, v128_t after_c6_u8x16,
                                                                  v128_t is_continuation_u8x16) {
    v128_t low6_u8x16 = wasm_v128_and(source_u8x16, wasm_i8x16_splat(0x3F));
    v128_t c4_u8x16 = sz_utf8_gather64_v128_(wasm_v128_load(&sz_utf8_fold_latin_c4_deltas_v128_[0]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c4_deltas_v128_[16]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c4_deltas_v128_[32]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c4_deltas_v128_[48]), low6_u8x16);
    v128_t c5_u8x16 = sz_utf8_gather64_v128_(wasm_v128_load(&sz_utf8_fold_latin_c5_deltas_v128_[0]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c5_deltas_v128_[16]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c5_deltas_v128_[32]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c5_deltas_v128_[48]), low6_u8x16);
    v128_t c6_u8x16 = sz_utf8_gather64_v128_(wasm_v128_load(&sz_utf8_fold_latin_c6_deltas_v128_[0]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c6_deltas_v128_[16]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c6_deltas_v128_[32]),
                                             wasm_v128_load(&sz_utf8_fold_latin_c6_deltas_v128_[48]), low6_u8x16);
    v128_t delta_u8x16 = wasm_i8x16_splat(0);
    delta_u8x16 = wasm_v128_bitselect(c4_u8x16, delta_u8x16, after_c4_u8x16);
    delta_u8x16 = wasm_v128_bitselect(c5_u8x16, delta_u8x16, after_c5_u8x16);
    delta_u8x16 = wasm_v128_bitselect(c6_u8x16, delta_u8x16, after_c6_u8x16);
    return wasm_v128_and(delta_u8x16, is_continuation_u8x16);
}

/** A 16-byte fold window: the chunk at <tt>text + position</tt> plus its cross-boundary neighbours. */
typedef struct {

    /** The 16 bytes at <tt>text + position</tt>. */
    v128_t source_u8x16;

    /** @c source_u8x16 slid up one lane, with the real predecessor byte, or zero at the start. */
    v128_t previous_u8x16;

    /** @c source_u8x16 slid down one lane, carrying the real successor byte. */
    v128_t next_u8x16;
} sz_utf8_uncased_window_v128_t;

/** Loads the fold window at <tt>text + position</tt>, reading a byte on each side of it too. */
STRINGZILLA_INLINE sz_utf8_uncased_window_v128_t sz_utf8_uncased_load_window_u8x16_v128_(sz_u8_t const *text,
                                                                                         sz_size_t position) {
    sz_utf8_uncased_window_v128_t window;
    window.source_u8x16 = wasm_v128_load(text + position);
    window.previous_u8x16 = sz_utf8_uncased_previous_u8x16_v128_(window.source_u8x16,
                                                                 position > 0 ? text[position - 1] : 0);
    window.next_u8x16 = sz_utf8_slide1down_v128_(window.source_u8x16, text[position + 16]);
    return window;
}

#pragma endregion Helpers

#pragma region Script Folds

STRINGZILLA_INLINE void sz_utf8_uncased_search_ascii_fold_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                      sz_u8_t *folded) {
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_size_t window = length - position < 16 ? length - position : 16;
        sz_store_partial_v128_((sz_ptr_t)(folded + position), sz_ascii_fold_v128_(wasm_v128_load(text + position)),
                               window);
    }
}

STRINGZILLA_INLINE void sz_utf8_uncased_search_western_europe_fold_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                               sz_u8_t *folded) {
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_size_t window = length - position < 16 ? length - position : 16;
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        v128_t after_c3_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC3));
        v128_t folded_u8x16 = sz_ascii_fold_v128_(source_u8x16);
        v128_t latin1_range_u8x16 = sz_utf8_in_range_v128_(source_u8x16, 0x80, 0x1F);
        v128_t is_latin1_upper_u8x16 = wasm_v128_andnot(wasm_v128_and(after_c3_u8x16, latin1_range_u8x16),
                                                        wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0x97)));
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, is_latin1_upper_u8x16, 0x20);
        v128_t eszett_lead_u8x16 = wasm_v128_and(wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xC3)),
                                                 wasm_i8x16_eq(next_u8x16, wasm_i8x16_splat((sz_i8_t)0x9F)));
        v128_t eszett_second_u8x16 = wasm_v128_and(after_c3_u8x16,
                                                   wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0x9F)));
        folded_u8x16 = wasm_v128_bitselect(wasm_i8x16_splat('s'), folded_u8x16,
                                           wasm_v128_or(eszett_lead_u8x16, eszett_second_u8x16));
        sz_store_partial_v128_((sz_ptr_t)(folded + position), folded_u8x16, window);
    }
}

STRINGZILLA_INLINE void sz_utf8_uncased_search_central_europe_fold_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                               sz_u8_t *folded) {
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_size_t window = length - position < 16 ? length - position : 16;
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        sz_unused_(next_u8x16);
        v128_t is_continuation_u8x16 = wasm_i8x16_eq(wasm_v128_and(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xC0)),
                                                     wasm_i8x16_splat((sz_i8_t)0x80));
        v128_t after_c3_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC3));
        v128_t after_c4_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC4));
        v128_t after_c5_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC5));
        v128_t folded_u8x16 = sz_ascii_fold_v128_(source_u8x16);
        v128_t latin1_range_u8x16 = sz_utf8_in_range_v128_(source_u8x16, 0x80, 0x1F);
        v128_t is_latin1_upper_u8x16 = wasm_v128_andnot(wasm_v128_and(after_c3_u8x16, latin1_range_u8x16),
                                                        wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0x97)));
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, is_latin1_upper_u8x16, 0x20);
        v128_t delta_u8x16 = sz_utf8_uncased_latin_delta_u8x16_v128_(source_u8x16, after_c4_u8x16, after_c5_u8x16,
                                                                     wasm_i8x16_splat(0), is_continuation_u8x16);
        folded_u8x16 = wasm_i8x16_add(folded_u8x16, wasm_v128_and(delta_u8x16, wasm_i8x16_splat(0x01)));
        sz_store_partial_v128_((sz_ptr_t)(folded + position), folded_u8x16, window);
    }
}

STRINGZILLA_INLINE void sz_utf8_uncased_search_cyrillic_fold_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                         sz_u8_t *folded) {
    static sz_align_(16) sz_u8_t const offsets[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0x10, 0x20, 0xE0, 0, 0, 0, 0, 0};
    v128_t offsets_lut_u8x16 = wasm_v128_load(offsets);
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_size_t window = length - position < 16 ? length - position : 16;
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        v128_t after_d0_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xD0));
        v128_t is_d0_u8x16 = wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xD0));
        v128_t folded_u8x16 = sz_ascii_fold_v128_(source_u8x16);
        v128_t offset_u8x16 = wasm_v128_and(wasm_i8x16_swizzle(offsets_lut_u8x16, wasm_u8x16_shr(source_u8x16, 4)),
                                            after_d0_u8x16);
        folded_u8x16 = wasm_i8x16_add(folded_u8x16, offset_u8x16);
        v128_t needs_d1_u8x16 = wasm_v128_and(is_d0_u8x16,
                                              wasm_v128_or(sz_utf8_in_range_v128_(next_u8x16, 0x80, 0x10),
                                                           sz_utf8_in_range_v128_(next_u8x16, 0xA0, 0x10)));
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, needs_d1_u8x16, 1);
        sz_store_partial_v128_((sz_ptr_t)(folded + position), folded_u8x16, window);
    }
}

STRINGZILLA_INLINE void sz_utf8_uncased_search_greek_fold_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                      sz_u8_t *folded) {
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_size_t window = length - position < 16 ? length - position : 16;
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        v128_t is_continuation_u8x16 = wasm_i8x16_eq(wasm_v128_and(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xC0)),
                                                     wasm_i8x16_splat((sz_i8_t)0x80));
        v128_t after_ce_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xCE));
        v128_t after_cf_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xCF));
        v128_t after_c2_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC2));
        v128_t is_ce_lead_u8x16 = wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xCE));
        v128_t after_ce_cont_u8x16 = wasm_v128_and(after_ce_u8x16, is_continuation_u8x16);
        v128_t folded_u8x16 = sz_ascii_fold_v128_(source_u8x16);

        v128_t ce_delta_u8x16 = wasm_v128_and(
            sz_utf8_gather64_v128_(wasm_v128_load(&sz_utf8_uncased_greek_ce_deltas_lut_[0]),
                                   wasm_v128_load(&sz_utf8_uncased_greek_ce_deltas_lut_[16]),
                                   wasm_v128_load(&sz_utf8_uncased_greek_ce_deltas_lut_[32]),
                                   wasm_v128_load(&sz_utf8_uncased_greek_ce_deltas_lut_[48]),
                                   wasm_v128_and(source_u8x16, wasm_i8x16_splat(0x3F))),
            after_ce_cont_u8x16);
        folded_u8x16 = wasm_i8x16_add(folded_u8x16, ce_delta_u8x16);

        v128_t final_sigma_u8x16 = wasm_v128_and(after_cf_u8x16,
                                                 wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0x82)));
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, final_sigma_u8x16, 0x01);
        v128_t micro_second_u8x16 = wasm_v128_and(after_c2_u8x16,
                                                  wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xB5)));
        folded_u8x16 = wasm_v128_bitselect(wasm_i8x16_splat((sz_i8_t)0xBC), folded_u8x16, micro_second_u8x16);

        // Lead rewrites computed directly from the lead + its `next` byte (cross-window safe).
        v128_t next_promote_u8x16 = sz_utf8_gather64_v128_(wasm_v128_load(&sz_utf8_uncased_greek_ce_promotes_lut_[0]),
                                                           wasm_v128_load(&sz_utf8_uncased_greek_ce_promotes_lut_[16]),
                                                           wasm_v128_load(&sz_utf8_uncased_greek_ce_promotes_lut_[32]),
                                                           wasm_v128_load(&sz_utf8_uncased_greek_ce_promotes_lut_[48]),
                                                           wasm_v128_and(next_u8x16, wasm_i8x16_splat(0x3F)));
        next_promote_u8x16 = wasm_v128_and(next_promote_u8x16, sz_utf8_in_range_v128_(next_u8x16, 0x80, 0x40));
        v128_t promote_lead_u8x16 = wasm_v128_and(is_ce_lead_u8x16,
                                                  wasm_i8x16_ne(next_promote_u8x16, wasm_i8x16_splat(0)));
        v128_t micro_lead_u8x16 = wasm_v128_and(wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xC2)),
                                                wasm_i8x16_eq(next_u8x16, wasm_i8x16_splat((sz_i8_t)0xB5)));
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, promote_lead_u8x16, 0x01);
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, micro_lead_u8x16, 0x0C);
        sz_store_partial_v128_((sz_ptr_t)(folded + position), folded_u8x16, window);
    }
}

STRINGZILLA_INLINE void sz_utf8_uncased_search_armenian_fold_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                         sz_u8_t *folded) {
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_size_t window = length - position < 16 ? length - position : 16;
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        v128_t is_d4_u8x16 = wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xD4));
        v128_t is_d5_u8x16 = wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xD5));
        v128_t after_d4_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xD4));
        v128_t after_d5_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xD5));
        v128_t folded_u8x16 = sz_ascii_fold_v128_(source_u8x16);
        v128_t d4_second_u8x16 = wasm_v128_and(after_d4_u8x16, sz_utf8_in_range_v128_(source_u8x16, 0xB1, 0x0F));
        v128_t d5_plus30_u8x16 = wasm_v128_and(after_d5_u8x16, sz_utf8_in_range_v128_(source_u8x16, 0x80, 0x10));
        v128_t d5_minus10_u8x16 = wasm_v128_and(after_d5_u8x16, sz_utf8_in_range_v128_(source_u8x16, 0x90, 0x07));
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, wasm_v128_or(d4_second_u8x16, d5_minus10_u8x16), 0xF0);
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, d5_plus30_u8x16, 0x30);
        v128_t promotes_d4_u8x16 = wasm_v128_and(is_d4_u8x16, sz_utf8_in_range_v128_(next_u8x16, 0xB1, 0x0F));
        v128_t promotes_d5_u8x16 = wasm_v128_and(is_d5_u8x16, sz_utf8_in_range_v128_(next_u8x16, 0x90, 0x07));
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, wasm_v128_or(promotes_d4_u8x16, promotes_d5_u8x16), 0x01);
        sz_store_partial_v128_((sz_ptr_t)(folded + position), folded_u8x16, window);
    }
}

STRINGZILLA_INLINE void sz_utf8_uncased_search_vietnamese_fold_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                           sz_u8_t *folded) {
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_size_t window = length - position < 16 ? length - position : 16;
        v128_t source_u8x16 = wasm_v128_load(text + position);
        v128_t previous_u8x16 = sz_utf8_uncased_previous_u8x16_v128_(source_u8x16,
                                                                     position > 0 ? text[position - 1] : 0);
        v128_t previous2_u8x16 = sz_utf8_uncased_previous_u8x16_v128_(previous_u8x16,
                                                                      position > 1 ? text[position - 2] : 0);
        v128_t is_continuation_u8x16 = wasm_i8x16_eq(wasm_v128_and(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xC0)),
                                                     wasm_i8x16_splat((sz_i8_t)0x80));
        v128_t after_c3_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC3));
        v128_t after_c4_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC4));
        v128_t after_c5_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC5));
        v128_t after_c6_u8x16 = wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC6));
        v128_t folded_u8x16 = sz_ascii_fold_v128_(source_u8x16);
        v128_t latin1_range_u8x16 = sz_utf8_in_range_v128_(source_u8x16, 0x80, 0x1F);
        v128_t is_latin1_upper_u8x16 = wasm_v128_andnot(wasm_v128_and(after_c3_u8x16, latin1_range_u8x16),
                                                        wasm_i8x16_eq(source_u8x16, wasm_i8x16_splat((sz_i8_t)0x97)));
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, is_latin1_upper_u8x16, 0x20);
        v128_t delta_u8x16 = sz_utf8_uncased_latin_delta_u8x16_v128_(source_u8x16, after_c4_u8x16, after_c5_u8x16,
                                                                     after_c6_u8x16, is_continuation_u8x16);
        folded_u8x16 = wasm_i8x16_add(folded_u8x16, wasm_v128_and(delta_u8x16, wasm_i8x16_splat(0x01)));
        v128_t after_e1_pair_u8x16 = wasm_v128_and(wasm_i8x16_eq(previous2_u8x16, wasm_i8x16_splat((sz_i8_t)0xE1)),
                                                   sz_utf8_in_range_v128_(previous_u8x16, 0xB8, 0x04));
        v128_t third_even_u8x16 = wasm_i8x16_eq(wasm_v128_and(source_u8x16, wasm_i8x16_splat(0x01)),
                                                wasm_i8x16_splat(0));
        v128_t excluded_third_u8x16 = wasm_v128_and(wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xBA)),
                                                    sz_utf8_in_range_v128_(source_u8x16, 0x96, 0x0A));
        v128_t fold_e1_u8x16 = wasm_v128_and(after_e1_pair_u8x16,
                                             wasm_v128_and(third_even_u8x16, is_continuation_u8x16));
        fold_e1_u8x16 = wasm_v128_andnot(fold_e1_u8x16, excluded_third_u8x16);
        folded_u8x16 = sz_utf8_masked_add_v128_(folded_u8x16, fold_e1_u8x16, 0x01);
        sz_store_partial_v128_((sz_ptr_t)(folded + position), folded_u8x16, window);
    }
}

#pragma endregion Script Folds

#pragma region Script Alarms

/** Keeps the dangers whose lead byte, one lane before, may hide the needle's folded window. */
STRINGZILLA_INLINE v128_t sz_utf8_uncased_mask_relevant_u8x16_v128_(v128_t danger_u8x16, v128_t previous_u8x16,
                                                                    v128_t relevant_leads_u8x16) {
    v128_t nibbles_u8x16 = wasm_v128_and(previous_u8x16, wasm_i8x16_splat(0x0F));
    return wasm_v128_and(danger_u8x16, wasm_i8x16_swizzle(relevant_leads_u8x16, nibbles_u8x16));
}

STRINGZILLA_INLINE int sz_utf8_uncased_search_western_europe_alarm_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                               v128_t relevant_leads_u8x16) {
    v128_t any_danger_u8x16 = wasm_i8x16_splat(0);
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        v128_t after_c3_u8x16 = sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xC3);
        v128_t after_c5_u8x16 = sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xC5);
        v128_t danger_u8x16 = wasm_v128_and(wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xBA),
                                                          sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE1)),
                                            sz_utf8_uncased_in_range_u8x16_v128_(next_u8x16, 0x96, 0x09));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x84),
                                                      sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE2)),
                                        wasm_v128_or(sz_utf8_uncased_equals_u8x16_v128_(next_u8x16, 0xAA),
                                                     sz_utf8_uncased_equals_u8x16_v128_(next_u8x16, 0xAB))));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xAC),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xEF)));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(after_c5_u8x16, sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xBF)));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(after_c5_u8x16, sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB8)));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(after_c3_u8x16, sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x9F)));
        danger_u8x16 = sz_utf8_uncased_mask_relevant_u8x16_v128_(danger_u8x16, previous_u8x16, relevant_leads_u8x16);
        any_danger_u8x16 = wasm_v128_or(any_danger_u8x16, danger_u8x16);
    }
    return wasm_v128_any_true(any_danger_u8x16);
}

STRINGZILLA_INLINE int sz_utf8_uncased_search_central_europe_alarm_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                               v128_t relevant_leads_u8x16) {
    v128_t any_danger_u8x16 = wasm_i8x16_splat(0);
    for (sz_size_t position = 0; position < length; position += 16) {
        v128_t source_u8x16 = wasm_v128_load(text + position);
        v128_t previous_u8x16 = sz_utf8_uncased_previous_u8x16_v128_(source_u8x16,
                                                                     position > 0 ? text[position - 1] : 0);
        v128_t after_c3_u8x16 = sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xC3);
        v128_t after_c4_u8x16 = sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xC4);
        v128_t after_c5_u8x16 = sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xC5);
        v128_t danger_u8x16 = wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x84),
                                            sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE2));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(after_c3_u8x16, sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x9F)));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(after_c4_u8x16, sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB0)));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(after_c4_u8x16, sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xBF)));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(after_c5_u8x16, sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xBF)));
        danger_u8x16 = wasm_v128_or(
            danger_u8x16, wasm_v128_and(after_c5_u8x16, sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB8)));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xAC),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xEF)));
        danger_u8x16 = sz_utf8_uncased_mask_relevant_u8x16_v128_(danger_u8x16, previous_u8x16, relevant_leads_u8x16);
        any_danger_u8x16 = wasm_v128_or(any_danger_u8x16, danger_u8x16);
    }
    return wasm_v128_any_true(any_danger_u8x16);
}

STRINGZILLA_INLINE int sz_utf8_uncased_search_cyrillic_alarm_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                         v128_t relevant_leads_u8x16) {
    v128_t any_danger_u8x16 = wasm_i8x16_splat(0);
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        v128_t danger_u8x16 = wasm_v128_and(wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB2),
                                                          sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE1)),
                                            sz_utf8_uncased_in_range_u8x16_v128_(next_u8x16, 0x80, 0x09));
        danger_u8x16 = sz_utf8_uncased_mask_relevant_u8x16_v128_(danger_u8x16, previous_u8x16, relevant_leads_u8x16);
        any_danger_u8x16 = wasm_v128_or(any_danger_u8x16, danger_u8x16);
    }
    return wasm_v128_any_true(any_danger_u8x16);
}

STRINGZILLA_INLINE int sz_utf8_uncased_search_greek_alarm_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                      v128_t relevant_leads_u8x16) {
    v128_t any_danger_u8x16 = wasm_i8x16_splat(0);
    for (sz_size_t position = 0; position < length; position += 16) {
        v128_t source_u8x16 = wasm_v128_load(text + position);
        v128_t previous_u8x16 = sz_utf8_uncased_previous_u8x16_v128_(source_u8x16,
                                                                     position > 0 ? text[position - 1] : 0);
        v128_t after_ce_u8x16 = sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xCE);
        v128_t after_cf_u8x16 = sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xCF);
        v128_t second_90_b0_u8x16 = wasm_v128_or(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x90),
                                                 sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB0));
        v128_t danger_u8x16 = wasm_v128_and(after_ce_u8x16, second_90_b0_u8x16);
        v128_t second_9x_u8x16 = wasm_v128_or(wasm_v128_or(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x90),
                                                           sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x91)),
                                              wasm_v128_or(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x95),
                                                           sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x96)));
        v128_t second_bx_u8x16 = wasm_v128_or(wasm_v128_or(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB0),
                                                           sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB1)),
                                              wasm_v128_or(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB4),
                                                           sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB5)));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(after_cf_u8x16, wasm_v128_or(second_9x_u8x16, second_bx_u8x16)));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x84),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE2)));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_or(sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE1),
                                                 sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xCD)));
        danger_u8x16 = sz_utf8_uncased_mask_relevant_u8x16_v128_(danger_u8x16, previous_u8x16, relevant_leads_u8x16);
        any_danger_u8x16 = wasm_v128_or(any_danger_u8x16, danger_u8x16);
    }
    return wasm_v128_any_true(any_danger_u8x16);
}

STRINGZILLA_INLINE int sz_utf8_uncased_search_armenian_alarm_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                         v128_t relevant_leads_u8x16) {
    v128_t any_danger_u8x16 = wasm_i8x16_splat(0);
    for (sz_size_t position = 0; position < length; position += 16) {
        v128_t source_u8x16 = wasm_v128_load(text + position);
        v128_t previous_u8x16 = sz_utf8_uncased_previous_u8x16_v128_(source_u8x16,
                                                                     position > 0 ? text[position - 1] : 0);
        v128_t danger_u8x16 = wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x87),
                                            sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xD6));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xAC),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xEF)));
        danger_u8x16 = sz_utf8_uncased_mask_relevant_u8x16_v128_(danger_u8x16, previous_u8x16, relevant_leads_u8x16);
        any_danger_u8x16 = wasm_v128_or(any_danger_u8x16, danger_u8x16);
    }
    return wasm_v128_any_true(any_danger_u8x16);
}

STRINGZILLA_INLINE int sz_utf8_uncased_search_vietnamese_alarm_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                           v128_t relevant_leads_u8x16) {
    v128_t any_danger_u8x16 = wasm_i8x16_splat(0);
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        v128_t danger_u8x16 = wasm_v128_and(wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xBA),
                                                          sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE1)),
                                            sz_utf8_uncased_in_range_u8x16_v128_(next_u8x16, 0x96, 0x0A));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x9F),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xC3)));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xBF),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xC5)));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xAC),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xEF)));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x84),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE2)));
        v128_t is_continuation_u8x16 = wasm_i8x16_eq(wasm_v128_and(source_u8x16, wasm_i8x16_splat((sz_i8_t)0xC0)),
                                                     wasm_i8x16_splat((sz_i8_t)0x80));
        v128_t delta_u8x16 = sz_utf8_uncased_latin_delta_u8x16_v128_(
            source_u8x16, wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC4)),
            wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC5)),
            wasm_i8x16_eq(previous_u8x16, wasm_i8x16_splat((sz_i8_t)0xC6)), is_continuation_u8x16);
        v128_t irregular_u8x16 = wasm_v128_and(
            wasm_i8x16_eq(wasm_v128_and(delta_u8x16, wasm_i8x16_splat((sz_i8_t)0x80)), wasm_i8x16_splat((sz_i8_t)0x80)),
            wasm_i8x16_splat(1));
        danger_u8x16 = wasm_v128_or(danger_u8x16, irregular_u8x16);
        danger_u8x16 = sz_utf8_uncased_mask_relevant_u8x16_v128_(danger_u8x16, previous_u8x16, relevant_leads_u8x16);
        any_danger_u8x16 = wasm_v128_or(any_danger_u8x16, danger_u8x16);
    }
    return wasm_v128_any_true(any_danger_u8x16);
}

STRINGZILLA_INLINE int sz_utf8_uncased_search_georgian_alarm_u8x16_v128_(sz_u8_t const *text, sz_size_t length,
                                                                         v128_t relevant_leads_u8x16) {
    v128_t any_danger_u8x16 = wasm_i8x16_splat(0);
    for (sz_size_t position = 0; position < length; position += 16) {
        sz_utf8_uncased_window_v128_t chunk = sz_utf8_uncased_load_window_u8x16_v128_(text, position);
        v128_t source_u8x16 = chunk.source_u8x16, previous_u8x16 = chunk.previous_u8x16, next_u8x16 = chunk.next_u8x16;
        v128_t after_e1_u8x16 = sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE1);
        v128_t danger_u8x16 = wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB2), after_e1_u8x16);
        danger_u8x16 = wasm_v128_or(
            danger_u8x16,
            wasm_v128_and(wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0x82), after_e1_u8x16),
                          sz_utf8_uncased_in_range_u8x16_v128_(next_u8x16, 0xA0, 0x46)));
        danger_u8x16 = wasm_v128_or(danger_u8x16,
                                    wasm_v128_and(sz_utf8_uncased_equals_u8x16_v128_(source_u8x16, 0xB4),
                                                  sz_utf8_uncased_equals_u8x16_v128_(previous_u8x16, 0xE2)));
        danger_u8x16 = sz_utf8_uncased_mask_relevant_u8x16_v128_(danger_u8x16, previous_u8x16, relevant_leads_u8x16);
        any_danger_u8x16 = wasm_v128_or(any_danger_u8x16, danger_u8x16);
    }
    return wasm_v128_any_true(any_danger_u8x16);
}

#pragma endregion Script Alarms

#pragma region Scripted driver

/** Folds one zero-padded chunk using script-specific rules. */
typedef void (*sz_utf8_uncased_search_fold_v128_t_)(sz_u8_t const *text, sz_size_t length, sz_u8_t *folded);

/** Non-zero when the chunk holds "danger" characters that its fold misreads, with a lead among the
 *  @c relevant_leads of the needle, as other dangers are harmless. */
typedef int (*sz_utf8_uncased_search_alarm_v128_t_)(sz_u8_t const *text, sz_size_t length, v128_t relevant_leads_u8x16);

STRINGZILLA_INLINE sz_cptr_t sz_utf8_uncased_search_scripted_v128_(                           //
    sz_utf8_uncased_search_fold_v128_t_ fold, sz_utf8_uncased_search_alarm_v128_t_ alarm,     //
    sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle, sz_size_t needle_length, //
    sz_utf8_uncased_needle_t const *needle_metadata, sz_size_t *match_length) {

    sz_size_t const folded_window_length = needle_metadata->folded_slice_length;
    sz_cptr_t const haystack_end = haystack + haystack_length;
    sz_size_t const offset_second = needle_metadata->probe_second;
    sz_size_t const offset_third = needle_metadata->probe_third;
    sz_size_t const offset_last = folded_window_length - 1;
    sz_u8_t const probe_first = needle_metadata->folded_slice[0];
    sz_u8_t const probe_second = needle_metadata->folded_slice[offset_second];
    sz_u8_t const probe_third = needle_metadata->folded_slice[offset_third];
    sz_u8_t const probe_last = needle_metadata->folded_slice[offset_last];
    v128_t const relevant_leads_u8x16 = wasm_v128_load(needle_metadata->relevant_leads);

    sz_rune_t needle_first_safe_folded_rune = 0;
    if (alarm) sz_rune_decode_unchecked((sz_cptr_t)needle_metadata->folded_slice, &needle_first_safe_folded_rune);

    // 32-byte chunks (NEON/Ice Lake granularity): finer than RVV strips so an alarmed chunk only serial-scans
    // ~32 bytes, and the danger retreat `step = valid_starts - 2` keeps cross-chunk patterns visible.
    enum { chunk_capacity_k = 32, fold_pad_k = 16 };
    sz_u8_t source_buffer[chunk_capacity_k + fold_pad_k];
    sz_u8_t folded_buffer[chunk_capacity_k + fold_pad_k];

    sz_cptr_t haystack_ptr = haystack;
    while (haystack_ptr < haystack_end) {
        sz_size_t const available = (sz_size_t)(haystack_end - haystack_ptr);
        if (available < folded_window_length) break;
        sz_size_t chunk_size = available < chunk_capacity_k ? available : chunk_capacity_k;
        sz_size_t const valid_starts = chunk_size - folded_window_length + 1;
        sz_size_t const step = !alarm ? valid_starts : valid_starts > 2 ? valid_starts - 2 : 1;

        sz_u8_t const *source = sz_utf8_uncased_load_padded_u8x16_v128_(haystack_ptr, chunk_size, source_buffer,
                                                                        chunk_capacity_k + fold_pad_k);

        if (alarm && alarm(source, chunk_size, relevant_leads_u8x16)) {
            sz_cptr_t match = sz_utf8_uncased_search_in_danger_zone_( //
                haystack, haystack_length, needle, needle_length, haystack_ptr, chunk_size,
                needle_first_safe_folded_rune, needle_metadata->offset_in_unfolded, match_length);
            if (match) return match;
            haystack_ptr += step;
            continue;
        }

        fold(source, chunk_size, folded_buffer);

        for (sz_size_t position = 0; position < valid_starts; position += 16) {
            sz_size_t lanes = valid_starts - position < 16 ? valid_starts - position : 16;
            v128_t match_u8x16 = wasm_i8x16_eq(wasm_v128_load(folded_buffer + position),
                                               wasm_i8x16_splat((sz_i8_t)probe_first));
            match_u8x16 = wasm_v128_and(match_u8x16,
                                        wasm_i8x16_eq(wasm_v128_load(folded_buffer + position + offset_second),
                                                      wasm_i8x16_splat((sz_i8_t)probe_second)));
            match_u8x16 = wasm_v128_and(match_u8x16,
                                        wasm_i8x16_eq(wasm_v128_load(folded_buffer + position + offset_third),
                                                      wasm_i8x16_splat((sz_i8_t)probe_third)));
            match_u8x16 = wasm_v128_and(match_u8x16,
                                        wasm_i8x16_eq(wasm_v128_load(folded_buffer + position + offset_last),
                                                      wasm_i8x16_splat((sz_i8_t)probe_last)));
            sz_u32_t matches = (sz_u32_t)wasm_i8x16_bitmask(match_u8x16);
            if (lanes < 16) matches &= ((sz_u32_t)1 << lanes) - 1;
            while (matches) {
                sz_size_t const candidate_offset = position + sz_u32_ctz(matches);
                matches &= matches - 1;
                int window_ok = 1;
                for (sz_size_t byte_index = 0; byte_index < folded_window_length; ++byte_index)
                    if (folded_buffer[candidate_offset + byte_index] != needle_metadata->folded_slice[byte_index]) {
                        window_ok = 0;
                        break;
                    }
                if (!window_ok) continue;
                sz_cptr_t match = sz_utf8_uncased_verify_match_( //
                    haystack, haystack_length, needle, needle_length,
                    (sz_size_t)(haystack_ptr - haystack) + candidate_offset, folded_window_length,
                    needle_metadata->offset_in_unfolded,
                    needle_length - needle_metadata->offset_in_unfolded - needle_metadata->length_in_unfolded,
                    match_length);
                if (match) return match;
            }
        }
        haystack_ptr += step;
    }

    if (alarm && haystack_ptr < haystack_end) {
        sz_cptr_t match = sz_utf8_uncased_search_in_danger_zone_( //
            haystack, haystack_length, needle, needle_length, haystack_ptr, (sz_size_t)(haystack_end - haystack_ptr),
            needle_first_safe_folded_rune, needle_metadata->offset_in_unfolded, match_length);
        if (match) return match;
    }
    *match_length = 0;
    return STRINGZILLA_NULL_CHAR;
}

#pragma endregion Scripted driver

#pragma region Case Invariance

/** 32-bit movemask of two 16-byte registers: bit @c i is lane @c i of @p low_u8x16, and bit 16 + i
 *  is lane @c i of @p high_u8x16. */
STRINGZILLA_INLINE sz_u32_t sz_utf8_uncased_movemask_u8x16x2_v128_(v128_t low_u8x16, v128_t high_u8x16) {
    return (sz_u32_t)(sz_u16_t)wasm_i8x16_bitmask(low_u8x16) |
           ((sz_u32_t)(sz_u16_t)wasm_i8x16_bitmask(high_u8x16) << 16);
}

/** Movemask of the bytes that can follow F0 in the letters of a script with case. */
STRINGZILLA_INLINE sz_u32_t sz_utf8_uncased_astral_seconds_u8x16x2_v128_(v128_t low_u8x16, v128_t high_u8x16) {
    static sz_u8_t const seconds[5] = {0x90, 0x91, 0x96, 0x9D, 0x9E};
    sz_u32_t hit = 0;
    for (int value = 0; value < 5; ++value) {
        v128_t second_u8x16 = wasm_i8x16_splat((sz_i8_t)seconds[value]);
        hit |= sz_utf8_uncased_movemask_u8x16x2_v128_(wasm_i8x16_eq(low_u8x16, second_u8x16),
                                                      wasm_i8x16_eq(high_u8x16, second_u8x16));
    }
    return hit;
}

STRINGZILLA_INLINE sz_cptr_t sz_utf8_find_cased_v128_(sz_cptr_t str, sz_size_t length) {
    sz_u8_t const *text_cursor = (sz_u8_t const *)str;
    while (length) {
        sz_size_t block_length = length < 29 ? length : 29;
        sz_u32_t lead_mask = block_length >= 32 ? 0xFFFFFFFFu : (((sz_u32_t)1 << block_length) - 1);
        v128_t low_u8x16, high_u8x16;
        if (length >= 32) { low_u8x16 = wasm_v128_load(text_cursor), high_u8x16 = wasm_v128_load(text_cursor + 16); }
        else {
            low_u8x16 = sz_load_partial_v128_((sz_cptr_t)text_cursor, length < 16 ? length : 16);
            high_u8x16 = length > 16 ? sz_load_partial_v128_((sz_cptr_t)(text_cursor + 16), length - 16)
                                     : wasm_i8x16_splat(0);
        }
        sz_u32_t is_upper = sz_utf8_uncased_movemask_u8x16x2_v128_(sz_utf8_in_range_v128_(low_u8x16, 'A', 26),
                                                                   sz_utf8_in_range_v128_(high_u8x16, 'A', 26));
        sz_u32_t is_lower = sz_utf8_uncased_movemask_u8x16x2_v128_(sz_utf8_in_range_v128_(low_u8x16, 'a', 26),
                                                                   sz_utf8_in_range_v128_(high_u8x16, 'a', 26));
        if (is_upper | is_lower) return sz_utf8_find_cased_serial_((sz_cptr_t)text_cursor, length);

        v128_t x80_u8x16 = wasm_i8x16_splat((sz_i8_t)0x80);
        sz_u32_t is_non_ascii = sz_utf8_uncased_movemask_u8x16x2_v128_(wasm_u8x16_ge(low_u8x16, x80_u8x16),
                                                                       wasm_u8x16_ge(high_u8x16, x80_u8x16)) &
                                lead_mask;
        if (is_non_ascii) {
            v128_t xe0_u8x16 = wasm_i8x16_splat((sz_i8_t)0xE0), xf0_u8x16 = wasm_i8x16_splat((sz_i8_t)0xF0);
            v128_t xc0_u8x16 = wasm_i8x16_splat((sz_i8_t)0xC0), xf8_u8x16 = wasm_i8x16_splat((sz_i8_t)0xF8);
            sz_u32_t is_two = sz_utf8_uncased_movemask_u8x16x2_v128_(
                                  wasm_i8x16_eq(wasm_v128_and(low_u8x16, xe0_u8x16), xc0_u8x16),
                                  wasm_i8x16_eq(wasm_v128_and(high_u8x16, xe0_u8x16), xc0_u8x16)) &
                              lead_mask;
            sz_u32_t is_three = sz_utf8_uncased_movemask_u8x16x2_v128_(
                                    wasm_i8x16_eq(wasm_v128_and(low_u8x16, xf0_u8x16), xe0_u8x16),
                                    wasm_i8x16_eq(wasm_v128_and(high_u8x16, xf0_u8x16), xe0_u8x16)) &
                                lead_mask;
            sz_u32_t is_four = sz_utf8_uncased_movemask_u8x16x2_v128_(
                                   wasm_i8x16_eq(wasm_v128_and(low_u8x16, xf8_u8x16), xf0_u8x16),
                                   wasm_i8x16_eq(wasm_v128_and(high_u8x16, xf8_u8x16), xf0_u8x16)) &
                               lead_mask;
            int const is_cased_four = is_four && ((is_four << 1) &
                                                  sz_utf8_uncased_astral_seconds_u8x16x2_v128_(low_u8x16, high_u8x16));
            if (is_cased_four) return sz_utf8_find_cased_serial_((sz_cptr_t)text_cursor, length);
            if (is_two) {
                sz_u32_t is_bicameral = sz_utf8_uncased_movemask_u8x16x2_v128_(
                    sz_utf8_in_range_v128_(low_u8x16, 0xC3, 0x14), sz_utf8_in_range_v128_(high_u8x16, 0xC3, 0x14));
                v128_t xc2_u8x16 = wasm_i8x16_splat((sz_i8_t)0xC2), xb5_u8x16 = wasm_i8x16_splat((sz_i8_t)0xB5);
                sz_u32_t is_c2 = sz_utf8_uncased_movemask_u8x16x2_v128_(wasm_i8x16_eq(low_u8x16, xc2_u8x16),
                                                                        wasm_i8x16_eq(high_u8x16, xc2_u8x16)) &
                                 is_two;
                int const is_micro = is_c2 && ((is_c2 << 1) & sz_utf8_uncased_movemask_u8x16x2_v128_(
                                                                  wasm_i8x16_eq(low_u8x16, xb5_u8x16),
                                                                  wasm_i8x16_eq(high_u8x16, xb5_u8x16)));
                if (is_micro) return sz_utf8_find_cased_serial_((sz_cptr_t)text_cursor, length);
                if (is_bicameral & is_two) return sz_utf8_find_cased_serial_((sz_cptr_t)text_cursor, length);
            }
            if (is_three) {
                v128_t xe1_u8x16 = wasm_i8x16_splat((sz_i8_t)0xE1), xef_u8x16 = wasm_i8x16_splat((sz_i8_t)0xEF);
                sz_u32_t is_e1 = sz_utf8_uncased_movemask_u8x16x2_v128_(wasm_i8x16_eq(low_u8x16, xe1_u8x16),
                                                                        wasm_i8x16_eq(high_u8x16, xe1_u8x16));
                if (is_e1 & is_three) return sz_utf8_find_cased_serial_((sz_cptr_t)text_cursor, length);
                sz_u32_t is_ef = sz_utf8_uncased_movemask_u8x16x2_v128_(wasm_i8x16_eq(low_u8x16, xef_u8x16),
                                                                        wasm_i8x16_eq(high_u8x16, xef_u8x16));
                if (is_ef & is_three) return sz_utf8_find_cased_serial_((sz_cptr_t)text_cursor, length);
                v128_t xe2_u8x16 = wasm_i8x16_splat((sz_i8_t)0xE2);
                sz_u32_t is_e2 = sz_utf8_uncased_movemask_u8x16x2_v128_(wasm_i8x16_eq(low_u8x16, xe2_u8x16),
                                                                        wasm_i8x16_eq(high_u8x16, xe2_u8x16)) &
                                 is_three;
                int const is_cased_e2 = is_e2 && ((is_e2 << 1) & ~sz_utf8_uncased_movemask_u8x16x2_v128_(
                                                                     sz_utf8_in_range_v128_(low_u8x16, 0x80, 0x04),
                                                                     sz_utf8_in_range_v128_(high_u8x16, 0x80, 0x04)));
                if (is_cased_e2) return sz_utf8_find_cased_serial_((sz_cptr_t)text_cursor, length);
                v128_t xea_u8x16 = wasm_i8x16_splat((sz_i8_t)0xEA);
                sz_u32_t is_ea = sz_utf8_uncased_movemask_u8x16x2_v128_(wasm_i8x16_eq(low_u8x16, xea_u8x16),
                                                                        wasm_i8x16_eq(high_u8x16, xea_u8x16)) &
                                 is_three;
                int const is_cased_ea =
                    is_ea && ((is_ea << 1) &
                              (sz_utf8_uncased_movemask_u8x16x2_v128_(sz_utf8_in_range_v128_(low_u8x16, 0x99, 0x07),
                                                                      sz_utf8_in_range_v128_(high_u8x16, 0x99, 0x07)) |
                               sz_utf8_uncased_movemask_u8x16x2_v128_(sz_utf8_in_range_v128_(low_u8x16, 0xAC, 0x03),
                                                                      sz_utf8_in_range_v128_(high_u8x16, 0xAC, 0x03))));
                if (is_cased_ea) return sz_utf8_find_cased_serial_((sz_cptr_t)text_cursor, length);
            }
        }
        text_cursor += block_length;
        length -= block_length;
    }
    return STRINGZILLA_NULL_CHAR;
}

#pragma endregion Case Invariance

STRINGZILLA_INLINE sz_cptr_t sz_utf8_uncased_search_v128_( //
    sz_cptr_t haystack, sz_size_t haystack_length,         //
    sz_cptr_t needle, sz_size_t needle_length,             //
    sz_utf8_uncased_needle_t const *needle_metadata, sz_size_t *match_length) {

    if (needle_length == 0) {
        *match_length = 0;
        return haystack;
    }

    if (needle_metadata->script == sz_utf8_uncased_rune_invariant_k) {
        sz_cptr_t result = sz_find_v128_(haystack, haystack_length, needle, needle_length);
        *match_length = result ? needle_length : 0;
        return result;
    }

    switch (needle_metadata->script) {
    case sz_utf8_uncased_rune_ascii_invariant_k:
        return sz_utf8_uncased_search_scripted_v128_(sz_utf8_uncased_search_ascii_fold_u8x16_v128_, STRINGZILLA_NULL,
                                                     haystack, haystack_length, needle, needle_length, needle_metadata,
                                                     match_length);
    case sz_utf8_uncased_rune_safe_western_europe_k:
        return sz_utf8_uncased_search_scripted_v128_(sz_utf8_uncased_search_western_europe_fold_u8x16_v128_,
                                                     sz_utf8_uncased_search_western_europe_alarm_u8x16_v128_, haystack,
                                                     haystack_length, needle, needle_length, needle_metadata,
                                                     match_length);
    case sz_utf8_uncased_rune_safe_central_europe_k:
        return sz_utf8_uncased_search_scripted_v128_(sz_utf8_uncased_search_central_europe_fold_u8x16_v128_,
                                                     sz_utf8_uncased_search_central_europe_alarm_u8x16_v128_, haystack,
                                                     haystack_length, needle, needle_length, needle_metadata,
                                                     match_length);
    case sz_utf8_uncased_rune_safe_cyrillic_k:
        return sz_utf8_uncased_search_scripted_v128_(
            sz_utf8_uncased_search_cyrillic_fold_u8x16_v128_, sz_utf8_uncased_search_cyrillic_alarm_u8x16_v128_,
            haystack, haystack_length, needle, needle_length, needle_metadata, match_length);
    case sz_utf8_uncased_rune_safe_greek_k:
        return sz_utf8_uncased_search_scripted_v128_(
            sz_utf8_uncased_search_greek_fold_u8x16_v128_, sz_utf8_uncased_search_greek_alarm_u8x16_v128_, haystack,
            haystack_length, needle, needle_length, needle_metadata, match_length);
    case sz_utf8_uncased_rune_safe_armenian_k:
        return sz_utf8_uncased_search_scripted_v128_(
            sz_utf8_uncased_search_armenian_fold_u8x16_v128_, sz_utf8_uncased_search_armenian_alarm_u8x16_v128_,
            haystack, haystack_length, needle, needle_length, needle_metadata, match_length);
    case sz_utf8_uncased_rune_safe_vietnamese_k:
        return sz_utf8_uncased_search_scripted_v128_(
            sz_utf8_uncased_search_vietnamese_fold_u8x16_v128_, sz_utf8_uncased_search_vietnamese_alarm_u8x16_v128_,
            haystack, haystack_length, needle, needle_length, needle_metadata, match_length);
    case sz_utf8_uncased_rune_safe_georgian_k:
        return sz_utf8_uncased_search_scripted_v128_(
            sz_utf8_uncased_search_ascii_fold_u8x16_v128_, sz_utf8_uncased_search_georgian_alarm_u8x16_v128_, haystack,
            haystack_length, needle, needle_length, needle_metadata, match_length);
    default: break;
    }

    return sz_utf8_uncased_search_serial_(haystack, haystack_length, needle, needle_length, needle_metadata,
                                          match_length);
}

#if STRINGZILLA_TARGET_V128
#if STRINGZILLA_FAMILY_UTF8_UNCASED

STRINGZILLA_API sz_status_t sz_utf8_uncased_search_v128(                                   //
    sz_cptr_t haystack, sz_size_t haystack_length, sz_utf8_uncased_needle_t const *needle, //
    sz_cptr_t *match, sz_size_t *match_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_uncased_search_v128_(haystack, haystack_length, needle->start, needle->length, needle,
                                          match_length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_uncased_order_v128(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b, sz_size_t b_length,
                                                       sz_ordering_t *ordering, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *ordering = sz_utf8_uncased_order_serial_(a, a_length, b, b_length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_cased_v128(sz_cptr_t text, sz_size_t length, sz_cptr_t *match,
                                                    sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_cased_v128_(text, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_UNCASED

#endif // STRINGZILLA_TARGET_V128

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_WASM_V128_
#endif // STRINGZILLA_ARCH_WASM_

#endif // STRINGZILLA_UTF8_UNCASED_V128_H_
