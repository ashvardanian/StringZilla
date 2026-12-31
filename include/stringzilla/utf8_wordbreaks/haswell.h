/**
 *  @file include/stringzilla/utf8_wordbreaks/haswell.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief Fully-vectorized UAX-29 Word_Break segmentation for AVX2 (Haswell).
 *
 *  The AVX2 twin of the Ice Lake kernel: no path scalar-walks codepoints or spills a YMM to the
 *  stack to call the serial oracle.
 *
 *  Each 64-byte window lives as two @c __m256i halves. The BMP property is one indexed lookup per
 *  codepoint into a page-compressed flat table - <tt>bmp_page_lut_[cp >> 8]</tt> picks one of 52 distinct
 *  256-byte pages, then <tt>flat_bmp_[page * 256 + (cp & 0xFF)]</tt> is the class - fetched with
 *  @c vpgatherdd; the Supplementary Plane still rides a @c vpshufb nibble cascade. Both are
 *  bit-identical to @c sz_rune_word_break_property.
 *
 *  Design note: the flat table is chosen for port pressure rather than instruction count.
 *  Cross-lane shuffles are port-5-only on Intel, so any dependent multi-stage shuffle cascade
 *  saturates that single port, while @c vpgatherdd issues on the load ports and leaves the shuffle
 *  port to the decode. Gathers pay off on multi-KB tables in general.
 *
 *  The classified window is lowered to the portable @ref sz_utf8_wordbreaks_frame_t and handed to
 *  the shared @c sz_utf8_wordbreaks_decide_window_ rule engine, so WB1-WB16 (including the
 *  cross-window bridge shadow / RI parity / left-context carry) run once in portable @c sz_u64_t
 *  bit algebra. Dense-compaction of the boundary mask uses the substrate's BMI2 index loop.
 *
 *  @see less_slow.cpp v0.3.0 Gather and Scatter: https://github.com/ashvardanian/less_slow.cpp/releases/tag/v0.3.0
 */
#ifndef STRINGZILLA_UTF8_WORDBREAKS_HASWELL_H_
#define STRINGZILLA_UTF8_WORDBREAKS_HASWELL_H_

#include "stringzilla/types.h" // `sz_u64_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#include "stringzilla/utf8_wordbreaks/tables.h" // `sz_utf8_wordbreaks_zwj_k`
#include "stringzilla/utf8_wordbreaks/serial.h" // `sz_utf8_wordbreaks_frame_t`
#include "stringzilla/utf8_runes/haswell.h"     // `sz_utf8_rune_window_haswell_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,bmi,bmi2,popcnt,lzcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "bmi", "bmi2", "popcnt", "lzcnt")
#endif

#pragma region UAX 29 Word Boundaries forward kernel

#pragma region In register vectorized classifier

/** Word_Break class byte for thirty-two BMP codepoints (per-lane high = cp>>8, low = cp&0xFF): the
 *  @c bmp_page_lut_ page LUT selects one of the 52 distinct 256-byte pages, then @c flat_bmp_ is
 *  fetched by @c vpgatherdd. Bit-exact with @c sz_rune_word_break_property over the whole BMP. */
STRINGZILLA_INLINE __m256i sz_utf8_wordbreaks_bmp_class_haswell_(__m256i high_bytes_u8x32, __m256i low_bytes_u8x32) {
    return sz_utf8_rune_flat_lookup_haswell_(sz_utf8_wordbreaks_bmp_page_lut_, sz_utf8_wordbreaks_flat_bmp_,
                                             high_bytes_u8x32, low_bytes_u8x32);
}

/** Word_Break class byte for thirty-two astral codepoints over the 20-bit <tt>offset = cp - 0x10000</tt>
 *  (5-nibble cascade), the AVX2 twin of @c sz_utf8_wordbreaks_classify_astral16_icelake_. Per-lane
 *  bytes: @p plane_off_u8x32 holds <tt>(offset >> 16) & 0xFF</tt> (low nibble meaningful), @p high_u8x32
 *  holds <tt>(offset >> 8) & 0xFF</tt>, and @p low_u8x32 holds <tt>offset & 0xFF</tt>. The result is bit-exact
 *  with @c sz_rune_word_break_property over the Supplementary Planes. */
STRINGZILLA_INLINE __m256i sz_utf8_wordbreaks_astral_class_haswell_(__m256i plane_off_u8x32, __m256i high_u8x32,
                                                                    __m256i low_u8x32) {
    __m256i const low_nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const n4_u8x32 = _mm256_and_si256(plane_off_u8x32, low_nibble_mask_u8x32);
    __m256i const n3_u8x32 = _mm256_and_si256(_mm256_srli_epi16(high_u8x32, 4), low_nibble_mask_u8x32);
    __m256i const stage1_index_u8x32 = _mm256_or_si256(_mm256_slli_epi16(n4_u8x32, 4), n3_u8x32);
    __m256i const page_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_wordbreaks_astral_stage1_, stage1_index_u8x32);
    __m256i const n2_u8x32 = _mm256_and_si256(high_u8x32, low_nibble_mask_u8x32);
    __m256i const leaf2_u8x32 = sz_utf8_rune_cascade_stage_haswell_(
        sz_utf8_wordbreaks_astral_stage2_low_, sz_utf8_wordbreaks_astral_stage2_low_count_k / 16, page_u8x32, n2_u8x32);
    __m256i const n1_u8x32 = _mm256_and_si256(_mm256_srli_epi16(low_u8x32, 4), low_nibble_mask_u8x32);
    __m256i const leaf_lo_u8x32 = sz_utf8_rune_cascade_stage_haswell_(sz_utf8_wordbreaks_astral_stage3_low_,
                                                                      sz_utf8_wordbreaks_astral_stage3_low_count_k / 16,
                                                                      leaf2_u8x32, n1_u8x32);
    __m256i const leaf_hi_u8x32 = sz_utf8_rune_cascade_stage_haswell_(
        sz_utf8_wordbreaks_astral_stage3_high_, sz_utf8_wordbreaks_astral_stage3_high_count_k / 16, leaf2_u8x32,
        n1_u8x32);
    __m256i const n0_u8x32 = _mm256_and_si256(low_u8x32, low_nibble_mask_u8x32);
    __m256i const leaf_group_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(leaf_lo_u8x32, 4), low_nibble_mask_u8x32),
        _mm256_slli_epi16(leaf_hi_u8x32, 4));
    __m256i const leaf_low_nibble_u8x32 = _mm256_and_si256(leaf_lo_u8x32, low_nibble_mask_u8x32);
    __m256i const stage4_lut_index_u8x32 = _mm256_or_si256(_mm256_slli_epi16(leaf_low_nibble_u8x32, 4), n0_u8x32);
    __m256i result_u8x32 = _mm256_setzero_si256();
    for (int group = 0; group < (int)sz_utf8_wordbreaks_astral_leaf_groups_k; ++group) {
        __m256i const value_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_wordbreaks_astral_stage4_groups_ + group * 256,
                                                                 stage4_lut_index_u8x32);
        __m256i const here_u8x32 = _mm256_cmpeq_epi8(leaf_group_u8x32, _mm256_set1_epi8((char)group));
        result_u8x32 = _mm256_blendv_epi8(result_u8x32, value_u8x32, here_u8x32);
    }
    return result_u8x32;
}

/** Word_Break class byte for thirty-two ASCII codepoints (cp < 0x80) via the existing 128-entry
 *  property table, read in-register by two @c lut64 halves (low six bits) blended on bit 6, the
 *  AVX2 twin of the icelake ASCII permute. The window byte equals the codepoint on ASCII lanes. */
STRINGZILLA_INLINE __m256i sz_utf8_wordbreaks_ascii_class_haswell_(__m256i bytes_u8x32) {
    __m256i const index_low6_u8x32 = _mm256_and_si256(bytes_u8x32, _mm256_set1_epi8(0x3F));
    __m256i const low_half_u8x32 = sz_utf8_rune_lut64_haswell_(sz_utf8_wordbreaks_property_ascii_ + 0,
                                                               index_low6_u8x32);
    __m256i const high_half_u8x32 = sz_utf8_rune_lut64_haswell_(sz_utf8_wordbreaks_property_ascii_ + 64,
                                                                index_low6_u8x32);
    __m256i const high_bit_u8x32 = _mm256_cmpeq_epi8(_mm256_and_si256(bytes_u8x32, _mm256_set1_epi8(0x40)),
                                                     _mm256_set1_epi8(0x40));
    return _mm256_blendv_epi8(low_half_u8x32, high_half_u8x32, high_bit_u8x32);
}

/** Start-compacting BMP classify: the BMP flat-table lookup is bit-exact but its output is consumed
 *  only on 2-/3-byte codepoint-start lanes (ASCII lanes are overwritten by the property-table
 *  blend, 4-byte lanes by the astral blend, continuation lanes are don't-cares). A 64-byte window
 *  holds at most 32 such BMP starts, or up to 64 with adjacent malformed leads, so this packs their
 *  @b (high,low) bytes into dense halves via the substrate @c ctz index loop, runs the lookup once
 *  per half in use - halving the @c vpgatherdd count on well-formed text - then scatters the dense
 *  class bytes back to their original byte lanes. The pack/scatter touch only set bits of
 *  @p bmp_starts.
 *  Bit-identical to two full @ref sz_utf8_wordbreaks_bmp_class_haswell_ passes on every BMP-start
 *  lane; every other lane is a don't-care left at its incoming value. */
STRINGZILLA_INLINE void sz_utf8_wordbreaks_bmp_compact_haswell_( //
    sz_u64_t bmp_starts, __m256i high_lo_u8x32, __m256i high_hi_u8x32, __m256i low_lo_u8x32, __m256i low_hi_u8x32,
    __m256i *out_lo_u8x32, __m256i *out_hi_u8x32) {
    sz_u8_t high_bytes[64], low_bytes[64];
    _mm256_storeu_si256((__m256i *)(high_bytes + 0), high_lo_u8x32);
    _mm256_storeu_si256((__m256i *)(high_bytes + 32), high_hi_u8x32);
    _mm256_storeu_si256((__m256i *)(low_bytes + 0), low_lo_u8x32);
    _mm256_storeu_si256((__m256i *)(low_bytes + 32), low_hi_u8x32);

    sz_u512_vec_t dense_high_vec, dense_low_vec, dense_class_vec;
    dense_high_vec.ymms[0] = dense_high_vec.ymms[1] = _mm256_setzero_si256();
    dense_low_vec.ymms[0] = dense_low_vec.ymms[1] = _mm256_setzero_si256();
    sz_u64_t remaining = bmp_starts;
    sz_size_t dense_index = 0;
    while (remaining) {
        sz_size_t const lane = (sz_size_t)_tzcnt_u64(remaining);
        remaining = _blsr_u64(remaining);
        dense_high_vec.u8s[dense_index] = high_bytes[lane];
        dense_low_vec.u8s[dense_index] = low_bytes[lane];
        ++dense_index;
    }

    // Well-formed text fills one half; adjacent malformed leads spill into the second.
    for (sz_size_t half = 0; half * 32 < dense_index; ++half)
        dense_class_vec.ymms[half] = sz_utf8_wordbreaks_bmp_class_haswell_(dense_high_vec.ymms[half],
                                                                           dense_low_vec.ymms[half]);

    sz_u8_t scatter_lo[32], scatter_hi[32];
    _mm256_storeu_si256((__m256i *)scatter_lo, *out_lo_u8x32);
    _mm256_storeu_si256((__m256i *)scatter_hi, *out_hi_u8x32);
    remaining = bmp_starts;
    dense_index = 0;
    while (remaining) {
        sz_size_t const lane = (sz_size_t)_tzcnt_u64(remaining);
        remaining = _blsr_u64(remaining);
        sz_u8_t const value = dense_class_vec.u8s[dense_index++];
        if (lane < 32) scatter_lo[lane] = value;
        else scatter_hi[lane - 32] = value;
    }
    *out_lo_u8x32 = _mm256_loadu_si256((__m256i const *)scatter_lo);
    *out_hi_u8x32 = _mm256_loadu_si256((__m256i const *)scatter_hi);
}

/** Per-window byte-lane classification (AVX2): the Word_Break class byte per lane as two @c __m256i
 *  halves, valid only on codepoint-start lanes (the engine reads classes only at starts). The
 *  Haswell twin of @ref sz_utf8_wordbreaks_classify_window_icelake_, bit-identical on every start
 *  lane. ASCII through the property table, BMP through the nibble cascade, 4-byte leads through the
 *  astral cascade with the codepoint high/low/plane reconstructed from the forward neighbours. */
STRINGZILLA_INLINE void sz_utf8_wordbreaks_classify_window_haswell_( //
    sz_utf8_rune_window_haswell_t window, __m256i *classes_lo_u8x32, __m256i *classes_hi_u8x32) {
    __m256i const raw_lo_u8x32 = window.window_low_u8x32, raw_hi_u8x32 = window.window_high_u8x32;
    sz_u64_t const ascii_starts = window.codepoint_starts & ~window.two_byte_starts & ~window.three_byte_starts &
                                  ~window.four_byte_starts;
    __m256i const four_select_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)window.four_byte_starts);
    __m256i const four_select_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_(
        (sz_u32_t)(window.four_byte_starts >> 32));
    __m256i const ascii_select_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)ascii_starts);
    __m256i const ascii_select_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(ascii_starts >> 32));

    // BMP class via the cascade over the decoder's reconstructed (high, low), run once over the
    // compacted 2-/3-byte start lanes. ASCII / 4-byte / continuation lanes are don't-cares here
    // (overwritten or unread below).
    __m256i out_lo_u8x32 = _mm256_setzero_si256();
    __m256i out_hi_u8x32 = _mm256_setzero_si256();
    sz_u64_t const bmp_starts = window.two_byte_starts | window.three_byte_starts;
    if (bmp_starts)
        sz_utf8_wordbreaks_bmp_compact_haswell_(bmp_starts, window.high_byte_low_u8x32, window.high_byte_high_u8x32,
                                                window.low_byte_low_u8x32, window.low_byte_high_u8x32, &out_lo_u8x32,
                                                &out_hi_u8x32);

    // ASCII lanes: read the 128-entry property table directly off the raw byte.
    out_lo_u8x32 = _mm256_blendv_epi8(out_lo_u8x32, sz_utf8_wordbreaks_ascii_class_haswell_(raw_lo_u8x32),
                                      ascii_select_lo_u8x32);
    out_hi_u8x32 = _mm256_blendv_epi8(out_hi_u8x32, sz_utf8_wordbreaks_ascii_class_haswell_(raw_hi_u8x32),
                                      ascii_select_hi_u8x32);

    // 4-byte (astral) lanes: reconstruct the codepoint from the lead + three forward neighbours, then the astral
    // cascade addressed by offset = codepoint - 0x10000 (the offset's plane nibble is `plane - 1`).
    if (window.four_byte_starts) {
        __m256i next1_lo_u8x32, next1_hi_u8x32, next2_lo_u8x32, next2_hi_u8x32, next3_lo_u8x32, next3_hi_u8x32;
        sz_utf8_forward_neighbours_haswell_(raw_lo_u8x32, raw_hi_u8x32, &next1_lo_u8x32, &next1_hi_u8x32,
                                            &next2_lo_u8x32, &next2_hi_u8x32);
        __m256i const low_successor_u8x32 = _mm256_permute2x128_si256(raw_lo_u8x32, raw_hi_u8x32, 0x21);
        next3_lo_u8x32 = _mm256_alignr_epi8(low_successor_u8x32, raw_lo_u8x32, 3);
        __m256i const high_successor_u8x32 = _mm256_permute2x128_si256(raw_hi_u8x32, raw_lo_u8x32, 0x21);
        next3_hi_u8x32 = _mm256_alignr_epi8(high_successor_u8x32, raw_hi_u8x32, 3);
        __m256i const plane_lo_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(raw_lo_u8x32, _mm256_set1_epi8(0x07)), 2),
                             _mm256_set1_epi8(0x1C)),
            sz_utf8_srl8_haswell_(next1_lo_u8x32, 4, 0x03));
        __m256i const plane_hi_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(raw_hi_u8x32, _mm256_set1_epi8(0x07)), 2),
                             _mm256_set1_epi8(0x1C)),
            sz_utf8_srl8_haswell_(next1_hi_u8x32, 4, 0x03));
        __m256i const high_lo_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next1_lo_u8x32, _mm256_set1_epi8(0x0F)), 4),
                             _mm256_set1_epi8((char)0xF0)),
            sz_utf8_srl8_haswell_(next2_lo_u8x32, 2, 0x0F));
        __m256i const high_hi_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next1_hi_u8x32, _mm256_set1_epi8(0x0F)), 4),
                             _mm256_set1_epi8((char)0xF0)),
            sz_utf8_srl8_haswell_(next2_hi_u8x32, 2, 0x0F));
        __m256i const low_lo_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next2_lo_u8x32, _mm256_set1_epi8(0x03)), 6),
                             _mm256_set1_epi8((char)0xC0)),
            _mm256_and_si256(next3_lo_u8x32, _mm256_set1_epi8(0x3F)));
        __m256i const low_hi_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next2_hi_u8x32, _mm256_set1_epi8(0x03)), 6),
                             _mm256_set1_epi8((char)0xC0)),
            _mm256_and_si256(next3_hi_u8x32, _mm256_set1_epi8(0x3F)));
        __m256i const plane_off_lo_u8x32 = _mm256_sub_epi8(plane_lo_u8x32, _mm256_set1_epi8(1));
        __m256i const plane_off_hi_u8x32 = _mm256_sub_epi8(plane_hi_u8x32, _mm256_set1_epi8(1));
        out_lo_u8x32 = _mm256_blendv_epi8(
            out_lo_u8x32, sz_utf8_wordbreaks_astral_class_haswell_(plane_off_lo_u8x32, high_lo_u8x32, low_lo_u8x32),
            four_select_lo_u8x32);
        out_hi_u8x32 = _mm256_blendv_epi8(
            out_hi_u8x32, sz_utf8_wordbreaks_astral_class_haswell_(plane_off_hi_u8x32, high_hi_u8x32, low_hi_u8x32),
            four_select_hi_u8x32);
    }
    *classes_lo_u8x32 = out_lo_u8x32;
    *classes_hi_u8x32 = out_hi_u8x32;
}

#pragma endregion In register vectorized classifier

#pragma region Mask algebra extractor

/** A 64-bit "class byte == @p value" lane mask over both class halves (two @c vpcmpeqb →
 *  mask_combine). */
STRINGZILLA_INLINE sz_u64_t sz_utf8_wordbreaks_class_mask_haswell_(__m256i classes_lo_u8x32, __m256i classes_hi_u8x32,
                                                                   sz_u8_t value) {
    __m256i const v_u8x32 = _mm256_set1_epi8((char)value);
    return sz_utf8_mask_combine_haswell_(_mm256_cmpeq_epi8(classes_lo_u8x32, v_u8x32),
                                         _mm256_cmpeq_epi8(classes_hi_u8x32, v_u8x32));
}

/** A 64-bit "raw window byte == @p value" lane mask over both window halves. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_wordbreaks_byte_equal_haswell_(__m256i low_half_u8x32, __m256i high_half_u8x32,
                                                                   sz_u8_t value) {
    __m256i const v_u8x32 = _mm256_set1_epi8((char)value);
    return sz_utf8_mask_combine_haswell_(_mm256_cmpeq_epi8(low_half_u8x32, v_u8x32),
                                         _mm256_cmpeq_epi8(high_half_u8x32, v_u8x32));
}

/** Per-half unsigned <tt>value >= bound</tt> mask (AVX2 has no unsigned compare):
 *  <tt>max_epu8(value,bound)==value</tt>. */
STRINGZILLA_INLINE __m256i sz_utf8_wordbreaks_cmpge_epu8_haswell_(__m256i value_u8x32, __m256i bound_u8x32) {
    return _mm256_cmpeq_epi8(_mm256_max_epu8(value_u8x32, bound_u8x32), value_u8x32);
}

/** Per-half "(high,low) 16-bit value in <tt>[lo, hi]</tt>" membership for one range (the AVX2 unsigned
 *  16-bit window-compare building block of @ref sz_utf8_wordbreaks_range16_mask_haswell_). */
STRINGZILLA_INLINE __m256i sz_utf8_wordbreaks_range16_one_haswell_(__m256i high_u8x32, __m256i low_u8x32, sz_u16_t lo,
                                                                   sz_u16_t hi) {
    __m256i const lo_high_u8x32 = _mm256_set1_epi8((char)(lo >> 8)), lo_low_u8x32 = _mm256_set1_epi8((char)(lo & 0xFF));
    __m256i const hi_high_u8x32 = _mm256_set1_epi8((char)(hi >> 8)), hi_low_u8x32 = _mm256_set1_epi8((char)(hi & 0xFF));
    __m256i const ones_u8x32 = _mm256_set1_epi8((char)0xFF);
    __m256i const eq_lo_u8x32 = _mm256_cmpeq_epi8(high_u8x32, lo_high_u8x32);
    __m256i const not_below_u8x32 = _mm256_or_si256(
        _mm256_andnot_si256(eq_lo_u8x32, sz_utf8_wordbreaks_cmpge_epu8_haswell_(high_u8x32, lo_high_u8x32)),
        _mm256_and_si256(eq_lo_u8x32, sz_utf8_wordbreaks_cmpge_epu8_haswell_(low_u8x32, lo_low_u8x32)));
    __m256i const high_below_hi_u8x32 = _mm256_andnot_si256(
        sz_utf8_wordbreaks_cmpge_epu8_haswell_(high_u8x32, hi_high_u8x32), ones_u8x32);
    __m256i const eq_hi_u8x32 = _mm256_cmpeq_epi8(high_u8x32, hi_high_u8x32);
    __m256i const not_above_u8x32 = _mm256_or_si256(
        high_below_hi_u8x32,
        _mm256_and_si256(eq_hi_u8x32, sz_utf8_wordbreaks_cmpge_epu8_haswell_(hi_low_u8x32, low_u8x32)));
    return _mm256_and_si256(not_below_u8x32, not_above_u8x32);
}

/** A 64-bit "(high,low) 16-bit value in any sorted <tt>[lo, hi]</tt> range" lane mask over both window
 *  halves, the AVX2 twin of @ref sz_utf8_wordbreaks_range16_mask_icelake_ (WSegSpace /
 *  Extended_Pictographic). */
STRINGZILLA_INLINE sz_u64_t sz_utf8_wordbreaks_range16_mask_haswell_( //
    __m256i high_lo_u8x32, __m256i high_hi_u8x32, __m256i low_lo_u8x32, __m256i low_hi_u8x32, sz_u16_t const *lo_table,
    sz_u16_t const *hi_table, int count) {
    __m256i hit_lo_u8x32 = _mm256_setzero_si256(), hit_hi_u8x32 = _mm256_setzero_si256();
    for (int range = 0; range < count; ++range) {
        hit_lo_u8x32 = _mm256_or_si256(
            hit_lo_u8x32,
            sz_utf8_wordbreaks_range16_one_haswell_(high_lo_u8x32, low_lo_u8x32, lo_table[range], hi_table[range]));
        hit_hi_u8x32 = _mm256_or_si256(
            hit_hi_u8x32,
            sz_utf8_wordbreaks_range16_one_haswell_(high_hi_u8x32, low_hi_u8x32, lo_table[range], hi_table[range]));
    }
    return sz_utf8_mask_combine_haswell_(hit_lo_u8x32, hit_hi_u8x32);
}

/** Per-ISA extractor: lower one classified 64-byte window to the portable
 *  @ref sz_utf8_wordbreaks_frame_t - the AVX2 twin of @ref sz_utf8_wordbreaks_build_frame_icelake_.
 *  Applies the truncated-edge U+FFFD reclassify to the class halves, materializes every per-class
 *  lane mask + the raw-byte membership masks, the Extended_Pictographic mask (BMP + SMP range
 *  scan), and the per-lane class byte array. */
STRINGZILLA_INLINE sz_utf8_wordbreaks_frame_t sz_utf8_wordbreaks_build_frame_haswell_(
    sz_utf8_rune_window_haswell_t window, __m256i classes_lo_u8x32, __m256i classes_hi_u8x32, sz_u64_t start_bytes_all,
    sz_u64_t length_two, sz_u64_t length_three, sz_u64_t length_four, int want_pictographic) {

    sz_size_t const loaded = window.loaded;
    sz_u64_t const valid = sz_u64_mask_until_serial_(loaded);
    sz_u64_t const start_bytes = start_bytes_all & valid;
    __m256i const raw_lo_u8x32 = window.window_low_u8x32, raw_hi_u8x32 = window.window_high_u8x32;

    // Truncated-edge U+FFFD reclassify (force the class to Other on a lead whose declared span runs past `loaded`).
    sz_u64_t const lead_two = length_two & start_bytes;
    sz_u64_t const lead_three = length_three & start_bytes;
    sz_u64_t const lead_four = length_four & start_bytes;
    sz_u64_t const truncated_raw = ((lead_two & ~sz_u64_mask_until_serial_(loaded > 1 ? loaded - 1 : 0)) |
                                    (lead_three & ~sz_u64_mask_until_serial_(loaded > 2 ? loaded - 2 : 0)) |
                                    (lead_four & ~sz_u64_mask_until_serial_(loaded > 3 ? loaded - 3 : 0))) &
                                   valid;
    if (truncated_raw) {
        __m256i const other_u8x32 = _mm256_set1_epi8((char)sz_utf8_wordbreaks_other_k);
        __m256i const sel_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)truncated_raw);
        __m256i const sel_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(truncated_raw >> 32));
        classes_lo_u8x32 = _mm256_blendv_epi8(classes_lo_u8x32, other_u8x32, sel_lo_u8x32);
        classes_hi_u8x32 = _mm256_blendv_epi8(classes_hi_u8x32, other_u8x32, sel_hi_u8x32);
    }

    sz_utf8_wordbreaks_frame_t frame;
    frame.class_aletter = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                 sz_utf8_wordbreaks_aletter_k);
    frame.class_hebrew = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                sz_utf8_wordbreaks_hebrew_letter_k);
    frame.class_numeric = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                 sz_utf8_wordbreaks_numeric_k);
    frame.class_katakana = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                  sz_utf8_wordbreaks_katakana_k);
    frame.class_extendnumlet = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                      sz_utf8_wordbreaks_extendnumlet_k);
    frame.class_extend = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                sz_utf8_wordbreaks_extend_k);
    frame.class_zwj = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                             sz_utf8_wordbreaks_zwj_k);
    frame.class_format = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                sz_utf8_wordbreaks_format_k);
    frame.class_midletter = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                   sz_utf8_wordbreaks_midletter_k);
    frame.class_midnum = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                sz_utf8_wordbreaks_midnum_k);
    frame.class_mid_quotes = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                    sz_utf8_wordbreaks_mid_quotes_k);
    frame.class_cr = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                            sz_utf8_wordbreaks_cr_k);
    frame.class_lf = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                            sz_utf8_wordbreaks_lf_k);
    frame.class_newline = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                 sz_utf8_wordbreaks_newline_k);
    frame.class_regional = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                  sz_utf8_wordbreaks_regional_ind_k);

    sz_u64_t const non_ascii_lanes = sz_utf8_mask_combine_haswell_(raw_lo_u8x32, raw_hi_u8x32) & valid;
    frame.non_ascii_lanes = non_ascii_lanes;
    frame.double_quote_byte = sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0x22) & valid;
    frame.single_quote_byte = sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0x27) & valid;

    // WB3d WSegSpace raw membership: the ASCII U+0020 byte compare OR the multibyte (high,low) range scan.
    sz_u64_t wseg_multibyte = 0ull;
    if (non_ascii_lanes)
        wseg_multibyte = sz_utf8_wordbreaks_range16_mask_haswell_(
                             window.high_byte_low_u8x32, window.high_byte_high_u8x32, window.low_byte_low_u8x32,
                             window.low_byte_high_u8x32, sz_utf8_wordbreaks_wseg_low_, sz_utf8_wordbreaks_wseg_high_,
                             sz_utf8_wordbreaks_wseg_count_k) &
                         non_ascii_lanes;
    frame.wseg = (wseg_multibyte | (sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0x20) & valid));

    // WB3c Extended_Pictographic raw membership (BMP range scan on non-4-byte lanes, SMP range scan on plane-one
    // 4-byte lanes). Rare-class gated on `want_pictographic` (an in-window ZWJ or the carried `prev_ends_in_zwj`), so
    // the ~156-range scan is skipped on the common no-ZWJ window. The engine applies the final gating.
    frame.pictographic = 0ull;
    sz_u64_t const four_byte = window.four_byte_starts & valid;
    if (want_pictographic) {
        __m256i next1_lo_u8x32, next1_hi_u8x32, next2_lo_u8x32, next2_hi_u8x32, next3_lo_u8x32, next3_hi_u8x32;
        sz_utf8_forward_neighbours_haswell_(raw_lo_u8x32, raw_hi_u8x32, &next1_lo_u8x32, &next1_hi_u8x32,
                                            &next2_lo_u8x32, &next2_hi_u8x32);
        __m256i const low_successor_u8x32 = _mm256_permute2x128_si256(raw_lo_u8x32, raw_hi_u8x32, 0x21);
        next3_lo_u8x32 = _mm256_alignr_epi8(low_successor_u8x32, raw_lo_u8x32, 3);
        __m256i const high_successor_u8x32 = _mm256_permute2x128_si256(raw_hi_u8x32, raw_lo_u8x32, 0x21);
        next3_hi_u8x32 = _mm256_alignr_epi8(high_successor_u8x32, raw_hi_u8x32, 3);
        __m256i const plane_lo_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(raw_lo_u8x32, _mm256_set1_epi8(0x07)), 2),
                             _mm256_set1_epi8(0x1C)),
            sz_utf8_srl8_haswell_(next1_lo_u8x32, 4, 0x03));
        __m256i const plane_hi_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(raw_hi_u8x32, _mm256_set1_epi8(0x07)), 2),
                             _mm256_set1_epi8(0x1C)),
            sz_utf8_srl8_haswell_(next1_hi_u8x32, 4, 0x03));
        __m256i const one_u8x32 = _mm256_set1_epi8(1);
        sz_u64_t const plane_one = sz_utf8_mask_combine_haswell_(_mm256_cmpeq_epi8(plane_lo_u8x32, one_u8x32),
                                                                 _mm256_cmpeq_epi8(plane_hi_u8x32, one_u8x32));
        __m256i const smp_high_lo_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next1_lo_u8x32, _mm256_set1_epi8(0x0F)), 4),
                             _mm256_set1_epi8((char)0xF0)),
            sz_utf8_srl8_haswell_(next2_lo_u8x32, 2, 0x0F));
        __m256i const smp_high_hi_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next1_hi_u8x32, _mm256_set1_epi8(0x0F)), 4),
                             _mm256_set1_epi8((char)0xF0)),
            sz_utf8_srl8_haswell_(next2_hi_u8x32, 2, 0x0F));
        __m256i const smp_low_lo_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next2_lo_u8x32, _mm256_set1_epi8(0x03)), 6),
                             _mm256_set1_epi8((char)0xC0)),
            _mm256_and_si256(next3_lo_u8x32, _mm256_set1_epi8(0x3F)));
        __m256i const smp_low_hi_u8x32 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next2_hi_u8x32, _mm256_set1_epi8(0x03)), 6),
                             _mm256_set1_epi8((char)0xC0)),
            _mm256_and_si256(next3_hi_u8x32, _mm256_set1_epi8(0x3F)));
        sz_u64_t const pictographic_bmp = sz_utf8_wordbreaks_range16_mask_haswell_(
            window.high_byte_low_u8x32, window.high_byte_high_u8x32, window.low_byte_low_u8x32,
            window.low_byte_high_u8x32, sz_utf8_wordbreaks_pict_bmp_low_, sz_utf8_wordbreaks_pict_bmp_high_,
            sz_utf8_wordbreaks_pict_bmp_count_k);
        sz_u64_t const pictographic_smp = sz_utf8_wordbreaks_range16_mask_haswell_(
            smp_high_lo_u8x32, smp_high_hi_u8x32, smp_low_lo_u8x32, smp_low_hi_u8x32, sz_utf8_wordbreaks_pict_smp_low_,
            sz_utf8_wordbreaks_pict_smp_high_, sz_utf8_wordbreaks_pict_smp_count_k);
        frame.pictographic = (pictographic_bmp & non_ascii_lanes & ~four_byte) |
                             (pictographic_smp & four_byte & plane_one);
    }

    _mm256_storeu_si256((__m256i *)(frame.classes_byte + 0), classes_lo_u8x32);
    _mm256_storeu_si256((__m256i *)(frame.classes_byte + 32), classes_hi_u8x32);
    return frame;
}

#pragma endregion Mask algebra extractor

#pragma region Codepoint partition

/** Resolve one window into the maximal-subpart partition - the AVX2 twin of
 *  @ref sz_utf8_wordbreaks_partition_icelake_: compute the per-ISA @c sz_u64_t masks and delegate
 *  to the portable @ref sz_utf8_wordbreaks_partition_from_masks_. */
STRINGZILLA_INLINE sz_utf8_wordbreaks_partition_t sz_utf8_wordbreaks_partition_haswell_(
    sz_utf8_rune_window_haswell_t window, sz_u64_t valid, int at_end_of_text) {
    __m256i const raw_lo_u8x32 = window.window_low_u8x32, raw_hi_u8x32 = window.window_high_u8x32;
    sz_u64_t const real_continuation = window.continuation & valid;
    __m256i const high_nibble_lo_u8x32 = sz_utf8_srl8_haswell_(raw_lo_u8x32, 4, 0x0F);
    __m256i const high_nibble_hi_u8x32 = sz_utf8_srl8_haswell_(raw_hi_u8x32, 4, 0x0F);
    sz_u64_t const length_two = (sz_utf8_mask_combine_haswell_(
                                    _mm256_or_si256(_mm256_cmpeq_epi8(high_nibble_lo_u8x32, _mm256_set1_epi8(0x0C)),
                                                    _mm256_cmpeq_epi8(high_nibble_lo_u8x32, _mm256_set1_epi8(0x0D))),
                                    _mm256_or_si256(_mm256_cmpeq_epi8(high_nibble_hi_u8x32, _mm256_set1_epi8(0x0C)),
                                                    _mm256_cmpeq_epi8(high_nibble_hi_u8x32, _mm256_set1_epi8(0x0D))))) &
                                valid;
    sz_u64_t const length_three = sz_utf8_mask_combine_haswell_(
                                      _mm256_cmpeq_epi8(high_nibble_lo_u8x32, _mm256_set1_epi8(0x0E)),
                                      _mm256_cmpeq_epi8(high_nibble_hi_u8x32, _mm256_set1_epi8(0x0E))) &
                                  valid;
    sz_u64_t const length_four = sz_utf8_mask_combine_haswell_(
                                     _mm256_cmpeq_epi8(high_nibble_lo_u8x32, _mm256_set1_epi8(0x0F)),
                                     _mm256_cmpeq_epi8(high_nibble_hi_u8x32, _mm256_set1_epi8(0x0F))) &
                                 valid;
    sz_u64_t const length_ge_two = length_two | length_three | length_four;
    sz_u64_t bad_second_byte = 0ull;
    if (length_ge_two) {
        __m256i next1_lo_u8x32, next1_hi_u8x32, next2_lo_u8x32, next2_hi_u8x32;
        sz_utf8_forward_neighbours_haswell_(raw_lo_u8x32, raw_hi_u8x32, &next1_lo_u8x32, &next1_hi_u8x32,
                                            &next2_lo_u8x32, &next2_hi_u8x32);
        __m256i const a0_u8x32 = _mm256_set1_epi8((char)0xA0), b90_u8x32 = _mm256_set1_epi8((char)0x90);
        sz_u64_t const next1_at_least_a0 = sz_utf8_mask_combine_haswell_(
            sz_utf8_wordbreaks_cmpge_epu8_haswell_(next1_lo_u8x32, a0_u8x32),
            sz_utf8_wordbreaks_cmpge_epu8_haswell_(next1_hi_u8x32, a0_u8x32));
        sz_u64_t const next1_at_least_90 = sz_utf8_mask_combine_haswell_(
            sz_utf8_wordbreaks_cmpge_epu8_haswell_(next1_lo_u8x32, b90_u8x32),
            sz_utf8_wordbreaks_cmpge_epu8_haswell_(next1_hi_u8x32, b90_u8x32));
        sz_u64_t const lead_c0_c1 = (sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xC0) |
                                     sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xC1)) &
                                    valid;
        sz_u64_t const lead_e0 = sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xE0) & valid;
        sz_u64_t const lead_ed = sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xED) & valid;
        sz_u64_t const lead_f0 = sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xF0) & valid;
        sz_u64_t const lead_f4 = sz_utf8_wordbreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xF4) & valid;
        __m256i const f5_u8x32 = _mm256_set1_epi8((char)0xF5);
        sz_u64_t const lead_f5_or_more = sz_utf8_mask_combine_haswell_(
                                             sz_utf8_wordbreaks_cmpge_epu8_haswell_(raw_lo_u8x32, f5_u8x32),
                                             sz_utf8_wordbreaks_cmpge_epu8_haswell_(raw_hi_u8x32, f5_u8x32)) &
                                         valid;
        bad_second_byte = lead_c0_c1 | (lead_e0 & ~next1_at_least_a0) | (lead_ed & next1_at_least_a0) |
                          (lead_f0 & ~next1_at_least_90) | (lead_f4 & next1_at_least_90) | lead_f5_or_more;
    }
    return sz_utf8_wordbreaks_partition_from_masks_(real_continuation, length_two, length_three, length_four,
                                                    bad_second_byte, valid, at_end_of_text);
}

#pragma endregion Codepoint partition

#pragma region Forward driver

/** Forward UAX-29 word segmentation over <tt>[0, length)</tt> (Haswell AVX2): the overlap-free advancing
 *  driver, mirroring @ref sz_utf8_wordbreaks_icelake over the AVX2
 *  window/classify/partition/decide/drain leaves. Bit-exact with @c sz_utf8_wordbreaks_serial and
 *  @c sz_utf8_wordbreaks_icelake. */
STRINGZILLA_INLINE sz_size_t sz_utf8_wordbreaks_haswell_( //
    sz_cptr_t text, sz_size_t length,                     //
    sz_size_t *word_lengths, sz_size_t words_capacity) {

    if (length < 64) return sz_utf8_wordbreaks_serial_(text, length, word_lengths, words_capacity);
    if (length == 0 || words_capacity == 0) return 0;
    sz_u8_t const *text_u8 = (sz_u8_t const *)text;

    sz_size_t words = 0;         // words written to the output
    sz_size_t word_start = 0;    // start byte of the currently open (unfinished) word
    sz_size_t bridge_anchor = 0; // byte offset of the consumed, still-unresolved Mid* (valid while bridge_open)
    sz_size_t position = 0;      // codepoint-aligned anchor of the next window (advances cleanly)

    sz_utf8_wordbreaks_carry_t carry = sz_utf8_wordbreaks_carry_sot_();

    while (position < length) {
        sz_utf8_rune_window_haswell_t const window = sz_utf8_rune_decode_window_haswell_(text_u8 + position,
                                                                                         length - position);
        sz_size_t const loaded = window.loaded;
        sz_u64_t const valid = sz_u64_mask_until_serial_(loaded);

        __m256i classes_lo_u8x32, classes_hi_u8x32;
        sz_utf8_wordbreaks_classify_window_haswell_(window, &classes_lo_u8x32, &classes_hi_u8x32);

        sz_utf8_wordbreaks_partition_t const partition = sz_utf8_wordbreaks_partition_haswell_(
            window, valid, position + loaded >= length);
        sz_u64_t const start_bytes_all = partition.start_bytes;
        sz_u64_t const continuation_all = partition.continuation;
        sz_u64_t const forced_other = partition.forced_other;
        sz_u64_t const length_two = partition.length_two;
        sz_u64_t const length_three = partition.length_three;
        sz_u64_t const length_four = partition.length_four;
        if (forced_other) {
            __m256i const other_u8x32 = _mm256_set1_epi8((char)sz_utf8_wordbreaks_other_k);
            __m256i const sel_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)forced_other);
            __m256i const sel_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(forced_other >> 32));
            classes_lo_u8x32 = _mm256_blendv_epi8(classes_lo_u8x32, other_u8x32, sel_lo_u8x32);
            classes_hi_u8x32 = _mm256_blendv_epi8(classes_hi_u8x32, other_u8x32, sel_hi_u8x32);
        }

        sz_bool_t const more_text = (position + loaded < length) ? sz_true_k : sz_false_k;

        // Effective-window<64: when more text follows, the final codepoint's blind byte span may spill past the
        // 64-byte edge. Trust and classify only up to the last fully decoded codepoint (`complete_limit`).
        sz_size_t complete_limit = loaded;
        if (more_text) {
            sz_u64_t const two = length_two & start_bytes_all;
            sz_u64_t const three = length_three & start_bytes_all;
            sz_u64_t const four = length_four & start_bytes_all;
            sz_u64_t const straddle = ((two & ~sz_u64_mask_until_serial_(loaded > 1 ? loaded - 1 : 0)) |
                                       (three & ~sz_u64_mask_until_serial_(loaded > 2 ? loaded - 2 : 0)) |
                                       (four & ~sz_u64_mask_until_serial_(loaded > 3 ? loaded - 3 : 0))) &
                                      valid;
            sz_size_t limit = straddle ? (sz_size_t)_tzcnt_u64(straddle) : loaded;
            if (sz_utf8_is_continuation_(text_u8[position + loaded])) {
                sz_size_t const last_lead = (sz_size_t)(63 - (int)_lzcnt_u64(start_bytes_all));
                sz_size_t const last_lead_length = sz_utf8_lead_length(text_u8[position + last_lead]);
                if (last_lead + last_lead_length > loaded && last_lead < limit) limit = last_lead;
            }
            if (limit > 0) complete_limit = limit;
        }

        int const want_pictographic = sz_utf8_wordbreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                             sz_utf8_wordbreaks_zwj_k) != 0 ||
                                      carry.prev_ends_in_zwj;
        sz_utf8_wordbreaks_frame_t const frame = sz_utf8_wordbreaks_build_frame_haswell_(
            window, classes_lo_u8x32, classes_hi_u8x32, start_bytes_all, length_two, length_three, length_four,
            want_pictographic);

        sz_utf8_wordbreaks_carry_t carry_full = carry;
        sz_utf8_wordbreaks_window_t const win = sz_utf8_wordbreaks_decide_window_(
            &frame, start_bytes_all, continuation_all, forced_other, length_two, length_three, length_four,
            complete_limit, &carry_full, more_text);

        sz_size_t const adv = win.resolved;
        sz_u64_t const boundary_lanes = win.breaks & sz_u64_mask_until_serial_(adv);
        if (win.deferred_break) {
            if (words == words_capacity) return words;
            word_lengths[words] = bridge_anchor - word_start;
            ++words;
            word_start = bridge_anchor;
        }

        words = sz_utf8_rune_drain_forward_haswell_(boundary_lanes, position, word_lengths, words, words_capacity,
                                                    &word_start);
        if (words == words_capacity) return words;

        if (adv > 0 && adv < complete_limit) {
            sz_utf8_wordbreaks_carry_t carry_to_edge = carry;
            sz_utf8_wordbreaks_decide_window_(&frame, start_bytes_all, continuation_all, forced_other, length_two,
                                              length_three, length_four, adv, &carry_to_edge, sz_true_k);
            carry = carry_to_edge;
            position += adv;
        }
        else {
            int const bridge_opened = carry_full.bridge_open && !carry.bridge_open;
            carry = carry_full;
            if (bridge_opened) bridge_anchor = position;
            position += complete_limit ? complete_limit : loaded;
        }
    }

    if (words == words_capacity) return words;
    word_lengths[words] = length - word_start;
    return words + 1;
}

#pragma endregion Forward driver

#pragma endregion UAX 29 Word Boundaries forward kernel

#if STRINGZILLA_TARGET_HASWELL
#if STRINGZILLA_FAMILY_UTF8_WORDBREAKS

STRINGZILLA_API sz_status_t sz_utf8_wordbreaks_haswell(sz_cptr_t text, sz_size_t length, sz_size_t *lengths,
                                                       sz_size_t capacity, sz_size_t *count, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *count = sz_utf8_wordbreaks_haswell_(text, length, lengths, capacity);
    sz_assert_(sz_utf8_segments_consistent_(length, capacity, *count, lengths));
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_WORDBREAKS

#endif // STRINGZILLA_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_UTF8_WORDBREAKS_HASWELL_H_
