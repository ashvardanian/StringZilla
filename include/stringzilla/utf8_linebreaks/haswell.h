/**
 *  @file include/stringzilla/utf8_linebreaks/haswell.h
 *  @author Ash Vardanian
 *  @date June 24, 2026
 *  @brief Haswell (AVX2) backend for UAX-14 line break boundaries.
 */
#ifndef STRINGZILLA_UTF8_LINEBREAKS_HASWELL_H_
#define STRINGZILLA_UTF8_LINEBREAKS_HASWELL_H_

#include "stringzilla/types.h" // `sz_u64_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#include "stringzilla/utf8_linebreaks/tables.h" // `sz_utf8_linebreaks_zwj_k`
#include "stringzilla/utf8_linebreaks/serial.h" // `sz_utf8_linebreaks_carry_t`
#include "stringzilla/utf8_runes/haswell.h"     // `sz_utf8_rune_window_haswell_t`

#if defined(__cplusplus)
extern "C" {
#endif

/*  The AVX2 twin of the Ice Lake classifier: a contiguous run of codepoints resolves to
 *  per-codepoint class, side and dotted bytes with no per-lane scalar loop and no serial deferral.
 *  Each 64-byte window lives as two @c __m256i halves, @c _lo for lanes [0, 32) and @c _hi for
 *  lanes [32, 64); every per-lane class compare is @c _mm256_cmpeq_epi8 on both halves OR-combined
 *  to a @c sz_u64_t via @c mask_combine_haswell_. The BMP palette index is one indexed lookup per
 *  codepoint into a page-compressed flat table via @c sz_utf8_linebreaks_bmp_index_haswell_:
 *  `bmp_page_lut_[cp >> 8]` picks one of 67 pages, then `flat_bmp_[page * 256 + low]` is fetched by
 *  @c vpgatherdd. The astral path uses the @c sz_utf8_linebreaks_classify_astral_haswell_ cascade.
 *  The palette descriptor is unpacked to the LB1-resolved class byte and the engine side byte,
 *  bit-identical to the icelake descriptor unpack.
 *
 *  The flat table is chosen for port pressure, not instruction count: cross-lane shuffles
 *  are port-5-only, so any dependent shuffle cascade saturates that single port, while
 *  @c vpgatherdd issues on the load ports and leaves the shuffle port to the decode.
 *  Gathers pay off on multi-KB tables in general, as less_slow.cpp v0.3.0 "Gather and
 *  Scatter" shows: https://github.com/ashvardanian/less_slow.cpp/releases/tag/v0.3.0 */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,bmi,bmi2,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "bmi", "bmi2", "popcnt")
#endif

#pragma region UAX 14 Line Boundaries forward kernel

#pragma region In register vectorized classifier

/**
 *  @brief Flat-palette index for thirty-two BMP codepoints, bit-exact with
 *      @c sz_rune_line_break_property.
 *
 *  Per lane, @p high_u8x32 holds cp >> 8 and @p low_u8x32 holds cp & 0xFF. The @c bmp_page_lut_
 *  page LUT selects one of the 67 distinct 256-byte pages, then <tt>flat_bmp_[page * 256 + low]</tt> is
 *  fetched by four @c vpgatherdd. The leaf byte indexes @c sz_utf8_linebreaks_flat_palette_, not
 *  the 62-entry cascade palette. Covers the whole BMP.
 */
STRINGZILLA_INLINE __m256i sz_utf8_linebreaks_bmp_index_haswell_(__m256i high_u8x32, __m256i low_u8x32) {
    return sz_utf8_rune_flat_lookup_haswell_(sz_utf8_linebreaks_bmp_page_lut_, sz_utf8_linebreaks_flat_bmp_, high_u8x32,
                                             low_u8x32);
}

/** All-ones lane mask where the single bit @p bit is set in @p bytes_u8x32; @p bit must have
 *  exactly one bit set. */
STRINGZILLA_INLINE __m256i sz_utf8_linebreaks_bit_mask_haswell_(__m256i bytes_u8x32, sz_u8_t bit) {
    __m256i const bit_u8x32 = _mm256_set1_epi8((char)bit);
    return _mm256_cmpeq_epi8(_mm256_and_si256(bytes_u8x32, bit_u8x32), bit_u8x32);
}

/**
 *  @brief Split thirty-two flat-palette indices into the low and high byte of their
 *      16-bit Line_Break descriptors.
 *
 *  Four scale-2 @c vpgatherdd read <tt>flat_palette_[index]</tt> eight lanes at a time - the AVX2 stand-in
 *  for icelake's @c vpermi2w over the two palette tiles, as AVX2 has no cross-lane word permute -
 *  and the shared @c pack4_u32_to_u8_haswell_ narrows each descriptor byte back into lane order.
 *  Every index originates in the flat leaf, so it is always below 56 and the scale-2 gather stays
 *  inside the 64-word padded palette.
 */
STRINGZILLA_INLINE void sz_utf8_linebreaks_flat_palette_descriptors_haswell_(__m256i palette_indices_u8x32,
                                                                             __m256i *descriptor_low_bytes_u8x32,
                                                                             __m256i *descriptor_high_bytes_u8x32) {
    __m128i const indices_low_u8x16 = _mm256_castsi256_si128(palette_indices_u8x32);
    __m128i const indices_high_u8x16 = _mm256_extracti128_si256(palette_indices_u8x32, 1);
    __m128i const index_quarters_u8x16[4] = {indices_low_u8x16, _mm_srli_si128(indices_low_u8x16, 8),
                                             indices_high_u8x16, _mm_srli_si128(indices_high_u8x16, 8)};
    __m256i low_byte_quarters_u32x8[4], high_byte_quarters_u32x8[4];
    for (int quarter = 0; quarter < 4; ++quarter) {
        __m256i const descriptors_u32x8 = _mm256_i32gather_epi32(
            (int const *)sz_utf8_linebreaks_flat_palette_, _mm256_cvtepu8_epi32(index_quarters_u8x16[quarter]), 2);
        low_byte_quarters_u32x8[quarter] = _mm256_and_si256(descriptors_u32x8, _mm256_set1_epi32(0xFF));
        high_byte_quarters_u32x8[quarter] = _mm256_and_si256(_mm256_srli_epi32(descriptors_u32x8, 8),
                                                             _mm256_set1_epi32(0xFF));
    }
    *descriptor_low_bytes_u8x32 = sz_utf8_rune_pack4_u32_to_u8_haswell_(
        low_byte_quarters_u32x8[0], low_byte_quarters_u32x8[1], low_byte_quarters_u32x8[2], low_byte_quarters_u32x8[3]);
    *descriptor_high_bytes_u8x32 = sz_utf8_rune_pack4_u32_to_u8_haswell_(
        high_byte_quarters_u32x8[0], high_byte_quarters_u32x8[1], high_byte_quarters_u32x8[2],
        high_byte_quarters_u32x8[3]);
}

/**
 *  @brief Expand thirty-two flat-palette indices to the LB1-resolved class byte, the engine side
 *      byte and the all-ones DottedCircle lane mask.
 *
 *  The AVX2 twin of @ref sz_utf8_linebreaks_flat_palette_unpack_icelake_. Every descriptor field
 *  the engine reads lives below bit 14 - class in bits 0-5, Pi/Pf in 6/7, EAW and Cn|ExtPict in
 *  8/9, SA-is-mark in 12, DottedCircle in 13 - so the whole unpack stays in the byte domain over
 *  the descriptor's low and high byte, with no 16-bit lane widening. Applies the serial resolution
 *  aliasing (SA → AL/CM, AI/SG/XX → AL, CJ → NS); the RI and ZWJ side bits come from the raw class,
 *  the mark side bit from the resolved class.
 */
STRINGZILLA_INLINE void sz_utf8_linebreaks_flat_palette_unpack_haswell_(__m256i palette_indices_u8x32,
                                                                        __m256i *classes_out_u8x32,
                                                                        __m256i *side_out_u8x32,
                                                                        __m256i *dotted_select_out_u8x32) {
    __m256i descriptor_low_bytes_u8x32, descriptor_high_bytes_u8x32;
    sz_utf8_linebreaks_flat_palette_descriptors_haswell_(palette_indices_u8x32, &descriptor_low_bytes_u8x32,
                                                         &descriptor_high_bytes_u8x32);

    __m256i const raw_classes_u8x32 = _mm256_and_si256(descriptor_low_bytes_u8x32, _mm256_set1_epi8(0x3F));
    __m256i classes_u8x32 = raw_classes_u8x32;
    __m256i const is_sa_u8x32 = _mm256_cmpeq_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_sa_k));
    __m256i const sa_is_mark_u8x32 = sz_utf8_linebreaks_bit_mask_haswell_(descriptor_high_bytes_u8x32, 1 << 4);
    classes_u8x32 = _mm256_blendv_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_al_k), is_sa_u8x32);
    classes_u8x32 = _mm256_blendv_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_cm_k),
                                       _mm256_and_si256(is_sa_u8x32, sa_is_mark_u8x32));
    __m256i const is_alias_u8x32 = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpeq_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_ai_k)),
                        _mm256_cmpeq_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_sg_k))),
        _mm256_cmpeq_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_xx_k)));
    classes_u8x32 = _mm256_blendv_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_al_k), is_alias_u8x32);
    __m256i const is_cj_u8x32 = _mm256_cmpeq_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_cj_k));
    classes_u8x32 = _mm256_blendv_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_ns_k), is_cj_u8x32);

    __m256i side_u8x32 = _mm256_setzero_si256();
    side_u8x32 = _mm256_or_si256(
        side_u8x32, _mm256_and_si256(sz_utf8_linebreaks_bit_mask_haswell_(descriptor_low_bytes_u8x32, 1 << 6),
                                     _mm256_set1_epi8((char)sz_utf8_linebreaks_side_pi_k)));
    side_u8x32 = _mm256_or_si256(
        side_u8x32, _mm256_and_si256(sz_utf8_linebreaks_bit_mask_haswell_(descriptor_low_bytes_u8x32, 1 << 7),
                                     _mm256_set1_epi8((char)sz_utf8_linebreaks_side_pf_k)));
    side_u8x32 = _mm256_or_si256(
        side_u8x32, _mm256_and_si256(sz_utf8_linebreaks_bit_mask_haswell_(descriptor_high_bytes_u8x32, 1 << 0),
                                     _mm256_set1_epi8((char)sz_utf8_linebreaks_side_eaw_k)));
    side_u8x32 = _mm256_or_si256(
        side_u8x32,
        _mm256_and_si256(sz_utf8_linebreaks_bit_mask_haswell_(descriptor_high_bytes_u8x32, 1 << 1),
                         _mm256_set1_epi8((char)(sz_utf8_linebreaks_side_cn_k | sz_utf8_linebreaks_side_extpict_k))));
    side_u8x32 = _mm256_or_si256(
        side_u8x32,
        _mm256_and_si256(_mm256_cmpeq_epi8(raw_classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_ri_k)),
                         _mm256_set1_epi8((char)sz_utf8_linebreaks_side_ri_k)));
    side_u8x32 = _mm256_or_si256(
        side_u8x32,
        _mm256_and_si256(_mm256_cmpeq_epi8(raw_classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_zwj_k)),
                         _mm256_set1_epi8((char)sz_utf8_linebreaks_side_zwj_k)));
    __m256i const class_is_mark_u8x32 = _mm256_or_si256(
        _mm256_cmpeq_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_cm_k)),
        _mm256_cmpeq_epi8(classes_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_zwj_k)));
    side_u8x32 = _mm256_or_si256(
        side_u8x32, _mm256_and_si256(class_is_mark_u8x32, _mm256_set1_epi8((char)sz_utf8_linebreaks_side_mark_k)));

    *classes_out_u8x32 = classes_u8x32;
    *side_out_u8x32 = side_u8x32;
    *dotted_select_out_u8x32 = sz_utf8_linebreaks_bit_mask_haswell_(descriptor_high_bytes_u8x32, 1 << 5);
}

/**
 *  @brief Palette index for thirty-two astral codepoints over the 20-bit offset = cp - 0x10000,
 *      a 5-nibble cascade.
 *
 *  The AVX2 twin of @c sz_utf8_linebreaks_classify_astral16_icelake_, and bit-exact with it.
 *  Per-lane bytes: @p plane_u8x32 holds (offset >> 16) & 0xFF with only the low nibble meaningful,
 *  @p high_u8x32 holds (offset >> 8) & 0xFF, and @p low_u8x32 holds offset & 0xFF.
 */
STRINGZILLA_INLINE __m256i sz_utf8_linebreaks_classify_astral_haswell_(__m256i plane_u8x32, __m256i high_u8x32,
                                                                       __m256i low_u8x32) {
    __m256i const low_nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const n4_u8x32 = _mm256_and_si256(plane_u8x32, low_nibble_mask_u8x32);
    __m256i const n3_u8x32 = _mm256_and_si256(_mm256_srli_epi16(high_u8x32, 4), low_nibble_mask_u8x32);
    __m256i const stage1_index_u8x32 = _mm256_or_si256(_mm256_slli_epi16(n4_u8x32, 4), n3_u8x32);
    __m256i const page_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_linebreaks_astral_stage1_, stage1_index_u8x32);
    __m256i const n2_u8x32 = _mm256_and_si256(high_u8x32, low_nibble_mask_u8x32);
    __m256i const leaf2_lo_u8x32 = sz_utf8_rune_cascade_stage_haswell_(
        sz_utf8_linebreaks_astral_stage2_low_, sz_utf8_linebreaks_astral_stage2_low_count_k / 16, page_u8x32, n2_u8x32);
    __m256i const n1_u8x32 = _mm256_and_si256(_mm256_srli_epi16(low_u8x32, 4), low_nibble_mask_u8x32);
    __m256i const leaf_lo_u8x32 = sz_utf8_rune_cascade_stage_haswell_(sz_utf8_linebreaks_astral_stage3_low_,
                                                                      sz_utf8_linebreaks_astral_stage3_low_count_k / 16,
                                                                      leaf2_lo_u8x32, n1_u8x32);
    __m256i const leaf_hi_u8x32 = sz_utf8_rune_cascade_stage_haswell_(
        sz_utf8_linebreaks_astral_stage3_high_, sz_utf8_linebreaks_astral_stage3_high_count_k / 16, leaf2_lo_u8x32,
        n1_u8x32);
    __m256i const n0_u8x32 = _mm256_and_si256(low_u8x32, low_nibble_mask_u8x32);
    __m256i const leaf_group_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(leaf_lo_u8x32, 4), low_nibble_mask_u8x32),
        _mm256_slli_epi16(leaf_hi_u8x32, 4));
    __m256i const leaf_low_nibble_u8x32 = _mm256_and_si256(leaf_lo_u8x32, low_nibble_mask_u8x32);
    __m256i const stage4_lut_index_u8x32 = _mm256_or_si256(_mm256_slli_epi16(leaf_low_nibble_u8x32, 4), n0_u8x32);
    __m256i result_u8x32 = _mm256_setzero_si256();
    for (int group = 0; group < (int)sz_utf8_linebreaks_astral_leaf_groups_k; ++group) {
        __m256i const value_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_linebreaks_astral_stage4_groups_ + group * 256,
                                                                 stage4_lut_index_u8x32);
        __m256i const here_u8x32 = _mm256_cmpeq_epi8(leaf_group_u8x32, _mm256_set1_epi8((char)group));
        result_u8x32 = _mm256_blendv_epi8(result_u8x32, value_u8x32, here_u8x32);
    }
    return result_u8x32;
}

/** Per-half unsigned @p value_u8x32 ≥ @p bound_u8x32 mask, since AVX2 has no unsigned compare:
 *  <tt>max_epu8(value, bound) == value</tt>. */
STRINGZILLA_INLINE __m256i sz_utf8_linebreaks_cmpge_epu8_haswell_(__m256i value_u8x32, __m256i bound_u8x32) {
    return _mm256_cmpeq_epi8(_mm256_max_epu8(value_u8x32, bound_u8x32), value_u8x32);
}

/**
 *  @brief Per-half unsigned @p value_u8x32 < @p bound_u8x32 mask: the complement of the ≥ mask.
 *
 *  The @c min_epu8 form, <tt>min_epu8(value, bound) == value && value != bound</tt>, is awkward, and
 *  the ≥ negation via <tt>min_epu8(value, bound - 1) == value</tt> is fragile at a zero bound; instead
 *  AND-NOT the ≥ mask against ones, which keeps it branch- and bias-free.
 */
STRINGZILLA_INLINE __m256i sz_utf8_linebreaks_cmplt_epu8_haswell_(__m256i value_u8x32, __m256i bound_u8x32) {
    return _mm256_andnot_si256(sz_utf8_linebreaks_cmpge_epu8_haswell_(value_u8x32, bound_u8x32),
                               _mm256_set1_epi8((char)0xFF));
}

/** A 64-bit "(byte & @p mask) == @p pattern" lane mask over both window halves, via @c vpand
 *  and @c vpcmpeqb. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_linebreaks_byte_match_haswell_(__m256i low_half_u8x32, __m256i high_half_u8x32,
                                                                   sz_u8_t mask, sz_u8_t pattern) {
    __m256i const mask_byte_u8x32 = _mm256_set1_epi8((char)mask), pattern_byte_u8x32 = _mm256_set1_epi8((char)pattern);
    return sz_utf8_mask_combine_haswell_(
        _mm256_cmpeq_epi8(_mm256_and_si256(low_half_u8x32, mask_byte_u8x32), pattern_byte_u8x32),
        _mm256_cmpeq_epi8(_mm256_and_si256(high_half_u8x32, mask_byte_u8x32), pattern_byte_u8x32));
}

/** A 64-bit "byte == @p value" lane mask over both window halves. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_linebreaks_byte_equal_haswell_(__m256i low_half_u8x32, __m256i high_half_u8x32,
                                                                   sz_u8_t value) {
    __m256i const value_byte_u8x32 = _mm256_set1_epi8((char)value);
    return sz_utf8_mask_combine_haswell_(_mm256_cmpeq_epi8(low_half_u8x32, value_byte_u8x32),
                                         _mm256_cmpeq_epi8(high_half_u8x32, value_byte_u8x32));
}

/** A 64-bit unsigned "byte ≥ @p bound" lane mask over both window halves. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_linebreaks_byte_ge_haswell_(__m256i low_half_u8x32, __m256i high_half_u8x32,
                                                                sz_u8_t bound) {
    __m256i const bound_u8x32 = _mm256_set1_epi8((char)bound);
    return sz_utf8_mask_combine_haswell_(sz_utf8_linebreaks_cmpge_epu8_haswell_(low_half_u8x32, bound_u8x32),
                                         sz_utf8_linebreaks_cmpge_epu8_haswell_(high_half_u8x32, bound_u8x32));
}

/** A 64-bit unsigned "byte < @p bound" lane mask over both window halves. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_linebreaks_byte_lt_haswell_(__m256i low_half_u8x32, __m256i high_half_u8x32,
                                                                sz_u8_t bound) {
    __m256i const bound_u8x32 = _mm256_set1_epi8((char)bound);
    return sz_utf8_mask_combine_haswell_(sz_utf8_linebreaks_cmplt_epu8_haswell_(low_half_u8x32, bound_u8x32),
                                         sz_utf8_linebreaks_cmplt_epu8_haswell_(high_half_u8x32, bound_u8x32));
}

/** The class or side byte held at byte-lane @p lane, extracted in-register without a
 *  scalar window store. */
STRINGZILLA_INLINE sz_u8_t sz_utf8_linebreaks_byte_at_haswell_(__m256i lanes_lo_u8x32, __m256i lanes_hi_u8x32,
                                                               sz_size_t lane) {
    __m256i const source_u8x32 = lane < 32 ? lanes_lo_u8x32 : lanes_hi_u8x32;
    sz_size_t const within = lane < 32 ? lane : lane - 32;
    sz_u8_t bytes[32];
    _mm256_storeu_si256((__m256i *)bytes, source_u8x32);
    return bytes[within];
}

/** Per-window AVX2 byte-lane classification: class and side per lane as two @c __m256i halves, plus
 *  the effective-start and U+FFFD masks. The Haswell twin of @ref sz_utf8_linebreaks_classified_t.
 *   */
typedef struct sz_utf8_linebreaks_classified_haswell_t {

    /** Per-byte-lane Line_Break class, lanes [0,32) (valid only on @c starts lanes). */
    __m256i classes_low_u8x32;

    /** Per-byte-lane Line_Break class, lanes [32,64). */
    __m256i classes_high_u8x32;

    /** Per-byte-lane engine side byte, lanes [0,32). */
    __m256i side_low_u8x32;

    /** Per-byte-lane engine side byte, lanes [32,64). */
    __m256i side_high_u8x32;

    /** Bit i set => lane i is DottedCircle U+25CC. */
    sz_u64_t dotted;

    /** Effective codepoint starts: valid leads (at their lane) + 1-byte U+FFFD units. */
    sz_u64_t starts;

    /** Effective-start lanes that are ill-formed (decoded as U+FFFD, class AL). */
    sz_u64_t replacement;

    /** Bytes that are not effective starts (consumed continuations) within @c loaded. */
    sz_u64_t non_start;

    /** Bytes loaded into this window (<= 64). */
    sz_size_t loaded;
} sz_utf8_linebreaks_classified_haswell_t;

/** Compute the third forward neighbour <tt>next3[i] = window[i+3]</tt> over all 64 lanes with mod-64 wrap,
 *  the AVX2 twin of icelake's <tt>_mm512_permutexvar_epi8(lane_identity+3)</tt>. Same idiom as the
 *  substrate @c forward_neighbours_haswell_: @c permute2x128 brings the successor 128-bit block in,
 *  then @c alignr shifts by 3. */
STRINGZILLA_INLINE void sz_utf8_linebreaks_next3_haswell_(__m256i window_lo_u8x32, __m256i window_hi_u8x32,
                                                          __m256i *next3_lo_u8x32, __m256i *next3_hi_u8x32) {
    __m256i const low_successor_u8x32 = _mm256_permute2x128_si256(window_lo_u8x32, window_hi_u8x32, 0x21);
    *next3_lo_u8x32 = _mm256_alignr_epi8(low_successor_u8x32, window_lo_u8x32, 3);
    __m256i const high_successor_u8x32 = _mm256_permute2x128_si256(window_hi_u8x32, window_lo_u8x32, 0x21);
    *next3_hi_u8x32 = _mm256_alignr_epi8(high_successor_u8x32, window_hi_u8x32, 3);
}

/** Resolve the per-lane palette index of one half to class, side and dotted bytes through the
 *  precomputed 62-entry palette tables. @c lut256_haswell_ reads each 64-entry table by
 *  @p index_u8x32, which is below 64, so only the low four rows are selected; bit-identical to the
 *  icelake @c vpermb palette permute. */
STRINGZILLA_INLINE void sz_utf8_linebreaks_palette_unpack_haswell_(__m256i index_u8x32, __m256i *classes_u8x32,
                                                                   __m256i *side_u8x32, __m256i *dotted_u8x32) {
    *classes_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_linebreaks_palette_class_, index_u8x32);
    *side_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_linebreaks_palette_side_, index_u8x32);
    *dotted_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_linebreaks_palette_dotted_, index_u8x32);
}

/**
 *  @brief Classify a decoded 64-byte window onto byte-start lanes, in-register and zero-scalar.
 *
 *  The AVX2 twin of @ref sz_utf8_linebreaks_classify_window_icelake_, bit-identical on every lane.
 *  Reproduces the serial "consume-1 U+FFFD" malformed policy: an invalid lead, a short or stray
 *  continuation, an overlong, a surrogate, or an out-of-range lead each become one single-byte
 *  U+FFFD unit of class AL.
 */
STRINGZILLA_INLINE sz_utf8_linebreaks_classified_haswell_t sz_utf8_linebreaks_classify_window_haswell_(
    sz_utf8_rune_window_haswell_t window) {
    sz_u64_t const loaded_mask = sz_u64_mask_until_serial_(window.loaded);
    sz_u64_t const continuation = window.continuation & loaded_mask;
    sz_u64_t const two_byte = window.two_byte_starts;
    sz_u64_t const three_byte = window.three_byte_starts;
    sz_u64_t const four_byte = window.four_byte_starts;
    __m256i const raw_lo_u8x32 = window.window_low_u8x32, raw_hi_u8x32 = window.window_high_u8x32;

    //  Forward neighbours (mod-64 wrap, matching icelake's `_mm512_permutexvar_epi8`).
    __m256i next1_lo_u8x32, next1_hi_u8x32, next2_lo_u8x32, next2_hi_u8x32, next3_lo_u8x32, next3_hi_u8x32;
    sz_utf8_forward_neighbours_haswell_(raw_lo_u8x32, raw_hi_u8x32, &next1_lo_u8x32, &next1_hi_u8x32, &next2_lo_u8x32,
                                        &next2_hi_u8x32);
    sz_utf8_linebreaks_next3_haswell_(raw_lo_u8x32, raw_hi_u8x32, &next3_lo_u8x32, &next3_hi_u8x32);

    sz_u64_t const next1_continuation = continuation >> 1, next2_continuation = continuation >> 2,
                   next3_continuation = continuation >> 3;

    //  Ill-formed-lead gate (LEVER B), bit-identical to icelake: only C0/C1, E0, ED, F0, F4/>=F5 leads can be
    //  overlong / surrogate / out-of-range; detect their presence with raw-only tests and, when absent, take the
    //  cheap "lead + enough continuations" validity path.
    sz_u64_t const lead_c0_c1 = sz_utf8_linebreaks_byte_ge_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xC0) &
                                sz_utf8_linebreaks_byte_lt_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xC2);
    sz_u64_t const lead_e0 = sz_utf8_linebreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xE0);
    sz_u64_t const lead_ed = sz_utf8_linebreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xED);
    sz_u64_t const lead_f0 = sz_utf8_linebreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xF0);
    sz_u64_t const lead_f4_or_above = sz_utf8_linebreaks_byte_ge_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xF4);
    sz_u64_t const danger_leads = (lead_c0_c1 | lead_e0 | lead_ed | lead_f0 | lead_f4_or_above) & loaded_mask;

    sz_u64_t valid2, valid3, valid4;
    if (!danger_leads) {
        valid2 = two_byte & next1_continuation;
        valid3 = three_byte & next1_continuation & next2_continuation;
        valid4 = four_byte & next1_continuation & next2_continuation & next3_continuation;
    }
    else {
        //  Exact prior algebra: per-lane value-bit predicates for overlong / surrogate / out-of-range detection.
        sz_u64_t const lead_not_overlong2 = ~sz_utf8_linebreaks_byte_match_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0x1E,
                                                                                    0x00); // (raw & 0x1E) != 0
        sz_u64_t const b0_e0 = lead_e0, b0_ed = lead_ed, b0_f0 = lead_f0;
        sz_u64_t const b0_f4 = sz_utf8_linebreaks_byte_equal_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xF4);
        sz_u64_t const b0_above_f4 = sz_utf8_linebreaks_byte_ge_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0xF5);
        sz_u64_t const b1_lt_a0 = sz_utf8_linebreaks_byte_lt_haswell_(next1_lo_u8x32, next1_hi_u8x32, 0xA0);
        sz_u64_t const b1_ge_a0 = sz_utf8_linebreaks_byte_ge_haswell_(next1_lo_u8x32, next1_hi_u8x32, 0xA0);
        sz_u64_t const b1_lt_90 = sz_utf8_linebreaks_byte_lt_haswell_(next1_lo_u8x32, next1_hi_u8x32, 0x90);
        sz_u64_t const b1_ge_90 = sz_utf8_linebreaks_byte_ge_haswell_(next1_lo_u8x32, next1_hi_u8x32, 0x90);

        sz_u64_t const overlong3 = three_byte & b0_e0 & b1_lt_a0;
        sz_u64_t const surrogate3 = three_byte & b0_ed & b1_ge_a0;
        sz_u64_t const overlong4 = four_byte & b0_f0 & b1_lt_90;
        sz_u64_t const above4 = four_byte & ((b0_f4 & b1_ge_90) | b0_above_f4);
        valid2 = two_byte & next1_continuation & lead_not_overlong2;
        valid3 = three_byte & next1_continuation & next2_continuation & ~overlong3 & ~surrogate3;
        valid4 = four_byte & next1_continuation & next2_continuation & next3_continuation & ~overlong4 & ~above4;
    }
    sz_u64_t const true_ascii = sz_utf8_linebreaks_byte_lt_haswell_(raw_lo_u8x32, raw_hi_u8x32, 0x80) & loaded_mask &
                                ~continuation;

    //  Rebuild high/low per lead length so cp = (plane<<16)|(high<<8)|low is exact (decode_window_ uses the
    //  2/3-byte formula only). Replacement lanes are overridden downstream, so their garbage never reaches the
    //  palette. low4/high4 mirror the icelake 4-byte reconstruction.
    __m256i const low_four_lo_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next2_lo_u8x32, _mm256_set1_epi8(0x03)), 6),
                         _mm256_set1_epi8((char)0xC0)),
        _mm256_and_si256(next3_lo_u8x32, _mm256_set1_epi8(0x3F)));
    __m256i const low_four_hi_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next2_hi_u8x32, _mm256_set1_epi8(0x03)), 6),
                         _mm256_set1_epi8((char)0xC0)),
        _mm256_and_si256(next3_hi_u8x32, _mm256_set1_epi8(0x3F)));
    __m256i const high_four_lo_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next1_lo_u8x32, _mm256_set1_epi8(0x0F)), 4),
                         _mm256_set1_epi8((char)0xF0)),
        sz_utf8_srl8_haswell_(next2_lo_u8x32, 2, 0x0F));
    __m256i const high_four_hi_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(next1_hi_u8x32, _mm256_set1_epi8(0x0F)), 4),
                         _mm256_set1_epi8((char)0xF0)),
        sz_utf8_srl8_haswell_(next2_hi_u8x32, 2, 0x0F));

    __m256i const ascii_select_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)true_ascii);
    __m256i const ascii_select_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(true_ascii >> 32));
    __m256i const four_select_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)four_byte);
    __m256i const four_select_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(four_byte >> 32));

    __m256i low_lo_u8x32 = _mm256_blendv_epi8(window.low_byte_low_u8x32, raw_lo_u8x32, ascii_select_lo_u8x32);
    __m256i low_hi_u8x32 = _mm256_blendv_epi8(window.low_byte_high_u8x32, raw_hi_u8x32, ascii_select_hi_u8x32);
    low_lo_u8x32 = _mm256_blendv_epi8(low_lo_u8x32, low_four_lo_u8x32, four_select_lo_u8x32);
    low_hi_u8x32 = _mm256_blendv_epi8(low_hi_u8x32, low_four_hi_u8x32, four_select_hi_u8x32);
    //  high is zeroed on ASCII lanes (cp == raw byte, high == 0), then 4-byte high reconstructed.
    __m256i high_lo_u8x32 = _mm256_andnot_si256(ascii_select_lo_u8x32, window.high_byte_low_u8x32);
    __m256i high_hi_u8x32 = _mm256_andnot_si256(ascii_select_hi_u8x32, window.high_byte_high_u8x32);
    high_lo_u8x32 = _mm256_blendv_epi8(high_lo_u8x32, high_four_lo_u8x32, four_select_lo_u8x32);
    high_hi_u8x32 = _mm256_blendv_epi8(high_hi_u8x32, high_four_hi_u8x32, four_select_hi_u8x32);

    sz_u64_t const valid_start = true_ascii | valid2 | valid3 | valid4;
    sz_u64_t const consumed = (((valid2 | valid3 | valid4) << 1) | ((valid3 | valid4) << 2) | (valid4 << 3)) &
                              continuation & loaded_mask;
    sz_u64_t const starts = loaded_mask & ~consumed;
    sz_u64_t const replacement = starts & ~valid_start;

    //  4-byte plane bits (bits 16..20 of the codepoint); zero on every non-4-byte lane.
    __m256i const plane_lo_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(raw_lo_u8x32, _mm256_set1_epi8(0x07)), 2),
                         _mm256_set1_epi8(0x1C)),
        sz_utf8_srl8_haswell_(next1_lo_u8x32, 4, 0x03));
    __m256i const plane_hi_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_slli_epi16(_mm256_and_si256(raw_hi_u8x32, _mm256_set1_epi8(0x07)), 2),
                         _mm256_set1_epi8(0x1C)),
        sz_utf8_srl8_haswell_(next1_hi_u8x32, 4, 0x03));
    __m256i const plane_masked_lo_u8x32 = _mm256_and_si256(four_select_lo_u8x32, plane_lo_u8x32);
    __m256i const plane_masked_hi_u8x32 = _mm256_and_si256(four_select_hi_u8x32, plane_hi_u8x32);

    //  Flat-palette index per byte-lane, in one pass. BMP (cp < 0x10000) through the
    //  page-compressed flat leaf; replacement lanes forced to U+FFFD's index (U+FFFD is itself BMP,
    //  so it shares this index space). Astral lanes cannot join here: the astral cascade still
    //  speaks the 62-entry palette, a different index space, so they are blended after the
    //  expansion, on the resolved class/side bytes. Only valid 4-byte starts join that late blend:
    //  an invalid 4-byte lead is a replacement lane whose U+FFFD resolution must survive it, so
    //  `valid4`, not `four_byte`, gates the blend.
    sz_u64_t const is_astral = valid4 & loaded_mask;
    __m256i palette_indices_low_u8x32 = sz_utf8_linebreaks_bmp_index_haswell_(high_lo_u8x32, low_lo_u8x32);
    __m256i palette_indices_high_u8x32 = sz_utf8_linebreaks_bmp_index_haswell_(high_hi_u8x32, low_hi_u8x32);
    if (replacement) {
        __m256i const replacement_indices_u8x32 = sz_utf8_linebreaks_bmp_index_haswell_(_mm256_set1_epi8((char)0xFF),
                                                                                        _mm256_set1_epi8((char)0xFD));
        __m256i const replacement_select_low_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)replacement);
        __m256i const replacement_select_high_u8x32 = sz_utf8_byte_mask_from_bits_haswell_(
            (sz_u32_t)(replacement >> 32));
        palette_indices_low_u8x32 = _mm256_blendv_epi8(palette_indices_low_u8x32, replacement_indices_u8x32,
                                                       replacement_select_low_u8x32);
        palette_indices_high_u8x32 = _mm256_blendv_epi8(palette_indices_high_u8x32, replacement_indices_u8x32,
                                                        replacement_select_high_u8x32);
    }

    sz_utf8_linebreaks_classified_haswell_t result;
    __m256i dotted_select_low_u8x32, dotted_select_high_u8x32;
    sz_utf8_linebreaks_flat_palette_unpack_haswell_(palette_indices_low_u8x32, &result.classes_low_u8x32,
                                                    &result.side_low_u8x32, &dotted_select_low_u8x32);
    sz_utf8_linebreaks_flat_palette_unpack_haswell_(palette_indices_high_u8x32, &result.classes_high_u8x32,
                                                    &result.side_high_u8x32, &dotted_select_high_u8x32);
    if (is_astral) {
        //  The astral cascade is addressed by offset = codepoint - 0x10000; the codepoint's plane
        //  byte is `(cp>>16)` (>=1 for astral), so the offset plane nibble is `plane - 1`. The low
        //  16 bits are unchanged by subtracting 0x10000, so `high`/`low` feed the cascade directly.
        //  Its 62-entry palette's byte tables carry the very same LB1 resolution the flat
        //  descriptor unpack applies (verified entry by entry), so blending the resolved bytes
        //  matches blending indices in a single shared space, which the two palettes do not form.
        __m256i const astral_select_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)is_astral);
        __m256i const astral_select_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(is_astral >> 32));
        __m256i const plane_off_lo_u8x32 = _mm256_sub_epi8(plane_masked_lo_u8x32, _mm256_set1_epi8(1));
        __m256i const plane_off_hi_u8x32 = _mm256_sub_epi8(plane_masked_hi_u8x32, _mm256_set1_epi8(1));
        __m256i const astral_indices_low_u8x32 = sz_utf8_linebreaks_classify_astral_haswell_(
            plane_off_lo_u8x32, high_lo_u8x32, low_lo_u8x32);
        __m256i const astral_indices_high_u8x32 = sz_utf8_linebreaks_classify_astral_haswell_(
            plane_off_hi_u8x32, high_hi_u8x32, low_hi_u8x32);
        __m256i astral_classes_u8x32, astral_side_u8x32, astral_dotted_bytes_u8x32;
        sz_utf8_linebreaks_palette_unpack_haswell_(astral_indices_low_u8x32, &astral_classes_u8x32, &astral_side_u8x32,
                                                   &astral_dotted_bytes_u8x32);
        result.classes_low_u8x32 = _mm256_blendv_epi8(result.classes_low_u8x32, astral_classes_u8x32,
                                                      astral_select_lo_u8x32);
        result.side_low_u8x32 = _mm256_blendv_epi8(result.side_low_u8x32, astral_side_u8x32, astral_select_lo_u8x32);
        dotted_select_low_u8x32 = _mm256_blendv_epi8(
            dotted_select_low_u8x32, _mm256_cmpgt_epi8(astral_dotted_bytes_u8x32, _mm256_setzero_si256()),
            astral_select_lo_u8x32);
        sz_utf8_linebreaks_palette_unpack_haswell_(astral_indices_high_u8x32, &astral_classes_u8x32, &astral_side_u8x32,
                                                   &astral_dotted_bytes_u8x32);
        result.classes_high_u8x32 = _mm256_blendv_epi8(result.classes_high_u8x32, astral_classes_u8x32,
                                                       astral_select_hi_u8x32);
        result.side_high_u8x32 = _mm256_blendv_epi8(result.side_high_u8x32, astral_side_u8x32, astral_select_hi_u8x32);
        dotted_select_high_u8x32 = _mm256_blendv_epi8(
            dotted_select_high_u8x32, _mm256_cmpgt_epi8(astral_dotted_bytes_u8x32, _mm256_setzero_si256()),
            astral_select_hi_u8x32);
    }
    sz_u64_t const dotted = sz_utf8_mask_combine_haswell_(dotted_select_low_u8x32, dotted_select_high_u8x32);
    result.dotted = dotted & starts;
    result.starts = starts;
    result.replacement = replacement;
    result.non_start = loaded_mask & ~starts;
    result.loaded = window.loaded;
    return result;
}

#pragma endregion In register vectorized classifier

#pragma region Mask algebra rule engine

/** Build a 64-bit "lane class == @p cls" mask over both class halves, two @c vpcmpeqb then
 *  a mask combine. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_linebreaks_class_mask_haswell_(__m256i classes_lo_u8x32, __m256i classes_hi_u8x32,
                                                                   sz_u8_t cls) {
    return sz_utf8_linebreaks_byte_equal_haswell_(classes_lo_u8x32, classes_hi_u8x32, cls);
}

/** Build a 64-bit "lane (side & @p bit) ≠ 0" mask over both side halves. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_linebreaks_side_mask_haswell_(__m256i side_lo_u8x32, __m256i side_hi_u8x32,
                                                                  sz_u8_t bit) {
    __m256i const bit_u8x32 = _mm256_set1_epi8((char)bit);
    __m256i const masked_lo_u8x32 = _mm256_and_si256(side_lo_u8x32, bit_u8x32),
                  masked_hi_u8x32 = _mm256_and_si256(side_hi_u8x32, bit_u8x32);
    return sz_utf8_mask_combine_haswell_(_mm256_or_si256(_mm256_cmpgt_epi8(masked_lo_u8x32, _mm256_setzero_si256()),
                                                         _mm256_cmpeq_epi8(masked_lo_u8x32, bit_u8x32)),
                                         _mm256_or_si256(_mm256_cmpgt_epi8(masked_hi_u8x32, _mm256_setzero_si256()),
                                                         _mm256_cmpeq_epi8(masked_hi_u8x32, bit_u8x32)));
}

/** Byte-lane gate and base derivation for LB9 and LB10: the AVX2 twin of
 *  @ref sz_utf8_linebreaks_byte_frame_icelake_. */
typedef struct sz_utf8_linebreaks_byte_frame_haswell_t {

    /** Class per lane [0,32) with lone marks reclassified to AL (LB10). */
    __m256i classes_low_u8x32;

    /** Class per lane [32,64). */
    __m256i classes_high_u8x32;

    /** Cluster-base lanes (every effective start except an attached CM/ZWJ). */
    sz_u64_t base;

    /** Transparent lanes for neighbour fills: continuations + attached-mark starts. */
    sz_u64_t gate;

    /** Attached CM/ZWJ start lanes (LB9). */
    sz_u64_t attached;

    /** LB10 lone marks reclassified to AL; their side bits must be cleared. */
    sz_u64_t lone_mark;
} sz_utf8_linebreaks_byte_frame_haswell_t;

STRINGZILLA_INLINE sz_utf8_linebreaks_byte_frame_haswell_t sz_utf8_linebreaks_byte_frame_haswell_(
    sz_utf8_linebreaks_classified_haswell_t classified, sz_u64_t carried_base) {
    sz_u64_t const starts = classified.starts, non_start = classified.non_start;
    __m256i const classes_lo_u8x32 = classified.classes_low_u8x32, classes_hi_u8x32 = classified.classes_high_u8x32;
    sz_u64_t const mark_start =
        (sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32, sz_utf8_linebreaks_cm_k) |
         sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32, sz_utf8_linebreaks_zwj_k)) &
        starts;
    sz_u64_t const excluded =
        (sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32, sz_utf8_linebreaks_bk_k) |
         sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32, sz_utf8_linebreaks_cr_k) |
         sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32, sz_utf8_linebreaks_lf_k) |
         sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32, sz_utf8_linebreaks_nl_k) |
         sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32, sz_utf8_linebreaks_sp_k) |
         sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32, sz_utf8_linebreaks_zw_k)) &
        starts;
    sz_u64_t const good_base = starts & ~excluded & ~mark_start;
    sz_u64_t const mark_bytes = sz_u64_fill_right_(mark_start, non_start) | mark_start;
    sz_u64_t const flood = sz_u64_fill_right_(good_base | (mark_start & carried_base), non_start | mark_bytes);
    sz_u64_t const attached = flood & mark_start;
    sz_u64_t const lone_mark = mark_start & ~attached;

    sz_utf8_linebreaks_byte_frame_haswell_t frame;
    //  Reclassify lone marks to AL in both halves (LB10).
    __m256i const al_u8x32 = _mm256_set1_epi8((char)sz_utf8_linebreaks_al_k);
    __m256i const lone_select_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)lone_mark);
    __m256i const lone_select_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(lone_mark >> 32));
    frame.classes_low_u8x32 = _mm256_blendv_epi8(classes_lo_u8x32, al_u8x32, lone_select_lo_u8x32);
    frame.classes_high_u8x32 = _mm256_blendv_epi8(classes_hi_u8x32, al_u8x32, lone_select_hi_u8x32);
    frame.base = starts & ~attached;
    frame.gate = non_start | attached;
    frame.attached = attached;
    frame.lone_mark = lone_mark;
    return frame;
}

/**
 *  @brief Lowers one classified 64-byte window to the portable @ref sz_utf8_linebreaks_frame_t.
 *
 *  A per-ISA extractor, the AVX2 twin of @ref sz_utf8_linebreaks_build_frame_icelake_. Builds the
 *  byte-level cluster frame for LB9 and LB10, and materializes per-class membership after the LB10
 *  reclassify, the raw ZWJ and five side-bit masks, and the per-lane class and side bytes, two
 *  @c vpstoreu halves each.
 */
STRINGZILLA_INLINE sz_utf8_linebreaks_frame_t sz_utf8_linebreaks_build_frame_haswell_(
    sz_utf8_linebreaks_classified_haswell_t classified, sz_u64_t carried_base, sz_u8_t *effective_class_byte_out,
    sz_u8_t *side_byte_out) {
    sz_utf8_linebreaks_byte_frame_haswell_t const byte_frame = sz_utf8_linebreaks_byte_frame_haswell_(classified,
                                                                                                      carried_base);
    __m256i const classes_lo_u8x32 = byte_frame.classes_low_u8x32, classes_hi_u8x32 = byte_frame.classes_high_u8x32;
    //  LB10 reclassify carries the side bits with it: zero the side byte on lone-mark lanes (serial zeros the
    //  descriptor). `andnot(lone_select, side)` clears those lanes.
    __m256i const lone_select_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)byte_frame.lone_mark);
    __m256i const lone_select_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(byte_frame.lone_mark >> 32));
    __m256i const side_lo_u8x32 = _mm256_andnot_si256(lone_select_lo_u8x32, classified.side_low_u8x32);
    __m256i const side_hi_u8x32 = _mm256_andnot_si256(lone_select_hi_u8x32, classified.side_high_u8x32);

    sz_utf8_linebreaks_frame_t frame;
    frame.base = byte_frame.base;
    frame.gate = byte_frame.gate;
    frame.attached = byte_frame.attached;
    frame.lone_mark = byte_frame.lone_mark;
    frame.non_start = classified.non_start;
    frame.dotted = classified.dotted;
    frame.starts = classified.starts;
    frame.replacement = classified.replacement;
    //  Full unroll is load-bearing (mirrors icelake): SROA promotes the per-class array to registers and drops the
    //  `vpcmpeqb` pairs for classes the engine never reads; a runtime index keeps it stack-resident (~7% slower).
#pragma GCC unroll sz_utf8_linebreaks_class_count_k
    for (sz_size_t cls = 0; cls != sz_utf8_linebreaks_class_count_k; ++cls)
        frame.effective_class[cls] = sz_utf8_linebreaks_class_mask_haswell_(classes_lo_u8x32, classes_hi_u8x32,
                                                                            (sz_u8_t)cls);
    frame.raw_zwj = sz_utf8_linebreaks_class_mask_haswell_(classified.classes_low_u8x32, classified.classes_high_u8x32,
                                                           sz_utf8_linebreaks_zwj_k);
    frame.side_pi = sz_utf8_linebreaks_side_mask_haswell_(side_lo_u8x32, side_hi_u8x32, sz_utf8_linebreaks_side_pi_k);
    frame.side_pf = sz_utf8_linebreaks_side_mask_haswell_(side_lo_u8x32, side_hi_u8x32, sz_utf8_linebreaks_side_pf_k);
    frame.side_eaw = sz_utf8_linebreaks_side_mask_haswell_(side_lo_u8x32, side_hi_u8x32, sz_utf8_linebreaks_side_eaw_k);
    frame.side_cn = sz_utf8_linebreaks_side_mask_haswell_(side_lo_u8x32, side_hi_u8x32, sz_utf8_linebreaks_side_cn_k);
    frame.side_ext = sz_utf8_linebreaks_side_mask_haswell_(side_lo_u8x32, side_hi_u8x32,
                                                           sz_utf8_linebreaks_side_extpict_k);
    _mm256_storeu_si256((__m256i *)(effective_class_byte_out + 0), classes_lo_u8x32);
    _mm256_storeu_si256((__m256i *)(effective_class_byte_out + 32), classes_hi_u8x32);
    _mm256_storeu_si256((__m256i *)(side_byte_out + 0), side_lo_u8x32);
    _mm256_storeu_si256((__m256i *)(side_byte_out + 32), side_hi_u8x32);
    return frame;
}

/** Byte-level UAX-14 rule engine, Haswell entry: extract the portable frame in-register, then
 *  delegate every LB1-LB31 decision to the portable @ref sz_utf8_linebreaks_decide_window_. */
STRINGZILLA_INLINE sz_utf8_linebreaks_window_t sz_utf8_linebreaks_decide_window_haswell_(
    sz_utf8_linebreaks_classified_haswell_t classified, sz_utf8_linebreaks_carry_t carry,
    sz_utf8_linebreaks_carry_t *carry_out, sz_size_t complete_limit, sz_bool_t more_text) {
    sz_u8_t effective_class_byte[64], side_byte[64];
    sz_utf8_linebreaks_frame_t const frame = sz_utf8_linebreaks_build_frame_haswell_(
        classified, sz_utf8_linebreaks_carried_base_(carry), effective_class_byte, side_byte);
    return sz_utf8_linebreaks_decide_window_(&frame, effective_class_byte, side_byte, carry, carry_out, complete_limit,
                                             more_text);
}

#pragma endregion Mask algebra rule engine

#pragma region Forward driver

/** Largest byte prefix of the window whose codepoints are all fully loaded, never below 1: the AVX2
 *  twin of @ref sz_utf8_linebreaks_complete_limit_icelake_ over the Haswell window struct. */
STRINGZILLA_INLINE sz_size_t sz_utf8_linebreaks_complete_limit_haswell_(sz_utf8_rune_window_haswell_t window,
                                                                        sz_bool_t more_text) {
    sz_size_t const loaded = window.loaded;
    if (!more_text) return loaded;
    sz_u64_t const valid = sz_u64_mask_until_serial_(loaded);
    sz_u64_t const starts = window.codepoint_starts & valid;
    sz_u64_t const two = window.two_byte_starts & starts;
    sz_u64_t const three = window.three_byte_starts & starts;
    sz_u64_t const four = window.four_byte_starts & starts;
    sz_u64_t const straddle = ((two & ~sz_u64_mask_until_serial_(loaded > 1 ? loaded - 1 : 0)) |
                               (three & ~sz_u64_mask_until_serial_(loaded > 2 ? loaded - 2 : 0)) |
                               (four & ~sz_u64_mask_until_serial_(loaded > 3 ? loaded - 3 : 0))) &
                              valid;
    sz_size_t const limit = straddle ? (sz_size_t)_tzcnt_u64(straddle) : loaded;
    return limit > 0 ? limit : loaded;
}

/** Byte-level zero-scalar forward UAX-14 kernel for Haswell AVX2: the overlap-free advancing driver
 *  mirroring @ref sz_utf8_linebreaks_icelake_ over the AVX2 window, classify and drain leaves. */
STRINGZILLA_INLINE sz_size_t sz_utf8_linebreaks_haswell_( //
    sz_cptr_t text, sz_size_t length,                     //
    sz_size_t *lengths, sz_size_t capacity) {

    if (length < 64) return sz_utf8_linebreaks_serial_(text, length, lengths, capacity);
    if (length == 0 || capacity == 0) return 0;
    sz_u8_t const *bytes = (sz_u8_t const *)text;
    sz_size_t produced = 0;
    sz_size_t line_start = 0;
    sz_size_t deferred_position = 0;
    sz_size_t position = 0;
    sz_utf8_linebreaks_carry_t carry = sz_utf8_linebreaks_carry_sot_();

    while (position < length) {
        sz_utf8_rune_window_haswell_t const window = sz_utf8_rune_decode_window_haswell_(bytes + position,
                                                                                         length - position);
        sz_bool_t const more_text = (sz_bool_t)(position + window.loaded < length);
        sz_size_t const complete_limit = sz_utf8_linebreaks_complete_limit_haswell_(window, more_text);
        sz_utf8_linebreaks_classified_haswell_t const classified = sz_utf8_linebreaks_classify_window_haswell_(window);

        sz_utf8_linebreaks_carry_t carry_next = carry;
        sz_utf8_linebreaks_window_t const win = sz_utf8_linebreaks_decide_window_haswell_(
            classified, carry, &carry_next, complete_limit, more_text);
        if (win.deferred_break) {
            lengths[produced] = deferred_position - line_start;
            ++produced;
            line_start = deferred_position;
            if (produced == capacity) return produced;
        }
        if (win.defers) deferred_position = position;
        produced = sz_utf8_rune_drain_forward_haswell_(win.breaks, position, lengths, produced, capacity, &line_start);
        if (produced >= capacity) return produced;

        carry = carry_next;
        position += win.resolved;
    }

    if (produced < capacity) lengths[produced] = length - line_start, ++produced;
    return produced;
}

#pragma endregion Forward driver

#pragma endregion UAX 14 Line Boundaries forward kernel

#if STRINGZILLA_TARGET_HASWELL
#if STRINGZILLA_FAMILY_UTF8_LINEBREAKS

STRINGZILLA_API sz_status_t sz_utf8_linebreaks_haswell(sz_cptr_t text, sz_size_t length, sz_size_t *lengths,
                                                       sz_size_t capacity, sz_size_t *count, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *count = sz_utf8_linebreaks_haswell_(text, length, lengths, capacity);
    sz_assert_(sz_utf8_segments_consistent_(length, capacity, *count, lengths));
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_LINEBREAKS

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

#endif // STRINGZILLA_UTF8_LINEBREAKS_HASWELL_H_
