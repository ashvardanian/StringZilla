/**
 *  @file include/stringzilla/utf8_graphemes/haswell.h
 *  @author Ash Vardanian
 *  @date June 24, 2026
 *  @brief Haswell AVX2 backend for UAX-29 extended grapheme clusters, vectorized end-to-end.
 *
 *  The AVX2 twin of the Ice Lake grapheme kernel. Each 64-byte window lives as two @c __m256i
 *  halves; every lane is decoded through the shared codepoint substrate,
 *  @c sz_utf8_rune_decode_window_haswell_, classified into one packed Grapheme_Cluster_Break
 *  descriptor per lane by a register-resident @c vpshufb nibble cascade, the AVX2 twin of the VBMI
 *  BMP trie and 4-stage astral trie, compacted to a codepoint-dense descriptor byte buffer, and
 *  resolved by the shared portable boundary engine, @c sz_utf8_graphemes_window_boundaries_. AVX2
 *  lacks @c vpermb and @c vpcompressb; no lane runs a scalar rule loop or defers to serial.
 */
#ifndef STRINGZILLA_UTF8_GRAPHEMES_HASWELL_H_
#define STRINGZILLA_UTF8_GRAPHEMES_HASWELL_H_

#include "stringzilla/types.h" // `sz_u64_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#include "stringzilla/utf8_graphemes/tables.h" // `sz_utf8_graphemes_astral_stage3_low_count_k`
#include "stringzilla/utf8_graphemes/serial.h" // `sz_utf8_graphemes_window_masks_t`
#include "stringzilla/utf8_runes/haswell.h"    // `sz_utf8_rune_window_haswell_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,bmi,bmi2,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "bmi", "bmi2", "popcnt")
#endif

#pragma region Grapheme_Cluster_Break classifier

/** Packed descriptor byte for thirty-two BMP codepoints, with per-lane high = cp >> 8 and low =
 *  cp & 0xFF. The @c bmp_page_lut_ page LUT selects one of the 54 distinct 256-byte pages, then
 *  @c flat_bmp_ is fetched by @c vpgatherdd. The leaf carries the descriptor directly, folding
 *  in the serial @c id_to_desc permute. Bit-exact with @c sz_rune_grapheme_break_property over
 *  the whole BMP, Hangul included, with no separate formula. */
STRINGZILLA_INLINE __m256i sz_utf8_graphemes_bmp_descriptor_haswell_(__m256i high_bytes_u8x32,
                                                                     __m256i low_bytes_u8x32) {
    return sz_utf8_rune_flat_lookup_haswell_(sz_utf8_graphemes_bmp_page_lut_, sz_utf8_graphemes_flat_bmp_,
                                             high_bytes_u8x32, low_bytes_u8x32);
}

/** Packed descriptor byte for thirty-two astral codepoints over offset = cp - 0x10000 with a
 *  5-nibble cascade, the AVX2 twin of the Ice Lake astral trie. Per-lane bytes: @p plane = (offset
 *  >> 16) & 0xFF with only the low nibble meaningful, @p high = (offset >> 8) & 0xFF,
 *  @p low = offset & 0xFF. Gather-free and bit-exact. */
STRINGZILLA_INLINE __m256i sz_utf8_graphemes_astral_descriptor_haswell_(__m256i plane_u8x32, __m256i high_u8x32,
                                                                        __m256i low_u8x32) {
    __m256i const low_nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i const n4_u8x32 = _mm256_and_si256(plane_u8x32, low_nibble_mask_u8x32);
    __m256i const n3_u8x32 = _mm256_and_si256(_mm256_srli_epi16(high_u8x32, 4), low_nibble_mask_u8x32);
    __m256i const stage1_index_u8x32 = _mm256_or_si256(_mm256_slli_epi16(n4_u8x32, 4), n3_u8x32);
    __m256i const page_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_graphemes_astral_stage1_, stage1_index_u8x32);
    __m256i const n2_u8x32 = _mm256_and_si256(high_u8x32, low_nibble_mask_u8x32);
    // leaf2 ids fit in a byte (n_leaf2 <= 255), so only the lo plane carries information; the stage3 cascade selects
    // on `leaf2` directly with a tile_count covering every leaf2 id (the hi plane is all-zero and unused).
    __m256i const leaf2_u8x32 = sz_utf8_rune_cascade_stage_haswell_(
        sz_utf8_graphemes_astral_stage2_low_, sz_utf8_graphemes_astral_stage2_low_count_k / 16, page_u8x32, n2_u8x32);
    __m256i const n1_u8x32 = _mm256_and_si256(_mm256_srli_epi16(low_u8x32, 4), low_nibble_mask_u8x32);
    __m256i const leaf_lo_u8x32 = sz_utf8_rune_cascade_stage_haswell_(
        sz_utf8_graphemes_astral_stage3_low_, sz_utf8_graphemes_astral_stage3_low_count_k / 16, leaf2_u8x32, n1_u8x32);
    __m256i const leaf_hi_u8x32 = sz_utf8_rune_cascade_stage_haswell_(sz_utf8_graphemes_astral_stage3_high_,
                                                                      sz_utf8_graphemes_astral_stage3_high_count_k / 16,
                                                                      leaf2_u8x32, n1_u8x32);
    __m256i const n0_u8x32 = _mm256_and_si256(low_u8x32, low_nibble_mask_u8x32);
    __m256i const leaf_group_u8x32 = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi16(leaf_lo_u8x32, 4), low_nibble_mask_u8x32),
        _mm256_slli_epi16(leaf_hi_u8x32, 4));
    __m256i const leaf_low_nibble_u8x32 = _mm256_and_si256(leaf_lo_u8x32, low_nibble_mask_u8x32);
    __m256i const stage4_lut_index_u8x32 = _mm256_or_si256(_mm256_slli_epi16(leaf_low_nibble_u8x32, 4), n0_u8x32);
    __m256i result_u8x32 = _mm256_setzero_si256();
    for (int group = 0; group < (int)sz_utf8_graphemes_astral_leaf_groups_k; ++group) {
        __m256i const value_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_graphemes_astral_stage4_groups_ + group * 256,
                                                                 stage4_lut_index_u8x32);
        __m256i const here_u8x32 = _mm256_cmpeq_epi8(leaf_group_u8x32, _mm256_set1_epi8((char)group));
        result_u8x32 = _mm256_blendv_epi8(result_u8x32, value_u8x32, here_u8x32);
    }
    return result_u8x32;
}

/** Per-half unsigned <tt>value >= bound</tt> mask, as AVX2 lacks an unsigned byte compare:
 *  <tt>max_epu8(value, bound) == value</tt>. */
STRINGZILLA_INLINE __m256i sz_utf8_graphemes_cmpge_epu8_haswell_(__m256i value_u8x32, __m256i bound_u8x32) {
    return _mm256_cmpeq_epi8(_mm256_max_epu8(value_u8x32, bound_u8x32), value_u8x32);
}

/** 64-bit unsigned <tt>low ≤ cp ≤ high</tt> mask over reconstructed BMP codepoints carried in
 *  @p high_byte and @p low_byte halves. With cp = (high << 8) | low, the inclusive 16-bit range
 *  test passes a high byte strictly between the bounds unconditionally, and on the boundary high
 *  bytes checks the low byte against its bound. Two halves, branchless. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_graphemes_cp_in_range_haswell_(__m256i high_lo_u8x32, __m256i low_lo_u8x32,
                                                                   __m256i high_hi_u8x32, __m256i low_hi_u8x32,
                                                                   sz_u16_t lo, sz_u16_t hi) {
    sz_u8_t const lo_h = (sz_u8_t)(lo >> 8), lo_l = (sz_u8_t)(lo & 0xFF);
    sz_u8_t const hi_h = (sz_u8_t)(hi >> 8), hi_l = (sz_u8_t)(hi & 0xFF);
    __m256i const lo_h_v_u8x32 = _mm256_set1_epi8((char)lo_h), lo_l_v_u8x32 = _mm256_set1_epi8((char)lo_l);
    __m256i const hi_h_v_u8x32 = _mm256_set1_epi8((char)hi_h), hi_l_v_u8x32 = _mm256_set1_epi8((char)hi_l);
    // ge_low: high>lo_h, or (high==lo_h and low>=lo_l). le_high: high<hi_h, or (high==hi_h and low<=hi_l).
    __m256i const ge_low_lo_u8x32 = _mm256_or_si256(
        _mm256_andnot_si256(_mm256_cmpeq_epi8(high_lo_u8x32, lo_h_v_u8x32),
                            sz_utf8_graphemes_cmpge_epu8_haswell_(high_lo_u8x32, lo_h_v_u8x32)),
        _mm256_and_si256(_mm256_cmpeq_epi8(high_lo_u8x32, lo_h_v_u8x32),
                         sz_utf8_graphemes_cmpge_epu8_haswell_(low_lo_u8x32, lo_l_v_u8x32)));
    __m256i const ge_low_hi_u8x32 = _mm256_or_si256(
        _mm256_andnot_si256(_mm256_cmpeq_epi8(high_hi_u8x32, lo_h_v_u8x32),
                            sz_utf8_graphemes_cmpge_epu8_haswell_(high_hi_u8x32, lo_h_v_u8x32)),
        _mm256_and_si256(_mm256_cmpeq_epi8(high_hi_u8x32, lo_h_v_u8x32),
                         sz_utf8_graphemes_cmpge_epu8_haswell_(low_hi_u8x32, lo_l_v_u8x32)));
    __m256i const le_high_lo_u8x32 = _mm256_or_si256(
        _mm256_andnot_si256(_mm256_cmpeq_epi8(high_lo_u8x32, hi_h_v_u8x32),
                            sz_utf8_graphemes_cmpge_epu8_haswell_(hi_h_v_u8x32, high_lo_u8x32)),
        _mm256_and_si256(_mm256_cmpeq_epi8(high_lo_u8x32, hi_h_v_u8x32),
                         sz_utf8_graphemes_cmpge_epu8_haswell_(hi_l_v_u8x32, low_lo_u8x32)));
    __m256i const le_high_hi_u8x32 = _mm256_or_si256(
        _mm256_andnot_si256(_mm256_cmpeq_epi8(high_hi_u8x32, hi_h_v_u8x32),
                            sz_utf8_graphemes_cmpge_epu8_haswell_(hi_h_v_u8x32, high_hi_u8x32)),
        _mm256_and_si256(_mm256_cmpeq_epi8(high_hi_u8x32, hi_h_v_u8x32),
                         sz_utf8_graphemes_cmpge_epu8_haswell_(hi_l_v_u8x32, low_hi_u8x32)));
    return sz_utf8_mask_combine_haswell_(_mm256_and_si256(ge_low_lo_u8x32, le_high_lo_u8x32),
                                         _mm256_and_si256(ge_low_hi_u8x32, le_high_hi_u8x32));
}

/** Lanes whose BMP codepoint resolves uniformly to GCB=Other via the CJK and Kana arithmetic
 *  ranges, the AVX2 twin of @c sz_utf8_graphemes_cjk_other_icelake_:
 *  <tt>[0x3000,0xA66E] | [0xD7FC,0xFB1D]</tt> minus the interior Extend and enclosed exceptions. Such
 *  lanes need no cold cascade, as their descriptor is 0. */
STRINGZILLA_INLINE sz_u64_t sz_utf8_graphemes_cjk_other_haswell_(__m256i high_lo_u8x32, __m256i low_lo_u8x32,
                                                                 __m256i high_hi_u8x32, __m256i low_hi_u8x32) {
    sz_u64_t const run_a = sz_utf8_graphemes_cp_in_range_haswell_(high_lo_u8x32, low_lo_u8x32, high_hi_u8x32,
                                                                  low_hi_u8x32, 0x3000, 0xA66E);
    sz_u64_t const run_b = sz_utf8_graphemes_cp_in_range_haswell_(high_lo_u8x32, low_lo_u8x32, high_hi_u8x32,
                                                                  low_hi_u8x32, 0xD7FC, 0xFB1D);
    sz_u64_t const exc_a = sz_utf8_graphemes_cp_in_range_haswell_(high_lo_u8x32, low_lo_u8x32, high_hi_u8x32,
                                                                  low_hi_u8x32, 0x302A, 0x3030);
    sz_u64_t const exc_b = sz_utf8_graphemes_cp_in_range_haswell_(high_lo_u8x32, low_lo_u8x32, high_hi_u8x32,
                                                                  low_hi_u8x32, 0x3099, 0x309A);
    sz_u64_t const exc_c = sz_utf8_graphemes_cp_in_range_haswell_(high_lo_u8x32, low_lo_u8x32, high_hi_u8x32,
                                                                  low_hi_u8x32, 0x303D, 0x303D);
    sz_u64_t const exc_d = sz_utf8_graphemes_cp_in_range_haswell_(high_lo_u8x32, low_lo_u8x32, high_hi_u8x32,
                                                                  low_hi_u8x32, 0x3297, 0x3297);
    sz_u64_t const exc_e = sz_utf8_graphemes_cp_in_range_haswell_(high_lo_u8x32, low_lo_u8x32, high_hi_u8x32,
                                                                  low_hi_u8x32, 0x3299, 0x3299);
    return (run_a | run_b) & ~(exc_a | exc_b | exc_c | exc_d | exc_e);
}

/** Computes <tt>next3[i] = window[i+3]</tt> over all 64 lanes with mod-64 wrap, the AVX2 twin
 *  of the Ice Lake <tt>_mm512_permutexvar_epi8(lane_identity+3)</tt>, the idiom of the
 *  substrate forward neighbours. */
STRINGZILLA_INLINE void sz_utf8_graphemes_next3_haswell_(__m256i window_lo_u8x32, __m256i window_hi_u8x32,
                                                         __m256i *next3_lo_u8x32, __m256i *next3_hi_u8x32) {
    __m256i const low_successor_u8x32 = _mm256_permute2x128_si256(window_lo_u8x32, window_hi_u8x32, 0x21);
    *next3_lo_u8x32 = _mm256_alignr_epi8(low_successor_u8x32, window_lo_u8x32, 3);
    __m256i const high_successor_u8x32 = _mm256_permute2x128_si256(window_hi_u8x32, window_lo_u8x32, 0x21);
    *next3_hi_u8x32 = _mm256_alignr_epi8(high_successor_u8x32, window_hi_u8x32, 3);
}

/** Per-window per-lane descriptors as two @c __m256i halves, plus the codepoint-start lane mask
 *  and geometry: the AVX2 twin of the @c sz_utf8_graphemes_classify_window_full_icelake_ outputs.
 *   */
typedef struct sz_utf8_graphemes_classified_haswell_t {

    /** Packed descriptor per byte-lane for lanes [0,32), valid only on start lanes. */
    __m256i descriptors_low_u8x32;

    /** Packed descriptor per byte-lane for lanes [32,64). */
    __m256i descriptors_high_u8x32;

    /** Codepoint-start lanes within the effective span, trimmed to @c byte_span. */
    sz_u64_t start_lanes;

    /** Number of codepoint starts resolved, at most 64. */
    sz_size_t codepoint_count;

    /** Bytes consumed by the resolved codepoints, the offset of the next start. */
    sz_size_t byte_span;
} sz_utf8_graphemes_classified_haswell_t;

/** Decodes a 64-byte window, classifies every lane to a packed descriptor, and emits the
 *  per-lane descriptor halves with the trimmed codepoint-start geometry. Mirrors the Ice Lake
 *  decode and classify path, a value-based blind reconstruction so malformed input agrees
 *  byte-for-byte, without @c vpermb or @c vpgather. */
STRINGZILLA_INLINE sz_utf8_graphemes_classified_haswell_t sz_utf8_graphemes_classify_window_haswell_( //
    sz_u8_t const *text, sz_size_t length, sz_size_t base) {

    sz_utf8_rune_window_haswell_t const decoded = sz_utf8_rune_decode_window_haswell_(text + base, length - base);
    sz_size_t const loaded = decoded.loaded;
    sz_u64_t const loaded_mask = sz_u64_mask_until_serial_(loaded);
    sz_u64_t start_lanes = decoded.codepoint_starts;

    // Effective-window trim: a multi-byte lead near the 64-byte edge whose span runs past `loaded` would decode against
    // a wrapped neighbour; defer it to the next window. Branchless union of overrunning starts, take the lowest.
    sz_size_t byte_span = loaded;
    if (loaded >= 64) {
        sz_u64_t const two = decoded.two_byte_starts;
        sz_u64_t const three = decoded.three_byte_starts;
        sz_u64_t const four = decoded.four_byte_starts;
        sz_u64_t const overrun = (two & ~sz_u64_mask_until_serial_(loaded - 1)) |
                                 (three & ~sz_u64_mask_until_serial_(loaded - 2)) |
                                 (four & ~sz_u64_mask_until_serial_(loaded - 3));
        byte_span = overrun ? (sz_size_t)_tzcnt_u64(overrun) : loaded;
        start_lanes &= sz_u64_mask_until_serial_(byte_span);
    }

    __m256i const raw_lo_u8x32 = decoded.window_low_u8x32, raw_hi_u8x32 = decoded.window_high_u8x32;
    __m256i next1_lo_u8x32, next1_hi_u8x32, next2_lo_u8x32, next2_hi_u8x32, next3_lo_u8x32, next3_hi_u8x32;
    sz_utf8_forward_neighbours_haswell_(raw_lo_u8x32, raw_hi_u8x32, &next1_lo_u8x32, &next1_hi_u8x32, &next2_lo_u8x32,
                                        &next2_hi_u8x32);
    sz_utf8_graphemes_next3_haswell_(raw_lo_u8x32, raw_hi_u8x32, &next3_lo_u8x32, &next3_hi_u8x32);

    // Zero each `next k` lane whose source byte index reaches `loaded` (short final window only),
    // matching the icelake maskz neighbour fetch / serial blind decode that pads out-of-window
    // continuation bytes with 0. On a full window (`loaded == 64`) `loaded_mask` is all-ones so
    // this is inert and the only touched lanes (truncated edge leads) are already deferred by the
    // effective-window trim — so skip the six `vpshufb` mask builds entirely on the hot path.
    __m256i next1_lo_p_u8x32 = next1_lo_u8x32, next1_hi_p_u8x32 = next1_hi_u8x32, next2_lo_p_u8x32 = next2_lo_u8x32,
            next2_hi_p_u8x32 = next2_hi_u8x32, next3_lo_p_u8x32 = next3_lo_u8x32, next3_hi_p_u8x32 = next3_hi_u8x32;
    if (loaded < 64) {
        next1_lo_p_u8x32 = _mm256_and_si256(next1_lo_u8x32,
                                            sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(loaded_mask >> 1)));
        next1_hi_p_u8x32 = _mm256_and_si256(next1_hi_u8x32,
                                            sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)((loaded_mask >> 1) >> 32)));
        next2_lo_p_u8x32 = _mm256_and_si256(next2_lo_u8x32,
                                            sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(loaded_mask >> 2)));
        next2_hi_p_u8x32 = _mm256_and_si256(next2_hi_u8x32,
                                            sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)((loaded_mask >> 2) >> 32)));
        next3_lo_p_u8x32 = _mm256_and_si256(next3_lo_u8x32,
                                            sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(loaded_mask >> 3)));
        next3_hi_p_u8x32 = _mm256_and_si256(next3_hi_u8x32,
                                            sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)((loaded_mask >> 3) >> 32)));
    }

    // Reconstruct per-lane high/low (BMP) and plane/mid/low (astral) blindly from the raw lead and
    // its zeroed neighbours, mirroring `sz_utf8_graphemes_classify_window_icelake_` byte-for-byte.
    // ASCII lanes take identity (high=0, low=raw).
    __m256i const c03_u8x32 = _mm256_set1_epi8(0x03), c07_u8x32 = _mm256_set1_epi8(0x07),
                  c0f_u8x32 = _mm256_set1_epi8(0x0F), c1f_u8x32 = _mm256_set1_epi8(0x1F),
                  c3f_u8x32 = _mm256_set1_epi8(0x3F);
    // 2-byte: high = ((lead & 0x1F) >> 2) & 0x07; low = ((lead & 0x03) << 6) | (next1 & 0x3F).
    __m256i const two_high_lo_u8x32 = sz_utf8_srl8_haswell_(_mm256_and_si256(raw_lo_u8x32, c1f_u8x32), 2, 0x07);
    __m256i const two_high_hi_u8x32 = sz_utf8_srl8_haswell_(_mm256_and_si256(raw_hi_u8x32, c1f_u8x32), 2, 0x07);
    __m256i const two_low_lo_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(raw_lo_u8x32, c03_u8x32), 6),
                                                     _mm256_and_si256(next1_lo_p_u8x32, c3f_u8x32));
    __m256i const two_low_hi_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(raw_hi_u8x32, c03_u8x32), 6),
                                                     _mm256_and_si256(next1_hi_p_u8x32, c3f_u8x32));
    // 3-byte: high = ((lead & 0x0F) << 4) | ((next1 >> 2) & 0x0F); low = ((next1 & 0x03) << 6) | (next2 & 0x3F).
    __m256i const three_high_lo_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(raw_lo_u8x32, c0f_u8x32), 4),
                                                        sz_utf8_srl8_haswell_(next1_lo_p_u8x32, 2, 0x0F));
    __m256i const three_high_hi_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(raw_hi_u8x32, c0f_u8x32), 4),
                                                        sz_utf8_srl8_haswell_(next1_hi_p_u8x32, 2, 0x0F));
    __m256i const three_low_lo_u8x32 = _mm256_or_si256(
        _mm256_slli_epi16(_mm256_and_si256(next1_lo_p_u8x32, c03_u8x32), 6),
        _mm256_and_si256(next2_lo_p_u8x32, c3f_u8x32));
    __m256i const three_low_hi_u8x32 = _mm256_or_si256(
        _mm256_slli_epi16(_mm256_and_si256(next1_hi_p_u8x32, c03_u8x32), 6),
        _mm256_and_si256(next2_hi_p_u8x32, c3f_u8x32));

    sz_u64_t const ascii = sz_utf8_mask_combine_haswell_(
        _mm256_cmpeq_epi8(_mm256_and_si256(raw_lo_u8x32, _mm256_set1_epi8((char)0x80)), _mm256_setzero_si256()),
        _mm256_cmpeq_epi8(_mm256_and_si256(raw_hi_u8x32, _mm256_set1_epi8((char)0x80)), _mm256_setzero_si256()));
    sz_u64_t const three_byte = decoded.three_byte_starts;
    sz_u64_t const four_byte = decoded.four_byte_starts;

    __m256i const three_sel_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)three_byte);
    __m256i const three_sel_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(three_byte >> 32));
    __m256i const ascii_sel_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)ascii);
    __m256i const ascii_sel_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(ascii >> 32));

    __m256i non_ascii_high_lo_u8x32 = _mm256_blendv_epi8(two_high_lo_u8x32, three_high_lo_u8x32, three_sel_lo_u8x32);
    __m256i non_ascii_high_hi_u8x32 = _mm256_blendv_epi8(two_high_hi_u8x32, three_high_hi_u8x32, three_sel_hi_u8x32);
    __m256i non_ascii_low_lo_u8x32 = _mm256_blendv_epi8(two_low_lo_u8x32, three_low_lo_u8x32, three_sel_lo_u8x32);
    __m256i non_ascii_low_hi_u8x32 = _mm256_blendv_epi8(two_low_hi_u8x32, three_low_hi_u8x32, three_sel_hi_u8x32);
    // high = ascii ? 0 : non_ascii_high; low = ascii ? raw : non_ascii_low.
    __m256i high_lo_u8x32 = _mm256_andnot_si256(ascii_sel_lo_u8x32, non_ascii_high_lo_u8x32);
    __m256i high_hi_u8x32 = _mm256_andnot_si256(ascii_sel_hi_u8x32, non_ascii_high_hi_u8x32);
    __m256i low_lo_u8x32 = _mm256_blendv_epi8(non_ascii_low_lo_u8x32, raw_lo_u8x32, ascii_sel_lo_u8x32);
    __m256i low_hi_u8x32 = _mm256_blendv_epi8(non_ascii_low_hi_u8x32, raw_hi_u8x32, ascii_sel_hi_u8x32);

    // Astral plane/mid/low (offset domain reconstruction): plane = ((b0&7)<<2)|((next1>>4)&3);
    // mid = ((next1&F)<<4)|((next2>>2)&F); lo = ((next2&3)<<6)|(next3&3F).
    __m256i const plane_lo_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(raw_lo_u8x32, c07_u8x32), 2),
                                                   sz_utf8_srl8_haswell_(next1_lo_p_u8x32, 4, 0x03));
    __m256i const plane_hi_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(raw_hi_u8x32, c07_u8x32), 2),
                                                   sz_utf8_srl8_haswell_(next1_hi_p_u8x32, 4, 0x03));
    __m256i const mid_lo_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(next1_lo_p_u8x32, c0f_u8x32), 4),
                                                 sz_utf8_srl8_haswell_(next2_lo_p_u8x32, 2, 0x0F));
    __m256i const mid_hi_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(next1_hi_p_u8x32, c0f_u8x32), 4),
                                                 sz_utf8_srl8_haswell_(next2_hi_p_u8x32, 2, 0x0F));
    __m256i const alo_lo_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(next2_lo_p_u8x32, c03_u8x32), 6),
                                                 _mm256_and_si256(next3_lo_p_u8x32, c3f_u8x32));
    __m256i const alo_hi_u8x32 = _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(next2_hi_p_u8x32, c03_u8x32), 6),
                                                 _mm256_and_si256(next3_hi_p_u8x32, c3f_u8x32));

    // A 4-byte lead's blind codepoint is `(plane << 16) | (mid << 8) | alo` (not the 2-byte fold
    // the non-ASCII high/low computed above). Override its BMP high/low halves to `mid`/`alo` so an
    // overlong 4-byte lead whose blind plane is 0 (e.g. `F0 80 8D A9` → U+0369) resolves on the BMP
    // path exactly as serial/icelake do — those backends carry the full 21-bit value and split
    // BMP-vs-astral on `cp < 0x10000`, so a plane-0 4-byte lane is a BMP codepoint, not an astral
    // one. (The astral overwrite below is then gated on a non-zero in-range plane, mirroring
    // icelake's `is_astral`.)
    {
        __m256i const four_sel_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)decoded.four_byte_starts);
        __m256i const four_sel_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_(
            (sz_u32_t)(decoded.four_byte_starts >> 32));
        high_lo_u8x32 = _mm256_blendv_epi8(high_lo_u8x32, mid_lo_u8x32, four_sel_lo_u8x32);
        high_hi_u8x32 = _mm256_blendv_epi8(high_hi_u8x32, mid_hi_u8x32, four_sel_hi_u8x32);
        low_lo_u8x32 = _mm256_blendv_epi8(low_lo_u8x32, alo_lo_u8x32, four_sel_lo_u8x32);
        low_hi_u8x32 = _mm256_blendv_epi8(low_hi_u8x32, alo_hi_u8x32, four_sel_hi_u8x32);
    }

    // ASCII descriptor (cp < 0x80) via a single 256-LUT over the raw byte — the cheap gated fast path so a pure-ASCII
    // window (the common English case) never pays the full BMP nibble cascade. Mirrors icelake's `ascii_desc` vpermb.
    __m256i const ascii_desc_lo_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_graphemes_ascii_desc_lut_, raw_lo_u8x32);
    __m256i const ascii_desc_hi_u8x32 = sz_utf8_rune_lut256_haswell_(sz_utf8_graphemes_ascii_desc_lut_, raw_hi_u8x32);
    // Any non-ASCII lead present? gate the cold full-BMP cascade behind it. The CJK / Kana arithmetic ranges resolve
    // to GCB=Other (descriptor 0, the ASCII fast path's value on those lanes is overwritten to 0), so a pure-CJK or
    // pure-ASCII window skips the 13-group cascade entirely (mirrors icelake's `cjk_other` cold-gate).
    sz_u64_t const non_ascii = loaded_mask & ~ascii;
    __m256i desc_lo_u8x32 = ascii_desc_lo_u8x32, desc_hi_u8x32 = ascii_desc_hi_u8x32;
    sz_u64_t cold = non_ascii;
    if (non_ascii) {
        sz_u64_t const cjk_other =
            sz_utf8_graphemes_cjk_other_haswell_(high_lo_u8x32, low_lo_u8x32, high_hi_u8x32, low_hi_u8x32) & non_ascii;
        cold = non_ascii & ~cjk_other;
        // Force the CJK-other lanes to descriptor 0 (their ASCII-LUT value on a non-ASCII byte is junk; clear it).
        __m256i const cjk_sel_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)cjk_other);
        __m256i const cjk_sel_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(cjk_other >> 32));
        desc_lo_u8x32 = _mm256_andnot_si256(cjk_sel_lo_u8x32, desc_lo_u8x32);
        desc_hi_u8x32 = _mm256_andnot_si256(cjk_sel_hi_u8x32, desc_hi_u8x32);
    }
    if (cold) {
        // A cold (non-ASCII, non-CJK-other) lane is present: resolve every lane through the
        // full-BMP cascade (Hangul / 2-byte / 3-byte), overwriting the ASCII fast path. ASCII and
        // CJK-other lanes resolve identically (the cascade reproduces 0 for the carved CJK ranges),
        // so the blend below is exact.
        __m256i const bmp_lo_u8x32 = sz_utf8_graphemes_bmp_descriptor_haswell_(high_lo_u8x32, low_lo_u8x32);
        __m256i const bmp_hi_u8x32 = sz_utf8_graphemes_bmp_descriptor_haswell_(high_hi_u8x32, low_hi_u8x32);
        __m256i const ascii_sel2_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)ascii);
        __m256i const ascii_sel2_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(ascii >> 32));
        desc_lo_u8x32 = _mm256_blendv_epi8(bmp_lo_u8x32, ascii_desc_lo_u8x32, ascii_sel2_lo_u8x32);
        desc_hi_u8x32 = _mm256_blendv_epi8(bmp_hi_u8x32, ascii_desc_hi_u8x32, ascii_sel2_hi_u8x32);
    }
    // A 4-byte lead splits three ways on its blind plane = bits[16..20] of cp, matching icelake's value dispatch
    // (`is_bmp = cp < 0x10000`, `is_astral = 0x10000 <= cp < 0x110000`, else Other):
    //   plane == 0      -> BMP codepoint (cp = (mid<<8)|alo); already resolved through the BMP path above, since the
    //                      high/low override seated `mid`/`alo` for these lanes (e.g. overlong `F0 80 8D A9` -> U+0369).
    //   plane in [1,16]  -> genuine astral (cp in 0x10000..0x10FFFF); overwrite with the 4-byte trie descriptor.
    //   plane >= 17      -> cp >= 0x110000 (e.g. overlong `F4 90 80 80`); neither BMP nor astral, force Other (0).
    // `plane_lo/hi` carry the 5-bit plane per 4-byte-lead lane (junk on other lanes, gated out by `four_byte`).
    sz_u64_t const plane_nonzero = sz_utf8_mask_combine_haswell_(
        _mm256_cmpgt_epi8(plane_lo_u8x32, _mm256_setzero_si256()),
        _mm256_cmpgt_epi8(plane_hi_u8x32, _mm256_setzero_si256()));
    sz_u64_t const plane_le_16 = sz_utf8_mask_combine_haswell_(
        sz_utf8_graphemes_cmpge_epu8_haswell_(_mm256_set1_epi8(0x10), plane_lo_u8x32),
        sz_utf8_graphemes_cmpge_epu8_haswell_(_mm256_set1_epi8(0x10), plane_hi_u8x32));
    sz_u64_t const is_astral = four_byte & plane_nonzero & plane_le_16 & loaded_mask;
    sz_u64_t const is_overrange = four_byte & plane_nonzero & ~plane_le_16 & loaded_mask;
    if (is_astral) {
        // offset = cp - 0x10000; high16/low16 unchanged, plane nibble = cp_plane - 1. The reconstructed `plane`
        // holds bits [16..20] of cp; subtract 1 to get the offset plane nibble (matching the linebreaks astral path).
        __m256i const astral_sel_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)is_astral);
        __m256i const astral_sel_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(is_astral >> 32));
        __m256i const plane_off_lo_u8x32 = _mm256_sub_epi8(_mm256_and_si256(astral_sel_lo_u8x32, plane_lo_u8x32),
                                                           _mm256_set1_epi8(1));
        __m256i const plane_off_hi_u8x32 = _mm256_sub_epi8(_mm256_and_si256(astral_sel_hi_u8x32, plane_hi_u8x32),
                                                           _mm256_set1_epi8(1));
        __m256i const astral_lo_u8x32 = sz_utf8_graphemes_astral_descriptor_haswell_(plane_off_lo_u8x32, mid_lo_u8x32,
                                                                                     alo_lo_u8x32);
        __m256i const astral_hi_u8x32 = sz_utf8_graphemes_astral_descriptor_haswell_(plane_off_hi_u8x32, mid_hi_u8x32,
                                                                                     alo_hi_u8x32);
        desc_lo_u8x32 = _mm256_blendv_epi8(desc_lo_u8x32, astral_lo_u8x32, astral_sel_lo_u8x32);
        desc_hi_u8x32 = _mm256_blendv_epi8(desc_hi_u8x32, astral_hi_u8x32, astral_sel_hi_u8x32);
    }
    if (is_overrange) {
        // cp >= 0x110000: clear to Other (0), the BMP-path value seated on these lanes is meaningless.
        desc_lo_u8x32 = _mm256_andnot_si256(sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)is_overrange),
                                            desc_lo_u8x32);
        desc_hi_u8x32 = _mm256_andnot_si256(sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(is_overrange >> 32)),
                                            desc_hi_u8x32);
    }

    // `0xF8..0xFF` begin no valid sequence and match no lead-length mask; force their start lanes to the Other
    // descriptor (0) so they classify neighbour-independently, matching serial/icelake (U+FFFD → Other).
    sz_u64_t const invalid_lead = sz_utf8_mask_combine_haswell_(
        _mm256_cmpeq_epi8(_mm256_max_epu8(raw_lo_u8x32, _mm256_set1_epi8((char)0xF8)), raw_lo_u8x32),
        _mm256_cmpeq_epi8(_mm256_max_epu8(raw_hi_u8x32, _mm256_set1_epi8((char)0xF8)), raw_hi_u8x32));
    __m256i const valid_sel_lo_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)~invalid_lead);
    __m256i const valid_sel_hi_u8x32 = sz_utf8_byte_mask_from_bits_haswell_((sz_u32_t)(~invalid_lead >> 32));
    desc_lo_u8x32 = _mm256_and_si256(desc_lo_u8x32, valid_sel_lo_u8x32);
    desc_hi_u8x32 = _mm256_and_si256(desc_hi_u8x32, valid_sel_hi_u8x32);

    sz_utf8_graphemes_classified_haswell_t result;
    result.descriptors_low_u8x32 = desc_lo_u8x32;
    result.descriptors_high_u8x32 = desc_hi_u8x32;
    result.start_lanes = start_lanes;
    result.codepoint_count = (sz_size_t)_mm_popcnt_u64(start_lanes);
    result.byte_span = byte_span;
    return result;
}

#pragma endregion Grapheme_Cluster_Break classifier

#pragma region Boundary algebra extractor

/** Builds the codepoint-dense per-class window masks from the per-lane descriptor halves at the
 *  codepoint-start lanes, the AVX2 twin of @c sz_utf8_graphemes_build_masks_icelake_ feeding the
 *  same portable engine. Each per-class membership mask is built in the byte-lane domain, from
 *  @c vpcmpeqb halves into @c mask_combine, then compacted to the codepoint-dense domain by a
 *  single @c _pext_u64 over the start lanes, the analogue without @c vpcompressb of the Ice Lake
 *  per-class <tt>& valid</tt> after the dense compress. No scalar loop and no rule control flow. */
STRINGZILLA_INLINE sz_utf8_graphemes_window_masks_t sz_utf8_graphemes_build_masks_haswell_(
    sz_utf8_graphemes_classified_haswell_t classified, sz_u64_t valid) {
    sz_u64_t const starts = classified.start_lanes;
    __m256i const desc_lo_u8x32 = classified.descriptors_low_u8x32, desc_hi_u8x32 = classified.descriptors_high_u8x32;
    __m256i const class_lo_u8x32 = _mm256_and_si256(desc_lo_u8x32, _mm256_set1_epi8(0x0F));
    __m256i const class_hi_u8x32 = _mm256_and_si256(desc_hi_u8x32, _mm256_set1_epi8(0x0F));

    sz_utf8_graphemes_window_masks_t masks;
    for (int class_index = 0; class_index < 14; ++class_index) {
        __m256i const class_value_u8x32 = _mm256_set1_epi8((char)class_index);
        sz_u64_t const byte_mask = sz_utf8_mask_combine_haswell_(_mm256_cmpeq_epi8(class_lo_u8x32, class_value_u8x32),
                                                                 _mm256_cmpeq_epi8(class_hi_u8x32, class_value_u8x32));
        masks.class_bit[class_index] = _pext_u64(byte_mask, starts) & valid;
    }
    __m256i const ext_bit_u8x32 = _mm256_set1_epi8(0x40);
    sz_u64_t const ext_byte = sz_utf8_mask_combine_haswell_(
        _mm256_cmpeq_epi8(_mm256_and_si256(desc_lo_u8x32, ext_bit_u8x32), ext_bit_u8x32),
        _mm256_cmpeq_epi8(_mm256_and_si256(desc_hi_u8x32, ext_bit_u8x32), ext_bit_u8x32));
    masks.extended_pictographic = _pext_u64(ext_byte, starts) & valid;
    __m256i const incb_lo_u8x32 = _mm256_and_si256(sz_utf8_srl8_haswell_(desc_lo_u8x32, 4, 0x0F),
                                                   _mm256_set1_epi8(0x03));
    __m256i const incb_hi_u8x32 = _mm256_and_si256(sz_utf8_srl8_haswell_(desc_hi_u8x32, 4, 0x0F),
                                                   _mm256_set1_epi8(0x03));
    __m256i const incb_consonant_u8x32 = _mm256_set1_epi8((char)sz_utf8_graphemes_incb_consonant_k);
    __m256i const incb_extend_u8x32 = _mm256_set1_epi8((char)sz_utf8_graphemes_incb_extend_k);
    __m256i const incb_linker_u8x32 = _mm256_set1_epi8((char)sz_utf8_graphemes_incb_linker_k);
    masks.indic_consonant = _pext_u64(
                                sz_utf8_mask_combine_haswell_(_mm256_cmpeq_epi8(incb_lo_u8x32, incb_consonant_u8x32),
                                                              _mm256_cmpeq_epi8(incb_hi_u8x32, incb_consonant_u8x32)),
                                starts) &
                            valid;
    masks.indic_extend = _pext_u64(sz_utf8_mask_combine_haswell_(_mm256_cmpeq_epi8(incb_lo_u8x32, incb_extend_u8x32),
                                                                 _mm256_cmpeq_epi8(incb_hi_u8x32, incb_extend_u8x32)),
                                   starts) &
                         valid;
    masks.indic_linker = _pext_u64(sz_utf8_mask_combine_haswell_(_mm256_cmpeq_epi8(incb_lo_u8x32, incb_linker_u8x32),
                                                                 _mm256_cmpeq_epi8(incb_hi_u8x32, incb_linker_u8x32)),
                                   starts) &
                         valid;
    return masks;
}

#pragma endregion Boundary algebra extractor

#pragma region Grapheme forward driver

STRINGZILLA_INLINE sz_size_t sz_utf8_graphemes_haswell_( //
    sz_cptr_t text, sz_size_t length,                    //
    sz_size_t *cluster_lengths, sz_size_t clusters_capacity) {

    sz_size_t clusters = 0;
    if (length < 64) return sz_utf8_graphemes_serial_(text, length, cluster_lengths, clusters_capacity);
    if (length == 0 || clusters_capacity == 0) return 0;
    sz_u8_t const *text_u8 = (sz_u8_t const *)text;
    sz_utf8_graphemes_carry_t carry = sz_utf8_graphemes_carry_empty_();
    sz_size_t cluster_start = 0;
    sz_size_t base = 0;

    while (base < length) {
        sz_utf8_graphemes_classified_haswell_t const window = sz_utf8_graphemes_classify_window_haswell_(text_u8,
                                                                                                         length, base);
        if (window.codepoint_count == 0) break; // defensive: cannot happen for valid input

        int const codepoint_count = (int)window.codepoint_count;
        sz_u64_t const valid = (codepoint_count >= 64) ? ~0ull : ((1ull << codepoint_count) - 1);
        sz_utf8_graphemes_window_masks_t const masks = sz_utf8_graphemes_build_masks_haswell_(window, valid);
        sz_u64_t const dense_boundary = sz_utf8_graphemes_window_boundaries_(&masks, codepoint_count, valid, &carry);
        // Scatter dense boundary bits back to codepoint-start byte lanes (`_pdep_u64` deposits the j-th dense bit into
        // the j-th set start lane), recovering the byte-domain boundary mask the drain consumes.
        sz_u64_t boundary = _pdep_u64(dense_boundary, window.start_lanes);

        // GB1 anchor at byte 0 of the first window is the open cluster's own start, not a new break: clear it.
        if (base == 0) boundary &= ~1ull;
        clusters = sz_utf8_rune_drain_forward_haswell_(boundary, base, cluster_lengths, clusters, clusters_capacity,
                                                       &cluster_start);
        if (clusters == clusters_capacity) return clusters;
        base += window.byte_span;
    }

    cluster_lengths[clusters] = length - cluster_start;
    return clusters + 1;
}

#pragma endregion Grapheme forward driver

#if STRINGZILLA_TARGET_HASWELL
#if STRINGZILLA_FAMILY_UTF8_GRAPHEMES

STRINGZILLA_API sz_status_t sz_utf8_graphemes_haswell(sz_cptr_t text, sz_size_t length, sz_size_t *lengths,
                                                      sz_size_t capacity, sz_size_t *count, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *count = sz_utf8_graphemes_haswell_(text, length, lengths, capacity);
    sz_assert_(sz_utf8_segments_consistent_(length, capacity, *count, lengths));
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_GRAPHEMES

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

#endif // STRINGZILLA_UTF8_GRAPHEMES_HASWELL_H_
