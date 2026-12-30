/**
 *  @file include/stringzilla/utf8_tokens/rvv.h
 *  @author Ash Vardanian
 *  @date June 7, 2026
 *  @brief RISC-V Vector backend for UTF-8 newline and whitespace delimiter scanning.
 */
#ifndef STRINGZILLA_UTF8_TOKENS_RVV_H_
#define STRINGZILLA_UTF8_TOKENS_RVV_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_RISCV64_
#if STRINGZILLA_ARCH_RISCV64_RVV_

#include "stringzilla/utf8_runes/serial.h" // `sz_rune_decode_unchecked`
#include "stringzilla/utf8_tokens/serial.h" // `sz_utf8_newlines_serial`
#include "stringzilla/utf8_runes/rvv.h"     // `sz_utf8_count_rvv`

#if defined(__cplusplus)
extern "C" {
#endif

/*  Cap the logical tile so a @c u16 iota addresses every lane. RVV 1.0 allows @c VLEN up to 64 Kib,
 *  so @c e8m4 @c VLMAX reaches at most 32768, well within a @c u16 index. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

STRINGZILLA_INLINE sz_size_t sz_utf8_iterate_tile_bytes_rvv_(void) {
    sz_size_t vlmax = __riscv_vsetvlmax_e8m4();
    return vlmax < 4 ? 4 : vlmax; // need at least 4 lanes so the trusted region [0, tile-3] is non-empty
}

/** Peels a window's first @p emit_count matches: compresses lane offsets and lengths, then
 *  widen-stores the absolute pairs. */
STRINGZILLA_INLINE void sz_utf8_iterate_peel_tile_rvv_(                      //
    vuint8m4_t length_u8m4, vbool2_t start_mask_b2, sz_size_t tile_position, //
    sz_size_t vector_length, sz_size_t emit_count, sz_size_t *match_offsets, sz_size_t *match_lengths) {

    if (!emit_count) return;

    // `u16m8` and `u8m4` share the SEW/LMUL ratio (-> `vbool2`), so one mask drives both compactions.
    vuint16m8_t lane_iota_u16m8 = __riscv_vid_v_u16m8(vector_length);
    vuint16m8_t compact_indices_u16m8 = __riscv_vcompress_vm_u16m8(lane_iota_u16m8, start_mask_b2, vector_length);
    vuint8m4_t compact_lengths_u8m4 = __riscv_vcompress_vm_u8m4(length_u8m4, start_mask_b2, vector_length);

    // Widen only the low `emit_count` compacted indices to 64-bit, add the absolute tile base, store both arrays.
    sz_size_t store_offset = 0;
    while (store_offset < emit_count) {
        sz_size_t store_length = __riscv_vsetvl_e64m8(emit_count - store_offset);
        vuint16m2_t indices_u16m2 = __riscv_vget_v_u16m8_u16m2(
            __riscv_vslidedown_vx_u16m8(compact_indices_u16m8, store_offset, vector_length), 0);
        vuint8m1_t lengths_u8m1 = __riscv_vget_v_u8m4_u8m1(
            __riscv_vslidedown_vx_u8m4(compact_lengths_u8m4, store_offset, vector_length), 0);

        vuint64m8_t offsets_u64m8 = __riscv_vadd_vx_u64m8(
            __riscv_vwcvtu_x_x_v_u64m8(__riscv_vwcvtu_x_x_v_u32m4(indices_u16m2, store_length), store_length),
            (sz_u64_t)tile_position, store_length);
        __riscv_vse64_v_u64m8((sz_u64_t *)match_offsets + store_offset, offsets_u64m8, store_length);

        vuint64m8_t lengths_u64m8 = __riscv_vwcvtu_x_x_v_u64m8(
            __riscv_vwcvtu_x_x_v_u32m4(__riscv_vwcvtu_x_x_v_u16m2(lengths_u8m1, store_length), store_length),
            store_length);
        __riscv_vse64_v_u64m8((sz_u64_t *)match_lengths + store_offset, lengths_u64m8, store_length);
        store_offset += store_length;
    }
}

/*  Classify a tile into a per-lane byte-length vector, where 0 means no delimiter starts here. The
 *  2nd and 3rd bytes are carried from the buffer via @c next and @c after_next; multi-byte masks
 *  are computed unconditionally. */
STRINGZILLA_INLINE vuint8m4_t sz_utf8_classify_newlines_rvv_(sz_u8_t const *text_u8, sz_size_t position,
                                                             vuint8m4_t bytes_u8m4, vuint8m4_t next_u8m4,
                                                             vuint8m4_t after_next_u8m4, sz_size_t vector_length) {
    vuint8m4_t length_u8m4 = __riscv_vmv_v_x_u8m4(0, vector_length);
    // '\n' '\v' '\f' (0x0A-0x0C) and a lone '\r' (0x0D): length 1.
    vbool2_t is_lf_vt_ff_b2 = __riscv_vmsltu_vx_u8m4_b2(__riscv_vsub_vx_u8m4(bytes_u8m4, 0x0A, vector_length), 3,
                                                        vector_length);
    vbool2_t is_cr_b2 = __riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0x0D, vector_length);
    length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 1, __riscv_vmor_mm_b2(is_lf_vt_ff_b2, is_cr_b2, vector_length),
                                          vector_length);
    // '\r\n': length 2 (overrides the lone-'\r').
    vbool2_t is_cr_lf_b2 = __riscv_vmand_mm_b2(is_cr_b2, __riscv_vmseq_vx_u8m4_b2(next_u8m4, 0x0A, vector_length),
                                               vector_length);
    length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 2, is_cr_lf_b2, vector_length);
    // U+0085 NEL (C2 85): length 2.
    vbool2_t is_nel_b2 = __riscv_vmand_mm_b2(__riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0xC2, vector_length),
                                             __riscv_vmseq_vx_u8m4_b2(next_u8m4, 0x85, vector_length), vector_length);
    length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 2, is_nel_b2, vector_length);
    // U+2028 / U+2029 (E2 80 A8 / E2 80 A9): length 3.
    vbool2_t is_e2_80_b2 = __riscv_vmand_mm_b2(__riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0xE2, vector_length),
                                               __riscv_vmseq_vx_u8m4_b2(next_u8m4, 0x80, vector_length), vector_length);
    vbool2_t is_a8_a9_b2 = __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(after_next_u8m4, 0xA8, vector_length),
                                              __riscv_vmseq_vx_u8m4_b2(after_next_u8m4, 0xA9, vector_length),
                                              vector_length);
    length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 3, __riscv_vmand_mm_b2(is_e2_80_b2, is_a8_a9_b2, vector_length),
                                          vector_length);
    // An LF that is the 2nd byte of a CRLF is owned by the CR's match: the previous byte (carried via
    // `vslide1up`) being '\r' identifies it, also covering a CRLF that straddled the previous tile edge.
    sz_u8_t carry_prev = (position != 0) ? text_u8[position - 1] : 0;
    vuint8m4_t prev_u8m4 = __riscv_vslide1up_vx_u8m4(bytes_u8m4, carry_prev, vector_length);
    vbool2_t is_lf_of_crlf_b2 = __riscv_vmand_mm_b2(__riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0x0A, vector_length),
                                                    __riscv_vmseq_vx_u8m4_b2(prev_u8m4, 0x0D, vector_length),
                                                    vector_length);
    return __riscv_vmerge_vxm_u8m4(length_u8m4, 0, is_lf_of_crlf_b2, vector_length);
}

STRINGZILLA_INLINE vuint8m4_t sz_utf8_classify_whitespaces_rvv_(vuint8m4_t bytes_u8m4, vuint8m4_t next_u8m4,
                                                                vuint8m4_t after_next_u8m4, sz_size_t vector_length) {
    vuint8m4_t length_u8m4 = __riscv_vmv_v_x_u8m4(0, vector_length);
    // ASCII whitespace: '\t'-'\r' (0x09-0x0D) and ' ' (0x20): length 1.
    vbool2_t is_ascii_ws_b2 = __riscv_vmor_mm_b2(
        __riscv_vmsltu_vx_u8m4_b2(__riscv_vsub_vx_u8m4(bytes_u8m4, 0x09, vector_length), 5, vector_length),
        __riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0x20, vector_length), vector_length);
    length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 1, is_ascii_ws_b2, vector_length);
    // U+0085 NEL (C2 85) and U+00A0 NBSP (C2 A0): length 2.
    vbool2_t is_c2_b2 = __riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0xC2, vector_length);
    vbool2_t next_85_a0_b2 = __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(next_u8m4, 0x85, vector_length),
                                                __riscv_vmseq_vx_u8m4_b2(next_u8m4, 0xA0, vector_length),
                                                vector_length);
    length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 2, __riscv_vmand_mm_b2(is_c2_b2, next_85_a0_b2, vector_length),
                                          vector_length);
    // U+1680 Ogham space mark (E1 9A 80): length 3.
    vbool2_t is_ogham_b2 = __riscv_vmand_mm_b2(
        __riscv_vmand_mm_b2(__riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0xE1, vector_length),
                            __riscv_vmseq_vx_u8m4_b2(next_u8m4, 0x9A, vector_length), vector_length),
        __riscv_vmseq_vx_u8m4_b2(after_next_u8m4, 0x80, vector_length), vector_length);
    length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 3, is_ogham_b2, vector_length);
    // U+2000-U+200A, U+2028, U+2029, U+202F (E2 80 {80-8A, A8, A9, AF}) and U+205F (E2 81 9F): length 3.
    vbool2_t is_e2_b2 = __riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0xE2, vector_length);
    vbool2_t is_e2_80_b2 = __riscv_vmand_mm_b2(is_e2_b2, __riscv_vmseq_vx_u8m4_b2(next_u8m4, 0x80, vector_length),
                                               vector_length);
    vbool2_t third_2000_200a_b2 = __riscv_vmsltu_vx_u8m4_b2(__riscv_vsub_vx_u8m4(after_next_u8m4, 0x80, vector_length),
                                                            0x0B, vector_length);
    vbool2_t third_a8_a9_af_b2 = __riscv_vmor_mm_b2(
        __riscv_vmor_mm_b2(__riscv_vmseq_vx_u8m4_b2(after_next_u8m4, 0xA8, vector_length),
                           __riscv_vmseq_vx_u8m4_b2(after_next_u8m4, 0xA9, vector_length), vector_length),
        __riscv_vmseq_vx_u8m4_b2(after_next_u8m4, 0xAF, vector_length), vector_length);
    vbool2_t is_e2_80_ws_b2 = __riscv_vmand_mm_b2(
        is_e2_80_b2, __riscv_vmor_mm_b2(third_2000_200a_b2, third_a8_a9_af_b2, vector_length), vector_length);
    vbool2_t is_e2_81_9f_b2 = __riscv_vmand_mm_b2(
        __riscv_vmand_mm_b2(is_e2_b2, __riscv_vmseq_vx_u8m4_b2(next_u8m4, 0x81, vector_length), vector_length),
        __riscv_vmseq_vx_u8m4_b2(after_next_u8m4, 0x9F, vector_length), vector_length);
    length_u8m4 = __riscv_vmerge_vxm_u8m4(
        length_u8m4, 3, __riscv_vmor_mm_b2(is_e2_80_ws_b2, is_e2_81_9f_b2, vector_length), vector_length);
    // U+3000 ideographic space (E3 80 80): length 3.
    vbool2_t is_e3_b2 = __riscv_vmand_mm_b2(
        __riscv_vmand_mm_b2(__riscv_vmseq_vx_u8m4_b2(bytes_u8m4, 0xE3, vector_length),
                            __riscv_vmseq_vx_u8m4_b2(next_u8m4, 0x80, vector_length), vector_length),
        __riscv_vmseq_vx_u8m4_b2(after_next_u8m4, 0x80, vector_length), vector_length);
    return __riscv_vmerge_vxm_u8m4(length_u8m4, 3, is_e3_b2, vector_length);
}

/*  Shared window, carry, trusted-lane and peel scaffolding for both delimiter sets. The
 *  @c classify_newlines flag selects the per-lane classifier and the post-loop CRLF straddle fixup;
 *  otherwise the two paths are identical. */
STRINGZILLA_INLINE sz_size_t sz_utf8_iterate_multistep_rvv_( //
    sz_cptr_t text, sz_size_t length,                        //
    sz_size_t *match_offsets, sz_size_t *match_lengths,      //
    sz_size_t matches_capacity, sz_size_t *bytes_consumed, int classify_newlines) {

    sz_u8_t const *text_u8 = (sz_u8_t const *)text;
    sz_size_t count = 0, position = 0;
    sz_size_t tile = sz_utf8_iterate_tile_bytes_rvv_();

    while (position < length && count < matches_capacity) {
        sz_size_t vector_length = __riscv_vsetvl_e8m4(length - position);
        vuint8m4_t bytes_u8m4 = __riscv_vle8_v_u8m4(text_u8 + position, vector_length);
        sz_u8_t carry_first = (position + vector_length < length) ? text_u8[position + vector_length] : 0;
        sz_u8_t carry_second = (position + vector_length + 1 < length) ? text_u8[position + vector_length + 1] : 0;
        vuint8m4_t next_u8m4 = __riscv_vslide1down_vx_u8m4(bytes_u8m4, carry_first, vector_length);
        vuint8m4_t after_next_u8m4 = __riscv_vslide1down_vx_u8m4(next_u8m4, carry_second, vector_length);

        vuint8m4_t length_u8m4 = classify_newlines
                                     ? sz_utf8_classify_newlines_rvv_(text_u8, position, bytes_u8m4, next_u8m4,
                                                                      after_next_u8m4, vector_length)
                                     : sz_utf8_classify_whitespaces_rvv_(bytes_u8m4, next_u8m4, after_next_u8m4,
                                                                         vector_length);

        // Trust starts in lanes [0, vl-3] on a full tile so =<3-byte tails are fully loaded; on the final
        // (masked) tile (`vl < tile`) trust every valid lane (carried tails are real bytes or the at-EOF 0).
        sz_size_t trusted_lanes = (vector_length >= tile) ? vector_length - 2 : vector_length;
        vuint16m8_t lane_iota_u16m8 = __riscv_vid_v_u16m8(vector_length);
        vbool2_t trusted_mask_b2 = __riscv_vmsltu_vx_u16m8_b2(lane_iota_u16m8, (sz_u16_t)trusted_lanes, vector_length);
        vbool2_t start_mask_b2 = __riscv_vmand_mm_b2(__riscv_vmsne_vx_u8m4_b2(length_u8m4, 0, vector_length),
                                                     trusted_mask_b2, vector_length);

        // Capacity cut: emit only as many of this tile's matches as the output can still hold.
        sz_size_t window_matches = (sz_size_t)__riscv_vcpop_m_b2(start_mask_b2, vector_length);
        sz_size_t emit_count = sz_min_of_two(window_matches, matches_capacity - count);
        sz_utf8_iterate_peel_tile_rvv_(length_u8m4, start_mask_b2, position, vector_length, emit_count,
                                       match_offsets + count, match_lengths + count);
        count += emit_count;
        if (count == matches_capacity) { // output buffer full: resume past the last emitted match
            position = match_offsets[count - 1] + match_lengths[count - 1];
            break;
        }
        position += (vector_length >= tile) ? tile - 2 : vector_length;
    }

    // For newlines: if the loop stopped on the LF of an already-emitted CRLF, resume past it.
    if (classify_newlines && position != 0 && position < length && text_u8[position - 1] == '\r' &&
        text_u8[position] == '\n')
        ++position;
    if (bytes_consumed) *bytes_consumed = position;
    sz_assert_(sz_utf8_batch_consistent_(length, matches_capacity, count, bytes_consumed ? *bytes_consumed : length,
                                         match_offsets, match_lengths));
    return count;
}

/*  Per-lane test of bit `low & 7` in the gathered bitmap byte. */
STRINGZILLA_INLINE vbool2_t sz_utf8_tokens_test_bit_rvv_(vuint8m4_t bitmap_byte_u8m4, vuint8m4_t low_u8m4,
                                                         sz_size_t vector_length) {
    vuint8m4_t shift_u8m4 = __riscv_vand_vx_u8m4(low_u8m4, 7, vector_length);
    vuint8m4_t bit_u8m4 = __riscv_vand_vx_u8m4(__riscv_vsrl_vv_u8m4(bitmap_byte_u8m4, shift_u8m4, vector_length), 1,
                                               vector_length);
    return __riscv_vmsne_vx_u8m4_b2(bit_u8m4, 0, vector_length);
}

/*  BMP membership from each lane's high and low codepoint bytes: block id by @c vluxei8,
 *  then the block's bitmap byte by @c vluxei16, as the bitmaps span 1664 bytes. */
STRINGZILLA_INLINE vbool2_t sz_utf8_tokens_bmp_membership_rvv_(vuint8m4_t high_u8m4, vuint8m4_t low_u8m4,
                                                               sz_size_t vector_length) {
    vuint8m4_t block_u8m4 = __riscv_vluxei8_v_u8m4(sz_utf8_tokens_bmp_block_, high_u8m4, vector_length);
    vuint16m8_t row_u16m8 = __riscv_vsll_vx_u16m8(__riscv_vzext_vf2_u16m8(block_u8m4, vector_length), 5, vector_length);
    vuint16m8_t column_u16m8 = __riscv_vzext_vf2_u16m8(__riscv_vsrl_vx_u8m4(low_u8m4, 3, vector_length), vector_length);
    vuint8m4_t byte_u8m4 = __riscv_vluxei16_v_u8m4(
        sz_utf8_tokens_bmp_bitmaps_, __riscv_vadd_vv_u16m8(row_u16m8, column_u16m8, vector_length), vector_length);
    return sz_utf8_tokens_test_bit_rvv_(byte_u8m4, low_u8m4, vector_length);
}

/*  Astral membership over the lanes in @p four_byte_b2, the only ones whose gathers are enabled:
 *  plane group by @c vluxei8, bitmap row by @c vluxei16 over the 512-entry level two,
 *  then the bitmap byte. */
STRINGZILLA_INLINE vbool2_t sz_utf8_tokens_astral_membership_rvv_(vbool2_t four_byte_b2, vuint8m4_t lead_u8m4,
                                                                  vuint8m4_t next1_u8m4, vuint8m4_t next2_u8m4,
                                                                  vuint8m4_t next3_u8m4, sz_size_t vector_length) {
    vuint8m4_t b1_u8m4 = __riscv_vand_vx_u8m4(next1_u8m4, 0x3F, vector_length);
    vuint8m4_t b2_u8m4 = __riscv_vand_vx_u8m4(next2_u8m4, 0x3F, vector_length);
    vuint8m4_t plane_u8m4 = __riscv_vor_vv_u8m4(
        __riscv_vsll_vx_u8m4(__riscv_vand_vx_u8m4(lead_u8m4, 0x07, vector_length), 2, vector_length),
        __riscv_vsrl_vx_u8m4(b1_u8m4, 4, vector_length), vector_length);
    vuint8m4_t sub_u8m4 = __riscv_vor_vv_u8m4(__riscv_vsll_vx_u8m4(b1_u8m4, 4, vector_length),
                                              __riscv_vsrl_vx_u8m4(b2_u8m4, 2, vector_length), vector_length);
    vuint8m4_t low_u8m4 = __riscv_vor_vv_u8m4(__riscv_vsll_vx_u8m4(b2_u8m4, 6, vector_length),
                                              __riscv_vand_vx_u8m4(next3_u8m4, 0x3F, vector_length), vector_length);

    // A well-formed four-byte lead has `plane` in [1, 16]; the other lanes never touch memory.
    vuint8m4_t group_u8m4 = __riscv_vluxei8_v_u8m4_m(four_byte_b2, sz_utf8_tokens_astral_l1_,
                                                     __riscv_vsub_vx_u8m4(plane_u8m4, 1, vector_length), vector_length);
    vuint16m8_t level_two_u16m8 = __riscv_vadd_vv_u16m8(
        __riscv_vsll_vx_u16m8(__riscv_vzext_vf2_u16m8(group_u8m4, vector_length), 8, vector_length),
        __riscv_vzext_vf2_u16m8(sub_u8m4, vector_length), vector_length);
    vuint8m4_t block_u8m4 = __riscv_vluxei16_v_u8m4_m(four_byte_b2, sz_utf8_tokens_astral_l2_, level_two_u16m8,
                                                      vector_length);
    vuint16m8_t row_u16m8 = __riscv_vsll_vx_u16m8(__riscv_vzext_vf2_u16m8(block_u8m4, vector_length), 5, vector_length);
    vuint16m8_t column_u16m8 = __riscv_vzext_vf2_u16m8(__riscv_vsrl_vx_u8m4(low_u8m4, 3, vector_length), vector_length);
    vuint8m4_t byte_u8m4 = __riscv_vluxei16_v_u8m4_m(four_byte_b2, sz_utf8_tokens_astral_bitmaps_,
                                                     __riscv_vadd_vv_u16m8(row_u16m8, column_u16m8, vector_length),
                                                     vector_length);
    return __riscv_vmand_mm_b2(four_byte_b2, sz_utf8_tokens_test_bit_rvv_(byte_u8m4, low_u8m4, vector_length),
                               vector_length);
}

/*  Delimiter codepoints, matching @ref sz_utf8_delimiters_serial_ lane by lane: a lane reports
 *  only when a well-formed sequence starts there, so the three bytes after every lane come from
 *  the buffer via @c vslide1down carries, and a truncated tail reads zeros, which are never
 *  continuation bytes. Lanes are independent, hence the whole tile is trusted and a match may
 *  run past its tile edge. */
STRINGZILLA_INLINE sz_size_t sz_utf8_delimiters_rvv_( //
    sz_cptr_t text, sz_size_t length,                 //
    sz_size_t *match_offsets, sz_size_t *match_lengths, sz_size_t matches_capacity, sz_size_t *bytes_consumed) {

    sz_u8_t const *text_u8 = (sz_u8_t const *)text;
    sz_size_t count = 0, position = 0;

    while (position < length && count < matches_capacity) {
        sz_size_t vector_length = __riscv_vsetvl_e8m4(length - position);
        vuint8m4_t lead_u8m4 = __riscv_vle8_v_u8m4(text_u8 + position, vector_length);
        sz_u8_t carry[3] = {0, 0, 0};
        for (sz_size_t offset = 0; offset != 3; ++offset)
            if (position + vector_length + offset < length) carry[offset] = text_u8[position + vector_length + offset];
        vuint8m4_t next1_u8m4 = __riscv_vslide1down_vx_u8m4(lead_u8m4, carry[0], vector_length);
        vuint8m4_t next2_u8m4 = __riscv_vslide1down_vx_u8m4(next1_u8m4, carry[1], vector_length);
        vuint8m4_t next3_u8m4 = __riscv_vslide1down_vx_u8m4(next2_u8m4, carry[2], vector_length);

        vbool2_t continues1_b2 = __riscv_vmseq_vx_u8m4_b2(__riscv_vand_vx_u8m4(next1_u8m4, 0xC0, vector_length), 0x80,
                                                          vector_length);
        vbool2_t continues2_b2 = __riscv_vmseq_vx_u8m4_b2(__riscv_vand_vx_u8m4(next2_u8m4, 0xC0, vector_length), 0x80,
                                                          vector_length);
        vbool2_t continues3_b2 = __riscv_vmseq_vx_u8m4_b2(__riscv_vand_vx_u8m4(next3_u8m4, 0xC0, vector_length), 0x80,
                                                          vector_length);
        vbool2_t is_ascii_b2 = __riscv_vmsltu_vx_u8m4_b2(lead_u8m4, 0x80, vector_length);

        // Two-byte leads skip the overlong C0/C1.
        vbool2_t two_byte_b2 = __riscv_vmand_mm_b2(
            __riscv_vmsltu_vx_u8m4_b2(__riscv_vsub_vx_u8m4(lead_u8m4, 0xC2, vector_length), 0x1E, vector_length),
            continues1_b2, vector_length);

        // Three-byte leads skip overlong E0 80..9F and the surrogates ED A0..BF.
        vbool2_t lead_e0_b2 = __riscv_vmseq_vx_u8m4_b2(lead_u8m4, 0xE0, vector_length);
        vbool2_t lead_ed_b2 = __riscv_vmseq_vx_u8m4_b2(lead_u8m4, 0xED, vector_length);
        vbool2_t next1_below_a0_b2 = __riscv_vmsltu_vx_u8m4_b2(next1_u8m4, 0xA0, vector_length);
        vbool2_t bad_three_b2 = __riscv_vmor_mm_b2(__riscv_vmand_mm_b2(lead_e0_b2, next1_below_a0_b2, vector_length),
                                                   __riscv_vmandn_mm_b2(lead_ed_b2, next1_below_a0_b2, vector_length),
                                                   vector_length);
        vbool2_t three_byte_b2 = __riscv_vmandn_mm_b2(
            __riscv_vmand_mm_b2(
                __riscv_vmsltu_vx_u8m4_b2(__riscv_vsub_vx_u8m4(lead_u8m4, 0xE0, vector_length), 0x10, vector_length),
                __riscv_vmand_mm_b2(continues1_b2, continues2_b2, vector_length), vector_length),
            bad_three_b2, vector_length);

        // Four-byte leads run F0..F4, skipping overlong F0 80..8F and anything past U+10FFFF,
        // which is F4 90 and above.
        vbool2_t lead_f0_b2 = __riscv_vmseq_vx_u8m4_b2(lead_u8m4, 0xF0, vector_length);
        vbool2_t lead_f4_b2 = __riscv_vmseq_vx_u8m4_b2(lead_u8m4, 0xF4, vector_length);
        vbool2_t next1_below_90_b2 = __riscv_vmsltu_vx_u8m4_b2(next1_u8m4, 0x90, vector_length);
        vbool2_t bad_four_b2 = __riscv_vmor_mm_b2(__riscv_vmand_mm_b2(lead_f0_b2, next1_below_90_b2, vector_length),
                                                  __riscv_vmandn_mm_b2(lead_f4_b2, next1_below_90_b2, vector_length),
                                                  vector_length);
        vbool2_t four_byte_b2 = __riscv_vmandn_mm_b2(
            __riscv_vmand_mm_b2(
                __riscv_vmsltu_vx_u8m4_b2(__riscv_vsub_vx_u8m4(lead_u8m4, 0xF0, vector_length), 5, vector_length),
                __riscv_vmand_mm_b2(__riscv_vmand_mm_b2(continues1_b2, continues2_b2, vector_length), continues3_b2,
                                    vector_length),
                vector_length),
            bad_four_b2, vector_length);

        // Rebuild the high and low bytes of each BMP codepoint:
        // ASCII is `0:byte`, then the 2- and 3-byte forms.
        vuint8m4_t b1_u8m4 = __riscv_vand_vx_u8m4(next1_u8m4, 0x3F, vector_length);
        vuint8m4_t b2_u8m4 = __riscv_vand_vx_u8m4(next2_u8m4, 0x3F, vector_length);
        vuint8m4_t high_two_u8m4 = __riscv_vsrl_vx_u8m4(__riscv_vand_vx_u8m4(lead_u8m4, 0x1F, vector_length), 2,
                                                        vector_length);
        vuint8m4_t low_two_u8m4 = __riscv_vor_vv_u8m4(
            __riscv_vsll_vx_u8m4(__riscv_vand_vx_u8m4(lead_u8m4, 0x03, vector_length), 6, vector_length), b1_u8m4,
            vector_length);
        vuint8m4_t high_three_u8m4 = __riscv_vor_vv_u8m4(
            __riscv_vsll_vx_u8m4(__riscv_vand_vx_u8m4(lead_u8m4, 0x0F, vector_length), 4, vector_length),
            __riscv_vsrl_vx_u8m4(b1_u8m4, 2, vector_length), vector_length);
        vuint8m4_t low_three_u8m4 = __riscv_vor_vv_u8m4(
            __riscv_vsll_vx_u8m4(__riscv_vand_vx_u8m4(next1_u8m4, 0x03, vector_length), 6, vector_length), b2_u8m4,
            vector_length);
        vuint8m4_t high_u8m4 = __riscv_vmv_v_x_u8m4(0, vector_length);
        high_u8m4 = __riscv_vmerge_vvm_u8m4(high_u8m4, high_two_u8m4, two_byte_b2, vector_length);
        high_u8m4 = __riscv_vmerge_vvm_u8m4(high_u8m4, high_three_u8m4, three_byte_b2, vector_length);
        vuint8m4_t low_u8m4 = __riscv_vmerge_vvm_u8m4(lead_u8m4, low_two_u8m4, two_byte_b2, vector_length);
        low_u8m4 = __riscv_vmerge_vvm_u8m4(low_u8m4, low_three_u8m4, three_byte_b2, vector_length);

        vbool2_t bmp_b2 = __riscv_vmor_mm_b2(__riscv_vmor_mm_b2(is_ascii_b2, two_byte_b2, vector_length), three_byte_b2,
                                             vector_length);
        vbool2_t member_b2 = __riscv_vmand_mm_b2(
            bmp_b2, sz_utf8_tokens_bmp_membership_rvv_(high_u8m4, low_u8m4, vector_length), vector_length);
        if (__riscv_vfirst_m_b2(four_byte_b2, vector_length) >= 0)
            member_b2 = __riscv_vmor_mm_b2(member_b2,
                                           sz_utf8_tokens_astral_membership_rvv_(four_byte_b2, lead_u8m4, next1_u8m4,
                                                                                 next2_u8m4, next3_u8m4, vector_length),
                                           vector_length);

        // Byte length per lane: 1, plus 1 on a two-byte, 2 on a three-byte
        // and 3 on a four-byte start.
        vuint8m4_t length_u8m4 = __riscv_vmv_v_x_u8m4(1, vector_length);
        length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 2, two_byte_b2, vector_length);
        length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 3, three_byte_b2, vector_length);
        length_u8m4 = __riscv_vmerge_vxm_u8m4(length_u8m4, 4, four_byte_b2, vector_length);

        sz_size_t window_matches = (sz_size_t)__riscv_vcpop_m_b2(member_b2, vector_length);
        sz_size_t emit_count = sz_min_of_two(window_matches, matches_capacity - count);
        sz_utf8_iterate_peel_tile_rvv_(length_u8m4, member_b2, position, vector_length, emit_count,
                                       match_offsets + count, match_lengths + count);
        count += emit_count;
        if (count == matches_capacity) { // output buffer full: resume past the last emitted match
            position = match_offsets[count - 1] + match_lengths[count - 1];
            break;
        }
        position += vector_length;
    }

    if (bytes_consumed) *bytes_consumed = position;
    return count;
}

/*  UAX-29 word-boundary detection (TR29 Word_Break), byte-identical to the serial reference.
 *
 *  An outer window driver, either the @c _rvv_ or the @c _rfind_ one, slides an @c e8m4 window
 *  anchored two bytes before the open boundary, so trusted lanes [2, vl - 2] carry the full
 *  neighbour context from i - 2 to i + 1. An all-ASCII window is classified from its raw bytes and
 *  reduced to a per-lane boundary mask, compacted, biased to absolute offsets, and emitted as a
 *  shifted-difference @b (start,length) stream. Any non-ASCII or edge window takes one scalar
 *  codepoint step; malformed UTF-8, which a single window scan cannot reproduce, is routed
 *  wholesale to serial by the well-formedness gate below. */
#if STRINGZILLA_TARGET_RVV
#if STRINGZILLA_FAMILY_UTF8_TOKENS

STRINGZILLA_API sz_status_t sz_utf8_newlines_rvv(                                   //
    sz_cptr_t text, sz_size_t length,                                               //
    sz_size_t *match_offsets, sz_size_t *match_lengths, sz_size_t matches_capacity, //
    sz_size_t *matches_count, sz_size_t *bytes_consumed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *matches_count = sz_utf8_iterate_multistep_rvv_(text, length, match_offsets, match_lengths, matches_capacity,
                                                    bytes_consumed, 1);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_whitespaces_rvv(                                //
    sz_cptr_t text, sz_size_t length,                                               //
    sz_size_t *match_offsets, sz_size_t *match_lengths, sz_size_t matches_capacity, //
    sz_size_t *matches_count, sz_size_t *bytes_consumed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *matches_count = sz_utf8_iterate_multistep_rvv_(text, length, match_offsets, match_lengths, matches_capacity,
                                                    bytes_consumed, 0);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_delimiters_rvv(                                 //
    sz_cptr_t text, sz_size_t length,                                               //
    sz_size_t *match_offsets, sz_size_t *match_lengths, sz_size_t matches_capacity, //
    sz_size_t *matches_count, sz_size_t *bytes_consumed, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *matches_count = sz_utf8_delimiters_rvv_(text, length, match_offsets, match_lengths, matches_capacity,
                                             bytes_consumed);
    sz_assert_(sz_utf8_batch_consistent_(length, matches_capacity, *matches_count,
                                         bytes_consumed ? *bytes_consumed : length, match_offsets, match_lengths));
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_TOKENS

#endif // STRINGZILLA_TARGET_RVV

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_RISCV64_RVV_
#endif // STRINGZILLA_ARCH_RISCV64_

#endif // STRINGZILLA_UTF8_TOKENS_RVV_H_
