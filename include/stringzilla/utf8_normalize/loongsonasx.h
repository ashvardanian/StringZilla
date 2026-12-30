/**
 *  @file include/stringzilla/utf8_normalize/loongsonasx.h
 *  @author Ash Vardanian
 *  @date June 15, 2026
 *  @brief LoongArch LASX 256-bit backend for the single-pass normalizer, NFD / NFC / NFKD / NFKC.
 *
 *  This backend overrides exactly one point of the shared engine: the scan primitive
 *  @c sz_utf8_normalize_classify_loongsonasx_, which locates the first non-inert byte for a form.
 *  The two public entry points, @c sz_utf8_normalize_loongsonasx and
 *  @c sz_utf8_find_denormalized_loongsonasx, reuse the force-inlined engines from <tt>serial.h</tt>,
 *  passing this scanner as the constant function address that devirtualizes the call.
 *
 *  The scanner mirrors the Skylake structure at 256-bit width: a 32-byte all-ASCII gate via the
 *  @c sz_xvmovemask_b_utf8_normalize_loongsonasx_ reduction, then a lead-byte classify over the
 *  shared 64-entry @c sz_utf8_normalize_lead_lut_, then the shared cold per-codepoint verify,
 *  @c sz_utf8_normalize_verify_block_. LASX has no 64-entry permute, so the lookup uses the
 *  even/odd two-table @c __lasx_xvshuf_b blend from <tt>find/loongsonasx.h</tt>: <tt>xvshuf_b(hi, lo, index)</tt>
 *  is a 32-entry per-128-bit-lane select over two 16-byte tables, keyed on the low five index bits,
 *  and two such selects, for index < 32 and index ≥ 32, are blended by @c __lasx_xvbitsel_v on bit
 *  five of the index to cover all 64 entries.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_LOONGSONASX_H_
#define STRINGZILLA_UTF8_NORMALIZE_LOONGSONASX_H_

#include "stringzilla/types.h" // `sz_u8_t`

#if STRINGZILLA_ARCH_LOONGARCH64_
#if STRINGZILLA_ARCH_LOONGARCH64_LOONGSONASX_

#include "stringzilla/utf8_normalize/serial.h" // `sz_cptr_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

/**
 *  @brief Packs each byte's sign bit into a 32-bit mask, matching AVX2's @c _mm256_movemask_epi8.
 *
 *  As in <tt>utf8_runes/loongsonasx.h</tt>, @c __lasx_xvmskltz_b packs the sign bits into a 16-bit mask
 *  per 128-bit lane, word 0 for the low lane and word 4 for the high one, and this joins the two.
 */
STRINGZILLA_INLINE sz_u32_t sz_xvmovemask_b_utf8_normalize_loongsonasx_(__m256i sign_extended_u8x32) {
    __m256i collected_u32x8 = __lasx_xvmskltz_b(sign_extended_u8x32);
    sz_u32_t low = (sz_u32_t)__lasx_xvpickve2gr_wu(collected_u32x8, 0);
    sz_u32_t high = (sz_u32_t)__lasx_xvpickve2gr_wu(collected_u32x8, 4);
    return (low & 0xFFFFu) | ((high & 0xFFFFu) << 16);
}

/**
 *  @brief 64-entry lead lookup without a wide permute: two even/odd @c __lasx_xvshuf_b selects over
 *      the broadcast LUT halves, blended on bit five of the index; <tt>families & form_flag</tt> then
 *      picks the form.
 *
 *  @p index_u8x32 holds <tt>byte & 0x3F</tt> per lane. <tt>__lasx_xvshuf_b(high, low, index)</tt> selects, per
 *  128-bit lane, <tt>low[index]</tt> for @c index in [0, 16) and <tt>high[index - 16]</tt> for @c index in [16,
 *  32), reading only the low five index bits. So one select covers the index range [0, 32) over
 *  tables 0..15 and 16..31, and a second covers [32, 64), because the discarded bit five re-bases
 *  the index onto [0, 32) over tables 32..47 and 48..63. @c __lasx_xvbitsel_v then picks the high
 *  select wherever bit five of the index is set, i.e. for indices of 32 and above.
 */
STRINGZILLA_INLINE __m256i sz_utf8_normalize_lead_lookup_loongsonasx_(__m256i index_u8x32, __m256i table_low_0_u8x32,
                                                                      __m256i table_low_1_u8x32,
                                                                      __m256i table_high_0_u8x32,
                                                                      __m256i table_high_1_u8x32) {
    __m256i families_low_u8x32 = __lasx_xvshuf_b(table_low_1_u8x32, table_low_0_u8x32, index_u8x32);
    __m256i families_high_u8x32 = __lasx_xvshuf_b(table_high_1_u8x32, table_high_0_u8x32, index_u8x32);
    // Bit five (0x20) of the index is set exactly for index ≥ 32, so select the high half there.
    __m256i select_high_u8x32 = __lasx_xvslt_bu(__lasx_xvreplgr2vr_b(0x1F), index_u8x32);
    return __lasx_xvbitsel_v(families_low_u8x32, families_high_u8x32, select_high_u8x32);
}

/**
 *  @brief LASX scan primitive: finds the first byte starting a non-inert codepoint for @p form.
 *
 *  Matches @c sz_utf8_normalize_classify_serial_ semantics, computed from the unified props trie.
 *  The hot loop uses a 32-byte window gate plus the two-table @c __lasx_xvshuf_b lead-classify; the
 *  cold per-codepoint verify carries the combining class across windows and reports order or
 *  quick-check violations exactly.
 *
 *  @return The first such byte, or NULL.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_loongsonasx_(sz_cptr_t text, sz_size_t length,
                                                                       sz_normal_form_t form) {
    sz_u8_t const *position = (sz_u8_t const *)text;
    sz_u8_t const *const end = position + length;
    sz_u8_t const form_flag = sz_utf8_normalize_form_flag_(form);
    sz_u8_t previous_canonical_combining_class = 0;

    // The 64-entry LUT as four 16-byte tables, each copied into both 128-bit lanes as in
    // `find/loongsonasx.h`, so the per-lane `__lasx_xvshuf_b` picks the same table for either half.
    sz_u8_t table_low_0_bytes[32], table_low_1_bytes[32], table_high_0_bytes[32], table_high_1_bytes[32];
    for (sz_size_t lane = 0; lane != 16; ++lane) {
        table_low_0_bytes[lane] = table_low_0_bytes[lane + 16] = sz_utf8_normalize_lead_lut_[lane + 0];
        table_low_1_bytes[lane] = table_low_1_bytes[lane + 16] = sz_utf8_normalize_lead_lut_[lane + 16];
        table_high_0_bytes[lane] = table_high_0_bytes[lane + 16] = sz_utf8_normalize_lead_lut_[lane + 32];
        table_high_1_bytes[lane] = table_high_1_bytes[lane + 16] = sz_utf8_normalize_lead_lut_[lane + 48];
    }
    __m256i const table_low_0_u8x32 = __lasx_xvld(table_low_0_bytes, 0);
    __m256i const table_low_1_u8x32 = __lasx_xvld(table_low_1_bytes, 0);
    __m256i const table_high_0_u8x32 = __lasx_xvld(table_high_0_bytes, 0);
    __m256i const table_high_1_u8x32 = __lasx_xvld(table_high_1_bytes, 0);

    while (position + 32 <= end) {
        __m256i bytes_u8x32 = __lasx_xvld(position, 0);
        // All-ASCII gate: a high (sign) bit marks a non-ASCII byte. An ASCII-only window is inert.
        sz_u32_t non_ascii = sz_xvmovemask_b_utf8_normalize_loongsonasx_(bytes_u8x32);
        if (non_ascii == 0) {
            position += 32, previous_canonical_combining_class = 0;
            continue;
        }
        // Lead bytes only: non-ASCII and not a 10xxxxxx continuation byte.
        __m256i non_ascii_u8x32 = __lasx_xvslt_b(bytes_u8x32, __lasx_xvreplgr2vr_b(0));
        __m256i continuation_u8x32 = __lasx_xvseq_b(__lasx_xvand_v(bytes_u8x32, __lasx_xvreplgr2vr_b((char)0xC0)),
                                                    __lasx_xvreplgr2vr_b((char)0x80));
        __m256i is_lead_u8x32 = __lasx_xvandn_v(continuation_u8x32, non_ascii_u8x32);
        // Classify each lead by the 64-entry LUT at byte & 0x3F, then keep the flagged form bit.
        __m256i index_u8x32 = __lasx_xvand_v(bytes_u8x32, __lasx_xvreplgr2vr_b(0x3F));
        __m256i families_u8x32 = sz_utf8_normalize_lead_lookup_loongsonasx_(
            index_u8x32, table_low_0_u8x32, table_low_1_u8x32, table_high_0_u8x32, table_high_1_u8x32);
        __m256i has_flag_u8x32 = __lasx_xvslt_bu(__lasx_xvreplgr2vr_b(0),
                                                 __lasx_xvand_v(families_u8x32, __lasx_xvreplgr2vr_b((char)form_flag)));
        __m256i flagged_u8x32 = __lasx_xvand_v(is_lead_u8x32, has_flag_u8x32);
        if (sz_xvmovemask_b_utf8_normalize_loongsonasx_(flagged_u8x32) == 0) {
            // 32 bytes inert for the form: skip, then realign onto a codepoint boundary.
            position += 32, previous_canonical_combining_class = 0;
            while (position < end && sz_utf8_is_continuation_(*position)) ++position;
            continue;
        }
        // A candidate lead is somewhere in the window; verify exactly, codepoint by codepoint.
        sz_cptr_t violation = sz_utf8_normalize_verify_block_(&position, position + 32, end, form_flag,
                                                              &previous_canonical_combining_class);
        if (violation) return violation;
    }
    // The shared scalar verify finishes the sub-32-byte tail, carrying the combining class across.
    return sz_utf8_normalize_verify_block_(&position, end, end, form_flag, &previous_canonical_combining_class);
}

#if STRINGZILLA_TARGET_LOONGSONASX
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_loongsonasx(sz_cptr_t source, sz_size_t source_length,
                                                          sz_normal_form_t form, sz_ptr_t target,
                                                          sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target,
                                               &sz_utf8_normalize_classify_loongsonasx_, &sz_utf8_uncased_fold_serial_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_loongsonasx(sz_cptr_t source, sz_size_t source_length,
                                                                  sz_normal_form_t form, sz_cptr_t *match,
                                                                  sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_loongsonasx_,
                                               &sz_utf8_uncased_fold_serial_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

#endif // STRINGZILLA_TARGET_LOONGSONASX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_LOONGARCH64_LOONGSONASX_
#endif // STRINGZILLA_ARCH_LOONGARCH64_

#endif // STRINGZILLA_UTF8_NORMALIZE_LOONGSONASX_H_
