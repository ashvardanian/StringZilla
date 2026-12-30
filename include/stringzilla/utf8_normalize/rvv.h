/**
 *  @file include/stringzilla/utf8_normalize/rvv.h
 *  @author Ash Vardanian
 *  @date June 15, 2026
 *  @brief RISC-V Vector 1.0 backend for the single-pass normalizer, NFD / NFC / NFKD / NFKC.
 *
 *  Like every other backend, this overrides exactly one point of the shared engine: the scan
 *  primitive @c sz_utf8_normalize_classify_rvv_, which locates the first non-inert byte for a form.
 *  The two public entry points, @c sz_utf8_normalize_rvv and @c sz_utf8_find_denormalized_rvv,
 *  reuse the force-inlined engines from <tt>serial.h</tt>, passing this scanner as the constant function
 *  address that devirtualizes the call.
 *
 *  RVV is the cleanest backend of the family: the 64-entry lead lookup
 *  @c sz_utf8_normalize_lead_lut_ needs no table split, neither a @c vpshufb 16-lane window nor a
 *  @c vqtbl4q register quad. A single indexed @c vluxei8 gather over <tt>byte & 0x3F</tt> reads the family
 *  bits straight from memory at any @c VLEN, the same idiom the word-break classifier in
 *  <tt>utf8_wordbreaks/rvv.h</tt> uses for its ASCII property table. A per-strip ASCII gate, @c vmsgtu for
 *  the high bit reduced with @c vfirst, keeps the dominant inert case off the LUT entirely, and any
 *  strip that survives the gate is handed to the shared scalar verify.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_RVV_H_
#define STRINGZILLA_UTF8_NORMALIZE_RVV_H_

#include "stringzilla/types.h" // `sz_u8_t`

#if STRINGZILLA_ARCH_RISCV64_
#if STRINGZILLA_ARCH_RISCV64_RVV_

#include "stringzilla/utf8_normalize/serial.h" // `sz_size_t`
#include "stringzilla/utf8_uncased_fold/rvv.h" // `sz_utf8_uncased_fold_rvv_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=+v"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=+v")
#endif

/**
 *  @brief RVV scan primitive: finds the first byte starting a non-inert codepoint for @p form.
 *
 *  Matches @c sz_utf8_normalize_classify_serial_ semantics. The hot loop classifies whole @c e8m8
 *  strips: a @c vfirst over the high-bit mask skips all-ASCII strips with zero LUT work, and a
 *  @c vluxei8 gather over <tt>sz_utf8_normalize_lead_lut_[byte & 0x3F]</tt> masked by the form flag
 *  identifies any candidate non-inert lead. The cold per-codepoint verify,
 *  @c sz_utf8_normalize_verify_block_, carries the combining class across strips and reports order
 *  and quick-check violations exactly, including in the partial final strip.
 *
 *  @return The first such byte, or NULL.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_rvv_(sz_cptr_t text, sz_size_t length,
                                                               sz_normal_form_t form) {
    sz_u8_t const *position = (sz_u8_t const *)text;
    sz_u8_t const *const end = position + length;
    sz_u8_t previous_canonical_combining_class = 0;
    sz_u8_t const form_flag = sz_utf8_normalize_form_flag_(form);

    while (position < end) {
        sz_size_t vector_length = __riscv_vsetvl_e8m8((sz_size_t)(end - position));
        vuint8m8_t bytes_u8m8 = __riscv_vle8_v_u8m8(position, vector_length);

        // ASCII gate: a strip with no high-bit byte is wholly inert for every form.
        vbool1_t non_ascii_b1 = __riscv_vmsgtu_vx_u8m8_b1(bytes_u8m8, 0x7F, vector_length);
        if (__riscv_vfirst_m_b1(non_ascii_b1, vector_length) < 0) {
            position += vector_length, previous_canonical_combining_class = 0;
            continue;
        }

        // Lead bytes only: non-ASCII and not a `10xxxxxx` continuation.
        vbool1_t continuation_b1 = __riscv_vmseq_vx_u8m8_b1(__riscv_vand_vx_u8m8(bytes_u8m8, 0xC0, vector_length), 0x80,
                                                            vector_length);
        vbool1_t is_lead_b1 = __riscv_vmandn_mm_b1(non_ascii_b1, continuation_b1, vector_length);

        // 64-entry lead lookup by indexed gather over `byte & 0x3F` - no table split at any VLEN.
        vuint8m8_t index_u8m8 = __riscv_vand_vx_u8m8(bytes_u8m8, 0x3F, vector_length);
        vuint8m8_t families_u8m8 = __riscv_vluxei8_v_u8m8(sz_utf8_normalize_lead_lut_, index_u8m8, vector_length);
        vbool1_t has_flag_b1 = __riscv_vmsne_vx_u8m8_b1(__riscv_vand_vx_u8m8(families_u8m8, form_flag, vector_length),
                                                        0, vector_length);
        vbool1_t flagged_b1 = __riscv_vmand_mm_b1(is_lead_b1, has_flag_b1, vector_length);

        if (__riscv_vfirst_m_b1(flagged_b1, vector_length) < 0) { // strip inert for the form: skip and realign
            position += vector_length, previous_canonical_combining_class = 0;
            while (position < end && sz_utf8_is_continuation_(*position)) ++position;
            continue;
        }

        // A candidate lead is somewhere in the strip; verify exactly, codepoint by codepoint.
        sz_u8_t const *block_end = position + vector_length > end ? end : position + vector_length;
        sz_cptr_t violation = sz_utf8_normalize_verify_block_(&position, block_end, end, form_flag,
                                                              &previous_canonical_combining_class);
        if (violation) return violation;
    }
    // The verify handles the partial final strip in-loop, so a clean exit means the span is inert.
    return STRINGZILLA_NULL_CHAR;
}

#if STRINGZILLA_TARGET_RVV
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_rvv(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                  sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target, &sz_utf8_normalize_classify_rvv_,
                                               &sz_utf8_uncased_fold_rvv_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_rvv(sz_cptr_t source, sz_size_t source_length,
                                                          sz_normal_form_t form, sz_cptr_t *match, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_rvv_,
                                               &sz_utf8_uncased_fold_rvv_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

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

#endif // STRINGZILLA_UTF8_NORMALIZE_RVV_H_
