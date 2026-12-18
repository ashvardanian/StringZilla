/**
 *  @file include/stringzilla/utf8_uncased_fold/icelake.h
 *  @author Ash Vardanian
 *  @date November 28, 2025
 *  @brief Ice Lake (AVX-512) backend for UTF-8 case folding.
 *
 *  @sa c/stringzilla/utf8_uncased_fold.h
 */
#ifndef STRINGZILLA_UTF8_UNCASED_FOLD_ICELAKE_H_
#define STRINGZILLA_UTF8_UNCASED_FOLD_ICELAKE_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_ICELAKE_

#include "stringzilla/utf8_uncased_fold/serial.h" // `sz_utf8_fold_lead_latin_flag_k`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__) && STRINGZILLA_HAS_CLANG_EVEX512_
#pragma clang attribute push(                                                                                    \
    __attribute__((                                                                                              \
        target("avx,avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vbmi2,bmi,bmi2,lzcnt,popcnt,evex512"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                                       \
    __attribute__((target("avx,avx512f,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vbmi2,bmi,bmi2,lzcnt,popcnt"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512vbmi", "avx512vbmi2", "bmi", "bmi2", \
                   "lzcnt", "popcnt")
#endif

/** Detects ASCII uppercase A-Z, returning a mask of the bytes in range 0x41-0x5A. */
#define sz_is_ascii_upper_icelake_(src_u8x64) \
    _mm512_cmplt_epu8_mask(_mm512_sub_epi8((src_u8x64), a_upper_u8x64), subtract26_u8x64)

/** Apply ASCII case folding (+0x20) to masked positions. */
#define sz_fold_ascii_icelake_(src_u8x64, upper_mask, apply_mask) \
    _mm512_mask_add_epi8((src_u8x64), (upper_mask) & (apply_mask), (src_u8x64), ascii_case_offset_u8x64)

/** Fold ASCII A-Z in source vector within a prefix mask, returning folded result. */
#define sz_fold_ascii_in_prefix_icelake_(src_u8x64, prefix_mask)                                          \
    _mm512_mask_add_epi8((src_u8x64), sz_is_ascii_upper_icelake_(src_u8x64) & (prefix_mask), (src_u8x64), \
                         ascii_case_offset_u8x64)

/** Georgian uppercase transformation: E1 82/83 XX → E2 B4 YY. Sets E2 at lead byte positions and
 *  B4 at second byte positions, and adjusts third bytes (−0x20 for 82 sequences, +0x20 for 83). */
#define sz_transform_georgian_icelake_(folded, georgian_leads, is_82_upper, is_83_upper, prefix_mask)                \
    do {                                                                                                             \
        (folded) = _mm512_mask_blend_epi8((georgian_leads), (folded), _mm512_set1_epi8((char)0xE2));                 \
        (folded) = _mm512_mask_blend_epi8((georgian_leads) << 1, (folded), _mm512_set1_epi8((char)0xB4));            \
        (folded) = _mm512_mask_sub_epi8((folded), (is_82_upper) & (prefix_mask), (folded), ascii_case_offset_u8x64); \
        (folded) = _mm512_mask_add_epi8((folded), (is_83_upper) & (prefix_mask), (folded), ascii_case_offset_u8x64); \
    } while (0)

/**
 *  @brief Finds the first invalid position within @p load_mask, or @p chunk_size if all are valid.
 *
 *  This safely handles the edge case where all 64 bytes are valid, where ctz(0) is undefined.
 *  Positions clear in @p is_valid or in @p load_mask are either invalid or outside the loaded
 *  chunk. When all loaded bytes are valid, no such position exists, so @p chunk_size is returned
 *  instead of calling ctz(0).
 *
 *  @param[in] is_valid Bitmask where bit i is set if byte i passes the validity check.
 *  @param[in] load_mask Bitmask of the bytes actually loaded from the source.
 *  @param[in] chunk_size Number of bytes in the current chunk, returned when all of them are valid.
 *  @return Index of the first invalid byte, or @p chunk_size if all loaded bytes are valid.
 */
STRINGZILLA_INLINE sz_size_t sz_first_invalid_icelake_(sz_u64_t is_valid, sz_u64_t load_mask, sz_size_t chunk_size) {
    sz_u64_t invalid_mask = ~is_valid | ~load_mask;
    return invalid_mask ? (sz_size_t)_tzcnt_u64(invalid_mask) : chunk_size;
}

/** OR-reduces all 64 byte lanes of a ZMM register into one byte of accumulated flags. */
STRINGZILLA_INLINE sz_u8_t sz_utf8_fold_reduce_or_u8_icelake_(__m512i flags_u8x64) {
    __m256i upper_u8x32 = _mm512_extracti64x4_epi64(flags_u8x64, 1);
    __m256i or256_u8x32 = _mm256_or_si256(_mm512_castsi512_si256(flags_u8x64), upper_u8x32);
    __m128i or128_u8x16 = _mm_or_si128(_mm256_castsi256_si128(or256_u8x32), _mm256_extracti128_si256(or256_u8x32, 1));
    or128_u8x16 = _mm_or_si128(or128_u8x16, _mm_unpackhi_epi64(or128_u8x16, or128_u8x16));
    sz_u64_t or64 = (sz_u64_t)_mm_cvtsi128_si64(or128_u8x16);
    or64 |= or64 >> 32, or64 |= or64 >> 16, or64 |= or64 >> 8;
    return (sz_u8_t)or64;
}

/**
 *  @brief Folds a chunk containing only caseless multi-byte scripts mixed with ASCII.
 *
 *  Folds ASCII A-Z in place and copies everything else, trimming incomplete trailing sequences.
 *
 *  @return Bytes consumed and written, or zero if the chunk starts with an incomplete sequence.
 */
STRINGZILLA_INLINE sz_size_t sz_utf8_uncased_fold_caseless_chunk_icelake_( //
    __m512i source_u8x64, __mmask64 load_m64, sz_size_t chunk_size,        //
    __mmask64 is_two_byte_lead_m64, __mmask64 is_three_byte_lead_m64, __mmask64 malformed_lead_m64, sz_ptr_t target) {

    __m512i const a_upper_u8x64 = _mm512_set1_epi8('A');
    __m512i const subtract26_u8x64 = _mm512_set1_epi8(26);
    __m512i const ascii_case_offset_u8x64 = _mm512_set1_epi8(0x20);

    // Don't split a trailing 2-byte or 3-byte sequence across chunks; a malformed lead is foreign and
    // truncates here so the strict serial fallback copies it one byte at a time, matching the reference.
    __mmask64 incomplete_m64 = (is_two_byte_lead_m64 & ~sz_u64_mask_until_(chunk_size > 1 ? chunk_size - 1 : 0)) |
                               (is_three_byte_lead_m64 & ~sz_u64_mask_until_(chunk_size > 2 ? chunk_size - 2 : 0)) |
                               malformed_lead_m64;
    incomplete_m64 &= load_m64;
    sz_size_t copy_length = incomplete_m64 ? (sz_size_t)_tzcnt_u64(incomplete_m64) : chunk_size;
    if (copy_length == 0) return 0;

    __mmask64 prefix_m64 = sz_u64_mask_until_(copy_length);
    _mm512_mask_storeu_epi8(target, prefix_m64, sz_fold_ascii_in_prefix_icelake_(source_u8x64, prefix_m64));
    return copy_length;
}

/**
 *  @brief Folds a chunk of Latin text in place: ASCII, Latin-1 Supplement (C2-C3), Latin
 *      Extended-A/B (C4-C6), and Latin Extended Additional (E1 B8-BB) - the working set of German,
 *      Czech, Vietnamese, and most other Latin-script languages.
 *
 *  Latin Extended folding is parity-based: uppercase codepoints are even and fold to the next odd
 *  codepoint. The codepoint's low bit lives in the last byte of its UTF-8 sequence, so the fold is
 *  an in-place masked +1. Per-codepoint deltas come from @c VPERMB tables indexed by the
 *  continuation byte's low 6 bits; table entries flag the irregular codepoints that expand, shrink,
 *  or fold across blocks, and each truncates the chunk and routes one rune to the serial fallback.
 *
 *  @return Bytes consumed and written, or zero if the first character needs the serial path.
 */
STRINGZILLA_INLINE sz_size_t sz_utf8_uncased_fold_latin_chunk_icelake_( //
    __m512i source_u8x64, __mmask64 load_m64, sz_size_t chunk_size,     //
    __mmask64 is_continuation_m64, __mmask64 is_three_byte_lead_m64, __mmask64 malformed_lead_m64, sz_ptr_t target) {

    __m512i const a_upper_u8x64 = _mm512_set1_epi8('A');
    __m512i const subtract26_u8x64 = _mm512_set1_epi8(26);
    __m512i const ascii_case_offset_u8x64 = _mm512_set1_epi8(0x20);

    // Per-codepoint deltas for 2-byte Latin Extended sequences, indexed by the continuation
    // byte's low 6 bits: 0x00 = identity, 0x01 = fold by +1, 0x80 = irregular (serial).
    // Generated from Unicode full case folding; verified against the serial reference in tests.
    __m512i const c4_deltas_lut_u8x64 = _mm512_set_epi8( // Latin Ext-A U+0100-013F: 'Ā'-'Ŀ'
        // 'Ŀ' (U+013F, C4 BF) folds to 'ŀ' (U+0140, C5 80) - the +1 crosses into the next lead
        // byte, so it cannot fold in place and is flagged irregular alongside 'İ'.
        (char)0x80, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, (char)0x80, // 0x3F..0x30
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,                   // 0x2F..0x20: even-parity pairs
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,                   // 0x1F..0x10
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1                    // 0x0F..0x00
    );
    __m512i const c5_deltas_lut_u8x64 = _mm512_set_epi8(                  // Latin Ext-A U+0140-017F: 'ŀ'-'ſ'
        (char)0x80, 0, 1, 0, 1, 0, 1, (char)0x80, 0, 1, 0, 1, 0, 1, 0, 1, // 0x3F..0x30: 'ſ' and 'Ÿ' irregular
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,                   // 0x2F..0x20
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,                   // 0x1F..0x10
        0, 1, 0, 1, 0, 1, (char)0x80, 0, 1, 0, 1, 0, 1, 0, 1, 0           // 0x0F..0x00: 'ŉ' irregular, odd head
    );
    __m512i const c6_deltas_lut_u8x64 = _mm512_set_epi8( // Latin Ext-B U+0180-01BF: 'ƀ'-'ƿ'
        0, 0, 0, 1, 0, 0, 0, 1, (char)0x80, 0, 1, 0, 1, (char)0x80, (char)0x80, 0, 1, (char)0x80, 0, 1, 0, 0,
        (char)0x80, 0, 1, (char)0x80, 0, 1, 0, 1, 0, 1, (char)0x80, 0, (char)0x80, (char)0x80, 0, 0, 0, 1, (char)0x80,
        (char)0x80, 0, (char)0x80, (char)0x80, 0, 1, (char)0x80, (char)0x80, (char)0x80, 0, 0, 1, (char)0x80,
        (char)0x80, 0, 1, (char)0x80, 0, 1, 0, 1, (char)0x80, 0);

    // Lead byte detection: C2/C3 Latin-1, C4-C6 Latin Extended, E1 Latin Extended Additional
    __mmask64 is_c2_m64 = _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0xC2));
    __mmask64 is_c3_m64 = _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0xC3));
    __mmask64 is_c4_m64 = _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0xC4));
    __mmask64 is_c5_m64 = _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0xC5));
    __mmask64 is_c6_m64 = _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0xC6));
    __mmask64 is_e1_m64 = _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0xE1));

    // E1 sequences qualify only when the second byte is B8-BB (Latin Extended Additional);
    // other E1 sub-families (Georgian, Greek Extended) route to the generic paths.
    __mmask64 e1_second_positions_m64 = (is_e1_m64 << 1) & load_m64;
    __mmask64 is_b8_bb_second_m64 = e1_second_positions_m64 &
                                    _mm512_cmplt_epu8_mask(_mm512_sub_epi8(source_u8x64, _mm512_set1_epi8((char)0xB8)),
                                                           _mm512_set1_epi8(0x04));
    __mmask64 foreign_e1_second_m64 = e1_second_positions_m64 & ~is_b8_bb_second_m64;

    // Latin Extended Additional irregulars: E1 BA 96-9E expand or shrink when folded
    __mmask64 e1_ba_third_positions_m64 =
        ((is_b8_bb_second_m64 & _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0xBA))) << 1) & load_m64;
    __mmask64 irregular_m64 = e1_ba_third_positions_m64 &
                              _mm512_cmplt_epu8_mask(_mm512_sub_epi8(source_u8x64, _mm512_set1_epi8((char)0x96)),
                                                     _mm512_set1_epi8(0x09));

    // Latin Extended 2-byte deltas and their irregular flags
    __mmask64 after_c4_m64 = (is_c4_m64 << 1) & is_continuation_m64;
    __mmask64 after_c5_m64 = (is_c5_m64 << 1) & is_continuation_m64;
    __mmask64 after_c6_m64 = (is_c6_m64 << 1) & is_continuation_m64;
    __m512i c4_deltas_u8x64 = _mm512_maskz_permutexvar_epi8(after_c4_m64, source_u8x64, c4_deltas_lut_u8x64);
    __m512i c5_deltas_u8x64 = _mm512_maskz_permutexvar_epi8(after_c5_m64, source_u8x64, c5_deltas_lut_u8x64);
    __m512i c6_deltas_u8x64 = _mm512_maskz_permutexvar_epi8(after_c6_m64, source_u8x64, c6_deltas_lut_u8x64);
    __m512i extended_deltas_u8x64 = _mm512_ternarylogic_epi64(c4_deltas_u8x64, c5_deltas_u8x64, c6_deltas_u8x64,
                                                              0xFE); // A | B | C
    irregular_m64 |= _mm512_test_epi8_mask(extended_deltas_u8x64, _mm512_set1_epi8((char)0x80));

    // Truncate at the first irregular codepoint, foreign E1 sub-family, or malformed lead - the
    // byte before a flagged continuation is the lead, so step back to the start of that sequence. A
    // malformed lead is itself a lead, so the walk-back stays put and the strict serial fallback
    // copies one byte.
    __mmask64 stop_m64 = (irregular_m64 | foreign_e1_second_m64 | malformed_lead_m64) & load_m64;
    sz_size_t fold_length = chunk_size;
    if (stop_m64) {
        sz_size_t first_flagged_position = (sz_size_t)_tzcnt_u64(stop_m64);
        // Find the lead by walking back over continuations (at most 2 steps for E1 thirds)
        while (first_flagged_position && ((is_continuation_m64 >> first_flagged_position) & 1))
            --first_flagged_position;
        fold_length = first_flagged_position;
    }

    // Don't split a trailing 2-byte or 3-byte sequence across chunks
    __mmask64 is_two_byte_lead_m64 = is_c2_m64 | is_c3_m64 | is_c4_m64 | is_c5_m64 | is_c6_m64;
    __mmask64 incomplete_m64 = (is_two_byte_lead_m64 & ~sz_u64_mask_until_(fold_length > 1 ? fold_length - 1 : 0)) |
                               (is_three_byte_lead_m64 & ~sz_u64_mask_until_(fold_length > 2 ? fold_length - 2 : 0));
    incomplete_m64 &= sz_u64_mask_until_(fold_length);
    if (incomplete_m64) fold_length = (sz_size_t)_tzcnt_u64(incomplete_m64);
    if (fold_length == 0) return 0;
    __mmask64 prefix_m64 = sz_u64_mask_until_(fold_length);

    // 1. ASCII A-Z
    __m512i folded_u8x64 = sz_fold_ascii_in_prefix_icelake_(source_u8x64, prefix_m64);

    // 2. Latin-1 Supplement: 'À'-'Þ' (C3 80-9E, excluding '×' at 0x97) get +0x20
    __mmask64 after_c3_m64 = (is_c3_m64 << 1) & prefix_m64;
    __mmask64 is_latin1_upper_m64 = _mm512_mask_cmplt_epu8_mask(
        after_c3_m64, _mm512_sub_epi8(source_u8x64, _mm512_set1_epi8((char)0x80)), _mm512_set1_epi8(0x1F));
    is_latin1_upper_m64 &= ~_mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0x97));
    folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, is_latin1_upper_m64, folded_u8x64, ascii_case_offset_u8x64);

    // 3. 'ß' (U+00DF, C3 9F) → "ss" (U+0073 U+0073, 73 73): replace both bytes in place
    __mmask64 is_eszett_second_m64 = after_c3_m64 & _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0x9F));
    folded_u8x64 = _mm512_mask_set1_epi8(folded_u8x64, is_eszett_second_m64 | (is_eszett_second_m64 >> 1), 's');

    // 4. 'µ' (U+00B5, C2 B5) → 'μ' (U+03BC, CE BC): both bytes replaced in place
    __mmask64 is_micro_second_m64 = ((is_c2_m64 << 1) & prefix_m64) &
                                    _mm512_cmpeq_epi8_mask(source_u8x64, _mm512_set1_epi8((char)0xB5));
    folded_u8x64 = _mm512_mask_mov_epi8(folded_u8x64, is_micro_second_m64 >> 1, _mm512_set1_epi8((char)0xCE));
    folded_u8x64 = _mm512_mask_mov_epi8(folded_u8x64, is_micro_second_m64, _mm512_set1_epi8((char)0xBC));

    // 5. Latin Extended-A/B: masked +1 on the continuation byte (deltas are 0x00 or 0x01 here)
    __mmask64 extended_positions_m64 = (after_c4_m64 | after_c5_m64 | after_c6_m64) & prefix_m64;
    folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, extended_positions_m64, folded_u8x64, extended_deltas_u8x64);

    // 6. Latin Extended Additional: +1 on even third bytes of E1 B8-BB sequences
    __mmask64 e1_third_positions_m64 = (is_b8_bb_second_m64 << 1) & prefix_m64;
    __mmask64 is_even_codepoint_m64 = ~_mm512_test_epi8_mask(source_u8x64, _mm512_set1_epi8(0x01));
    folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, e1_third_positions_m64 & is_even_codepoint_m64, folded_u8x64,
                                        _mm512_set1_epi8(0x01));

    _mm512_mask_storeu_epi8(target, prefix_m64, folded_u8x64);
    return fold_length;
}

STRINGZILLA_OUTLINED sz_size_t sz_utf8_uncased_fold_icelake_(sz_cptr_t source, sz_size_t source_length,
                                                             sz_ptr_t target) {
    // This algorithm exploits the idea, that most text in a single ZMM register is either:
    //
    // 1. All ASCII single-byte codepoints
    //    Fast-path: detect A-Z (0x41-0x5A) and add 0x20 to convert to lowercase.
    //
    // 2. Mixture of 2-byte codepoints in one language (continuous range) and 1-byte ASCII codepoints
    //
    //    2.1. Latin-1 Supplement (C3 80-BF): À-ß and à-ÿ.
    //         Folding is trivial +32 to second byte for 80-9E (except × at 0x97).
    //         Special case: 'ß' (U+00DF, C3 9F) → "ss" (U+0073 U+0073, 73 73) - handled via mask blend.
    //
    //    2.2. Basic Cyrillic (D0/D1): Ѐ-џ and А-я (U+0400-U+045F).
    //         Folding maps uppercase → lowercase:
    //         - D0 80-8F (Ѐ-Џ) → D1 90-9F (ѐ-џ): +0x10, D0→D1
    //         - D0 90-9F (А-П) → D0 B0-BF (а-п): +0x20
    //         - D0 A0-AF (Р-Я) → D1 80-8F (р-я): −0x20, D0→D1
    //         Excludes Extended-A (D1 A0+) which uses parity (+1) folding.
    //
    //    2.3. Greek (CE/CF): Basic Greek letters Α-Ω and α-ω.
    //         Uppercase is in CE, but lowercase spans both CE and CF:
    //         - CE 91-9F (Α-Ο) → CE B1-BF (α-ο) (+0x20)
    //         - CE A0-AB (Π-Ϋ, skipping A2) → CF 80-8B (π-ϋ) (CE→CF and −0x20)
    //         - CF 82 ('ς' U+03C2) → CF 83 ('σ' U+03C3) (+1)
    //         Excludes archaic letters, tonos/diacritics, and symbol variants needing special handling.
    //
    // 3. Groups of 3-byte codepoints - split into caseless and case-aware paths
    //
    //    3.1. Caseless 3-byte content: CJK (E4-E9), Hangul (EA with safe seconds),
    //         most punctuation (E2 80-83), Thai, Hindi, etc.
    //         Fast-path: copy directly without transformation.
    //
    //    3.2. Georgian uppercase (E1 82 A0-BF, E1 83 80-85/87/8D) → lowercase (E2 B4 80-AF).
    //         Full 3-byte transformation: lead E1→E2, second byte→B4,
    //         third byte ±0x20 depending on original second byte (82 vs 83).
    //
    //    3.3. Fullwidth Latin:
    //         - Ａ-Ｚ: 'Ａ' (U+FF21, EF BC A1) → 'ａ' (U+FF41, EF BD 81) (third byte +0x20, second byte BC→BD)
    //
    // 4. Groups of 4-byte codepoints (emoji, historic scripts)
    //    Generally caseless, but Deseret/Warang Citi have folding rules.
    //    Falls back to serial code for rare case-aware sequences.
    //
    // Within these assumptions, this kernel vectorizes case folding for simple cases, when
    // a sequence of bytes in a certain range can be folded by a single constant addition/subtraction.
    // For more complex cases it periodically switches to serial code.
    //
    // UTF-8 encoding quick reference:
    //
    //   Bytes | Range          | Lead Byte | Pattern
    //   1     | U+0000-007F    | 0xxxxxxx  | ASCII
    //   2     | U+0080-07FF    | 110xxxxx  | C2-DF lead + 1 continuation
    //   3     | U+0800-FFFF    | 1110xxxx  | E0-EF lead + 2 continuations
    //   4     | U+10000-10FFFF | 11110xxx  | F0-F4 lead + 3 continuations
    //
    // Continuation bytes are 10xxxxxx (0x80-0xBF). Lead-byte detection: (byte & 0xC0) == 0x80 marks a
    // continuation, (byte & 0xF0) == 0xE0 a 3-byte lead, and (byte & 0xF8) == 0xF0 a 4-byte lead.
    //
    sz_u512_vec_t source_vec;
    sz_ptr_t target_start = target;
    sz_cptr_t const source_start = source;
    sz_size_t const source_full_length = source_length;

    // Pre-compute constants used in multiple places
    __m512i const indices_u8x64 = _mm512_set_epi8(                      //
        63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, //
        47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, //
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, //
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    __m512i const a_upper_u8x64 = _mm512_set1_epi8('A');
    __m512i const subtract26_u8x64 = _mm512_set1_epi8(26);
    __m512i const ascii_case_offset_u8x64 = _mm512_set1_epi8(0x20); // Difference between 'A' and 'a'

    // UTF-8 lead byte detection constants:
    // Continuation bytes match: (byte & 0xC0) == 0x80  → pattern 10xxxxxx
    // 3-byte leads match:       (byte & 0xF0) == 0xE0  → pattern 1110xxxx
    // 4-byte leads match:       (byte & 0xF8) == 0xF0  → pattern 11110xxx
    __m512i const utf8_cont_test_u8x64 = _mm512_set1_epi8((char)0xC0);
    __m512i const utf8_cont_pattern_u8x64 = _mm512_set1_epi8((char)0x80);
    __m512i const utf8_3byte_test_u8x64 = _mm512_set1_epi8((char)0xF0);
    __m512i const utf8_3byte_pattern_u8x64 = _mm512_set1_epi8((char)0xE0);
    __m512i const utf8_4byte_test_u8x64 = _mm512_set1_epi8((char)0xF8);

    while (source_length) {
        // Prefetch ahead to hide memory latency on large datasets.
        // This helps when processing multi-GB files that don't fit in cache.
        _mm_prefetch(source + 1024, _MM_HINT_T1); // To L2: 16 cache lines ahead
        _mm_prefetch(source + 512, _MM_HINT_T0);  // To L1: 8 cache lines ahead
        _mm_prefetch(source + 576, _MM_HINT_T0);  // To L1: 9 cache lines ahead
        _mm_prefetch(source + 640, _MM_HINT_T0);  // To L1: 10 cache lines ahead

        sz_size_t chunk_size = sz_min_of_two(source_length, 64);
        __mmask64 load_m64 = sz_u64_mask_until_(chunk_size);
        source_vec.zmm = _mm512_maskz_loadu_epi8(load_m64, source);
        __mmask64 is_non_ascii_m64 = _mm512_movepi8_mask(source_vec.zmm);

        // Fast path: Check for pure ASCII first, before computing any masks.
        // This is the most common case for English and many other Latin-script texts.
        // Avoids computing 6+ masks that would be wasted on pure ASCII chunks.
        if (is_non_ascii_m64 == 0) {
            _mm512_mask_storeu_epi8(target, load_m64, sz_fold_ascii_in_prefix_icelake_(source_vec.zmm, load_m64));
            target += chunk_size, source += chunk_size, source_length -= chunk_size;
            continue;
        }

        // Compute lead byte masks only for non-ASCII chunks.
        //
        // Optimization: Use VPTERNLOGD (imm8=0x80 = A & B) instead of VPAND.
        // - VPAND executes on p0/p5 only (2 ports)
        // - VPTERNLOGD executes on p0/p1/p5 (3 ports)
        // - VPCMPEQ-to-mask is p5-only (bottleneck)
        // By moving AND operations to VPTERNLOGD, we reduce p5 contention, allowing
        // the subsequent CMPEQ operations to execute with less stalling.
        //
        // Original pattern:
        //   _mm512_cmpeq_epi8_mask(_mm512_and_si512(src, mask), pattern)
        // Optimized pattern:
        //   _mm512_cmpeq_epi8_mask(_mm512_ternarylogic_epi64(src, mask, mask, 0x80), pattern)
        //
        __m512i masked_cont_u8x64 = _mm512_ternarylogic_epi64(source_vec.zmm, utf8_cont_test_u8x64,
                                                              utf8_cont_test_u8x64, 0x80);
        __m512i masked_3byte_u8x64 = _mm512_ternarylogic_epi64(source_vec.zmm, utf8_3byte_test_u8x64,
                                                               utf8_3byte_test_u8x64, 0x80);
        __m512i masked_4byte_u8x64 = _mm512_ternarylogic_epi64(source_vec.zmm, utf8_4byte_test_u8x64,
                                                               utf8_4byte_test_u8x64, 0x80);
        __mmask64 is_cont_m64 = _mm512_cmpeq_epi8_mask(masked_cont_u8x64, utf8_cont_pattern_u8x64);
        __mmask64 is_three_byte_lead_m64 = _mm512_cmpeq_epi8_mask(masked_3byte_u8x64, utf8_3byte_pattern_u8x64);
        __mmask64 is_four_byte_lead_m64 = _mm512_cmpeq_epi8_mask(masked_4byte_u8x64, utf8_3byte_test_u8x64);

        // Classify lead bytes once: a single VPERMB maps every lead (0xC0-0xFF, via its low
        // 6 bits) onto a folding-family flag, and an OR-reduction summarizes which families
        // occur in this chunk. The dispatch below routes uniform chunks straight to their
        // handler instead of probing per-script fast paths sequentially - mixed Latin text
        // (e.g. Vietnamese with its 2-byte and 3-byte diacritics) otherwise fails every
        // purity precondition and degrades to one short prefix per full cascade pass.
        __mmask64 is_lead_m64 = is_non_ascii_m64 & ~is_cont_m64 & load_m64;

        // Branchless well-formedness gate, mirroring `sz_rune_decode`: a lead is well-formed iff
        // its required continuations follow and it is not overlong/surrogate/out-of-range. Shifting
        // `is_cont_m64` down by 1/2/3 tests "the next 1/2/3 bytes are continuations"; the
        // bad-special compares strip the overlong (E0 < A0, F0 < 90), surrogate (ED ≥ A0) and
        // out-of-range (F4 ≥ 90) leads, plus C0/C1 and F5..FF which never appear in
        // `is_two_byte_lead_classifier_m64`/the 4-byte mask below. For valid text every lead
        // already has its continuations, so `well_formed_lead_m64 == is_lead_m64` and the handlers
        // below are unchanged; only the malformed leads are excluded and routed to the strict
        // serial fallback path.
        __mmask64 is_two_byte_lead_classifier_m64 = is_lead_m64 & ~is_three_byte_lead_m64 & ~is_four_byte_lead_m64;
        __mmask64 next_is_cont_m64 = is_cont_m64 >> 1;
        __mmask64 next2_is_cont_m64 = is_cont_m64 >> 2;
        __mmask64 next3_is_cont_m64 = is_cont_m64 >> 3;
        // C0/C1 are overlong 2-byte leads: serial copies them one byte at a time, so exclude them here.
        __mmask64 is_c0c1_lead_m64 = _mm512_cmplt_epu8_mask(
            _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xC0)), _mm512_set1_epi8(2));
        // Second-byte value tests, aligned to the lead by shifting the byte-position masks down by one.
        __mmask64 second_lt_a0_at_lead_m64 = _mm512_cmplt_epu8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xA0)) >> 1;
        __mmask64 second_lt_90_at_lead_m64 = _mm512_cmplt_epu8_mask(source_vec.zmm, _mm512_set1_epi8((char)0x90)) >> 1;
        __mmask64 is_e0_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xE0));
        __mmask64 is_ed_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xED));
        __mmask64 is_f0_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xF0));
        __mmask64 is_f4_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xF4));
        __mmask64 bad_special_lead_m64 = (is_e0_lead_m64 & second_lt_a0_at_lead_m64) |
                                         (is_ed_lead_m64 & ~second_lt_a0_at_lead_m64) |
                                         (is_f0_lead_m64 & second_lt_90_at_lead_m64) |
                                         (is_f4_lead_m64 & ~second_lt_90_at_lead_m64);
        __mmask64 well_formed_two_byte_m64 = is_two_byte_lead_classifier_m64 & ~is_c0c1_lead_m64 & next_is_cont_m64;
        __mmask64 well_formed_three_byte_m64 = is_three_byte_lead_m64 & next_is_cont_m64 & next2_is_cont_m64;
        __mmask64 well_formed_four_byte_m64 = is_four_byte_lead_m64 & next_is_cont_m64 & next2_is_cont_m64 &
                                              next3_is_cont_m64;
        __mmask64 well_formed_lead_m64 =
            (well_formed_two_byte_m64 | well_formed_three_byte_m64 | well_formed_four_byte_m64) & ~bad_special_lead_m64;
        // Malformed leads are foreign to every family: handlers stop at them and the strict per-rune fallback
        // copies one byte to resync, exactly as the serial reference does.
        __mmask64 malformed_lead_m64 = is_lead_m64 & ~well_formed_lead_m64;

        // `VPERMB` table of `sz_utf8_fold_lead_family_t` flags indexed by the low 6 bits of the lead byte:
        // leads 0xC0-0xFF map onto indices 0x00-0x3F injectively, and ASCII/continuation bytes are masked
        // out upfront. Same 64 values as `sz_utf8_fold_lead_families_lut_`, but `_mm512_set_epi8` lists
        // lanes 0x3F → 0x00, so the groups below read in descending index order.
        __m512i const lead_families_lut_u8x64 = _mm512_set_epi8(
            // Indices 0x3F..0x30 (leads F0-FF): supplementary planes and invalid leads
            (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
            (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
            // Indices 0x2F..0x20 (leads E0-EF): EF/EA/E2 guarded, E1 special, the rest caseless
            0x40, 0x01, 0x01, 0x01, 0x01, 0x40, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x40, 0x20, 0x01,
            // Indices 0x1F..0x10 (leads D0-DF): D7-DF caseless, D2-D6 complex, D0-D1 Cyrillic
            0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
            (char)0x80, 0x08, 0x08,
            // Indices 0x0F..0x00 (leads C0-CF): CE/CF Greek, C7-CD complex, C4-C6 Latin Ext, C2-C3 Latin
            0x10, 0x10, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, 0x04, 0x04,
            0x04, 0x02, 0x02, (char)0x80, (char)0x80);
        __m512i lead_families_u8x64 = _mm512_maskz_permutexvar_epi8(is_lead_m64, source_vec.zmm,
                                                                    lead_families_lut_u8x64);
        sz_u8_t lead_families = sz_utf8_fold_reduce_or_u8_icelake_(lead_families_u8x64);

        if (!(lead_families & ~sz_utf8_fold_lead_caseless_flag_k)) {
            __mmask64 is_two_byte_lead_m64 = is_lead_m64 & ~is_three_byte_lead_m64 & ~is_four_byte_lead_m64;
            sz_size_t handled = sz_utf8_uncased_fold_caseless_chunk_icelake_(
                source_vec.zmm, load_m64, chunk_size, is_two_byte_lead_m64, is_three_byte_lead_m64, malformed_lead_m64,
                target);
            if (handled) {
                target += handled, source += handled, source_length -= handled;
                continue;
            }
        }
        else if ((lead_families & (sz_utf8_fold_lead_latin_extended_flag_k | sz_utf8_fold_lead_e1_flag_k)) &&
                 !(lead_families & ~(sz_utf8_fold_lead_latin_flag_k | sz_utf8_fold_lead_latin_extended_flag_k |
                                     sz_utf8_fold_lead_e1_flag_k))) {
            sz_size_t handled = sz_utf8_uncased_fold_latin_chunk_icelake_(
                source_vec.zmm, load_m64, chunk_size, is_cont_m64, is_three_byte_lead_m64, malformed_lead_m64, target);
            if (handled) {
                target += handled, source += handled, source_length -= handled;
                continue;
            }
        }
        // Mixed or complex chunks continue through the per-script fast paths below

        // Early fast path: Pure 3-byte content (no ASCII, no 2-byte, no 4-byte)
        // This is common for CJK, Hindi (Devanagari), Thai, etc.
        // Check if all non-ASCII bytes are 3-byte leads or continuations
        {
            __mmask64 is_valid_pure_3byte_m64 = (is_three_byte_lead_m64 | is_cont_m64) & ~malformed_lead_m64;
            // Quick check: if all bits match, we have pure 3-byte content (a malformed 3-byte lead breaks the
            // equality and routes the chunk to the truncating cascade, where it stops one byte at a time).
            if ((is_valid_pure_3byte_m64 & load_m64) == (is_non_ascii_m64 & load_m64) && !is_four_byte_lead_m64) {
                // Check for problematic leads that have case folding:
                //   - E1: Georgian, Greek Extended, Latin Extended Additional
                //   - E2: Glagolitic (B0-B1), Coptic (B2-B3), Letterlike (84 = Kelvin/Angstrom)
                //   - EF: Fullwidth A-Z
                // E2 80-83 are safe (General Punctuation quotes); other E2 ranges have folding
                // EA is mostly safe (Hangul B0-BF) but some second bytes have folding:
                //   - 0x99-0x9F: Cyrillic Ext-B, Latin Ext-D (A640-A7FF)
                //   - 0xAD-0xAE: Cherokee Supplement (AB70-ABBF)
                // Optimization: Range compression for E1/E2 detection.
                // E1 (0xE1) and E2 (0xE2) are adjacent, so instead of 2 CMPEQ operations:
                //   is_e1_mask = CMPEQ(src, E1)  // p5-only
                //   is_e2_mask = CMPEQ(src, E2)  // p5-only
                // We use 1 range check + 1 CMPEQ:
                //   is_e1_e2_mask = (src - E1) < 2  // SUB (any port) + CMPLT (p5)
                //   is_e1_mask = CMPEQ(src, E1)     // p5 (still needed for final check)
                //   is_e2_mask = is_e1_e2_mask & ~is_e1_mask  // KANDN (k-unit, not p5)
                // Net effect: saves 1 p5 operation and enables early-out on combined mask.
                //
                // Original pattern:
                //   is_e1_mask = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xE1));
                //   is_e2_mask = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xE2));
                //
                __mmask64 is_e1_e2_m64 = _mm512_cmplt_epu8_mask(
                    _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xE1)), _mm512_set1_epi8(2));
                __mmask64 is_e1_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xE1));
                __mmask64 is_ef_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xEF));
                // For E2, only allow 80-83 (General Punctuation quotes) through - many other E2 ranges have folding
                // (84 Letterlike, 93 Enclosed Alphanumerics, B0-B3 Glagolitic/Coptic, etc.)
                __mmask64 is_e2_m64 = _kand_mask64(is_e1_e2_m64, _knot_mask64(is_e1_m64));
                __mmask64 e2_second_byte_positions_m64 = is_e2_m64 << 1;
                // E2 folding needed if second byte is not in 80-83 range
                __mmask64 is_e2_folding_m64 = e2_second_byte_positions_m64 &
                                              ~_mm512_cmplt_epu8_mask(
                                                  _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0x80)),
                                                  _mm512_set1_epi8(0x04)); // not 80-83
                // For EA, check if second byte is in problematic ranges
                __mmask64 is_ea_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xEA));
                __mmask64 ea_second_byte_positions_m64 = is_ea_m64 << 1;
                // EA 99-9F (second byte 0x99-0x9F) or EA AD-AE (second byte 0xAD-0xAE)
                __mmask64 is_ea_folding_m64 =
                    ea_second_byte_positions_m64 &
                    (_mm512_cmplt_epu8_mask(_mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0x99)),
                                            _mm512_set1_epi8(0x07)) | // 0x99-0x9F
                     _mm512_cmplt_epu8_mask(_mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xAD)),
                                            _mm512_set1_epi8(0x02))); // 0xAD-0xAE
                if (!(is_e1_m64 | is_e2_folding_m64 | is_ea_folding_m64 | is_ef_m64)) {
                    // Safe 3-byte content (E0, E3-E9, EB-EE) - no 3-byte case folding needed.
                    // But ASCII mixed in still needs folding! Use sz_fold_ascii_in_prefix_icelake_.
                    // Just need to avoid splitting a 3-byte sequence at the end.
                    sz_size_t copy_length = chunk_size;
                    // Check if last 1-2 bytes are an incomplete sequence
                    __mmask64 leads_in_chunk_m64 = is_three_byte_lead_m64 & load_m64;
                    if (leads_in_chunk_m64) {
                        int last_lead_pos = 63 - (int)_lzcnt_u64(leads_in_chunk_m64);
                        if (last_lead_pos + 3 > (int)copy_length) copy_length = last_lead_pos;
                    }
                    if (copy_length > 0) {
                        __mmask64 copy_m64 = sz_u64_mask_until_(copy_length);
                        _mm512_mask_storeu_epi8(target, copy_m64,
                                                sz_fold_ascii_in_prefix_icelake_(source_vec.zmm, copy_m64));
                        target += copy_length, source += copy_length, source_length -= copy_length;
                        continue;
                    }
                }
            }
        }

        // 2. Two-byte UTF-8 sequences (valid lead bytes C2-DF)
        //
        // 2.1. Latin-1 Supplement (C3 80 - C3 BF) mixed with ASCII
        __mmask64 is_latin1_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xC3));
        __mmask64 latin1_second_byte_positions_m64 = is_latin1_lead_m64 << 1;
        sz_size_t latin1_length = 0;
        if (lead_families & sz_utf8_fold_lead_latin_flag_k) {
            __mmask64 is_valid_latin1_mix_m64 =
                (~is_non_ascii_m64 | is_latin1_lead_m64 | latin1_second_byte_positions_m64) & ~malformed_lead_m64;
            latin1_length = sz_first_invalid_icelake_(is_valid_latin1_mix_m64, load_m64, chunk_size);
            latin1_length -= latin1_length && ((is_latin1_lead_m64 >> (latin1_length - 1)) & 1); // Don't split seq
        }

        if (latin1_length >= 2) {
            __mmask64 prefix_m64 = sz_u64_mask_until_(latin1_length);
            __mmask64 latin1_second_bytes_m64 = latin1_second_byte_positions_m64 & prefix_m64;

            // ASCII A-Z (0x41-0x5A) and Latin-1 À-Þ (second byte 0x80-0x9E, excluding × at 0x97)
            // both get +0x20 added.
            __mmask64 is_upper_ascii_m64 = sz_is_ascii_upper_icelake_(source_vec.zmm);
            __mmask64 is_latin1_upper_m64 = _mm512_mask_cmplt_epu8_mask(
                latin1_second_bytes_m64, _mm512_sub_epi8(source_vec.zmm, utf8_cont_pattern_u8x64),
                _mm512_set1_epi8(0x1F));
            is_latin1_upper_m64 ^= _mm512_mask_cmpeq_epi8_mask(is_latin1_upper_m64, source_vec.zmm,
                                                               _mm512_set1_epi8((char)0x97)); // Exclude ×
            __m512i folded_u8x64 = sz_fold_ascii_icelake_(source_vec.zmm, is_upper_ascii_m64 | is_latin1_upper_m64,
                                                          prefix_m64);

            // 'ß' (U+00DF, C3 9F) → "ss" (U+0073 U+0073, 73 73): replace both bytes with 's'
            __mmask64 is_eszett_m64 = _mm512_mask_cmpeq_epi8_mask(latin1_second_bytes_m64, source_vec.zmm,
                                                                  _mm512_set1_epi8((char)0x9F));
            folded_u8x64 = _mm512_mask_set1_epi8(folded_u8x64, is_eszett_m64 | (is_eszett_m64 >> 1), 's');

            _mm512_mask_storeu_epi8(target, prefix_m64, folded_u8x64);
            target += latin1_length, source += latin1_length, source_length -= latin1_length;
            continue;
        }

        // 2.2. Cyrillic fast path (D0/D1 lead bytes for basic Cyrillic 0x0400-0x045F)
        //
        // Cyrillic D0/D1 uppercase → lowercase transformations:
        // Input Range      | Codepoints            | Output              | Transform
        // D0 80-8F         | Ѐ-Џ (U+0400-040F)     | D1 90-9F (ѐ-џ)      | +0x10, D0→D1
        // D0 90-9F         | А-П (U+0410-041F)     | D0 B0-BF (а-п)      | +0x20
        // D0 A0-AF         | Р-Я (U+0420-042F)     | D1 80-8F (р-я)      | −0x20, D0→D1
        // D0 B0-BF         | а-п (lowercase)       | unchanged           | —
        // D1 80-9F         | р-џ (lowercase)       | unchanged           | —
        // D1 A0+           | Extended-A (U+0460+)  | → serial path       | +1 parity
        //
        // EXCLUDED from fast path: Cyrillic Extended-A (0x0460-04FF) which starts at D1 A0.
        // These use +1 folding for even codepoints and must go through the general 2-byte path.
        if (lead_families & sz_utf8_fold_lead_cyrillic_flag_k) {
            // Optimization: Range compression for D0/D1 Cyrillic detection.
            // D0 (0xD0) and D1 (0xD1) are adjacent, so instead of 2 CMPEQ + OR:
            //   is_d0_mask = CMPEQ(src, D0)  // p5-only
            //   is_d1_mask = CMPEQ(src, D1)  // p5-only
            //   is_cyrillic_lead_mask = is_d0_mask | is_d1_mask
            // We use 1 range check + 1 CMPEQ:
            //   is_cyrillic_lead_mask = (src - D0) < 2  // SUB (any port) + CMPLT (p5)
            //   is_d0_mask = CMPEQ(src, D0)             // p5 (still needed for is_after_d0_mask)
            //   is_d1_mask = is_cyrillic_lead_mask & ~is_d0_mask  // KANDN (k-unit, not p5)
            // Net effect: saves 1 p5 operation.
            //
            // Original pattern:
            //   is_d0_mask = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xD0));
            //   is_d1_mask = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xD1));
            //   is_cyrillic_lead_mask = is_d0_mask | is_d1_mask;
            //
            __mmask64 is_cyrillic_lead_m64 = _mm512_cmplt_epu8_mask(
                _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xD0)), _mm512_set1_epi8(2));
            __mmask64 is_d0_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xD0));
            __mmask64 is_d1_m64 = _kand_mask64(is_cyrillic_lead_m64, _knot_mask64(is_d0_m64));
            __mmask64 cyrillic_second_byte_positions_m64 = is_cyrillic_lead_m64 << 1;

            // Exclude Cyrillic Extended-A: D1 with second byte >= 0xA0 (U+0460+)
            // These have +1 folding rules, not the basic Cyrillic patterns
            __mmask64 is_d1_extended_m64 = (is_d1_m64 << 1) &
                                           _mm512_cmpge_epu8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xA0));

            // Check for pure basic Cyrillic + ASCII mix (no extended)
            __mmask64 is_valid_cyrillic_mix_m64 = ~is_non_ascii_m64 | is_cyrillic_lead_m64 |
                                                  cyrillic_second_byte_positions_m64;
            is_valid_cyrillic_mix_m64 &= ~is_d1_extended_m64 & ~malformed_lead_m64; // Stop at Cyrillic Extended
            sz_size_t cyrillic_length = sz_first_invalid_icelake_(is_valid_cyrillic_mix_m64, load_m64, chunk_size);
            cyrillic_length -= cyrillic_length && ((is_cyrillic_lead_m64 >> (cyrillic_length - 1)) & 1);

            if (cyrillic_length >= 2) {
                __mmask64 prefix_m64 = sz_u64_mask_until_(cyrillic_length);
                __mmask64 is_after_d0_m64 = (is_d0_m64 << 1) & prefix_m64;

                // Start with source, apply ASCII folding
                __m512i folded_u8x64 = sz_fold_ascii_in_prefix_icelake_(source_vec.zmm, prefix_m64);

                // D0 second bytes: apply Cyrillic uppercase folding
                // Range 0x80-0x8F (Ѐ-Џ): second byte += 0x10, lead becomes D1
                // Range 0x90-0x9F (А-П): second byte += 0x20, lead stays D0
                // Range 0xA0-0xAF (Р-Я): second byte -= 0x20, lead becomes D1
                __mmask64 is_d0_upper1_m64 = _mm512_mask_cmplt_epu8_mask(is_after_d0_m64, source_vec.zmm,
                                                                         _mm512_set1_epi8((char)0x90));
                __mmask64 is_d0_upper2_m64 = _mm512_mask_cmplt_epu8_mask(
                    is_after_d0_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0x90)),
                    _mm512_set1_epi8(0x10));
                __mmask64 is_d0_upper3_m64 = _mm512_mask_cmplt_epu8_mask(
                    is_after_d0_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xA0)),
                    _mm512_set1_epi8(0x10));

                // Apply transformations
                // Ѐ-Џ (0x80-0x8F): +0x10 to second byte
                folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, is_d0_upper1_m64, folded_u8x64,
                                                    _mm512_set1_epi8(0x10));
                // А-П (0x90-0x9F): +0x20 to second byte
                folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, is_d0_upper2_m64, folded_u8x64,
                                                    _mm512_set1_epi8(0x20));
                // Р-Я (0xA0-0xAF): -0x20 to second byte (wraps to 0x80-0x8F)
                folded_u8x64 = _mm512_mask_sub_epi8(folded_u8x64, is_d0_upper3_m64, folded_u8x64,
                                                    _mm512_set1_epi8(0x20));

                // Fix lead bytes: Ѐ-Џ and Р-Я need D0→D1
                __mmask64 needs_d1_m64 = ((is_d0_upper1_m64 | is_d0_upper3_m64) >> 1) & (is_d0_m64 & prefix_m64);
                folded_u8x64 = _mm512_mask_mov_epi8(folded_u8x64, needs_d1_m64, _mm512_set1_epi8((char)0xD1));

                _mm512_mask_storeu_epi8(target, prefix_m64, folded_u8x64);
                target += cyrillic_length, source += cyrillic_length, source_length -= cyrillic_length;
                continue;
            }
        }

        // 2.3. Greek fast path (CE/CF lead bytes for basic Greek 0x0370-0x03FF)
        //
        // Greek CE/CF uppercase → lowercase transformations:
        // Input Range      | Codepoints            | Output              | Transform
        // CE 91-9F         | Α-Ο (U+0391-039F)     | CE B1-BF (α-ο)      | +0x20
        // CE A0-A1         | Π-Ρ (U+03A0-03A1)     | CF 80-81 (π-ρ)      | −0x20, CE→CF
        // CE A3-AB         | Σ-Ϋ (U+03A3-03AB)     | CF 83-8B (σ-ϋ)      | −0x20, CE→CF
        // CE B1-BF         | α-ο (lowercase)       | unchanged           | —
        // CF 80-8B         | π-ϋ (lowercase)       | unchanged           | —
        // CF 82            | ς (U+03C2, final sigma) | CF 83 (σ U+03C3)   | +1
        //
        // EXCLUDED from fast path: Greek tonos/diacritics (CE 84-90) and extended symbols (CF 8C+).
        // These have irregular folding rules and must go through the general 2-byte path.
        if (lead_families & sz_utf8_fold_lead_greek_flag_k) {
            __mmask64 is_ce_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xCE));
            __mmask64 is_cf_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xCF));
            __mmask64 is_greek_lead_m64 = is_ce_m64 | is_cf_m64;
            __mmask64 greek_second_byte_positions_m64 = is_greek_lead_m64 << 1;

            // Exclude problematic Greek ranges that need serial handling:
            // - CE 84-90: tonos/diacritics with irregular folding (U+0384-0390)
            // - CE 8C, 8E-8F: Ό, Ύ, Ώ with non-standard offsets
            // - CE B0: ΰ (U+03B0) expands to 3 codepoints
            // - CF 8F+: 'Ϗ' (U+03CF) and extended symbols with irregular folding
            // Check second bytes after CE leads
            __mmask64 is_ce_problematic_m64 =
                (is_ce_m64 << 1) &
                (_mm512_cmplt_epu8_mask(source_vec.zmm, _mm512_set1_epi8((char)0x91)) | // < 0x91
                 _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xB0))); // == 0xB0 (ΰ expands)
            // Check second bytes after CF leads. 80-8E are basic lowercase incl. the tonos vowels
            // 'ό' 'ύ' 'ώ' (CF 8C-8E), which fold to themselves; only 'Ϗ' (CF 8F) and the symbols
            // beyond it have irregular folding. Final sigma (CF 82) is transformed below.
            __mmask64 is_cf_problematic_m64 = (is_cf_m64 << 1) &
                                              _mm512_cmpge_epu8_mask(source_vec.zmm, _mm512_set1_epi8((char)0x8F));

            // Check for pure basic Greek + ASCII mix (no problematic ranges)
            __mmask64 is_valid_greek_mix_m64 = ~is_non_ascii_m64 | is_greek_lead_m64 | greek_second_byte_positions_m64;
            is_valid_greek_mix_m64 &= ~(is_ce_problematic_m64 | is_cf_problematic_m64) & ~malformed_lead_m64;
            sz_size_t greek_length = sz_first_invalid_icelake_(is_valid_greek_mix_m64, load_m64, chunk_size);
            greek_length -= greek_length && ((is_greek_lead_m64 >> (greek_length - 1)) & 1);

            if (greek_length >= 2) {
                __mmask64 prefix_m64 = sz_u64_mask_until_(greek_length);
                __mmask64 is_after_ce_m64 = (is_ce_m64 << 1) & prefix_m64;
                __mmask64 is_after_cf_m64 = (is_cf_m64 << 1) & prefix_m64;

                // Start with source, apply ASCII folding
                __m512i folded_u8x64 = sz_fold_ascii_in_prefix_icelake_(source_vec.zmm, prefix_m64);

                // CE second bytes: Range 91-9F gets +0x20, Range A0-A1 and A3-AB gets -0x20 (lead changes)
                // Note: A2 is unassigned (U+03A2) and must be excluded!
                // 91-9F: (second - 0x91) < 0x0F
                __mmask64 is_ce_upper1_m64 = _mm512_mask_cmplt_epu8_mask(
                    is_after_ce_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0x91)),
                    _mm512_set1_epi8(0x0F));
                // A0-A1: Π-Ρ (2 chars)
                __mmask64 is_ce_upper2a_m64 = _mm512_mask_cmplt_epu8_mask(
                    is_after_ce_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xA0)),
                    _mm512_set1_epi8(0x02));
                // A3-AB: Σ-Ϋ (9 chars) - skip A2 which is unassigned
                __mmask64 is_ce_upper2b_m64 = _mm512_mask_cmplt_epu8_mask(
                    is_after_ce_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xA3)),
                    _mm512_set1_epi8(0x09));
                __mmask64 is_ce_upper2_m64 = is_ce_upper2a_m64 | is_ce_upper2b_m64;

                // Apply +0x20 for CE 91-9F
                folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, is_ce_upper1_m64, folded_u8x64,
                                                    _mm512_set1_epi8(0x20));
                // Apply -0x20 for CE A0-AB
                folded_u8x64 = _mm512_mask_sub_epi8(folded_u8x64, is_ce_upper2_m64, folded_u8x64,
                                                    _mm512_set1_epi8(0x20));

                // Fix lead bytes: CE A0-AB need CE→CF
                __mmask64 needs_cf_m64 = (is_ce_upper2_m64 >> 1) & (is_ce_m64 & prefix_m64);
                folded_u8x64 = _mm512_mask_mov_epi8(folded_u8x64, needs_cf_m64, _mm512_set1_epi8((char)0xCF));

                // Handle final sigma: 'ς' (U+03C2, CF 82) → 'σ' (U+03C3, CF 83)
                __mmask64 is_final_sigma_m64 = is_after_cf_m64 &
                                               _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0x82));
                folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, is_final_sigma_m64, folded_u8x64,
                                                    _mm512_set1_epi8(1));

                _mm512_mask_storeu_epi8(target, prefix_m64, folded_u8x64);
                target += greek_length, source += greek_length, source_length -= greek_length;
                continue;
            }
        }

        // 2.4. Fast path for 2-byte scripts without case folding (Hebrew, Arabic, Syriac, etc.)
        //
        // Lead bytes D7-DF cover Hebrew (D7), Arabic (D8-DB), Syriac (DC-DD), Thaana/NKo (DE-DF).
        // None of these scripts have case distinctions, so we can just copy them unchanged.
        // Note: D5/D6 cover Armenian which HAS case folding (including U+0587 which expands).
        __mmask64 is_caseless_2byte_m64 = 0;
        if (lead_families & sz_utf8_fold_lead_caseless_flag_k)
            is_caseless_2byte_m64 = _mm512_cmpge_epu8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xD7)) &
                                    _mm512_cmple_epu8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xDF));
        if (is_caseless_2byte_m64) {
            __mmask64 is_caseless_second_m64 = is_caseless_2byte_m64 << 1;
            __mmask64 is_valid_caseless_m64 = (~is_non_ascii_m64 | is_caseless_2byte_m64 | is_caseless_second_m64) &
                                              ~malformed_lead_m64;
            sz_size_t caseless_length = sz_first_invalid_icelake_(is_valid_caseless_m64, load_m64, chunk_size);
            caseless_length -= caseless_length && ((is_caseless_2byte_m64 >> (caseless_length - 1)) & 1);

            if (caseless_length >= 2) {
                __mmask64 prefix_m64 = sz_u64_mask_until_(caseless_length);
                // Fold only ASCII A-Z, copy 2-byte unchanged
                _mm512_mask_storeu_epi8(target, prefix_m64,
                                        sz_fold_ascii_in_prefix_icelake_(source_vec.zmm, prefix_m64));
                target += caseless_length, source += caseless_length, source_length -= caseless_length;
                continue;
            }
        }

        // 2.5. Other 2-byte scripts (Latin Extended, Greek, Cyrillic, Armenian)
        //
        // Unlike Latin-1 where folding is a simple +0x20 to the second byte in-place, these scripts
        // require unpacking to 32-bit codepoints because:
        //   - Different scripts have different folding offsets (+0x20 for Cyrillic/Greek, +0x30 for Armenian, +0x50 for
        //   Cyrillic Ѐ-Џ)
        //   - Latin Extended-A uses parity-based rules (even codepoints → +1, odd → +1 in different ranges)
        //   - Some codepoints expand (İ→iı, ŉ→ʼn) requiring serial handling
        //
        // Strategy: Compress character start positions, gather lead/continuation bytes, expand to 32-bit,
        // decode UTF-8 to codepoints, apply vectorized folding rules, re-encode to UTF-8, scatter back
        // using expand instructions. Processes up to 16 characters per iteration.
        //
        // Detect any 2-byte lead (110xxxxx = 0xC0-0xDF) except C3 (Latin-1, already handled above)
        __mmask64 is_two_byte_lead_m64 = _mm512_cmpeq_epi8_mask(
            _mm512_and_si512(source_vec.zmm, _mm512_set1_epi8((char)0xE0)), _mm512_set1_epi8((char)0xC0));
        is_two_byte_lead_m64 &= ~is_latin1_lead_m64; // Exclude C3
        __mmask64 two_byte_second_positions_m64 = is_two_byte_lead_m64 << 1;

        // Accept all well-formed 2-byte sequences, detecting singletons after decoding. A malformed
        // lead truncates the run, so the strict serial fallback copies it one byte at a time.
        __mmask64 is_valid_two_byte_mix_m64 =
            (~is_non_ascii_m64 | is_two_byte_lead_m64 | two_byte_second_positions_m64) & ~malformed_lead_m64;
        sz_size_t two_byte_length = sz_first_invalid_icelake_(is_valid_two_byte_mix_m64, load_m64, chunk_size);
        two_byte_length -= two_byte_length && ((is_two_byte_lead_m64 >> (two_byte_length - 1)) & 1);

        if (two_byte_length >= 2) {
            __mmask64 prefix_m64 = sz_u64_mask_until_(two_byte_length);
            __mmask64 is_char_start_m64 = (~is_non_ascii_m64 | is_two_byte_lead_m64) & prefix_m64;
            sz_size_t character_count = (sz_size_t)_mm_popcnt_u64(is_char_start_m64);

            // Compress character start positions, gather first/second bytes
            sz_u512_vec_t char_indices_vec;
            char_indices_vec.zmm = _mm512_maskz_compress_epi8(is_char_start_m64, indices_u8x64);

            // We can only process 16 chars at a time (one ZMM register of 32-bit values)
            // If we have more, truncate the prefix to only include those 16 chars
            if (character_count > 16) {
                sz_u8_t last_char_index = char_indices_vec.u8s[15]; // 16th char's byte position
                two_byte_length = last_char_index + ((is_two_byte_lead_m64 >> last_char_index) & 1 ? 2 : 1);
                prefix_m64 = sz_u64_mask_until_(two_byte_length);
                is_char_start_m64 &= prefix_m64;
                character_count = 16;
            }

            sz_u512_vec_t first_bytes_vec, second_bytes_vec;
            first_bytes_vec.zmm = _mm512_permutexvar_epi8(char_indices_vec.zmm, source_vec.zmm);
            second_bytes_vec.zmm = _mm512_permutexvar_epi8(_mm512_add_epi8(char_indices_vec.zmm, _mm512_set1_epi8(1)),
                                                           source_vec.zmm);

            // Expand to 32-bit for arithmetic
            __m512i first_wide_u32x16 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(first_bytes_vec.zmm));
            __m512i second_wide_u32x16 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(second_bytes_vec.zmm));
            __mmask16 is_two_byte_char_m16 = (__mmask16)_pext_u64(is_two_byte_lead_m64 & prefix_m64, is_char_start_m64);

            // Decode: ASCII as-is, 2-byte as ((first & 0x1F) << 6) | (second & 0x3F)
            __m512i decoded_u32x16 = _mm512_or_si512(
                _mm512_slli_epi32(_mm512_and_si512(first_wide_u32x16, _mm512_set1_epi32(0x1F)), 6),
                _mm512_and_si512(second_wide_u32x16, _mm512_set1_epi32(0x3F)));
            __m512i codepoints_u32x16 = _mm512_mask_blend_epi32(is_two_byte_char_m16, first_wide_u32x16,
                                                                decoded_u32x16);

            // Detect codepoints that need serial handling - only ranges with case folding that
            // our vectorized rules don't handle correctly. Ranges without case folding (Arabic,
            // Hebrew, etc.) can pass through unchanged since no folding rules will match.
            __mmask16 needs_serial_m16 =
                // Specific singletons/expanders in Latin Extended-A:
                _mm512_cmpeq_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(0x0130)) | // İ (expands)
                _mm512_cmpeq_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(0x0149)) | // ŉ (expands)
                _mm512_cmpeq_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(0x0178)) | // Ÿ → ÿ (0x00FF)
                _mm512_cmpeq_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(0x017F)) | // ſ → s (ASCII)
                // Latin Extended-B: 0x0180-0x024F (irregular case folding patterns)
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0180)),
                                        _mm512_set1_epi32(0x00D0)) | // 0x0180-0x024F
                // Greek singletons with non-standard folding: 0x0345-0x0390
                // (Basic Greek Α-Ω 0x0391-0x03A9 and α-ω 0x03B1-0x03C9 are handled by vectorized +0x20 rules)
                // (Final sigma ς 0x03C2 → σ is also vectorized)
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0345)),
                                        _mm512_set1_epi32(0x4C)) | // 0x0345-0x0390
                // Greek ΰ (0x03B0) expands to 3 codepoints
                _mm512_cmpeq_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(0x03B0)) |
                // Greek symbols with non-standard folding: 0x03CF-0x03FF
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x03CF)),
                                        _mm512_set1_epi32(0x31)) | // 0x03CF-0x03FF
                // Cyrillic Extended: 0x0460-0x052F (has case folding, not covered)
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0460)),
                                        _mm512_set1_epi32(0x00D0)) | // 0x0460-0x052F
                // Armenian ligature that expands: U+0587 (և → եւ, ech + yiwn)
                _mm512_cmpeq_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(0x0587));

            // Only consider characters we're actually processing
            needs_serial_m16 &= (__mmask16)((1u << character_count) - 1);

            // Handle serial-needed characters by processing them one at a time (assumes valid UTF-8)
            if (needs_serial_m16) {
                sz_size_t first_special_index = (sz_size_t)_tzcnt_u64((sz_u64_t)needs_serial_m16);
                if (first_special_index == 0) {
                    // First character needs serial - fold it if well-formed, else copy one byte to resync
                    sz_rune_t rune;
                    sz_rune_length_t const rune_length = sz_rune_decode(source, source + source_length, &rune);
                    if (rune_length == sz_rune_invalid_k) {
                        *target++ = *source++;
                        source_length -= 1;
                        continue;
                    }
                    sz_rune_t folded_runes[3]; // Unicode case folding produces at most 3 runes
                    sz_size_t folded_count = sz_unicode_fold_codepoint_(rune, folded_runes);
                    for (sz_size_t rune_index = 0; rune_index != folded_count; ++rune_index)
                        target += sz_rune_encode(folded_runes[rune_index], (sz_u8_t *)target);
                    source += rune_length;
                    source_length -= rune_length;
                    continue;
                }
                // Truncate to only process characters before the special one
                character_count = first_special_index;
                // Recalculate byte length from character positions
                sz_u8_t last_char_index = char_indices_vec.u8s[character_count - 1];
                two_byte_length = last_char_index + ((is_two_byte_lead_m64 >> last_char_index) & 1 ? 2 : 1);
                prefix_m64 = sz_u64_mask_until_(two_byte_length);
                is_char_start_m64 &= prefix_m64;
                is_two_byte_char_m16 = (__mmask16)_pext_u64(is_two_byte_lead_m64 & prefix_m64, is_char_start_m64);
            }

            // Apply folding rules - all use range check: (cp - base) < size
            __m512i folded_u32x16 = codepoints_u32x16;

            // ASCII A-Z: 0x0041-0x005A → +0x20
            folded_u32x16 = _mm512_mask_add_epi32(
                folded_u32x16,
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0041)),
                                        _mm512_set1_epi32(26)),
                folded_u32x16, _mm512_set1_epi32(0x20));
            // Cyrillic А-Я: 0x0410-0x042F → +0x20
            folded_u32x16 = _mm512_mask_add_epi32(
                folded_u32x16,
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0410)),
                                        _mm512_set1_epi32(0x20)),
                folded_u32x16, _mm512_set1_epi32(0x20));
            // Cyrillic Ѐ-Џ: 0x0400-0x040F → +0x50
            folded_u32x16 = _mm512_mask_add_epi32(
                folded_u32x16,
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0400)),
                                        _mm512_set1_epi32(0x10)),
                folded_u32x16, _mm512_set1_epi32(0x50));
            // Greek Α-Ρ: 0x0391-0x03A1 → +0x20
            folded_u32x16 = _mm512_mask_add_epi32(
                folded_u32x16,
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0391)),
                                        _mm512_set1_epi32(0x11)),
                folded_u32x16, _mm512_set1_epi32(0x20));
            // Greek Σ-Ϋ: 0x03A3-0x03AB → +0x20
            folded_u32x16 = _mm512_mask_add_epi32(
                folded_u32x16,
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x03A3)),
                                        _mm512_set1_epi32(0x09)),
                folded_u32x16, _mm512_set1_epi32(0x20));
            // Armenian Ա-Ֆ: 0x0531-0x0556 → +0x30
            folded_u32x16 = _mm512_mask_add_epi32(
                folded_u32x16,
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0531)),
                                        _mm512_set1_epi32(0x26)),
                folded_u32x16, _mm512_set1_epi32(0x30));
            // Latin Extended-A/B: complex alternating pattern with varying parity
            // Use _mm512_test_epi32_mask for cleaner parity check: returns 1 where (a & b) != 0
            __mmask16 is_odd_m16 = _mm512_test_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(1));
            __mmask16 is_even_m16 = ~is_odd_m16;
            // Ranges where even is uppercase (even → +1):
            // 0x0100-0x012F, 0x0132-0x0137, 0x014A-0x0177
            __mmask16 is_latin_even_upper_m16 =
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0100)),
                                        _mm512_set1_epi32(0x30)) |
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0132)),
                                        _mm512_set1_epi32(0x06)) |
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x014A)),
                                        _mm512_set1_epi32(0x2E));
            folded_u32x16 = _mm512_mask_add_epi32(folded_u32x16, is_latin_even_upper_m16 & is_even_m16, folded_u32x16,
                                                  _mm512_set1_epi32(1));
            // Ranges where odd is uppercase (odd → +1):
            // 0x0139-0x0148, 0x0179-0x017E
            __mmask16 is_latin_odd_upper_m16 =
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0139)),
                                        _mm512_set1_epi32(0x10)) |
                _mm512_cmplt_epu32_mask(_mm512_sub_epi32(codepoints_u32x16, _mm512_set1_epi32(0x0179)),
                                        _mm512_set1_epi32(0x06));
            folded_u32x16 = _mm512_mask_add_epi32(folded_u32x16, is_latin_odd_upper_m16 & is_odd_m16, folded_u32x16,
                                                  _mm512_set1_epi32(1));
            // Special case: µ (U+00B5 MICRO SIGN) → μ (U+03BC GREEK SMALL LETTER MU)
            folded_u32x16 = _mm512_mask_mov_epi32(folded_u32x16,
                                                  _mm512_cmpeq_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(0x00B5)),
                                                  _mm512_set1_epi32(0x03BC));
            // Special case: ς (U+03C2 GREEK SMALL LETTER FINAL SIGMA) → σ (U+03C3)
            folded_u32x16 = _mm512_mask_mov_epi32(folded_u32x16,
                                                  _mm512_cmpeq_epi32_mask(codepoints_u32x16, _mm512_set1_epi32(0x03C2)),
                                                  _mm512_set1_epi32(0x03C3));

            // Re-encode to UTF-8: lead = 0xC0 | (cp >> 6), second = 0x80 | (cp & 0x3F)
            __m512i new_lead_u32x16 = _mm512_or_si512(_mm512_set1_epi32(0xC0), _mm512_srli_epi32(folded_u32x16, 6));
            __m512i new_second_u32x16 = _mm512_or_si512(_mm512_set1_epi32(0x80),
                                                        _mm512_and_si512(folded_u32x16, _mm512_set1_epi32(0x3F)));
            // ASCII stays single-byte
            __mmask16 is_ascii_out_m16 = _mm512_cmplt_epu32_mask(folded_u32x16, _mm512_set1_epi32(0x80));
            new_lead_u32x16 = _mm512_mask_blend_epi32(is_ascii_out_m16, new_lead_u32x16, folded_u32x16);

            // Scatter back using expand (inverse of compress) - no scalar loop needed!
            // Pack 32-bit results to bytes
            __m512i lead_u8x64 = _mm512_zextsi128_si512(_mm512_cvtepi32_epi8(new_lead_u32x16));
            __m512i second_u8x64 = _mm512_zextsi128_si512(_mm512_cvtepi32_epi8(new_second_u32x16));

            // Expand lead bytes to char start positions
            __m512i result_u8x64 = _mm512_mask_expand_epi8(source_vec.zmm, is_char_start_m64, lead_u8x64);

            // For second bytes: compress only 2-byte chars' seconds, then expand to continuation positions
            __m512i second_compressed_u8x64 = _mm512_maskz_compress_epi8((__mmask64)is_two_byte_char_m16, second_u8x64);
            result_u8x64 = _mm512_mask_expand_epi8(result_u8x64, two_byte_second_positions_m64 & prefix_m64,
                                                   second_compressed_u8x64);

            _mm512_mask_storeu_epi8(target, prefix_m64, result_u8x64);
            target += two_byte_length, source += two_byte_length, source_length -= two_byte_length;
            continue;
        }

        // 3. Handle 3-byte sequences (E0-EF leads), possibly mixed with ASCII
        //
        // Most 3-byte codepoints have NO case folding, making this a fast-path copy:
        //   - CJK Unified Ideographs (U+4E00-9FFF, U+3400-4DBF): E4-E9, some E3
        //   - Hangul Syllables (U+AC00-D7AF): EA-ED
        //   - General Punctuation, Symbols, Currency, etc.
        //
        // Exceptions requiring special handling:
        //   - Latin Extended Additional (U+1E00-1EFF = E1 B8-BB): +1 folding for even → vectorized
        //   - Greek Extended (U+1F00-1FFF = E1 BC-BF): Complex expansions → serial
        //   - Capital Eszett (U+1E9E = E1 BA 9E): Expands to "ss" → serial
        //   - Fullwidth A-Z (U+FF21-FF3A = EF BC A1-BA): +0x20 to third byte → vectorized
        //   - Cyrillic Ext-B, Cherokee (EA 99-9F, AD-AE): +1 folding → serial
        //
        // Strategy:
        //   - Fast path: ASCII + safe 3-byte (E0, E3-E9, EB-EE, most of EA) → fold ASCII, copy 3-byte
        //   - E1 path: Check for Latin Ext Add (vectorized) vs Greek Extended (serial)
        //   - EF path: Check for Fullwidth A-Z (vectorized)
        {
            // Check for any byte that prevents the fast path
            // Problematic bytes: C0-DF (2-byte), E1, E2, EF, F0-FF (4-byte)
            // EA is mostly safe (Hangul B0-BF) but some second bytes have folding:
            //   - 0x99-0x9F: Cyrillic Ext-B, Latin Ext-D (A640-A7FF)
            //   - 0xAD-0xAE: Cherokee Supplement (AB70-ABBF)
            __mmask64 is_two_byte_lead_m64 = _mm512_cmplt_epu8_mask(
                _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xC0)),
                _mm512_set1_epi8(0x20)); // C0-DF
            __mmask64 is_e1_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xE1));
            __mmask64 is_e2_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xE2));
            __mmask64 is_ef_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xEF));
            // For EA, only flag as complex if second byte is in problematic ranges
            __mmask64 is_ea_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xEA));
            __mmask64 ea_second_byte_positions_m64 = is_ea_lead_m64 << 1;
            __mmask64 is_ea_complex_m64 =
                ea_second_byte_positions_m64 &
                (_mm512_cmplt_epu8_mask(_mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0x99)),
                                        _mm512_set1_epi8(0x07)) | // 0x99-0x9F
                 _mm512_cmplt_epu8_mask(_mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xAD)),
                                        _mm512_set1_epi8(0x02))); // 0xAD-0xAE
            __mmask64 has_complex_m64 = (is_two_byte_lead_m64 | is_four_byte_lead_m64 | is_e1_lead_m64 |
                                         is_e2_lead_m64 | is_ea_complex_m64 | is_ef_lead_m64) &
                                        load_m64;

            // Fast path: No complex bytes - just fold ASCII A-Z and copy everything else
            if (!has_complex_m64) {
                // All bytes are ASCII or safe 3-byte (E0, E3-E9, EB-EE range)
                // Accept: ASCII, safe 3-byte leads (E0, E3-E9, EB-EE), continuations - but not malformed leads
                __mmask64 is_valid_m64 = (~is_non_ascii_m64 | is_three_byte_lead_m64 | is_cont_m64) &
                                         ~malformed_lead_m64;
                sz_size_t valid_length = sz_first_invalid_icelake_(is_valid_m64, load_m64, chunk_size);

                // Don't split a 3-byte sequence at chunk boundary.
                // Note: `>= 1` is an optimization, not redundant! When valid_length == 0, the mask
                // operations below are no-ops, but skipping them saves ~5% throughput on mixed content.
                if (valid_length >= 1) {
                    __mmask64 all_leads_m64 = is_three_byte_lead_m64 & sz_u64_mask_until_(valid_length);
                    __mmask64 safe_m64 = valid_length >= 3 ? sz_u64_mask_until_(valid_length - 2) : 0;
                    __mmask64 unsafe_m64 = all_leads_m64 & ~safe_m64;
                    if (unsafe_m64) valid_length = (int)_tzcnt_u64(unsafe_m64);
                }

                if (valid_length >= 2) {
                    __mmask64 mask_m64 = sz_u64_mask_until_(valid_length);
                    // Fold ASCII A-Z, copy everything else unchanged
                    _mm512_mask_storeu_epi8(target, mask_m64,
                                            sz_fold_ascii_in_prefix_icelake_(source_vec.zmm, mask_m64));
                    target += valid_length, source += valid_length, source_length -= valid_length;
                    continue;
                }
            }

            // 3.1. Georgian fast path: handles E1 82/83 content
            //
            // Georgian script uses E1 82 and E1 83 lead sequences:
            //   - E1 82 A0-BF: Uppercase (Ⴀ-Ⴟ) - folds to E2 B4 80-9F
            //   - E1 83 80-85: Uppercase (Ⴠ-Ⴥ) - folds to E2 B4 A0-A5
            //   - E1 83 86-BF: Lowercase/other (ა-ჿ) - no folding needed
            //
            // We include all E1 82/83 content in the fast path, but only transform uppercase.
            if (is_e1_lead_m64 && source_length >= 3) {
                // Check if E1 leads have Georgian second bytes (82 or 83)
                __m512i georgian_second_bytes_u8x64 = _mm512_permutexvar_epi8(
                    _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(1)), source_vec.zmm);

                // Check for Georgian second bytes: 82 or 83
                // Only check positions where second byte is within chunk (positions 0-62 for 64-byte chunk)
                // Position 63's second byte would wrap around in the permutation
                __mmask64 safe_e1_m64 = is_e1_lead_m64 & (load_m64 >> 1);
                __mmask64 is_82_at_e1_m64 = _mm512_mask_cmpeq_epi8_mask(safe_e1_m64, georgian_second_bytes_u8x64,
                                                                        _mm512_set1_epi8((char)0x82));
                __mmask64 is_83_at_e1_m64 = _mm512_mask_cmpeq_epi8_mask(safe_e1_m64, georgian_second_bytes_u8x64,
                                                                        _mm512_set1_epi8((char)0x83));
                __mmask64 is_georgian_e1_m64 = is_82_at_e1_m64 | is_83_at_e1_m64;

                // Check if all E1 leads are Georgian (82/83) with no mixed content.
                // Note: Both conditions are necessary, not redundant!
                // - `!non_georgian_e1_m64`: every E1 lead is Georgian (no Greek Extended, etc.)
                // - `is_georgian_e1_m64`: at least one Georgian exists (handles empty safe_e1_m64)
                __mmask64 non_georgian_e1_m64 = safe_e1_m64 & ~is_georgian_e1_m64;
                if (!non_georgian_e1_m64 && is_georgian_e1_m64) {
                    // All Georgian 3-byte sequences are valid (E1 82 80-BF, E1 83 80-BF)
                    // We only transform the uppercase subset, rest passes through

                    // Find uppercase positions that need transformation:
                    // - E1 82 A0-BF: third byte in A0-BF range (U+10A0-10BF)
                    // - E1 83 80-85: third byte in 80-85 range (U+10C0-10C5)
                    // - E1 83 87: third byte = 87 (U+10C7)
                    // - E1 83 8D: third byte = 8D (U+10CD)
                    __mmask64 third_pos_82_m64 = is_82_at_e1_m64 << 2;
                    __mmask64 third_pos_83_m64 = is_83_at_e1_m64 << 2;

                    __mmask64 is_82_uppercase_m64 = _mm512_mask_cmplt_epu8_mask(
                        third_pos_82_m64 & load_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xA0)),
                        _mm512_set1_epi8(0x20));
                    // For E1 83: check 80-85, 87, or 8D
                    __mmask64 is_83_range_m64 = _mm512_mask_cmplt_epu8_mask(
                        third_pos_83_m64 & load_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0x80)),
                        _mm512_set1_epi8(0x06));
                    __mmask64 is_83_c7_m64 = _mm512_mask_cmpeq_epi8_mask(third_pos_83_m64 & load_m64, source_vec.zmm,
                                                                         _mm512_set1_epi8((char)0x87));
                    __mmask64 is_83_cd_m64 = _mm512_mask_cmpeq_epi8_mask(third_pos_83_m64 & load_m64, source_vec.zmm,
                                                                         _mm512_set1_epi8((char)0x8D));
                    __mmask64 is_83_uppercase_m64 = is_83_range_m64 | is_83_c7_m64 | is_83_cd_m64;

                    // Include ASCII, all Georgian E1 (not just uppercase), safe E2, continuations,
                    // safe EA E2 80-83 are safe (General Punctuation), others have case folding
                    // (Glagolitic, Coptic, etc.) Also include C2 leads (Latin-1 Supplement:
                    // U+0080-00BF) - no case folding needed
                    __mmask64 is_safe_ea_m64 = is_ea_lead_m64 & ~(is_ea_complex_m64 >> 1);
                    __mmask64 is_c2_lead_m64 = _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xC2));
                    // E2 is only safe if second byte is 80-83 (General Punctuation quotes)
                    __m512i second_bytes_for_e2_u8x64 = _mm512_permutexvar_epi8(
                        _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(1)), source_vec.zmm);
                    __mmask64 safe_e2_positions_m64 = is_e2_lead_m64 & (load_m64 >> 1); // Ensure second byte in chunk
                    __mmask64 is_safe_e2_m64 = safe_e2_positions_m64 &
                                               _mm512_mask_cmplt_epu8_mask(
                                                   safe_e2_positions_m64,
                                                   _mm512_sub_epi8(second_bytes_for_e2_u8x64,
                                                                   _mm512_set1_epi8((char)0x80)),
                                                   _mm512_set1_epi8(0x04)); // 80-83
                    __mmask64 is_valid_georgian_mix_m64 = ~is_non_ascii_m64 | is_georgian_e1_m64 | is_safe_e2_m64 |
                                                          is_cont_m64 | is_safe_ea_m64 | is_c2_lead_m64;
                    // Exclude other 2-byte leads (C3-DF may need folding), 4-byte, EF, and unsafe E2
                    __mmask64 is_foldable_2byte_m64 = is_two_byte_lead_m64 & ~is_c2_lead_m64;
                    __mmask64 is_unsafe_e2_m64 = is_e2_lead_m64 & ~is_safe_e2_m64;
                    is_valid_georgian_mix_m64 &= ~(is_foldable_2byte_m64 | is_four_byte_lead_m64 | is_ef_lead_m64 |
                                                   is_unsafe_e2_m64) &
                                                 ~malformed_lead_m64;
                    sz_size_t georgian_length = sz_first_invalid_icelake_(is_valid_georgian_mix_m64, load_m64,
                                                                          chunk_size);

                    // Don't split multi-byte sequences (2-byte C2, 3-byte E1/E2/EA).
                    // Note: `>= 1` is an optimization - skips mask ops when nothing valid.
                    if (georgian_length >= 1) {
                        __mmask64 prefix_m64 = sz_u64_mask_until_(georgian_length);
                        // Check for incomplete 3-byte sequences (leads in last 2 positions)
                        __mmask64 leads3_in_prefix_m64 = is_three_byte_lead_m64 & prefix_m64;
                        __mmask64 safe3_m64 = georgian_length >= 3 ? sz_u64_mask_until_(georgian_length - 2) : 0;
                        __mmask64 unsafe3_m64 = leads3_in_prefix_m64 & ~safe3_m64;
                        // Check for incomplete 2-byte sequences (leads in last position)
                        __mmask64 leads2_in_prefix_m64 = is_c2_lead_m64 & prefix_m64;
                        __mmask64 safe2_m64 = georgian_length >= 2 ? sz_u64_mask_until_(georgian_length - 1) : 0;
                        __mmask64 unsafe2_m64 = leads2_in_prefix_m64 & ~safe2_m64;
                        __mmask64 unsafe_m64 = unsafe3_m64 | unsafe2_m64;
                        if (unsafe_m64) georgian_length = (int)_tzcnt_u64(unsafe_m64);
                    }

                    if (georgian_length >= 2) {
                        __mmask64 prefix_m64 = sz_u64_mask_until_(georgian_length);

                        // Find uppercase leads that need transformation within prefix
                        __mmask64 uppercase_leads_m64 = ((is_82_uppercase_m64 | is_83_uppercase_m64) >> 2) &
                                                        is_georgian_e1_m64;
                        uppercase_leads_m64 &= prefix_m64;

                        // Transform only uppercase Georgian: E1 82/83 XX → E2 B4 YY
                        __m512i folded_u8x64 = source_vec.zmm;

                        // Set lead bytes to E2 where uppercase Georgian
                        folded_u8x64 = _mm512_mask_blend_epi8(uppercase_leads_m64, folded_u8x64,
                                                              _mm512_set1_epi8((char)0xE2));

                        // Set second bytes to B4 where uppercase Georgian
                        __mmask64 uppercase_second_pos_m64 = uppercase_leads_m64 << 1;
                        folded_u8x64 = _mm512_mask_blend_epi8(uppercase_second_pos_m64, folded_u8x64,
                                                              _mm512_set1_epi8((char)0xB4));

                        // Adjust third bytes for uppercase only: -0x20 for 82, +0x20 for 83
                        __mmask64 prefix_82_upper_m64 = is_82_uppercase_m64 & prefix_m64;
                        __mmask64 prefix_83_upper_m64 = is_83_uppercase_m64 & prefix_m64;
                        folded_u8x64 = _mm512_mask_sub_epi8(folded_u8x64, prefix_82_upper_m64, folded_u8x64,
                                                            _mm512_set1_epi8(0x20));
                        folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, prefix_83_upper_m64, folded_u8x64,
                                                            _mm512_set1_epi8(0x20));

                        // Also fold ASCII A-Z
                        folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64,
                                                            sz_is_ascii_upper_icelake_(source_vec.zmm) & prefix_m64,
                                                            folded_u8x64, ascii_case_offset_u8x64);

                        // Fold Micro Sign: 'µ' (U+00B5, C2 B5) → 'μ' (U+03BC, CE BC)
                        __mmask64 c2_in_prefix_m64 = is_c2_lead_m64 & prefix_m64;
                        __mmask64 c2_second_pos_m64 = c2_in_prefix_m64 << 1;
                        __mmask64 is_micro_second_m64 =
                            c2_second_pos_m64 & _mm512_cmpeq_epi8_mask(source_vec.zmm, _mm512_set1_epi8((char)0xB5));
                        __mmask64 is_micro_lead_m64 = is_micro_second_m64 >> 1;
                        folded_u8x64 = _mm512_mask_blend_epi8(is_micro_lead_m64, folded_u8x64,
                                                              _mm512_set1_epi8((char)0xCE));
                        folded_u8x64 = _mm512_mask_blend_epi8(is_micro_second_m64, folded_u8x64,
                                                              _mm512_set1_epi8((char)0xBC));

                        _mm512_mask_storeu_epi8(target, prefix_m64, folded_u8x64);
                        target += georgian_length, source += georgian_length, source_length -= georgian_length;
                        continue;
                    }
                }
            }

            // 3.2. Latin Extended Additional fast path: E1 B8-BB (U+1E00-1EFF)
            //
            // Vietnamese and other Latin Extended Additional characters use parity folding:
            //   - Even codepoints are uppercase → +1 to get lowercase
            //   - Odd codepoints are lowercase → no change
            // UTF-8 third byte determines parity: even third byte = even codepoint.
            //
            // Exceptions that need serial handling:
            //   - U+1E96–U+1E9E (E1 BA 96-9E):
            //     - 'ẖ' (U+1E96, E1 BA 96) → "ẖ" (U+0068 U+0331, 68 CC B1)
            //     - 'ẗ' (U+1E97, E1 BA 97) → "ẗ" (U+0074 U+0308, 74 CC 88)
            //     - 'ẘ' (U+1E98, E1 BA 98) → "ẘ" (U+0077 U+030A, 77 CC 8A)
            //     - 'ẙ' (U+1E99, E1 BA 99) → "ẙ" (U+0079 U+030A, 79 CC 8A)
            //     - 'ẚ' (U+1E9A, E1 BA 9A) → "aʾ" (U+0061 U+02BE, 61 CA BE)
            //     - 'ẛ' (U+1E9B, E1 BA 9B) → 'ṡ' (U+1E61, E1 B9 A1)
            //     - 'ẞ' (U+1E9E, E1 BA 9E) → "ss" (U+0073 U+0073, 73 73)
            if (is_e1_lead_m64 && source_length >= 3) {
                __m512i latin_ext_second_bytes_u8x64 = _mm512_permutexvar_epi8(
                    _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(1)), source_vec.zmm);
                __m512i latin_ext_third_bytes_u8x64 = _mm512_permutexvar_epi8(
                    _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(2)), source_vec.zmm);

                // Check for Latin Ext Add second bytes: B8, B9, BA, BB
                __mmask64 safe_e1_m64 = is_e1_lead_m64 & (load_m64 >> 1);
                __mmask64 is_latin_ext_e1_m64 = _mm512_mask_cmplt_epu8_mask(
                    safe_e1_m64, _mm512_sub_epi8(latin_ext_second_bytes_u8x64, _mm512_set1_epi8((char)0xB8)),
                    _mm512_set1_epi8(0x04)); // 0xB8-0xBB

                // Check for U+1E96-U+1E9E (E1 BA 96-9E) which expand to multiple codepoints
                __mmask64 is_ba_second_m64 = _mm512_mask_cmpeq_epi8_mask(safe_e1_m64, latin_ext_second_bytes_u8x64,
                                                                         _mm512_set1_epi8((char)0xBA));
                // Third byte in range 0x96-0x9E (9 values: 0x96 + 0..8)
                // Note: latin_ext_third_bytes_u8x64 holds third byte value at lead positions, so compare at
                // is_ba_second_m64 position
                __mmask64 is_special_third_m64 = is_ba_second_m64 & _mm512_mask_cmplt_epu8_mask(
                                                                        is_ba_second_m64,
                                                                        _mm512_sub_epi8(latin_ext_third_bytes_u8x64,
                                                                                        _mm512_set1_epi8((char)0x96)),
                                                                        _mm512_set1_epi8(0x09));

                // All E1 leads must be Latin Ext Add (no Greek Ext BC-BF, Georgian 82/83)
                __mmask64 non_latin_ext_e1_m64 = safe_e1_m64 & ~is_latin_ext_e1_m64;
                if (!non_latin_ext_e1_m64 && is_latin_ext_e1_m64 && !is_special_third_m64) {
                    // Pure Latin Extended Additional content
                    // Accept ASCII + Latin Ext Add E1 + continuations
                    __mmask64 is_valid_latin_ext_m64 = ~is_non_ascii_m64 | is_latin_ext_e1_m64 | is_cont_m64;
                    is_valid_latin_ext_m64 &= ~(is_four_byte_lead_m64 | is_ef_lead_m64) & ~malformed_lead_m64;
                    sz_size_t latin_ext_length = sz_first_invalid_icelake_(is_valid_latin_ext_m64, load_m64,
                                                                           chunk_size);

                    // Don't split 3-byte sequences
                    if (latin_ext_length >= 1) {
                        __mmask64 prefix_m64 = sz_u64_mask_until_(latin_ext_length);
                        __mmask64 leads_in_prefix_m64 = is_three_byte_lead_m64 & prefix_m64;
                        __mmask64 safe_m64 = latin_ext_length >= 3 ? sz_u64_mask_until_(latin_ext_length - 2) : 0;
                        __mmask64 unsafe_m64 = leads_in_prefix_m64 & ~safe_m64;
                        if (unsafe_m64) latin_ext_length = (int)_tzcnt_u64(unsafe_m64);
                    }

                    if (latin_ext_length >= 3) {
                        __mmask64 prefix_m64 = sz_u64_mask_until_(latin_ext_length);

                        // Find third byte positions of Latin Ext Add chars
                        __mmask64 third_positions_m64 = (is_latin_ext_e1_m64 & prefix_m64) << 2;
                        third_positions_m64 &= prefix_m64;

                        // Check parity: even third byte = uppercase (fold +1)
                        __mmask64 is_even_third_m64 = ~_mm512_test_epi8_mask(source_vec.zmm, _mm512_set1_epi8(0x01)) &
                                                      third_positions_m64;

                        // Apply folding
                        __m512i folded_u8x64 = source_vec.zmm;
                        folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, is_even_third_m64, folded_u8x64,
                                                            _mm512_set1_epi8(0x01));

                        // Also fold ASCII A-Z
                        folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64,
                                                            sz_is_ascii_upper_icelake_(source_vec.zmm) & prefix_m64,
                                                            folded_u8x64, ascii_case_offset_u8x64);

                        _mm512_mask_storeu_epi8(target, prefix_m64, folded_u8x64);
                        target += latin_ext_length, source += latin_ext_length, source_length -= latin_ext_length;
                        continue;
                    }
                }
            }

            // 3.4. Slow Path: Mixed 3-byte content with E1/E2/EF leads
            // This path handles remaining 3-byte content that couldn't use a fast path.
            // Sub-sections:
            //   • E1 Greek Extended / Capital Eszett detection → serial fallback
            //   • E2 validation (Glagolitic, Coptic, Letterlike) → serial fallback
            //   • Latin Extended Additional parity folding (vectorized)
            //   • Georgian transformation (vectorized)
            //   • Fullwidth A-Z (EF BC A1-BA) (vectorized)
            //
            // EA with problematic second bytes (is_ea_complex) also needs special handling
            // But plain EA (Hangul) is safe
            __mmask64 is_ea_lead_complex_m64 = is_ea_complex_m64 >> 1; // Shift back to lead position
            __mmask64 is_safe_three_byte_lead_m64 = is_three_byte_lead_m64 & ~is_e1_lead_m64 & ~is_e2_lead_m64 &
                                                    ~is_ea_lead_complex_m64 & ~is_ef_lead_m64;
            __mmask64 is_valid_mixed_m64 = ~is_non_ascii_m64 | is_safe_three_byte_lead_m64 | is_cont_m64;
            is_valid_mixed_m64 &= ~is_four_byte_lead_m64 & ~malformed_lead_m64;
            sz_size_t three_byte_length = sz_first_invalid_icelake_(is_valid_mixed_m64, load_m64, chunk_size);

            // Don't split a 3-byte sequence: find first incomplete lead and truncate there.
            // Note: `>= 1` is an optimization - skips mask ops when nothing valid.
            if (three_byte_length >= 1) {
                __mmask64 all_leads_m64 = is_three_byte_lead_m64 & sz_u64_mask_until_(three_byte_length);
                __mmask64 safe_leads_m64 = three_byte_length >= 3 ? sz_u64_mask_until_(three_byte_length - 2) : 0;
                __mmask64 unsafe_leads_m64 = all_leads_m64 & ~safe_leads_m64;
                if (unsafe_leads_m64) three_byte_length = (int)_tzcnt_u64(unsafe_leads_m64);
            }

            // Need at least 2 bytes
            if (three_byte_length >= 2) {
                __mmask64 prefix_3_m64 = sz_u64_mask_until_(three_byte_length);
                __mmask64 three_byte_leads_in_prefix_m64 = is_three_byte_lead_m64 & prefix_3_m64;

                // Check for problematic lead bytes in this prefix

                // E2 leads: E2 80-83 are safe (General Punctuation), but others need folding. For
                // safety and simplicity, treating all E2s here as unsafe forces serial fallback,
                // which handles both folding and identity cases correctly.
                __mmask64 is_unsafe_e2_m64 = is_e2_lead_m64 & three_byte_leads_in_prefix_m64;
                __mmask64 problematic_leads_m64 = (is_e1_lead_m64 | is_ef_lead_m64 | is_unsafe_e2_m64) &
                                                  three_byte_leads_in_prefix_m64;

                if (!problematic_leads_m64) {
                    // No E1 or EF leads in prefix - fold ASCII A-Z, copy 3-byte chars unchanged
                    _mm512_mask_storeu_epi8(target, prefix_3_m64,
                                            sz_fold_ascii_in_prefix_icelake_(source_vec.zmm, prefix_3_m64));
                    target += three_byte_length, source += three_byte_length, source_length -= three_byte_length;
                    continue;
                }

                // Check if E1 leads need special handling:
                // - Greek Extended (E1 BC-BF = 1F00-1FFF): complex expansions
                // - Capital Eszett (E1 BA 9E = U+1E9E): expands to "ss"
                __mmask64 is_e1_in_prefix_m64 = is_e1_lead_m64 & three_byte_leads_in_prefix_m64;
                if (is_e1_in_prefix_m64) {
                    __m512i e1_second_bytes_u8x64 = _mm512_permutexvar_epi8(
                        _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(1)), source_vec.zmm);
                    __m512i e1_third_bytes_u8x64 = _mm512_permutexvar_epi8(
                        _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(2)), source_vec.zmm);

                    // Check for Greek Extended (second byte BC-BF)
                    __mmask64 is_greek_ext_m64 = _mm512_mask_cmplt_epu8_mask(
                        is_e1_in_prefix_m64, _mm512_sub_epi8(e1_second_bytes_u8x64, _mm512_set1_epi8((char)0xBC)),
                        _mm512_set1_epi8(0x04));

                    // Check for U+1E96-U+1E9E (E1 BA 96-9E) which expand to multiple codepoints
                    __mmask64 is_ba_second_m64 = _mm512_mask_cmpeq_epi8_mask(is_e1_in_prefix_m64, e1_second_bytes_u8x64,
                                                                             _mm512_set1_epi8((char)0xBA));
                    // Third byte in range 0x96-0x9E (9 values)
                    __mmask64 is_special_third_m64 = _mm512_mask_cmplt_epu8_mask(
                        is_ba_second_m64, _mm512_sub_epi8(e1_third_bytes_u8x64, _mm512_set1_epi8((char)0x96)),
                        _mm512_set1_epi8(0x09));
                    __mmask64 needs_serial_e1_m64 = is_greek_ext_m64 | is_special_third_m64;

                    if (needs_serial_e1_m64) {
                        sz_size_t first_special_byte = (int)_tzcnt_u64(needs_serial_e1_m64);
                        if (first_special_byte == 0) {
                            // First char needs serial - fold it if well-formed, else copy one byte to resync
                            sz_rune_t rune;
                            sz_rune_length_t const rune_length = sz_rune_decode(source, source + source_length, &rune);
                            if (rune_length == sz_rune_invalid_k) {
                                *target++ = *source++;
                                source_length -= 1;
                                continue;
                            }
                            sz_rune_t folded_runes[3]; // Unicode case folding produces at most 3 runes
                            sz_size_t folded_count = sz_unicode_fold_codepoint_(rune, folded_runes);
                            for (sz_size_t rune_index = 0; rune_index != folded_count; ++rune_index)
                                target += sz_rune_encode(folded_runes[rune_index], (sz_u8_t *)target);
                            source += rune_length;
                            source_length -= rune_length;
                            continue;
                        }
                        three_byte_length = first_special_byte;
                        prefix_3_m64 = sz_u64_mask_until_(three_byte_length);
                        three_byte_leads_in_prefix_m64 = is_three_byte_lead_m64 & prefix_3_m64;
                        is_ef_lead_m64 &= prefix_3_m64;
                        is_e1_in_prefix_m64 = is_e1_lead_m64 & three_byte_leads_in_prefix_m64;
                    }

                    // Vectorized Latin Extended Additional (E1 B8-BB = U+1E00-1EFF)
                    // This covers Vietnamese letters which use +1 folding for even codepoints.
                    // Check for E1 B8/B9/BA/BB (second byte 0xB8-0xBB)
                    __mmask64 is_latin_ext_add_m64 = _mm512_mask_cmplt_epu8_mask(
                        is_e1_in_prefix_m64, _mm512_sub_epi8(e1_second_bytes_u8x64, _mm512_set1_epi8((char)0xB8)),
                        _mm512_set1_epi8(0x04)); // 0xB8-0xBB

                    if (is_latin_ext_add_m64) {
                        // For Latin Ext Add, even codepoints fold to +1
                        // The third byte determines parity: even third byte = even codepoint
                        // Third bytes 80, 82, 84... are even codepoints (uppercase)
                        // Note: U+1E96-1E9E (E1 BA 96-9E) are already filtered above via is_special_third_m64
                        __mmask64 third_positions_m64 = is_latin_ext_add_m64 << 2;
                        // Check if third byte is even (bit 0 = 0)
                        __mmask64 is_even_third_m64 = ~_mm512_test_epi8_mask(source_vec.zmm, _mm512_set1_epi8(0x01));
                        __mmask64 fold_third_m64 = third_positions_m64 & is_even_third_m64 & prefix_3_m64;

                        // Also fold ASCII A-Z (special handling: Latin Ext gets +1, ASCII gets +0x20)
                        __mmask64 is_upper_ascii_m64 = sz_is_ascii_upper_icelake_(source_vec.zmm);
                        // First apply +1 to both Latin Ext (fold_third_m64) and ASCII positions
                        __m512i folded_u8x64 = _mm512_mask_add_epi8(
                            source_vec.zmm, (fold_third_m64 | is_upper_ascii_m64) & prefix_3_m64, source_vec.zmm,
                            _mm512_set1_epi8(0x01));
                        // Then add remaining +0x1F to ASCII only (total +0x20)
                        folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, is_upper_ascii_m64 & prefix_3_m64,
                                                            folded_u8x64, _mm512_set1_epi8(0x1F));

                        _mm512_mask_storeu_epi8(target, prefix_3_m64, folded_u8x64);
                        target += three_byte_length, source += three_byte_length, source_length -= three_byte_length;
                        continue;
                    }

                    // Handle Georgian uppercase (E1 82/83) → lowercase (E2 B4)
                    // Georgian Mkhedruli: U+10A0-10C5 (E1 82 A0 - E1 83 85) → U+2D00-2D25 (E2 B4 80 - E2 B4 A5)
                    // This transformation changes the UTF-8 lead byte from E1 to E2, requiring special handling.
                    __mmask64 is_82_second_m64 = _mm512_mask_cmpeq_epi8_mask(is_e1_in_prefix_m64, e1_second_bytes_u8x64,
                                                                             _mm512_set1_epi8((char)0x82));
                    __mmask64 is_83_second_m64 = _mm512_mask_cmpeq_epi8_mask(is_e1_in_prefix_m64, e1_second_bytes_u8x64,
                                                                             _mm512_set1_epi8((char)0x83));
                    __mmask64 is_georgian_second_m64 = is_82_second_m64 | is_83_second_m64;

                    if (is_georgian_second_m64) {
                        // Validate third byte range for Georgian uppercase:
                        // - E1 82 A0-BF: U+10A0-10BF (32 chars)
                        // - E1 83 80-85: U+10C0-10C5 (6 chars)
                        __mmask64 third_pos_82_m64 = is_82_second_m64 << 2;
                        __mmask64 third_pos_83_m64 = is_83_second_m64 << 2;

                        // For E1 82: third byte must be A0-BF
                        __mmask64 is_82_valid_m64 = _mm512_mask_cmplt_epu8_mask(
                            third_pos_82_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0xA0)),
                            _mm512_set1_epi8(0x20));

                        // For E1 83: third byte must be 80-85
                        __mmask64 is_83_valid_m64 = _mm512_mask_cmplt_epu8_mask(
                            third_pos_83_m64, _mm512_sub_epi8(source_vec.zmm, _mm512_set1_epi8((char)0x80)),
                            _mm512_set1_epi8(0x06));

                        __mmask64 georgian_leads_m64 = ((is_82_valid_m64 | is_83_valid_m64) >> 2) & is_e1_in_prefix_m64;

                        if (georgian_leads_m64) {
                            // Transform: E1 82/83 XX → E2 B4 YY
                            // For 82: YY = XX - 0x20 (A0-BF → 80-9F)
                            // For 83: YY = XX + 0x20 (80-85 → A0-A5)

                            // Start with source, then apply transformations
                            __m512i folded_u8x64 = source_vec.zmm;

                            // Set lead bytes to E2 where Georgian
                            folded_u8x64 = _mm512_mask_blend_epi8(georgian_leads_m64, folded_u8x64,
                                                                  _mm512_set1_epi8((char)0xE2));

                            // Set second bytes to B4 where Georgian
                            __mmask64 georgian_second_pos_m64 = georgian_leads_m64 << 1;
                            folded_u8x64 = _mm512_mask_blend_epi8(georgian_second_pos_m64, folded_u8x64,
                                                                  _mm512_set1_epi8((char)0xB4));

                            // Adjust third bytes based on original second byte
                            // -0x20 for sequences that had 82, +0x20 for sequences that had 83
                            folded_u8x64 = _mm512_mask_sub_epi8(folded_u8x64, is_82_valid_m64, folded_u8x64,
                                                                _mm512_set1_epi8(0x20));
                            folded_u8x64 = _mm512_mask_add_epi8(folded_u8x64, is_83_valid_m64, folded_u8x64,
                                                                _mm512_set1_epi8(0x20));

                            // Also fold any ASCII A-Z that might be mixed in
                            folded_u8x64 = _mm512_mask_add_epi8(
                                folded_u8x64, sz_is_ascii_upper_icelake_(source_vec.zmm) & prefix_3_m64, folded_u8x64,
                                ascii_case_offset_u8x64);

                            _mm512_mask_storeu_epi8(target, prefix_3_m64, folded_u8x64);
                            target += three_byte_length, source += three_byte_length,
                                source_length -= three_byte_length;
                            continue;
                        }
                    }
                }

                // Handle EF leads - check for Fullwidth A-Z (FF21-FF3A = EF BC A1 - EF BC BA)
                __mmask64 is_ef_in_prefix_m64 = is_ef_lead_m64 & three_byte_leads_in_prefix_m64;
                if (is_ef_in_prefix_m64) {
                    __m512i ef_second_bytes_u8x64 = _mm512_permutexvar_epi8(
                        _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(1)), source_vec.zmm);
                    __m512i ef_third_bytes_u8x64 = _mm512_permutexvar_epi8(
                        _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(2)), source_vec.zmm);

                    // Check for EF BC (Fullwidth block FF00-FF3F)
                    __mmask64 is_ef_bc_m64 = _mm512_mask_cmpeq_epi8_mask(is_ef_in_prefix_m64, ef_second_bytes_u8x64,
                                                                         _mm512_set1_epi8((char)0xBC));

                    // Check third byte in A1-BA range (Fullwidth A-Z = FF21-FF3A)
                    // Third byte A1-BA corresponds to codepoints FF21-FF3A
                    __mmask64 is_fullwidth_az_m64 = _mm512_mask_cmplt_epu8_mask(
                        is_ef_bc_m64, _mm512_sub_epi8(ef_third_bytes_u8x64, _mm512_set1_epi8((char)0xA1)),
                        _mm512_set1_epi8(0x1A));

                    if (is_fullwidth_az_m64) {
                        // Has Fullwidth A-Z - apply +0x20 to third byte for those positions
                        // Also fold any ASCII A-Z in the mixed content
                        __mmask64 third_byte_positions_m64 = is_fullwidth_az_m64 << 2;
                        __mmask64 fold_m64 = (third_byte_positions_m64 | sz_is_ascii_upper_icelake_(source_vec.zmm)) &
                                             prefix_3_m64;
                        __m512i folded_u8x64 = _mm512_mask_add_epi8(source_vec.zmm, fold_m64, source_vec.zmm,
                                                                    ascii_case_offset_u8x64);
                        _mm512_mask_storeu_epi8(target, prefix_3_m64, folded_u8x64);
                        target += three_byte_length, source += three_byte_length, source_length -= three_byte_length;
                        continue;
                    }
                }

                // No special 3-byte cases found - fold ASCII A-Z, copy 3-byte unchanged
                // But do not copy if we detected unsafe E2s that weren't handled!
                if (!is_unsafe_e2_m64) {
                    _mm512_mask_storeu_epi8(target, prefix_3_m64,
                                            sz_fold_ascii_in_prefix_icelake_(source_vec.zmm, prefix_3_m64));
                    target += three_byte_length, source += three_byte_length, source_length -= three_byte_length;
                    continue;
                }
            }
        }

        // 4. Handle 4-byte sequences (emoji, rare scripts): detect lead bytes (11110xxx = F0-F7)
        {
            __mmask64 is_valid_four_byte_only_m64 = (is_four_byte_lead_m64 | is_cont_m64) & ~malformed_lead_m64;
            sz_size_t four_byte_length = sz_first_invalid_icelake_(is_valid_four_byte_only_m64, load_m64, chunk_size);

            // Don't split a 4-byte sequence: find first incomplete lead and truncate there.
            // Note: `>= 1` is an optimization - skips mask ops when nothing valid.
            if (four_byte_length >= 1) {
                __mmask64 all_leads_m64 = is_four_byte_lead_m64 & sz_u64_mask_until_(four_byte_length);
                __mmask64 safe_leads_m64 = four_byte_length >= 4 ? sz_u64_mask_until_(four_byte_length - 3) : 0;
                __mmask64 unsafe_leads_m64 = all_leads_m64 & ~safe_leads_m64;
                if (unsafe_leads_m64) four_byte_length = (int)_tzcnt_u64(unsafe_leads_m64);
            }

            if (four_byte_length >= 4) {
                // Check if all 4-byte chars are in non-folding ranges (emoji: second byte >= 0x9F)
                __m512i f0_second_bytes_u8x64 = _mm512_permutexvar_epi8(
                    _mm512_add_epi8(indices_u8x64, _mm512_set1_epi8(1)), source_vec.zmm);
                __mmask64 is_emoji_lead_m64 = _mm512_cmpge_epu8_mask(f0_second_bytes_u8x64,
                                                                     _mm512_set1_epi8((char)0x9F));
                __mmask64 prefix_4_m64 = sz_u64_mask_until_(four_byte_length);
                __mmask64 four_byte_leads_in_prefix_m64 = is_four_byte_lead_m64 & prefix_4_m64;

                // All 4-byte leads are emoji (second byte >= 0x9F) - no case folding needed
                if ((four_byte_leads_in_prefix_m64 & ~is_emoji_lead_m64) == 0) {
                    _mm512_mask_storeu_epi8(target, prefix_4_m64, source_vec.zmm);
                    target += four_byte_length, source += four_byte_length, source_length -= four_byte_length;
                    continue;
                }
            }
        }

        // Mixed content or expanding characters - process one character serially inline.
        // Fold only well-formed runes; copy malformed bytes (overlong, surrogate, out-of-range, truncated)
        // through unchanged one byte at a time, resyncing exactly like the serial reference.
        {
            sz_rune_t rune;
            sz_rune_length_t const rune_length = sz_rune_decode(source, source + source_length, &rune);
            if (rune_length == sz_rune_invalid_k) {
                *target++ = *source++;
                source_length -= 1;
                continue;
            }

            sz_rune_t folded_runes[3]; // Unicode case folding produces at most 3 runes
            sz_size_t folded_count = sz_unicode_fold_codepoint_(rune, folded_runes);
            for (sz_size_t rune_index = 0; rune_index != folded_count; ++rune_index)
                target += sz_rune_encode(folded_runes[rune_index], (sz_u8_t *)target);
            source += rune_length;
            source_length -= rune_length;
        }
    }

    sz_size_t const folded_length = (sz_size_t)(target - target_start);
    sz_assert_(folded_length <= source_full_length * 3 && "Folding grows one byte into three at most");
    sz_assert_no_overlap_(target_start, folded_length, source_start, source_full_length);
    return folded_length;
}

#if STRINGZILLA_TARGET_ICELAKE
#if STRINGZILLA_FAMILY_UTF8_UNCASED_FOLD

STRINGZILLA_API sz_status_t sz_utf8_uncased_fold_icelake(sz_cptr_t source, sz_size_t source_length, sz_ptr_t target,
                                                         sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_uncased_fold_icelake_(source, source_length, target);
    return sz_success_k;
}

/*  Undefine local helper macros to avoid namespace pollution */
#undef sz_is_ascii_upper_icelake_
#undef sz_fold_ascii_icelake_
#undef sz_fold_ascii_in_prefix_icelake_
#undef sz_transform_georgian_icelake_
#endif // STRINGZILLA_FAMILY_UTF8_UNCASED_FOLD

#endif // STRINGZILLA_TARGET_ICELAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_ICELAKE_
#endif // STRINGZILLA_ARCH_X8664_

#endif // STRINGZILLA_UTF8_UNCASED_FOLD_ICELAKE_H_
