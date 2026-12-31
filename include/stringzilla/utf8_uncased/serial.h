/**
 *  @file include/stringzilla/utf8_uncased/serial.h
 *  @author Ash Vardanian
 *  @date November 23, 2025
 *  @brief Uncased UTF-8 search, comparison & invariance checks: serial scaffolding.
 *
 *  @sa c/stringzilla/utf8_uncased.h
 */
#ifndef STRINGZILLA_UTF8_UNCASED_SERIAL_H_
#define STRINGZILLA_UTF8_UNCASED_SERIAL_H_

#include "stringzilla/types.h"                    // `sz_size_t`
#include "stringzilla/utf8_runes/serial.h"        // `sz_rune_decode_unchecked`
#include "stringzilla/utf8_uncased_fold/serial.h" // `sz_unicode_fold_codepoint_`
#include "stringzilla/find/serial.h"              // `sz_find_serial_`
#include "stringzilla/utf8_uncased/tables.h"      // `sz_utf8_uncased_runs_`

#ifdef __cplusplus
extern "C" {
#endif

/**
 *  @brief How a kernel folds the haystack it searches, one profile per script.
 *
 *  Some folds change a letter's length, so folding all of them would shuffle bytes in registers.
 *  A profile folds ASCII and the letters of its script that keep their length, in place, and raises
 *  an alarm on others its text may hold, which leaves the block to the serial scan. It misreads any
 *  other letter with a fold, so its kernel looks for a part of the needle none of those folds to.
 *
 *  The runes that rules out for each profile, and the alarms that matter to a needle, are generated
 *  from the folds and alarms themselves in @c utf8_uncased/tables.h.
 */
typedef enum {

    /** English and other ASCII text. Nothing raises an alarm, so its kernel can't look for letters
     *  like 's' and 'k', which 'ſ' and the Kelvin sign fold to. */
    sz_utf8_uncased_rune_ascii_invariant_k = 1,

    /**
     *  @brief Western European languages, like French, German, Spanish and Portuguese.
     *
     *  - Folds 'À'-'Þ' (C3 80-9E), all but '×'.
     *  - Alarms on 'ß', 'Ÿ', 'ſ', 'ẖ'-'ẞ' (E1 BA 96-9E), the Kelvin and Angstrom signs, and the
     *    block of ligatures like 'ﬁ' (EF AC).
     */
    sz_utf8_uncased_rune_safe_western_europe_k = 2,

    /**
     *  @brief Central European languages, like Polish, Czech and Hungarian, and Turkish.
     *
     *  - Folds 'À'-'Þ' (C3 80-9E), all but '×', and the pairs of Latin Extended-A (C4, C5).
     *  - Alarms on 'ß', 'İ', 'Ŀ', 'Ÿ', 'ſ', the letterlike symbols, with the Kelvin sign (E2 84),
     *    and the block of ligatures (EF AC).
     */
    sz_utf8_uncased_rune_safe_central_europe_k = 3,

    /**
     *  @brief Slavic languages in Cyrillic, like Russian, Ukrainian, Bulgarian and Serbian.
     *
     *  - Folds 'Ѐ'-'Я' (D0 80-AF), but not the extensions, like 'Ґ' (D2 90) or Kazakh 'Қ' (D2 9A).
     *  - Alarms on the historic variants 'ᲀ'-'ᲈ' (E1 B2 80-88).
     */
    sz_utf8_uncased_rune_safe_cyrillic_k = 4,

    /**
     *  @brief Modern Greek.
     *
     *  - Folds 'Ά'-'Ϋ' (CE 86-AB), 'ς' (CF 82) and the micro sign 'µ' (C2 B5).
     *  - Alarms on 'ΐ', 'ΰ', variants like 'ϐ' (CF 90-B5), archaic letters (CD), polytonic ones
     *    with all else E1 leads, and the letterlike symbols, with the Ohm sign (E2 84).
     */
    sz_utf8_uncased_rune_safe_greek_k = 5,

    /**
     *  @brief Armenian.
     *
     *  - Folds 'Ա'-'Ֆ' (D4 B1 to D5 96).
     *  - Alarms on 'և' (D6 87) and the block of ligatures like 'ﬓ' (EF AC).
     */
    sz_utf8_uncased_rune_safe_armenian_k = 6,

    /**
     *  @brief Vietnamese.
     *
     *  - Folds what the Central European profile does, 'Ơ', 'Ư' (C6 A0, C6 AF), and the pairs of
     *    Latin Extended Additional (E1 B8-BB).
     *  - Alarms on 'ß', 'ſ', 'ẖ'-'ẟ' (E1 BA 96-9F), the letterlike symbols, with the Kelvin sign
     *    (E2 84), and the block of ligatures (EF AC). RVV and WebAssembly add the letters under C4,
     *    C5 and C6 that fold to another lead.
     */
    sz_utf8_uncased_rune_safe_vietnamese_k = 7,

    /**
     *  @brief Georgian, whose modern letters 'ა'-'ჿ' (E1 83 90-BF) fold to themselves.
     *
     *  - Folds only ASCII.
     *  - Alarms on the capitals that fold to the modern letters (E1 B2), and on the church scripts
     *    (E1 82 A0-BF, E2 B4).
     */
    sz_utf8_uncased_rune_safe_georgian_k = 8,

    /** The needle has no cased codepoints, so an exact substring search finds every match. */
    sz_utf8_uncased_rune_invariant_k = 9,

    /** No SIMD profile fits the needle, so the search falls back to the serial kernel. */
    sz_utf8_uncased_rune_fallback_serial_k = 255,
} sz_utf8_uncased_rune_safety_profile_t;

#pragma region Case Invariance and Ordering

/**
 *  @brief Internal helper: checks if a single Unicode codepoint is case-agnostic.
 *
 *  A codepoint is case-agnostic if all of the following are true:
 *
 *  1. It folds to exactly itself (no transformation, no expansion)
 *  2. It does not belong to any bicameral (cased) script
 *  3. It does not appear in any case fold expansion as a target character
 *
 *  The third condition is critical. Consider 'ʾ' (U+02BE, CA BE):
 *
 *  - It has no case variant and folds to itself
 *  - However, 'ẚ' (U+1E9A, E1 BA 9A) → "aʾ" (U+0061 U+02BE, 61 CA BE)
 *  - A needle containing 'ʾ' must match at position 1 of the folded expansion of 'ẚ'
 *  - Binary search cannot handle this - it only sees 'ẚ' as a 3-byte sequence (E1 BA 9A)
 *  - Therefore 'ʾ' must not be treated as case-agnostic
 *
 *  This function implements the check via explicit range exclusions for all bicameral scripts and
 *  all Unicode blocks containing case fold expansion target characters.
 *
 *  @param[in] rune Unicode codepoint to check.
 *  @return @c sz_true_k if the codepoint is case-agnostic, @c sz_false_k otherwise.
 *
 *  @warning This is an internal function. Use @ref sz_utf8_find_cased_serial for string checking.
 *  @sa sz_utf8_find_cased_serial
 *  @sa sz_unicode_fold_codepoint_
 */
STRINGZILLA_CONSTEXPR sz_bool_t sz_rune_is_uncased_(sz_rune_t rune) {

    // Check if this rune participates in case folding
    sz_rune_t folded_runes[3];
    sz_size_t folded_count = sz_unicode_fold_codepoint_(rune, folded_runes);

    // If it expands or changes, it's not caseless
    if (folded_count != 1 || folded_runes[0] != rune) return sz_false_k;

    // Check if this rune is a lowercase target of some uppercase letter.
    // Lowercase letters that don't change when folded still participate in case
    // because uppercase versions fold TO them. We must mark entire bicameral
    // script ranges as "not caseless" to enable proper uncased matching.
    //
    // Important: Combining diacritical marks (U+0300-U+036F) can appear as non-first runes in
    // multi-rune case fold expansions. Example: ǰ (U+01F0) → j + ̌ (U+030C). A needle starting with
    // a combining caron could match inside such an expansion, so combining marks must not be
    // treated as case-agnostic.
    //
    // Bicameral scripts organized by UTF-8 lead byte for efficient checking:
    //
    // 1-byte sequences with upper and lower case (U+0000-007F): 00-7F
    if (rune >= 0x0041 && rune <= 0x005A) return sz_false_k; // Basic Latin (A-Z)
    if (rune >= 0x0061 && rune <= 0x007A) return sz_false_k; // Basic Latin (a-z)
    //
    // 2-byte sequences (U+0080-07FF): C2-DF lead bytes
    if (rune >= 0x00C0 && rune <= 0x00FF) return sz_false_k; // Latin-1 Supplement (À-ÿ)
    if (rune >= 0x0100 && rune <= 0x024F) return sz_false_k; // Latin Extended-A/B
    if (rune >= 0x0250 && rune <= 0x02AF) return sz_false_k; // IPA Extensions
    if (rune >= 0x02B0 && rune <= 0x02FF) return sz_false_k; // Spacing Modifier Letters (ʾ U+02BE appears in ẚ→aʾ)
    if (rune >= 0x0300 && rune <= 0x036F) return sz_false_k; // Combining Diacritical Marks (can appear in expansions!)
    if (rune >= 0x0370 && rune <= 0x03FF) return sz_false_k; // Greek and Coptic
    if (rune >= 0x0400 && rune <= 0x04FF) return sz_false_k; // Cyrillic
    if (rune >= 0x0500 && rune <= 0x052F) return sz_false_k; // Cyrillic Supplement
    if (rune >= 0x0531 && rune <= 0x0587) return sz_false_k; // Armenian (uppercase + lowercase + ligature)
    //
    // 3-byte sequences (U+0800-FFFF): E0-EF lead bytes
    if (rune >= 0x10A0 && rune <= 0x10FF) return sz_false_k; // Georgian (Asomtavruli + Mkhedruli)
    if (rune >= 0x13A0 && rune <= 0x13FD) return sz_false_k; // Cherokee (folds to uppercase!)
    if (rune >= 0x1C80 && rune <= 0x1C8F) return sz_false_k; // Cyrillic Extended-C
    if (rune >= 0x1C90 && rune <= 0x1CBF) return sz_false_k; // Georgian Extended (Mtavruli)
    if (rune == 0x1D79 || rune == 0x1D7D || rune == 0x1D8E)
        return sz_false_k; // Phonetic Extensions ᵹ ᵽ ᶎ (fold targets of Ᵹ U+A77D, Ᵽ U+2C63, Ᶎ U+A7C6)
    if (rune >= 0x1E00 && rune <= 0x1EFF) return sz_false_k; // Latin Extended Additional
    if (rune >= 0x1F00 && rune <= 0x1FFF) return sz_false_k; // Greek Extended
    if (rune == 0x214E) return sz_false_k;                   // ⅎ (fold target of Ⅎ U+2132)
    if (rune >= 0x2170 && rune <= 0x217F) return sz_false_k; // small Roman numerals (fold targets of U+2160-216F)
    if (rune == 0x2184) return sz_false_k;                   // ↄ (fold target of Ↄ U+2183)
    if (rune >= 0x24D0 && rune <= 0x24E9) return sz_false_k; // circled small Latin (fold targets of U+24B6-24CF)
    if (rune >= 0x2C00 && rune <= 0x2C5F) return sz_false_k; // Glagolitic
    if (rune >= 0x2C60 && rune <= 0x2C7F) return sz_false_k; // Latin Extended-C
    if (rune >= 0x2C80 && rune <= 0x2CFF) return sz_false_k; // Coptic
    if (rune >= 0x2D00 && rune <= 0x2D2F) return sz_false_k; // Georgian Supplement (Nuskhuri)
    if (rune >= 0x2DE0 && rune <= 0x2DFF) return sz_false_k; // Cyrillic Extended-A
    if (rune >= 0xA640 && rune <= 0xA69F) return sz_false_k; // Cyrillic Extended-B
    if (rune >= 0xA720 && rune <= 0xA7FF) return sz_false_k; // Latin Extended-D
    if (rune >= 0xAB30 && rune <= 0xAB6F) return sz_false_k; // Latin Extended-E
    if (rune >= 0xAB70 && rune <= 0xABBF) return sz_false_k; // Cherokee Supplement (lowercase)
    if (rune >= 0xFB00 && rune <= 0xFB06) return sz_false_k; // Alphabetic Presentation (ligatures)
    if (rune >= 0xFB13 && rune <= 0xFB17) return sz_false_k; // Armenian ligatures
    if (rune >= 0xFF21 && rune <= 0xFF5A) return sz_false_k; // Fullwidth Latin
    //
    // 4-byte sequences (U+10000-10FFFF): F0-F4 lead bytes
    if (rune >= 0x10400 && rune <= 0x1044F) return sz_false_k; // Deseret
    if (rune >= 0x104B0 && rune <= 0x104FF) return sz_false_k; // Osage
    if (rune >= 0x10570 && rune <= 0x105BF) return sz_false_k; // Vithkuqi
    if (rune >= 0x10780 && rune <= 0x107BF) return sz_false_k; // Latin Extended-F
    if (rune >= 0x10C80 && rune <= 0x10CFF) return sz_false_k; // Old Hungarian
    if (rune >= 0x10D70 && rune <= 0x10D85) return sz_false_k; // Garay small letters (fold targets of U+10D50-10D65)
    if (rune >= 0x118A0 && rune <= 0x118FF) return sz_false_k; // Warang Citi
    if (rune >= 0x16E40 && rune <= 0x16E9F) return sz_false_k; // Medefaidrin
    if (rune >= 0x16EBB && rune <= 0x16ED3) return sz_false_k; // Beria Erfe small letters (Unicode 17 fold targets)
    if (rune >= 0x1DF00 && rune <= 0x1DFFF) return sz_false_k; // Latin Extended-G
    if (rune >= 0x1E000 && rune <= 0x1E02F) return sz_false_k; // Glagolitic Supplement
    if (rune >= 0x1E030 && rune <= 0x1E08F) return sz_false_k; // Cyrillic Extended-D
    if (rune >= 0x1E900 && rune <= 0x1E95F) return sz_false_k; // Adlam

    return sz_true_k;
}

STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_find_cased_serial_(sz_cptr_t str, sz_size_t length) {
    sz_u8_t const *text_cursor = (sz_u8_t const *)str;
    sz_u8_t const *text_end = text_cursor + length;

    while (text_cursor < text_end) {
        sz_u8_t lead = *text_cursor;

        // ASCII fast path: only digits, punctuation, and control chars are caseless
        // A-Z (0x41-0x5A) and a-z (0x61-0x7A) participate in case folding
        if (sz_utf8_is_ascii_(lead)) {
            if ((lead >= 'A' && lead <= 'Z') || (lead >= 'a' && lead <= 'z')) return (sz_cptr_t)text_cursor;
            text_cursor++;
            continue;
        }

        // Multi-byte: decode and check. A byte that does not begin a well-formed codepoint is its own
        // 1-byte maximal subpart - it folds to itself, so it is caseless and never a violation; resync by one byte.
        sz_rune_t rune;
        sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)text_cursor, (sz_cptr_t)text_end, &rune);
        if (rune_length == sz_rune_invalid_k) {
            text_cursor++;
            continue;
        }
        if (sz_rune_is_uncased_(rune) == sz_false_k) return (sz_cptr_t)text_cursor;
        text_cursor += rune_length;
    }

    return STRINGZILLA_NULL_CHAR;
}

STRINGZILLA_INLINE sz_ordering_t sz_utf8_uncased_order_serial_(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b,
                                                               sz_size_t b_length) {
    sz_utf8_folded_iter_t a_iterator, b_iterator;
    sz_utf8_folded_iter_init_(&a_iterator, a, a_length);
    sz_utf8_folded_iter_init_(&b_iterator, b, b_length);

    sz_rune_t a_rune = 0,
              b_rune = 0; // Initialized to satisfy GCC's -Wmaybe-uninitialized; the iterators always set them.
    for (;;) {
        sz_bool_t pulled_from_a = sz_utf8_folded_iter_next_(&a_iterator, &a_rune);
        sz_bool_t pulled_from_b = sz_utf8_folded_iter_next_(&b_iterator, &b_rune);

        if (!pulled_from_a && !pulled_from_b) return sz_equal_k;
        if (!pulled_from_a) return sz_less_k;
        if (!pulled_from_b) return sz_greater_k;
        if (a_rune != b_rune) return sz_order_scalars_(a_rune, b_rune);
    }
}

#pragma endregion Case Invariance and Ordering

/** Pops the lowest candidate position from @p matches, returning its bit index: the scalar walk
 *  shared by every ISA probe filter, so vector kernels never materialize their own bit scans. */
STRINGZILLA_INLINE sz_size_t sz_utf8_uncased_pop_candidate_(sz_u64_t *matches) {
    sz_size_t const position = (sz_size_t)sz_u64_ctz(*matches);
    *matches &= *matches - 1;
    return position;
}

/** Per-codepoint Latin Extended-A fold deltas after a C4/C5 lead, indexed by the continuation
 *  byte's low 6 bits, <tt>text & 0x3F</tt>. Entry value is the in-place add: 0 = identity, 1 = fold by +1.
 *  The cross-block irregulars that the case-fold tables flag with 0x80 ('İ' C4 B0, 'Ŀ' C4 BF, 'Ÿ'
 *  C5 B8, 'ſ' C5 BF) are 0 here because the alarm routes them to the danger-zone handler, so the
 *  fold leaves them untouched. The parity matches explicit range checks but resolves in one
 *  @c vqtbl4q_u8 per lead family, verified against the serial reference in tests. */
static sz_u8_t const sz_utf8_uncased_central_c4_deltas_lut_[64] = {
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, // C4 80-8F: 'Ā'-'ď' even-parity pairs
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, // C4 90-9F
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, // C4 A0-AF
    0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, // C4 B0-BF: 'İ'/'ĸ'/'Ŀ' caseless or cross-block
};
static sz_u8_t const sz_utf8_uncased_central_c5_deltas_lut_[64] = {
    0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, // C5 80-8F: odd head, 'ŉ' (C5 89) irregular → 0
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, // C5 90-9F
    1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, // C5 A0-AF
    1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, // C5 B0-BF: 'Ÿ'/'ſ' cross-block → 0
};

/**
 *  @brief Monotonic-Greek second-byte fold deltas after a CE lead, indexed by <tt>text & 0x3F</tt>.
 *
 *  The per-rule range-check deltas, resolved in one @c vqtbl4q_u8: 'Ά' (86) +0x26, 'Έ'-'Ί' (88-8A)
 *  +0x25, 'Ύ'/'Ώ' (8E-8F) −1, 'Α'-'Ο' (91-9F) +0x20, 'Π'-'Ω' (A0-A9) and 'Ϊ'/'Ϋ' (AA-AB) −0x20. 'Ό'
 *  (8C) keeps its byte, as only its lead changes. The window at offset 64 flags the leads that
 *  promote from CE to CF, for the classes whose lowercase lands in CF.
 */
static sz_u8_t const sz_utf8_uncased_greek_ce_lut_[128] = {
    0,    0,    0,    0,    0,    0,    0x26, 0,
    0x25, 0x25, 0x25, 0,    0,    0,    0xFF, 0xFF, // CE 80-8F
    0,    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, // CE 90-9F
    0xE0, 0xE0, 0,    0xE0, 0xE0, 0xE0, 0xE0, 0xE0,
    0xE0, 0xE0, 0xE0, 0xE0, 0,    0,    0,    0, // CE A0-AF: U+03A2 is unassigned
    0,    0,    0,    0,    0,    0,    0,    0,
    0,    0,    0,    0,    0,    0,    0,    0, // CE B0-BF
    0,    0,    0,    0,    0,    0,    0,    0,
    0,    0,    0,    0,    1,    0,    1,    1, // CE 80-8F: 8C, 8E, 8F
    0,    0,    0,    0,    0,    0,    0,    0,
    0,    0,    0,    0,    0,    0,    0,    0, // CE 90-9F: stay under CE
    1,    1,    0,    1,    1,    1,    1,    1,
    1,    1,    1,    1,    0,    0,    0,    0, // CE A0-AB: promote
    0,    0,    0,    0,    0,    0,    0,    0,
    0,    0,    0,    0,    0,    0,    0,    0, // CE B0-BF
};
static sz_u8_t const *const sz_utf8_uncased_greek_ce_deltas_lut_ = sz_utf8_uncased_greek_ce_lut_ + 0;
static sz_u8_t const *const sz_utf8_uncased_greek_ce_promotes_lut_ = sz_utf8_uncased_greek_ce_lut_ + 64;

#pragma region Substring Search

/**
 *  @brief Verify head region uncasedly, iterating backward.
 *
 *  Walks backward from @p needle_end and @p haystack_end, comparing folded runes. Returns true if
 *  the needle region exhausts (matched), with haystack bytes consumed.
 *
 *  @param[in] needle_start Start of needle head region.
 *  @param[in] needle_end End of needle head region, where the safe window begins.
 *  @param[in] haystack_start Start of haystack, the lower bound for the backward scan.
 *  @param[in] haystack_end End of haystack head region, where the safe window was found.
 *  @param[out] match_length Haystack bytes consumed by this match.
 */
STRINGZILLA_CONSTEXPR sz_bool_t sz_utf8_uncased_verify_head_(sz_cptr_t needle_start, sz_cptr_t needle_end,
                                                             sz_cptr_t haystack_start, sz_cptr_t haystack_end,
                                                             sz_size_t *match_length) {

    // If needle head is empty, no haystack bytes needed
    if (needle_end <= needle_start) {
        *match_length = 0;
        return sz_true_k;
    }

    sz_utf8_folded_reverse_iter_t needle_riter, haystack_riter;
    sz_utf8_folded_reverse_iter_init_(&needle_riter, needle_start, needle_end);
    sz_utf8_folded_reverse_iter_init_(&haystack_riter, haystack_start, haystack_end);

    sz_rune_t needle_rune = 0, haystack_rune = 0;
    for (;;) {
        sz_bool_t have_needle = sz_utf8_folded_reverse_iter_prev_(&needle_riter, &needle_rune);

        // Needle exhausted - success! Unconsumed haystack runes are OK.
        // Example: "fi" matches suffix of "ﬃ" (folds to "ffi"), leaving first 'f' unused.
        if (!have_needle) {
            *match_length = (sz_size_t)(haystack_end - haystack_riter.ptr);
            return sz_true_k;
        }

        sz_bool_t have_haystack = sz_utf8_folded_reverse_iter_prev_(&haystack_riter, &haystack_rune);
        if (!have_haystack) return sz_false_k;
        if (needle_rune != haystack_rune) return sz_false_k;
    }
}

/**
 *  @brief Verify tail region uncasedly, iterating forward.
 *
 *  Walks forward, comparing folded runes. Returns true if the needle exhausts.
 *
 *  @param[in] needle_start Start of needle tail region.
 *  @param[in] needle_end End of needle tail region, equal to <tt>needle + needle_length</tt>.
 *  @param[in] haystack_start Start of haystack tail region.
 *  @param[in] haystack_end End of haystack, the upper bound for the forward scan.
 *  @param[out] match_length Haystack bytes consumed by this match.
 */
STRINGZILLA_CONSTEXPR sz_bool_t sz_utf8_uncased_verify_tail_(sz_cptr_t needle_start, sz_cptr_t needle_end,
                                                             sz_cptr_t haystack_start, sz_cptr_t haystack_end,
                                                             sz_size_t *match_length) {

    sz_size_t needle_length = (sz_size_t)(needle_end - needle_start);

    // Empty tail is trivially matched
    if (needle_length == 0) {
        *match_length = 0;
        return sz_true_k;
    }

    sz_utf8_folded_iter_t needle_iter, haystack_iter;
    sz_utf8_folded_iter_init_(&needle_iter, needle_start, needle_length);
    sz_utf8_folded_iter_init_(&haystack_iter, haystack_start, (sz_size_t)(haystack_end - haystack_start));

    sz_rune_t needle_rune = 0, haystack_rune = 0;
    for (;;) {
        sz_bool_t have_needle = sz_utf8_folded_iter_next_(&needle_iter, &needle_rune);

        if (!have_needle) {
            // Needle exhausted - success!
            *match_length = (sz_size_t)(haystack_iter.ptr - haystack_start);
            return sz_true_k;
        }

        sz_bool_t have_haystack = sz_utf8_folded_iter_next_(&haystack_iter, &haystack_rune);
        if (!have_haystack) return sz_false_k;
        if (needle_rune != haystack_rune) return sz_false_k;
    }
}

/** Whether @p needle matches from the rune @p skipped_runes of the folded letter at
 *  @p haystack_start on, like "ʾ" from the second rune of 'ẚ', in @p match_length bytes. */
STRINGZILLA_CONSTEXPR sz_bool_t sz_utf8_uncased_verify_from_rune_serial_( //
    sz_cptr_t needle, sz_size_t needle_length,                            //
    sz_cptr_t haystack_start, sz_cptr_t haystack_end,                     //
    sz_size_t skipped_runes, sz_size_t *match_length) {
    sz_rune_t needle_rune = 0, haystack_rune = 0;
    sz_utf8_folded_iter_t needle_iter, haystack_iter;
    sz_utf8_folded_iter_init_(&needle_iter, needle, needle_length);
    sz_utf8_folded_iter_init_(&haystack_iter, haystack_start, (sz_size_t)(haystack_end - haystack_start));
    for (; skipped_runes; --skipped_runes) sz_utf8_folded_iter_next_(&haystack_iter, &haystack_rune);
    while (sz_utf8_folded_iter_next_(&needle_iter, &needle_rune))
        if (!sz_utf8_folded_iter_next_(&haystack_iter, &haystack_rune) || needle_rune != haystack_rune)
            return sz_false_k;
    *match_length = (sz_size_t)(haystack_iter.ptr - haystack_start);
    return sz_true_k;
}

/**
 *  @brief Drops the first letter of a match if its last letter folds on to complete one more.
 *
 *  In "sß" the needle "ss" occurs from the 's' and inside the 'ß', and only the latter span holds
 *  no smaller match. The last letter must repeat a rune in its fold, as only 'ß', 'ẞ', 'ﬀ', 'ﬃ' and
 *  'ﬄ' do, so its last two bytes rule out nearly every match. No fold in Unicode lets a match
 *  shrink by more than one letter.
 *
 *  @param[in] match Start of a match.
 *  @param[in,out] match_length Length of the match in bytes.
 *  @return Start of the tightest match within the given one.
 */
STRINGZILLA_CONSTEXPR sz_cptr_t sz_utf8_uncased_tighten_match_serial_(sz_cptr_t needle, sz_size_t needle_length,
                                                                      sz_cptr_t match, sz_size_t *match_length) {
    if (*match_length < 3 || sz_utf8_is_ascii_((sz_u8_t)match[*match_length - 1])) return match;
    switch ((sz_u8_t)match[*match_length - 2] << 8 | (sz_u8_t)match[*match_length - 1]) {
    case 0xC39F: // 'ß' (C3 9F)
    case 0xBA9E: // 'ẞ' (E1 BA 9E)
    case 0xAC80: // 'ﬀ' (EF AC 80)
    case 0xAC83: // 'ﬃ' (EF AC 83)
    case 0xAC84: // 'ﬄ' (EF AC 84)
        break;
    default: return match;
    }

    sz_rune_t rune = 0;
    sz_size_t shorter = 0;
    sz_rune_length_t first = sz_rune_decode(match, match + *match_length, &rune);
    if (first == sz_rune_invalid_k) first = sz_rune_1byte_k;
    if (!sz_utf8_uncased_verify_tail_(needle, needle + needle_length, match + first, match + *match_length, &shorter))
        return match;
    *match_length = shorter;
    return match + first;
}

/**
 *  @brief Verify a complete match around a SIMD-detected window.
 *
 *  Verifies two regions: "head" before the window and "tail" after it. The middle part may still be
 *  partly unprocessed if it is larger than the "folded slice" of the needle; it is handled as part
 *  of the "tail", and @p needle_tail_bytes must be calculated accordingly.
 *
 *  @param[in] haystack Haystack start pointer, arbitrary case.
 *  @param[in] haystack_length Haystack length in bytes.
 *  @param[in] needle Needle start pointer, arbitrary case.
 *  @param[in] needle_length Needle length in bytes.
 *  @param[in] haystack_matched_offset Start offset of matched safe window in haystack in bytes.
 *  @param[in] haystack_matched_length Length of matched safe window in haystack in bytes.
 *  @param[in] needle_head_bytes Start of matched safe window in needle in bytes.
 *  @param[in] needle_tail_bytes Number of bytes in the needle remaining after the matched part.
 *  @param[out] match_length Total length of the verified match in haystack bytes.
 *  @return Match start pointer, or @c STRINGZILLA_NULL_CHAR if validation fails.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_uncased_verify_match_(             //
    sz_cptr_t haystack, sz_size_t haystack_length,                        //
    sz_cptr_t needle, sz_size_t needle_length,                            //
    sz_size_t haystack_matched_offset, sz_size_t haystack_matched_length, //
    sz_size_t needle_head_bytes, sz_size_t needle_tail_bytes,             //
    sz_size_t *match_length) {

    sz_cptr_t needle_end = needle + needle_length;
    sz_cptr_t haystack_end = haystack + haystack_length;

    // Verify head using backward iterators
    sz_size_t head_match_length = 0;
    if (needle_head_bytes)
        if (!sz_utf8_uncased_verify_head_(                    //
                needle, needle + needle_head_bytes,           // needle head region
                haystack, haystack + haystack_matched_offset, // haystack head region
                &head_match_length))
            return STRINGZILLA_NULL_CHAR;

    // Verify tail using forward iterators
    sz_size_t tail_match_length = 0;
    sz_cptr_t haystack_tail_start = haystack + haystack_matched_offset + haystack_matched_length;
    if (needle_tail_bytes)
        if (!sz_utf8_uncased_verify_tail_(                              //
                needle + needle_length - needle_tail_bytes, needle_end, // needle tail region
                haystack_tail_start, haystack_end,                      // haystack tail region
                &tail_match_length))
            return STRINGZILLA_NULL_CHAR;

    *match_length = head_match_length + haystack_matched_length + tail_match_length;
    return sz_utf8_uncased_tighten_match_serial_(needle, needle_length,
                                                 haystack + haystack_matched_offset - head_match_length, match_length);
}

/**
 *  @brief Hash-free uncased search for needles that fold to exactly 1 rune.
 *
 *  Examples: 'a', 'A', 'б', 'Б', but not 'ß' (U+00DF, C3 9F) → "ss", which is 2 runes.
 *
 *  Single-pass algorithm: parses each source rune, folds it, checks if it produces exactly one rune
 *  matching the target. No iterator overhead, no verification needed.
 *
 *  @param[in] haystack Pointer to the haystack string to search within.
 *  @param[in] haystack_length Length of the haystack in bytes.
 *  @param[in] needle_folded The single folded rune to search for.
 *  @param[out] match_length Length of the matched rune in haystack bytes on success.
 *  @return Pointer to the first matching rune, or @c STRINGZILLA_NULL_CHAR if not found.
 */
STRINGZILLA_CONSTEXPR sz_cptr_t sz_utf8_uncased_search_1folded_serial_( //
    sz_cptr_t haystack, sz_size_t haystack_length,                      //
    sz_rune_t needle_folded, sz_size_t *match_length) {

    sz_cptr_t const haystack_end = haystack + haystack_length;

    // Each haystack rune may fold in up to 3 runes
    sz_rune_t haystack_rune;
    sz_rune_length_t haystack_rune_length;

    // If we simply initialize the runes for zero, the code will break
    // when the needle itself is the NUL character
    sz_rune_t haystack_folded_runes[3] = {~needle_folded};
    while (haystack < haystack_end) {
        // A byte that does not begin a well-formed codepoint folds to itself and matches byte-for-byte;
        // resync by one byte. Fill the unused fold slots with sentinels so they never false-match.
        haystack_rune_length = sz_rune_decode(haystack, haystack_end, &haystack_rune);
        if (haystack_rune_length == sz_rune_invalid_k) {
            haystack_folded_runes[0] = sz_rune_malformed_byte_((sz_u8_t)*haystack);
            haystack_folded_runes[1] = ~needle_folded;
            haystack_folded_runes[2] = ~needle_folded;
            haystack_rune_length = sz_rune_1byte_k;
        }
        else { sz_unicode_fold_codepoint_(haystack_rune, haystack_folded_runes); }

        // Perform branchless equality check via arithmetic
        sz_u32_t has_match =                              //
            (haystack_folded_runes[0] == needle_folded) + //
            (haystack_folded_runes[1] == needle_folded) + //
            (haystack_folded_runes[2] == needle_folded);

        if (has_match) {
            *match_length = haystack_rune_length;
            return haystack;
        }

        haystack += haystack_rune_length;
    }

    *match_length = 0;
    return STRINGZILLA_NULL_CHAR;
}

/**
 *  @brief Verifies the needle anchored at folded rune @p anchor_index of a danger-zone codepoint.
 *
 *  The codepoint starts at @p danger_cursor. Anchoring on rune zero starts on a codepoint boundary,
 *  which the shared validator already handles. Past that, the runes of this one codepoint on either
 *  side of the anchor never reach a folded iterator, as the iterators step over the codepoint
 *  whole, so they are compared against the image directly.
 *
 *  @param[in] haystack_folded_runes The codepoint's folded image; @p anchor_index selects the rune
 *      to anchor on.
 *  @return Match start, or @c STRINGZILLA_NULL_CHAR when this anchor carries no match.
 */
STRINGZILLA_CONSTEXPR sz_cptr_t sz_utf8_uncased_verify_at_folded_rune_(            //
    sz_cptr_t haystack, sz_size_t haystack_length,                                 //
    sz_cptr_t needle, sz_size_t needle_length,                                     //
    sz_cptr_t danger_cursor, sz_size_t haystack_rune_length,                       //
    sz_rune_t const *haystack_folded_runes, sz_size_t haystack_folded_runes_count, //
    sz_size_t anchor_index,                                                        //
    sz_rune_t needle_first_safe_folded_rune,                                       //
    sz_size_t needle_first_safe_folded_rune_offset,                                //
    sz_size_t *match_length) {

    sz_cptr_t const haystack_end = haystack + haystack_length;

    if (anchor_index == 0)
        return sz_utf8_uncased_verify_match_(                     //
            haystack, haystack_length,                            //
            needle, needle_length,                                //
            (sz_size_t)(danger_cursor - haystack), 0,             // No pre-matched middle
            needle_first_safe_folded_rune_offset,                 //
            needle_length - needle_first_safe_folded_rune_offset, // Verify everything after head serially
            match_length);

    sz_cptr_t haystack_match_start = 0, haystack_match_end = 0;

    // Walk the needle head backwards against the haystack before the danger zone began.
    sz_rune_t needle_riter_rune = 0, haystack_riter_rune = 0;
    sz_utf8_folded_reverse_iter_t needle_riter, haystack_riter;
    sz_utf8_folded_reverse_iter_init_(&needle_riter, needle, needle + needle_first_safe_folded_rune_offset);
    sz_utf8_folded_reverse_iter_init_(&haystack_riter, haystack, danger_cursor);

    // This codepoint's own runes before the anchor, newest first.
    for (sz_size_t before = anchor_index; before-- > 0;) {
        if (!sz_utf8_folded_reverse_iter_prev_(&needle_riter, &needle_riter_rune)) break;
        if (needle_riter_rune != haystack_folded_runes[before]) return STRINGZILLA_NULL_CHAR;
    }

    for (;;) {
        // Needle exhausted - success!
        if (!sz_utf8_folded_reverse_iter_prev_(&needle_riter, &needle_riter_rune)) {
            haystack_match_start = haystack_riter.ptr;
            break;
        }
        if (!sz_utf8_folded_reverse_iter_prev_(&haystack_riter, &haystack_riter_rune)) return STRINGZILLA_NULL_CHAR;
        if (needle_riter_rune != haystack_riter_rune) return STRINGZILLA_NULL_CHAR;
    }

    // Walk the needle tail forwards from the safe window's start.
    sz_rune_t needle_iter_rune = 0, haystack_iter_rune = 0;
    sz_utf8_folded_iter_t needle_iter, haystack_iter;
    sz_utf8_folded_iter_init_(&needle_iter, needle + needle_first_safe_folded_rune_offset,
                              needle_length - needle_first_safe_folded_rune_offset);
    sz_utf8_folded_iter_init_(&haystack_iter, danger_cursor + haystack_rune_length,
                              (sz_size_t)(haystack_end - (danger_cursor + haystack_rune_length)));

    // Pop the `needle_first_safe_folded_rune` from the forward iterator
    {
        sz_bool_t have_needle = sz_utf8_folded_iter_next_(&needle_iter, &needle_iter_rune);
        sz_assert_(have_needle && needle_iter_rune == needle_first_safe_folded_rune);
        sz_unused_(have_needle);
    }

    // This codepoint's own runes after the anchor, oldest first.
    for (sz_size_t after = anchor_index + 1; after < haystack_folded_runes_count; ++after) {
        if (!sz_utf8_folded_iter_next_(&needle_iter, &needle_iter_rune)) break;
        if (needle_iter_rune != haystack_folded_runes[after]) return STRINGZILLA_NULL_CHAR;
    }

    for (;;) {
        // Needle exhausted - success!
        if (!sz_utf8_folded_iter_next_(&needle_iter, &needle_iter_rune)) {
            haystack_match_end = haystack_iter.ptr;
            break;
        }
        if (!sz_utf8_folded_iter_next_(&haystack_iter, &haystack_iter_rune)) return STRINGZILLA_NULL_CHAR;
        if (needle_iter_rune != haystack_iter_rune) return STRINGZILLA_NULL_CHAR;
    }

    if (haystack_match_start == 0 || haystack_match_end == 0) return STRINGZILLA_NULL_CHAR;
    *match_length = (sz_size_t)(haystack_match_end - haystack_match_start);
    return sz_utf8_uncased_tighten_match_serial_(needle, needle_length, haystack_match_start, match_length);
}

/**
 *  @brief Search a "danger zone" region using 1-folded candidate search and validation.
 *
 *  When SIMD kernels detect potentially problematic bytes (ligatures, Greek Extended, etc.), they
 *  fall back to this serial search within the affected chunk. This function:
 *
 *  1. Extracts the first folded rune from the needle's safe window
 *  2. Searches for candidates matching that rune
 *  3. Validates each candidate using the full verification pipeline
 *
 *  @param[in] haystack Full haystack string, arbitrary case.
 *  @param[in] haystack_length Full haystack length in bytes.
 *  @param[in] needle Full needle string, arbitrary case.
 *  @param[in] needle_length Full needle length.
 *  @param[in] danger_cursor Start of the danger zone region to search.
 *  @param[in] danger_length Length of the danger zone region in bytes.
 *  @param[in] needle_first_safe_folded_rune The first rune of the safe window, folded.
 *  @param[in] needle_first_safe_folded_rune_offset Offset of the safe window within the needle.
 *  @param[out] match_length Haystack bytes consumed by the match.
 *  @return Pointer to match start, or @c STRINGZILLA_NULL_CHAR if not found in this region.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_uncased_search_in_danger_zone_( //
    sz_cptr_t haystack, sz_size_t haystack_length,                     //
    sz_cptr_t needle, sz_size_t needle_length,                         //
    sz_cptr_t danger_cursor, sz_size_t danger_length,                  //
    sz_rune_t needle_first_safe_folded_rune,                           //
    sz_size_t needle_first_safe_folded_rune_offset,                    //
    sz_size_t *match_length) {

    sz_cptr_t const haystack_end = haystack + haystack_length;
    sz_cptr_t const danger_end = sz_min_of_two(danger_cursor + danger_length, haystack_end);
    while (danger_cursor < danger_end) {

        // Skip continuation bytes - they are mid-sequence, not valid rune starts.
        // Without this check, a continuation byte like 0xBA could be misinterpreted as U+00BA (º),
        // causing false matches when the danger zone starts mid-character.
        sz_u8_t lead_byte = *(sz_u8_t const *)danger_cursor;
        if (sz_utf8_is_continuation_(lead_byte)) {
            danger_cursor++;
            continue;
        }

        // The following part is practically the unpacked variant of `sz_utf8_uncased_search_1folded_serial_`,
        // that finds the first occurrence of the `needle_first_safe_folded_rune` haystack. The issue is that each one
        // `haystack_rune` may unpack into multiple `haystack_folded_runes`.
        sz_rune_t haystack_rune;
        sz_rune_length_t haystack_rune_length;
        sz_rune_t haystack_folded_runes[3] = {~needle_first_safe_folded_rune};
        // A byte that does not begin a well-formed codepoint folds to itself and resyncs by one byte.
        haystack_rune_length = sz_rune_decode(danger_cursor, haystack_end, &haystack_rune);
        sz_size_t haystack_folded_runes_count;
        if (haystack_rune_length == sz_rune_invalid_k) {
            haystack_folded_runes[0] = sz_rune_malformed_byte_((sz_u8_t)*danger_cursor);
            haystack_folded_runes_count = 1;
            haystack_rune_length = sz_rune_1byte_k;
        }
        else { haystack_folded_runes_count = sz_unicode_fold_codepoint_(haystack_rune, haystack_folded_runes); }

        // The needle's anchor may sit at any rune of this codepoint's folded image, and a candidate that
        // fails only rules out that rune - the next one is still open.
        for (sz_size_t anchor_index = 0; anchor_index < haystack_folded_runes_count; ++anchor_index) {
            if (haystack_folded_runes[anchor_index] != needle_first_safe_folded_rune) continue;
            sz_cptr_t const match = sz_utf8_uncased_verify_at_folded_rune_( //
                haystack, haystack_length,                                  //
                needle, needle_length,                                      //
                danger_cursor, (sz_size_t)haystack_rune_length,             //
                haystack_folded_runes, haystack_folded_runes_count,         //
                anchor_index,                                               //
                needle_first_safe_folded_rune,                              //
                needle_first_safe_folded_rune_offset,                       //
                match_length);
            if (match) return match;
        }

        // Move to next candidate
        danger_cursor += haystack_rune_length;
    }

    return STRINGZILLA_NULL_CHAR;
}

/**
 *  @brief Hash-free uncased search for needles that fold to exactly 2 runes.
 *
 *  Examples: 'ab', 'AB', 'ß' (U+00DF) → "ss", 'ﬁ' (U+FB01) → "fi".
 *
 *  Single-pass sliding window over the folded rune stream. Handles expansions by buffering folded
 *  runes from each source and tracking source boundaries.
 *
 *  @param[in] haystack Pointer to the haystack string to search within.
 *  @param[in] haystack_length Length of the haystack in bytes.
 *  @param[in] first_needle_folded First folded rune of the 2-rune needle.
 *  @param[in] second_needle_folded Second folded rune of the 2-rune needle.
 *  @param[out] match_length Length of the matched region in haystack bytes on success.
 *  @return Pointer to the first match, or @c STRINGZILLA_NULL_CHAR if not found.
 */
STRINGZILLA_CONSTEXPR sz_cptr_t sz_utf8_uncased_search_2folded_serial_( //
    sz_cptr_t haystack, sz_size_t haystack_length,                      //
    sz_rune_t first_needle_folded, sz_rune_t second_needle_folded, sz_size_t *match_length) {

    sz_cptr_t const haystack_end = haystack + haystack_length;

    sz_rune_t haystack_rune;
    sz_rune_length_t haystack_rune_length;

    // Source-codepoint begin pointer for the single history slot (slot [0]). It is never read
    // until at least one codepoint has been processed, because the sentinel `~first_needle_folded`
    // in slot [0] can never equal `first_needle_folded`, so `match_at_01` is 0 on the first step.
    sz_cptr_t first_history_source_begin = haystack;

    // If we simply initialize the runes for zero, the code will break
    // when the needle itself is the NUL character
    sz_rune_t haystack_folded_runes[4] = {~first_needle_folded};
    while (haystack < haystack_end) {
        // A byte that does not begin a well-formed codepoint folds to itself and resyncs by one byte.
        haystack_rune_length = sz_rune_decode(haystack, haystack_end, &haystack_rune);

        // Pre-fill positions [2] and [3] with sentinels before folding.
        // The fold will overwrite positions it uses; unused positions keep the sentinel.
        // This branchlessly prevents stale data from causing false matches.
        sz_rune_t sentinel = ~second_needle_folded;
        haystack_folded_runes[2] = sentinel;
        haystack_folded_runes[3] = sentinel;
        // Export into the last 3 rune entries of the 4-element array,
        // keeping the first position with historical data untouched
        sz_size_t folded_count;
        if (haystack_rune_length == sz_rune_invalid_k) {
            haystack_folded_runes[1] = sz_rune_malformed_byte_((sz_u8_t)*haystack);
            folded_count = 1;
            haystack_rune_length = sz_rune_1byte_k;
        }
        else { folded_count = sz_unicode_fold_codepoint_(haystack_rune, haystack_folded_runes + 1); }

        // Perform branchless equality check via arithmetic
        sz_u32_t has_match_f0 = first_needle_folded == haystack_folded_runes[0];
        sz_u32_t has_match_f1 = first_needle_folded == haystack_folded_runes[1];
        sz_u32_t has_match_f2 = first_needle_folded == haystack_folded_runes[2];
        sz_u32_t has_match_s1 = second_needle_folded == haystack_folded_runes[1];
        sz_u32_t has_match_s2 = second_needle_folded == haystack_folded_runes[2];
        sz_u32_t has_match_s3 = second_needle_folded == haystack_folded_runes[3];

        // Branchless match detection: each product is 0 or 1
        sz_u32_t match_at_01 = has_match_f0 * has_match_s1;
        sz_u32_t match_at_12 = has_match_f1 * has_match_s2;
        sz_u32_t match_at_23 = has_match_f2 * has_match_s3;
        sz_u32_t has_match = match_at_01 + match_at_12 + match_at_23;

        if (has_match) {
            // The first matched rune is in history slot [0] only for `match_at_01`; for `match_at_12`
            // and `match_at_23` it is in the current codepoint, so those are tighter. The last
            // matched rune is always within the current codepoint, so the match always ends at the
            // current codepoint's end.
            sz_cptr_t match_begin = match_at_12 + match_at_23 ? haystack : first_history_source_begin;
            sz_cptr_t match_end = haystack + haystack_rune_length;
            *match_length = (sz_size_t)(match_end - match_begin);
            return match_begin;
        }

        // The history slot is always fed by the codepoint just processed.
        haystack_folded_runes[0] = haystack_folded_runes[folded_count];
        first_history_source_begin = haystack;
        haystack += haystack_rune_length;
    }

    *match_length = 0;
    return STRINGZILLA_NULL_CHAR;
}

/**
 *  @brief Hash-free uncased search for needles that fold to exactly 3 runes.
 *
 *  Examples: 'abc', 'ABC', "aß" → "ass", "ﬁa" (U+FB01) → "fia".
 *
 *  Single-pass sliding window of 3 folded runes over the haystack's folded stream. Handles
 *  expansions by buffering folded runes and tracking source boundaries.
 *
 *  @param[in] haystack Pointer to the haystack string to search within.
 *  @param[in] haystack_length Length of the haystack in bytes.
 *  @param[in] first_needle_folded First folded rune of the 3-rune needle.
 *  @param[in] second_needle_folded Second folded rune of the 3-rune needle.
 *  @param[in] third_needle_folded Third folded rune of the 3-rune needle.
 *  @param[out] match_length Length of the matched region in haystack bytes on success.
 *  @return Pointer to the first match, or @c STRINGZILLA_NULL_CHAR if not found.
 */
STRINGZILLA_CONSTEXPR sz_cptr_t sz_utf8_uncased_search_3folded_serial_( //
    sz_cptr_t haystack, sz_size_t haystack_length,                      //
    sz_rune_t first_needle_folded, sz_rune_t second_needle_folded, sz_rune_t third_needle_folded,
    sz_size_t *match_length) {

    sz_cptr_t const haystack_end = haystack + haystack_length;

    sz_rune_t haystack_rune;
    sz_rune_length_t haystack_rune_length;

    // Source-codepoint begin pointers for the two history slots ([0] and [1]). Never read until the
    // corresponding slot holds a real (non-sentinel) rune, because the sentinels in slots [0],[1] can
    // never match their needle runes.
    sz_cptr_t history_source_begin[2] = {haystack, haystack};

    // Initialize historical slots with sentinels that can never match their respective needle positions
    // This prevents false matches on first iterations when history is not yet populated
    sz_rune_t haystack_folded_runes[5] = {~first_needle_folded, ~second_needle_folded, 0, 0, 0};
    while (haystack < haystack_end) {
        // A byte that does not begin a well-formed codepoint folds to itself and resyncs by one byte.
        haystack_rune_length = sz_rune_decode(haystack, haystack_end, &haystack_rune);

        // Pre-fill positions [3] and [4] with sentinels before folding.
        // The fold will overwrite positions it uses; unused positions keep the sentinel.
        // This branchlessly prevents stale data from causing false matches.
        sz_rune_t sentinel = ~third_needle_folded;
        haystack_folded_runes[3] = sentinel;
        haystack_folded_runes[4] = sentinel;
        // Export into the last 3 rune entries of the 5-element array,
        // keeping the first two positions with historical data untouched
        sz_size_t folded_count;
        if (haystack_rune_length == sz_rune_invalid_k) {
            haystack_folded_runes[2] = sz_rune_malformed_byte_((sz_u8_t)*haystack);
            folded_count = 1;
            haystack_rune_length = sz_rune_1byte_k;
        }
        else { folded_count = sz_unicode_fold_codepoint_(haystack_rune, haystack_folded_runes + 2); }

        // Perform branchless equality check via arithmetic
        sz_u32_t has_match_f0 = first_needle_folded == haystack_folded_runes[0];
        sz_u32_t has_match_f1 = first_needle_folded == haystack_folded_runes[1];
        sz_u32_t has_match_f2 = first_needle_folded == haystack_folded_runes[2];
        sz_u32_t has_match_s1 = second_needle_folded == haystack_folded_runes[1];
        sz_u32_t has_match_s2 = second_needle_folded == haystack_folded_runes[2];
        sz_u32_t has_match_s3 = second_needle_folded == haystack_folded_runes[3];
        sz_u32_t has_match_t2 = third_needle_folded == haystack_folded_runes[2];
        sz_u32_t has_match_t3 = third_needle_folded == haystack_folded_runes[3];
        sz_u32_t has_match_t4 = third_needle_folded == haystack_folded_runes[4];

        // Branchless match detection: each product is 0 or 1
        sz_u32_t match_at_012 = has_match_f0 * has_match_s1 * has_match_t2;
        sz_u32_t match_at_123 = has_match_f1 * has_match_s2 * has_match_t3;
        sz_u32_t match_at_234 = has_match_f2 * has_match_s3 * has_match_t4;
        sz_u32_t has_match = match_at_012 + match_at_123 + match_at_234;

        if (has_match) {
            // First matched rune slot: [0] for `match_at_012`, [1] for `match_at_123` (both history),
            // [2] for `match_at_234` (the current codepoint), and the latest is the tightest. The
            // last matched rune is always within the current codepoint, so the match always ends at
            // the current codepoint's end.
            sz_cptr_t match_begin;
            if (match_at_234) match_begin = haystack;
            else if (match_at_123) match_begin = history_source_begin[1];
            else match_begin = history_source_begin[0];
            sz_cptr_t match_end = haystack + haystack_rune_length;
            *match_length = (sz_size_t)(match_end - match_begin);
            return match_begin;
        }

        // Mirror the folded-rune shift for the per-slot source-begin pointers.
        if (folded_count >= 2) {
            // Both new history runes come from the current codepoint.
            haystack_folded_runes[0] = haystack_folded_runes[folded_count];
            haystack_folded_runes[1] = haystack_folded_runes[folded_count + 1];
            history_source_begin[0] = haystack;
            history_source_begin[1] = haystack;
        }
        else {
            sz_assert_(folded_count == 1);
            // Slot [0] inherits old slot [1]; slot [1] takes the current codepoint.
            haystack_folded_runes[0] = haystack_folded_runes[1];
            haystack_folded_runes[1] = haystack_folded_runes[2];
            history_source_begin[0] = history_source_begin[1];
            history_source_begin[1] = haystack;
        }

        haystack += haystack_rune_length;
    }

    *match_length = 0;
    return STRINGZILLA_NULL_CHAR;
}

STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_uncased_search_serial_( //
    sz_cptr_t haystack, sz_size_t haystack_length,             //
    sz_cptr_t needle, sz_size_t needle_length,                 //
    sz_utf8_uncased_needle_t const *needle_metadata, sz_size_t *match_length) {

    if (needle_length == 0) {
        *match_length = 0;
        return haystack;
    }

    if (needle_metadata->script == sz_utf8_uncased_rune_invariant_k) {
        sz_cptr_t result = sz_find_serial_(haystack, haystack_length, needle, needle_length);
        if (result) {
            *match_length = needle_length;
            return result;
        }
        *match_length = 0;
        return STRINGZILLA_NULL_CHAR;
    }

    // For short needles (up to 12 bytes which can fold to at most ~6 runes), try hash-free search.
    // We fold the needle first and dispatch based on the folded rune count.
    // This avoids ring buffer setup, hash multiplier computation, and rolling hash updates.
    if (needle_length <= 12) {
        sz_rune_t folded_runes[4]; // 4th slot accessed before loop exit
        sz_size_t folded_count = 0;
        sz_utf8_folded_iter_t iter;
        sz_utf8_folded_iter_init_(&iter, needle, needle_length);
        sz_rune_t rune;
        while (folded_count < 4 && sz_utf8_folded_iter_next_(&iter, &rune)) folded_runes[folded_count++] = rune;

        // Dispatch based on folded rune count
        switch (folded_count) {
        case 1:
            return sz_utf8_uncased_search_1folded_serial_( //
                haystack, haystack_length,                 //
                folded_runes[0], match_length);
        case 2:
            return sz_utf8_uncased_search_2folded_serial_( //
                haystack, haystack_length,                 //
                folded_runes[0], folded_runes[1], match_length);
        case 3:
            return sz_utf8_uncased_search_3folded_serial_( //
                haystack, haystack_length,                 //
                folded_runes[0], folded_runes[1], folded_runes[2], match_length);
        default: break; // 4+ folded runes: fall through to Rabin-Karp
        }
    }

    sz_size_t const ring_capacity = 32;
    sz_rune_t needle_runes[32];
    sz_size_t needle_prefix_count = 0;
    sz_u64_t needle_hash = 0;
    {
        sz_utf8_folded_iter_t needle_iter;
        sz_utf8_folded_iter_init_(&needle_iter, needle, needle_length);
        sz_rune_t rune;
        while (needle_prefix_count < ring_capacity && sz_utf8_folded_iter_next_(&needle_iter, &rune)) {
            needle_runes[needle_prefix_count++] = rune;
            needle_hash = needle_hash * 257 + rune;
        }
    }
    if (!needle_prefix_count) {
        *match_length = 0;
        return STRINGZILLA_NULL_CHAR;
    }

    sz_u64_t hash_multiplier = 1;
    for (sz_size_t lane_index = 1; lane_index < needle_prefix_count; ++lane_index) hash_multiplier *= 257;

    sz_rune_t window_runes[32];
    sz_cptr_t window_sources[32];     // Byte position of character that produced each window rune
    sz_size_t window_skip_counts[32]; // Runes to skip from first character's expansion
    sz_size_t ring_head = 0;
    sz_u64_t window_hash = 0;
    sz_utf8_folded_iter_t haystack_iter;
    sz_utf8_folded_iter_init_(&haystack_iter, haystack, haystack_length);

    sz_cptr_t window_start = haystack;
    sz_cptr_t current_source = haystack;
    sz_size_t current_skip = 0;
    sz_size_t window_count = 0;

    while (window_count < needle_prefix_count) {
        sz_cptr_t pre_advance_cursor = haystack_iter.ptr;
        sz_rune_t rune;
        if (!sz_utf8_folded_iter_next_(&haystack_iter, &rune)) break;
        window_runes[window_count] = rune;
        // Update source and skip only when starting a new character (not mid-expansion)
        if (haystack_iter.pending_index <= 1 || haystack_iter.pending_count == 0) {
            current_source = pre_advance_cursor;
            current_skip = 0;
        }
        window_sources[window_count] = current_source;
        window_skip_counts[window_count] = current_skip;
        window_hash = window_hash * 257 + rune;
        window_count++;
        // For next rune from same expansion, increment skip
        if (haystack_iter.pending_index > 0 && haystack_iter.pending_index < haystack_iter.pending_count)
            current_skip = haystack_iter.pending_index;
    }
    if (window_count < needle_prefix_count) {
        *match_length = 0;
        return STRINGZILLA_NULL_CHAR;
    }

    for (;;) {
        if (window_hash == needle_hash) {
            // The ring buffer is a circular array where `ring_head` points to the oldest (first) element.
            // A naive approach would use `window_runes[(ring_head + i) % needle_prefix_count]` for each comparison,
            // but modulo is expensive. Instead, we compare in two contiguous segments:
            //   - First segment:  window_runes[ring_head..needle_prefix_count) maps to needle_runes[0..first_segment)
            //   - Second segment: window_runes[0..ring_head) maps to needle_runes[first_segment..needle_prefix_count)
            sz_size_t first_segment = needle_prefix_count - ring_head;
            sz_size_t mismatches = 0;
            for (sz_size_t lane_index = 0; lane_index < first_segment; ++lane_index)
                mismatches += window_runes[ring_head + lane_index] != needle_runes[lane_index];
            for (sz_size_t lane_index = 0; lane_index < ring_head; ++lane_index)
                mismatches += window_runes[lane_index] != needle_runes[first_segment + lane_index];

            if (!mismatches && sz_utf8_uncased_verify_from_rune_serial_( //
                                   needle, needle_length, window_start, haystack + haystack_length,
                                   window_skip_counts[ring_head], match_length))
                return sz_utf8_uncased_tighten_match_serial_(needle, needle_length, window_start, match_length);
        }

        sz_cptr_t pre_advance_cursor = haystack_iter.ptr;
        sz_rune_t new_rune;
        if (!sz_utf8_folded_iter_next_(&haystack_iter, &new_rune)) break;

        window_hash -= window_runes[ring_head] * hash_multiplier;
        window_hash = window_hash * 257 + new_rune;

        // Advance ring head, avoiding modulo with a conditional (cheaper than integer division)
        sz_size_t next_head = ring_head + 1;
        next_head = next_head == needle_prefix_count ? 0 : next_head;

        window_runes[ring_head] = new_rune;
        // Update source and skip only when starting a new character (not mid-expansion)
        if (haystack_iter.pending_index <= 1 || haystack_iter.pending_count == 0) {
            current_source = pre_advance_cursor;
            current_skip = 0;
        }
        window_sources[ring_head] = current_source;
        window_skip_counts[ring_head] = current_skip;
        // For next rune from same expansion, increment skip
        if (haystack_iter.pending_index > 0 && haystack_iter.pending_index < haystack_iter.pending_count)
            current_skip = haystack_iter.pending_index;

        ring_head = next_head;
        window_start = window_sources[ring_head];
    }

    *match_length = 0;
    return STRINGZILLA_NULL_CHAR;
}

#pragma endregion Substring Search

/*  The character safety classifier and needle-metadata builder are ISA-agnostic: they only
 *  depend on the serial Unicode core (rune parsing and folding). The SIMD kernels (Ice Lake,
 *  etc.) consume the metadata it produces, so it lives here in the serial scaffolding rather
 *  than behind any `STRINGZILLA_TARGET_*` gate, keeping it reachable for every backend including
 *  pure serial builds. */
#pragma region Character Safety Profiles

/** A needle letter and its fold, all zero past the needle's end. */
typedef struct sz_utf8_uncased_letter_t {
    sz_rune_t folded[3];
    sz_u8_t folded_utf8[12];
    sz_size_t folded_count, folded_length, source_length;

    /** The bit of the profile made for the letter, or zero. */
    sz_u32_t script;
} sz_utf8_uncased_letter_t;

/** The needle letter at @c offset and its neighbors, where a zero rune stands for any rune. */
typedef struct sz_utf8_uncased_context_t {
    sz_size_t offset;
    sz_rune_t previous;
    sz_utf8_uncased_letter_t letter, next;
} sz_utf8_uncased_context_t;

/** The letters up to the current one that a profile reads right, with a count per folded byte. */
typedef struct sz_utf8_uncased_window_t {
    sz_size_t source_length, folded_length, diversity;

    /** Letters the profile is made for. */
    sz_size_t native_letters;
    sz_u8_t counts[256];
} sz_utf8_uncased_window_t;

/** The best window so far, all zero before any. */
typedef struct sz_utf8_uncased_choice_t {
    sz_size_t offset, source_length, folded_length, diversity;
    sz_u32_t script;
} sz_utf8_uncased_choice_t;

/** The bit of the profile made for @p rune, or zero. */
STRINGZILLA_CONSTEXPR sz_u32_t sz_utf8_uncased_script_of_serial_(sz_rune_t rune) {
    if (rune < 0x80) return 1u << sz_utf8_uncased_rune_ascii_invariant_k;
    if (rune < 0x100) return 1u << sz_utf8_uncased_rune_safe_western_europe_k;
    if (rune == 0x1A1 || rune == 0x1B0) return 1u << sz_utf8_uncased_rune_safe_vietnamese_k; // 'ơ', 'ư'
    if (rune < 0x250) return 1u << sz_utf8_uncased_rune_safe_central_europe_k;
    if (rune >= 0x370 && rune < 0x400) return 1u << sz_utf8_uncased_rune_safe_greek_k;
    if (rune >= 0x400 && rune < 0x500) return 1u << sz_utf8_uncased_rune_safe_cyrillic_k;
    if (rune >= 0x530 && rune < 0x590) return 1u << sz_utf8_uncased_rune_safe_armenian_k;
    if (rune >= 0x10D0 && rune < 0x1100) return 1u << sz_utf8_uncased_rune_safe_georgian_k;
    if (rune >= 0x1E00 && rune < 0x1F00) return 1u << sz_utf8_uncased_rune_safe_vietnamese_k;
    return 0;
}

/** The traits of @p rune between its folded neighbors, where a zero neighbor completes any pair. */
STRINGZILLA_INLINE sz_utf8_uncased_traits_t sz_utf8_uncased_traits_of_serial_(sz_rune_t previous, sz_rune_t rune,
                                                                              sz_rune_t next) {
    sz_size_t const pairs_count = sizeof(sz_utf8_uncased_pairs_) / sizeof(sz_utf8_uncased_pairs_[0]);
    sz_size_t run = 0, count = rune < 0x80 ? 1 : sizeof(sz_utf8_uncased_runs_) / sizeof(sz_utf8_uncased_runs_[0]);
    for (; count > 1; count -= count / 2)
        run += (sz_utf8_uncased_runs_[run + count / 2] >> sz_utf8_uncased_run_value_bits_k) <= rune ? count / 2 : 0;
    sz_u32_t const value = rune < 0x80 ? sz_utf8_uncased_ascii_values_[rune]
                                       : sz_utf8_uncased_runs_[run] & ((1u << sz_utf8_uncased_run_value_bits_k) - 1);
    sz_utf8_uncased_traits_t traits = sz_utf8_uncased_run_traits_[value];
    if (!(traits.blind & sz_utf8_uncased_in_pair_k)) return traits;
    for (sz_utf8_uncased_pair_t const *pair = sz_utf8_uncased_pairs_; pair != sz_utf8_uncased_pairs_ + pairs_count;
         ++pair)
        if ((pair->first == rune && (!next || next == pair->second)) ||
            (pair->second == rune && (!previous || previous == pair->first)))
            traits.blind |= pair->traits.blind, traits.relevant_leads |= pair->traits.relevant_leads;
    return traits;
}

/** The joined traits of the folded runes of the letter of @p context. */
STRINGZILLA_INLINE sz_utf8_uncased_traits_t sz_utf8_uncased_judge_letter_serial_(
    sz_utf8_uncased_context_t const *context) {
    sz_utf8_uncased_letter_t const *const letter = &context->letter;
    sz_utf8_uncased_traits_t judged = {0, 0};
    sz_rune_t previous = context->previous;
    for (sz_size_t index = 0; index != letter->folded_count; previous = letter->folded[index++]) {
        sz_rune_t const next = index + 1 != letter->folded_count ? letter->folded[index + 1] : context->next.folded[0];
        sz_utf8_uncased_traits_t const traits = sz_utf8_uncased_traits_of_serial_(previous, letter->folded[index],
                                                                                  next);
        judged.blind |= traits.blind, judged.relevant_leads |= traits.relevant_leads;
    }
    return judged;
}

/** Reads and folds the letter at @p offset into @p letter. */
STRINGZILLA_CONSTEXPR void sz_utf8_uncased_decode_letter_serial_(sz_cptr_t needle, sz_size_t length, sz_size_t offset,
                                                                 sz_utf8_uncased_letter_t *letter) {
    letter->folded[0] = 0, letter->folded_count = letter->folded_length = letter->source_length = letter->script = 0;
    if (offset == length) return;
    sz_rune_t rune = 0;
    letter->source_length = sz_rune_decode_unchecked(needle + offset, &rune);
    letter->folded_count = sz_unicode_fold_codepoint_(rune, letter->folded);
    letter->script = sz_utf8_uncased_script_of_serial_(letter->folded_count == 1 ? letter->folded[0] : rune);
    for (sz_size_t index = 0; index != letter->folded_count; ++index)
        letter->folded_length += sz_rune_encode(letter->folded[index], letter->folded_utf8 + letter->folded_length);
}

/** Moves @p context one letter right. */
STRINGZILLA_CONSTEXPR void sz_utf8_uncased_slide_context_serial_(sz_utf8_uncased_context_t *context, sz_cptr_t needle,
                                                                 sz_size_t length) {
    if (context->letter.folded_count) context->previous = context->letter.folded[context->letter.folded_count - 1];
    context->offset += context->letter.source_length;
    context->letter = context->next;
    sz_utf8_uncased_decode_letter_serial_(needle, length, context->offset + context->letter.source_length,
                                          &context->next);
}

/** Puts @p context at the letter starting at @p offset, after the needle's own letter before it. */
STRINGZILLA_CONSTEXPR void sz_utf8_uncased_open_context_serial_(sz_utf8_uncased_context_t *context, sz_cptr_t needle,
                                                                sz_size_t length, sz_size_t offset) {
    context->offset = sz_utf8_previous_rune_start_(needle, offset), context->previous = 0;
    sz_utf8_uncased_decode_letter_serial_(needle, offset, context->offset, &context->letter);
    sz_utf8_uncased_decode_letter_serial_(needle, length, offset, &context->next);
    sz_utf8_uncased_slide_context_serial_(context, needle, length);
}

/** Adds @p letter to @p window if @p change is one, or takes it back if it is minus one. */
STRINGZILLA_CONSTEXPR void sz_utf8_uncased_count_letter_serial_(sz_utf8_uncased_window_t *window,
                                                                sz_utf8_uncased_letter_t const *letter, sz_u32_t script,
                                                                int change) {
    for (sz_size_t index = 0; index != letter->folded_length; ++index) {
        sz_u8_t const byte = letter->folded_utf8[index];
        sz_size_t const before = window->counts[byte], after = before + change;
        window->counts[byte] = (sz_u8_t)after;
        window->diversity += (after != 0) - (before != 0);
    }
    window->folded_length += change * letter->folded_length, window->source_length += change * letter->source_length;
    window->native_letters += change * (letter->script == script);
}

/** Ends @p window with the letter of @p context, dropping its first ones past @p limit bytes. */
STRINGZILLA_CONSTEXPR void sz_utf8_uncased_advance_window_serial_(sz_utf8_uncased_window_t *window,
                                                                  sz_utf8_uncased_context_t const *context,
                                                                  sz_u32_t script, sz_size_t limit, sz_cptr_t needle,
                                                                  sz_size_t length) {
    sz_utf8_uncased_letter_t first = {{0}, {0}, 0, 0, 0, 0};
    while (window->folded_length + context->letter.folded_length > limit) {
        sz_utf8_uncased_decode_letter_serial_(needle, length, context->offset - window->source_length, &first);
        sz_utf8_uncased_count_letter_serial_(window, &first, script, -1);
    }
    sz_utf8_uncased_count_letter_serial_(window, &context->letter, script, 1);
}

/** Improves @p best with the windows of @p script that fold into at most @p limit bytes, the most
 *  distinct bytes first, then the longest, and returns the profiles the needle's letters need. */
STRINGZILLA_INLINE sz_u32_t sz_utf8_uncased_walk_script_serial_(sz_cptr_t needle, sz_size_t length, sz_size_t limit,
                                                                sz_u32_t script, sz_utf8_uncased_choice_t *best) {
    sz_utf8_uncased_window_t const empty = {0, 0, 0, 0, {0}};
    sz_utf8_uncased_window_t window = empty;
    sz_utf8_uncased_context_t context;
    sz_u32_t scripts = 0;
    for (sz_utf8_uncased_open_context_serial_(&context, needle, length, 0); context.letter.source_length;
         sz_utf8_uncased_slide_context_serial_(&context, needle, length)) {
        scripts |= context.letter.script;
        if (sz_utf8_uncased_judge_letter_serial_(&context).blind & script) {
            window = empty;
            continue;
        }
        sz_utf8_uncased_advance_window_serial_(&window, &context, script, limit, needle, length);
        if (!window.native_letters || window.diversity < best->diversity) continue;
        if (window.diversity == best->diversity &&
            (script != best->script || window.folded_length <= best->folded_length))
            continue;
        best->offset = context.offset + context.letter.source_length - window.source_length;
        best->source_length = window.source_length, best->folded_length = window.folded_length;
        best->diversity = window.diversity, best->script = script;
    }
    return scripts;
}

/** Picks the window with the most distinct bytes among the profiles the needle calls for, unless
 *  ASCII, whose fold is the cheapest, has one with 4 of them. */
STRINGZILLA_INLINE sz_utf8_uncased_choice_t sz_utf8_uncased_walk_windows_serial_(sz_cptr_t needle, sz_size_t length,
                                                                                 sz_size_t limit) {
    sz_u32_t const ascii = 1u << sz_utf8_uncased_rune_ascii_invariant_k;
    sz_utf8_uncased_choice_t best = {0, 0, 0, 0, 0};
    sz_u32_t remaining = sz_utf8_uncased_walk_script_serial_(needle, length, limit, ascii, &best) & ~ascii;
    if (best.diversity >= 4) return best;
    while (remaining) {
        sz_u32_t const script = 1u << sz_u32_ctz(remaining);
        remaining &= ~script;
        sz_utf8_uncased_walk_script_serial_(needle, length, limit, script, &best);
    }
    return best;
}

/**
 *  @brief Prepares @p needle, choosing its profile and the window the profile's kernel looks for.
 *
 *  A window is a run of whole needle letters that folds into at most 16 bytes, holds a letter the
 *  profile is made for, and overlaps the fold of no text letter the profile is blind to. The needle
 *  'ŉ' folds to "ʼn", so no window starts at its 'n'. ASCII windows win if they hold 4 distinct
 *  bytes, as their fold is the cheapest, and the most distinct bytes win otherwise.
 *
 *  Kernels compare four probes of the window, one more than exact search with Raita's heuristic:
 *
 *  1. implicit at <tt>refined->folded_slice[0]</tt>
 *  2. stored in @c refined->probe_second - targets last byte of 2nd character when 4+ chars
 *  3. stored in @c refined->probe_third - targets last byte of 3rd character when 4+ chars
 *  4. implicit at <tt>refined->folded_slice[refined->folded_slice_length - 1]</tt>
 *
 *  By aiming at the last byte of each UTF-8 codepoint we maximize diversity, as in a Russian text
 *  almost all letters will have the same first byte, but mostly different second byte. The same is
 *  true for many other languages. For short strings (< 4 bytes), probes will necessarily overlap -
 *  this is expected.
 *
 *  A malformed needle, or one without a window, is left to the serial kernel, and a caseless one
 *  to exact search, profiled @c sz_utf8_uncased_rune_invariant_k.
 *
 *  @param[in] needle Pointer to needle string (original, not folded).
 *  @param[in] needle_length Length in bytes.
 *  @param[out] refined The prepared needle, every field filled.
 */
STRINGZILLA_OUTLINED void sz_utf8_uncased_needle_init_serial_(sz_cptr_t needle, sz_size_t needle_length, //
                                                              sz_utf8_uncased_needle_t *refined) {

    refined->start = needle, refined->length = needle_length;
    refined->offset_in_unfolded = refined->length_in_unfolded = 0;
    refined->folded_slice_length = refined->probe_second = refined->probe_third = 0;
    for (sz_size_t index = 0; index != 16; ++index) refined->folded_slice[index] = refined->relevant_leads[index] = 0;

    // Exact search would find a malformed byte inside a well-formed letter, so check for it first
    if (sz_utf8_find_malformed(needle, needle_length) != STRINGZILLA_NULL_CHAR) {
        refined->script = sz_utf8_uncased_rune_fallback_serial_k;
        return;
    }
    if (sz_utf8_find_cased_serial_(needle, needle_length) == STRINGZILLA_NULL_CHAR) {
        refined->script = sz_utf8_uncased_rune_invariant_k;
        return;
    }

    sz_utf8_uncased_choice_t const best = sz_utf8_uncased_walk_windows_serial_( //
        needle, needle_length, sizeof(refined->folded_slice));
    if (!best.diversity) {
        refined->script = sz_utf8_uncased_rune_fallback_serial_k;
        return;
    }
    refined->script = (sz_u32_t)sz_u32_ctz(best.script);
    refined->offset_in_unfolded = best.offset, refined->length_in_unfolded = best.source_length;
    sz_u32_t relevant_leads = 0;
    sz_utf8_uncased_context_t context;
    for (sz_utf8_uncased_open_context_serial_(&context, needle, needle_length, best.offset);
         context.offset != best.offset + best.source_length;
         sz_utf8_uncased_slide_context_serial_(&context, needle, needle_length)) {
        relevant_leads |= sz_utf8_uncased_judge_letter_serial_(&context).relevant_leads;
        for (sz_size_t index = 0; index != context.letter.folded_length; ++index)
            refined->folded_slice[refined->folded_slice_length++] = context.letter.folded_utf8[index];
    }
    for (sz_size_t nibble = 0; nibble != 16; ++nibble)
        refined->relevant_leads[nibble] = (relevant_leads >> nibble) & 1 ? 0xFF : 0;

    // Compute probe positions - target last bytes of UTF-8 codepoints for maximum diversity
    sz_size_t const folded_length = refined->folded_slice_length;

    // Find character end positions in the folded slice
    // A byte is a character's last byte if the next byte is a UTF-8 leader (not continuation)
    sz_size_t char_ends[16];
    sz_size_t char_count = 0;
    for (sz_size_t byte_index = 0; byte_index < folded_length; ++byte_index) {
        sz_u8_t next = (byte_index + 1 < folded_length) ? refined->folded_slice[byte_index + 1]
                                                        : 0xC0; // Fake leader at end
        if (!sz_utf8_is_continuation_(next)) {                  // Next is not a continuation byte
            if (char_count < 16) char_ends[char_count++] = byte_index;
        }
    }

    // Determine probe positions
    if (char_count >= 4) {
        // 4+ characters: target last bytes of 2nd and 3rd characters
        refined->probe_second = char_ends[1];
        refined->probe_third = char_ends[2];
    }
    else if (folded_length <= 3) {
        // Very short: probes overlap
        refined->probe_second = (folded_length > 1) ? 1 : 0;
        refined->probe_third = (folded_length > 1) ? 1 : 0;
    }
    else {
        // 1-3 characters but 4+ bytes: use byte diversity search
        sz_u8_t byte_first = refined->folded_slice[0];
        sz_u8_t byte_last = refined->folded_slice[folded_length - 1];

        sz_size_t probe_second = folded_length / 3;
        sz_size_t probe_third = (folded_length * 2) / 3;

        // Try to find positions with bytes distinct from first/last
        for (sz_size_t byte_index = 1; byte_index < folded_length - 1; ++byte_index) {
            if (refined->folded_slice[byte_index] != byte_first && refined->folded_slice[byte_index] != byte_last) {
                probe_second = byte_index;
                break;
            }
        }

        sz_u8_t byte_second = refined->folded_slice[probe_second];
        for (sz_size_t byte_index = probe_second + 1; byte_index < folded_length - 1; ++byte_index) {
            if (refined->folded_slice[byte_index] != byte_first && refined->folded_slice[byte_index] != byte_last &&
                refined->folded_slice[byte_index] != byte_second) {
                probe_third = byte_index;
                break;
            }
        }

        // Clamp bounds
        if (probe_second == 0) probe_second = 1;
        if (probe_third >= folded_length - 1) probe_third = folded_length - 2;
        if (probe_third <= probe_second && probe_second + 1 < folded_length - 1) probe_third = probe_second + 1;

        refined->probe_second = probe_second;
        refined->probe_third = probe_third;
    }
}

#pragma endregion Character Safety Profiles

#if STRINGZILLA_TARGET_SERIAL
#if STRINGZILLA_FAMILY_UTF8_UNCASED

STRINGZILLA_API sz_status_t sz_utf8_uncased_needle_init_serial(sz_cptr_t needle, sz_size_t needle_length,
                                                               sz_utf8_uncased_needle_t *prepared, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    sz_utf8_uncased_needle_init_serial_(needle, needle_length, prepared);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_uncased_search_serial(                                 //
    sz_cptr_t haystack, sz_size_t haystack_length, sz_utf8_uncased_needle_t const *needle, //
    sz_cptr_t *match, sz_size_t *match_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_uncased_search_serial_(haystack, haystack_length, needle->start, needle->length, needle,
                                            match_length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_uncased_order_serial(sz_cptr_t a, sz_size_t a_length, sz_cptr_t b,
                                                         sz_size_t b_length, sz_ordering_t *ordering,
                                                         sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *ordering = sz_utf8_uncased_order_serial_(a, a_length, b, b_length);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_cased_serial(sz_cptr_t text, sz_size_t length, sz_cptr_t *match,
                                                      sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_cased_serial_(text, length);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_UNCASED

#endif // STRINGZILLA_TARGET_SERIAL

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_UTF8_UNCASED_SERIAL_H_
