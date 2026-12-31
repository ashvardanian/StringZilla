/**
 *  @file include/stringzilla/utf8_normalize/serial.h
 *  @author Ash Vardanian
 *  @date June 14, 2026
 *  @brief Serial backend for the single-pass Unicode normalizer, from NFD to NFKC_Casefold.
 *
 *  Implements the three UAX #15 primitives over UTF-8:
 *
 *  - canonical / compatibility @b decomposition (table-driven, plus algorithmic Hangul),
 *  - canonical @b ordering (stable insertion sort of each non-starter run by combining class),
 *  - canonical @b composition (Hangul algorithm + the partner-indexed primary-composite table).
 *
 *  NFKC_Casefold composes like NFKC over decompositions of its own, some of them empty, and
 *  folds the clean runs between dirty regions with the tier's @c utf8_uncased_fold kernel.
 *
 *  Work is streamed one combining segment at a time - a starter followed by its trailing
 *  non-starters - so no whole-string buffer is needed. Real-world non-starter runs are 1-2 long,
 *  and Stream-Safe Text caps them at 30, which fit the buffer of @b sz_utf8_normalize_seg_cap_k
 *  runes. A longer run is read from the source once for every combining class it holds instead.
 *
 *  The engine reads the unified <tt>utf8_normalize/tables.h</tt> record set and exposes two public entry
 *  points, a normalizer and a violation finder, that share a single scan primitive,
 *  @c sz_utf8_normalize_classify_serial_: the one point a NEON or other ISA backend overrides. The
 *  composition step is partner-indexed, so the compose key is a dense small-range search instead of
 *  a 42-bit <tt>(starter<<21)|combiner</tt> probe.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_SERIAL_H_
#define STRINGZILLA_UTF8_NORMALIZE_SERIAL_H_

#include "stringzilla/types.h"                    // `sz_u8_t`
#include "stringzilla/utf8_normalize/tables.h"    // `sz_utf8_normalize_props_t`
#include "stringzilla/utf8_runes/serial.h"        // `sz_rune_decode`, `sz_rune_encode`
#include "stringzilla/utf8_uncased_fold/serial.h" // `sz_utf8_uncased_fold_serial_`

#ifdef __cplusplus
extern "C" {
#endif

/** Geometry of the 3-stage props trie in <tt>tables.h</tt>. The stage widths are the only free parameters;
 *  the block sizes and index masks below are derived from them, so retuning the trie means editing
 *  one number per stage instead of keeping three hand-computed values in sync. */
enum {

    /** Codepoints covered by the tables. */
    sz_utf8_normalize_table_max_k = 0x30000,

    /** Stage-3 index width. */
    sz_utf8_normalize_low_bits_k = 3,

    /** Stage-3 block size. */
    sz_utf8_normalize_low_k = 1 << sz_utf8_normalize_low_bits_k,

    /** Stage-3 index mask. */
    sz_utf8_normalize_low_mask_k = sz_utf8_normalize_low_k - 1,

    /** Stage-2 index width. */
    sz_utf8_normalize_mid_bits_k = 5,

    /** Stage-2 block size. */
    sz_utf8_normalize_mid_k = 1 << sz_utf8_normalize_mid_bits_k,

    /** Stage-2 index mask. */
    sz_utf8_normalize_mid_mask_k = sz_utf8_normalize_mid_k - 1,

    /** Pool values at or above this are astral. */
    sz_utf8_normalize_pool_astral_k = 0xD800,

    /** Dense composition-partner ids. */
    sz_utf8_normalize_partner_count_k = 72,
};

/** Geometry of the separate u8-palette scan trie, derived the same way. */
enum {
    sz_utf8_normalize_scan_low_bits_k = 4,
    sz_utf8_normalize_scan_low_k = 1 << sz_utf8_normalize_scan_low_bits_k,
    sz_utf8_normalize_scan_low_mask_k = sz_utf8_normalize_scan_low_k - 1,
    sz_utf8_normalize_scan_mid_bits_k = 4,
    sz_utf8_normalize_scan_mid_k = 1 << sz_utf8_normalize_scan_mid_bits_k,
    sz_utf8_normalize_scan_mid_mask_k = sz_utf8_normalize_scan_mid_k - 1,
};

/** Working-buffer capacities for the single-pass engine. */
enum {

    /** Max runes buffered per combining segment: a starter and the 30 marks of Stream-Safe Text. */
    sz_utf8_normalize_seg_cap_k = 31,

    /** Stands in for the class of an erased codepoint, as Unicode's classes end at 254. */
    sz_utf8_normalize_class_erased_k = 255,

    /** Bytes of a clean run folded at once when checking it against NFKC_Casefold. */
    sz_utf8_normalize_fold_chunk_k = 256
};

/** Hangul is algorithmic and absent from the tables, so the syllable block is described by
 *  the standard's own constants from UAX #15, "Hangul Syllable Decomposition". The two
 *  counts are products of the jamo counts rather than the literals 588 and 11172, so the
 *  identities stay self-evident. */
enum {

    /** First precomposed syllable. */
    sz_utf8_normalize_hangul_s_base_k = 0xAC00,

    /** First leading jamo. */
    sz_utf8_normalize_hangul_l_base_k = 0x1100,

    /** First vowel jamo. */
    sz_utf8_normalize_hangul_v_base_k = 0x1161,

    /** Trailing jamo origin (index 0 means "no trailer"). */
    sz_utf8_normalize_hangul_t_base_k = 0x11A7,

    /** Leading jamos. */
    sz_utf8_normalize_hangul_l_count_k = 19,

    /** Vowel jamos. */
    sz_utf8_normalize_hangul_v_count_k = 21,

    /** Trailing jamos, the absent one included. */
    sz_utf8_normalize_hangul_t_count_k = 28,

    /** Syllables sharing one leading jamo. */
    sz_utf8_normalize_hangul_n_count_k = sz_utf8_normalize_hangul_v_count_k * sz_utf8_normalize_hangul_t_count_k,

    /** Precomposed syllables. */
    sz_utf8_normalize_hangul_s_count_k = sz_utf8_normalize_hangul_l_count_k * sz_utf8_normalize_hangul_n_count_k,
};

/** NFC/NFKC Quick_Check bits packed into @c sz_utf8_normalize_props_t::quick_check. */
enum sz_utf8_normalize_quick_check_t {
    sz_utf8_normalize_quick_check_nfc_k = 1 << 0,
    sz_utf8_normalize_quick_check_nfkc_k = 1 << 1,
    sz_utf8_normalize_quick_check_nfd_k = 1 << 2,
    sz_utf8_normalize_quick_check_nfkd_k = 1 << 3,
    sz_utf8_normalize_quick_check_nfkc_casefold_k = 1 << 4,
};

/** 3-stage trie index for @p codepoint, 0 for out-of-range or default codepoints. Shared by the
 *  props and scan lookups. */
STRINGZILLA_CONSTEXPR sz_u16_t sz_utf8_normalize_index_(sz_rune_t codepoint) {
    if (codepoint >= sz_utf8_normalize_table_max_k) {
        // Past the tables only plane 14's tags and variation selectors have properties: U+00AD's.
        if ((codepoint >> 12) != 0xE0) return 0;
        codepoint = 0xAD;
    }
    sz_size_t leaf = codepoint >> sz_utf8_normalize_low_bits_k;
    sz_u16_t mid = sz_utf8_normalize_stage1_[leaf >> sz_utf8_normalize_mid_bits_k];
    sz_u16_t block =
        sz_utf8_normalize_stage2_[(sz_size_t)mid * sz_utf8_normalize_mid_k + (leaf & sz_utf8_normalize_mid_mask_k)];
    return sz_utf8_normalize_stage3_[(sz_size_t)block * sz_utf8_normalize_low_k +
                                     (codepoint & sz_utf8_normalize_low_mask_k)];
}

/** Look up the per-codepoint normalization properties: canonical combining class, quick-check,
 *  decomposition and composition. */
STRINGZILLA_INLINE sz_utf8_normalize_props_t sz_utf8_normalize_lookup_(sz_rune_t codepoint) {
    return sz_utf8_normalize_props_[sz_utf8_normalize_index_(codepoint)];
}

/**
 *  @brief Cold-verify value <tt>(quick_check_flags << 8) | canonical_combining_class</tt>
 *      for @p codepoint.
 *
 *  Read via the compact scan trie. A dedicated palette trie, a u8 stage3 plus a small u16
 *  palette, keeps this cache-tight: the props trie's stage3 is u16 because it indexes 4k+
 *  records, and walking it for a full-CJK scan doubled the working set, running about 20%
 *  slower. Hangul's decomposition bits are baked into the generated values, so no runtime Hangul
 *  test is needed here.
 */
STRINGZILLA_CONSTEXPR sz_u16_t sz_utf8_normalize_value_(sz_rune_t codepoint) {
    if (codepoint >= sz_utf8_normalize_table_max_k) {
        if ((codepoint >> 12) != 0xE0) return 0;
        codepoint = 0xAD;
    }
    sz_size_t leaf = codepoint >> sz_utf8_normalize_scan_low_bits_k;
    sz_u16_t mid = sz_utf8_normalize_scan_stage1_[leaf >> sz_utf8_normalize_scan_mid_bits_k];
    sz_u16_t block = sz_utf8_normalize_scan_stage2_[(sz_size_t)mid * sz_utf8_normalize_scan_mid_k +
                                                    (leaf & sz_utf8_normalize_scan_mid_mask_k)];
    sz_u8_t palette_index = sz_utf8_normalize_scan_stage3_[(sz_size_t)block * sz_utf8_normalize_scan_low_k +
                                                           (codepoint & sz_utf8_normalize_scan_low_mask_k)];
    return sz_utf8_normalize_scan_palette_[palette_index];
}

/** Canonical_Combining_Class of a codepoint, 0 for starters and all Hangul jamo. */
STRINGZILLA_INLINE sz_u8_t sz_utf8_normalize_ccc_(sz_rune_t codepoint) {
    return sz_utf8_normalize_lookup_(codepoint).canonical_combining_class;
}

/**
 *  @brief Decompose one codepoint for @p form into 0-18 runes and their combining classes at once.
 *
 *  Fusing decomposition with the combining-class read avoids a second trie probe per codepoint on
 *  the common non-decomposing path, which is every base letter and every Hangul jamo.
 *
 *  @return Number of runes written to @p out and @p out_canonical_combining_class, 0 only for a
 *      codepoint NFKC_Casefold erases.
 */
STRINGZILLA_CONSTEXPR sz_size_t sz_utf8_normalize_decompose_rune_(sz_rune_t codepoint, sz_normal_form_t form,
                                                                  sz_rune_t *out,
                                                                  sz_u8_t *out_canonical_combining_class) {
    // Hangul syllables decompose algorithmically - they are absent from the tables;
    // jamo are starters.
    if (codepoint >= sz_utf8_normalize_hangul_s_base_k &&
        codepoint < sz_utf8_normalize_hangul_s_base_k + sz_utf8_normalize_hangul_s_count_k) {
        sz_u32_t syllable = codepoint - sz_utf8_normalize_hangul_s_base_k;
        out[0] = sz_utf8_normalize_hangul_l_base_k + syllable / sz_utf8_normalize_hangul_n_count_k,
        out_canonical_combining_class[0] = 0;
        out[1] = sz_utf8_normalize_hangul_v_base_k +
                 (syllable % sz_utf8_normalize_hangul_n_count_k) / sz_utf8_normalize_hangul_t_count_k,
        out_canonical_combining_class[1] = 0;
        sz_u32_t trailing = syllable % sz_utf8_normalize_hangul_t_count_k;
        if (trailing) {
            out[2] = sz_utf8_normalize_hangul_t_base_k + trailing, out_canonical_combining_class[2] = 0;
            return 3;
        }
        return 2;
    }
    sz_utf8_normalize_props_t properties = sz_utf8_normalize_lookup_(codepoint);
    sz_u16_t index = properties.nfd;
    if (form == sz_normal_form_nfkd_k || form == sz_normal_form_nfkc_k) index = properties.nfkd;
    else if (form == sz_normal_form_nfkc_casefold_k) index = properties.nfkc_casefold;
    if (index == 0) { // no decomposition: emit self with its own combining class (no second lookup)
        out[0] = codepoint, out_canonical_combining_class[0] = properties.canonical_combining_class;
        return 1;
    }
    sz_utf8_normalize_decomp_t decomposition = sz_utf8_normalize_decomp_[index];
    for (sz_size_t i = 0; i != decomposition.length; ++i) {
        sz_u16_t value = sz_utf8_normalize_pool_[decomposition.offset + i];
        sz_rune_t rune = value < sz_utf8_normalize_pool_astral_k
                             ? (sz_rune_t)value
                             : sz_utf8_normalize_pool_astral_[value - sz_utf8_normalize_pool_astral_k];
        out[i] = rune,
        out_canonical_combining_class[i] = sz_utf8_normalize_ccc_(
            rune); // decomposed runes are atomic; their class is a real lookup
    }
    return decomposition.length;
}

/**
 *  @brief Compose a starter @p a with a following codepoint @p b into a primary composite.
 *  @return The composed codepoint, or 0 if the pair does not compose.
 */
STRINGZILLA_CONSTEXPR sz_rune_t sz_utf8_normalize_compose_pair_(sz_rune_t a, sz_rune_t b) {
    // Hangul: leading + vowel jamo → LV syllable.
    if (a >= sz_utf8_normalize_hangul_l_base_k &&
        a < sz_utf8_normalize_hangul_l_base_k + sz_utf8_normalize_hangul_l_count_k && //
        b >= sz_utf8_normalize_hangul_v_base_k &&
        b < sz_utf8_normalize_hangul_v_base_k + sz_utf8_normalize_hangul_v_count_k) {
        sz_u32_t leading = a - sz_utf8_normalize_hangul_l_base_k, vowel = b - sz_utf8_normalize_hangul_v_base_k;
        return sz_utf8_normalize_hangul_s_base_k +
               (leading * sz_utf8_normalize_hangul_v_count_k + vowel) * sz_utf8_normalize_hangul_t_count_k;
    }
    // Hangul: LV syllable + trailing jamo → LVT syllable.
    if (a >= sz_utf8_normalize_hangul_s_base_k &&
        a < sz_utf8_normalize_hangul_s_base_k + sz_utf8_normalize_hangul_s_count_k &&        //
        (a - sz_utf8_normalize_hangul_s_base_k) % sz_utf8_normalize_hangul_t_count_k == 0 && //
        b > sz_utf8_normalize_hangul_t_base_k &&
        b < sz_utf8_normalize_hangul_t_base_k + sz_utf8_normalize_hangul_t_count_k)
        return a + (b - sz_utf8_normalize_hangul_t_base_k);

    // Primary-composite table (#3): the starter exposes a dense slice of partner ids; the combiner
    // carries its own dense partner id. A small range search keyed on the partner replaces the old
    // 42-bit `(a<<21)|b` probe - no runtime key pack, and the search space is per-starter tiny.
    sz_utf8_normalize_props_t props_a = sz_utf8_normalize_lookup_(a), props_b = sz_utf8_normalize_lookup_(b);
    if (props_a.starter == 0xFFFF || props_b.partner == 0xFFFF) return 0;
    sz_utf8_normalize_compose_starter_t starter_entry = sz_utf8_normalize_compose_starters_[props_a.starter];
    sz_size_t lo = starter_entry.offset, hi = (sz_size_t)starter_entry.offset + starter_entry.count;
    while (lo < hi) {
        sz_size_t middle = lo + ((hi - lo) >> 1);
        if (sz_utf8_normalize_compose_partner_[middle] < props_b.partner) { lo = middle + 1; }
        else { hi = middle; }
    }
    if (lo < (sz_size_t)((sz_size_t)starter_entry.offset + starter_entry.count) &&
        sz_utf8_normalize_compose_partner_[lo] == props_b.partner)
        return sz_utf8_normalize_compose_value_[lo];
    return 0;
}

/** Canonical ordering: a stable insertion sort of a combining segment by its combining classes. */
STRINGZILLA_CONSTEXPR void sz_utf8_normalize_canonical_order_(sz_rune_t *runes, sz_u8_t *canonical_combining_classes,
                                                              sz_size_t count) {
    for (sz_size_t i = 1; i < count; ++i) {
        sz_rune_t rune = runes[i];
        sz_u8_t canonical_combining_class = canonical_combining_classes[i];
        if (canonical_combining_class == 0) continue; // starters never move (only the leading one can be a starter)
        // Finding the slot before shifting keeps GCC's vectorizer off a false -Wstringop-overflow.
        sz_size_t j = i;
        while (j > 0 && canonical_combining_classes[j - 1] > canonical_combining_class) --j;
        for (sz_size_t k = i; k > j; --k)
            runes[k] = runes[k - 1], canonical_combining_classes[k] = canonical_combining_classes[k - 1];
        runes[j] = rune;
        canonical_combining_classes[j] = canonical_combining_class;
    }
}

/** Output sink: either appends UTF-8 to a destination, or compares against a source. */
typedef struct sz_utf8_normalize_out_t {

    /** Destination cursor, or NULL in compare mode. */
    sz_u8_t *dst;

    /** Source comparison cursor, used in compare mode. */
    sz_u8_t const *cmp;

    /** End of the source buffer, used in compare mode. */
    sz_u8_t const *cmp_end;

    /** Bytes written so far, used in write mode. */
    sz_size_t written;

    /** Still byte-identical to the source, used in compare mode. */
    sz_bool_t matches;
} sz_utf8_normalize_out_t;

STRINGZILLA_CONSTEXPR void sz_utf8_normalize_emit_(sz_utf8_normalize_out_t *out, sz_rune_t rune) {
    sz_u8_t bytes[4];
    sz_size_t length = (sz_size_t)sz_rune_encode(rune, bytes);
    if (out->dst) {
        for (sz_size_t i = 0; i != length; ++i) out->dst[i] = bytes[i];
        out->dst += length;
        out->written += length;
    }
    else if (out->matches) {
        for (sz_size_t i = 0; i != length; ++i)
            if (out->cmp == out->cmp_end || *out->cmp++ != bytes[i]) {
                out->matches = sz_false_k;
                return;
            }
    }
}

/**
 *  @brief Emit one literal byte to the sink, bypassing rune re-encoding.
 *
 *  A malformed byte is not a codepoint: it is its own 1-byte maximal subpart and must reach the
 *  output verbatim, never round-tripped through @c sz_rune_encode. It is an opaque barrier: it does
 *  not decompose, compose, or participate in canonical ordering.
 */
STRINGZILLA_CONSTEXPR void sz_utf8_normalize_emit_byte_(sz_utf8_normalize_out_t *out, sz_u8_t byte) {
    if (out->dst) { *out->dst++ = byte, ++out->written; }
    else if (out->matches) {
        if (out->cmp == out->cmp_end || *out->cmp++ != byte) out->matches = sz_false_k;
    }
}

/** Order, optionally compose, and emit one buffered combining segment. */
STRINGZILLA_CONSTEXPR void sz_utf8_normalize_flush_(sz_rune_t *runes, sz_u8_t *canonical_combining_classes,
                                                    sz_size_t count, sz_bool_t compose, sz_utf8_normalize_out_t *out) {
    if (count == 0) return;
    sz_utf8_normalize_canonical_order_(runes, canonical_combining_classes, count);

    if (compose && canonical_combining_classes[0] == 0) {
        // Standard canonical composition: fold each non-blocked non-starter into
        // the active starter.
        sz_rune_t starter = runes[0];
        sz_size_t produced = 1;
        int last_canonical_combining_class = 0;
        for (sz_size_t i = 1; i < count; ++i) {
            sz_rune_t codepoint = runes[i];
            sz_u8_t canonical_combining_class = canonical_combining_classes[i];
            if ((last_canonical_combining_class < (int)canonical_combining_class ||
                 last_canonical_combining_class == 0)) {
                sz_rune_t composed = sz_utf8_normalize_compose_pair_(starter, codepoint);
                if (composed) {
                    starter = composed;
                    runes[0] = composed;
                    continue; // composed away: do not append, do not advance the blocking class
                }
            }
            last_canonical_combining_class = canonical_combining_class;
            runes[produced] = codepoint;
            canonical_combining_classes[produced] = canonical_combining_class;
            ++produced;
        }
        count = produced;
    }

    for (sz_size_t i = 0; i < count; ++i) sz_utf8_normalize_emit_(out, runes[i]);
}

/** A place in the source: the codepoint at @c position and a @c part of its decomposition. */
typedef struct sz_utf8_normalize_cursor_t {
    sz_u8_t const *position;
    sz_size_t part;
} sz_utf8_normalize_cursor_t;

/** Takes the mark at @p cursor into @p mark, moves past it, and returns its combining class, or
 *  @c sz_utf8_normalize_class_erased_k for an erased codepoint, or 0 where the marks end. */
STRINGZILLA_INLINE sz_u8_t sz_utf8_normalize_next_mark_(sz_utf8_normalize_cursor_t *cursor, sz_u8_t const *end,
                                                        sz_normal_form_t form, sz_rune_t *mark) {
    sz_rune_t rune, decomposed[sz_utf8_normalize_decomp_max_k];
    sz_u8_t classes[sz_utf8_normalize_decomp_max_k];
    sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)cursor->position, (sz_cptr_t)end, &rune);
    sz_size_t const parts = rune_length ? sz_utf8_normalize_decompose_rune_(rune, form, decomposed, classes) : 0;
    sz_u8_t mark_class = rune_length ? sz_utf8_normalize_class_erased_k : 0;
    if (cursor->part < parts) mark_class = classes[cursor->part], *mark = decomposed[cursor->part];
    if (mark_class && cursor->part + 1 < parts) ++cursor->part;
    else if (mark_class) cursor->position += rune_length, cursor->part = 0;
    return mark_class;
}

/** Composes the marks of class @p visited from @p marks on into @p starter , up to the first that
 *  stays, and emits those that stay unless @p out is null. Nothing composes with a zero starter. */
STRINGZILLA_INLINE void sz_utf8_normalize_flush_class_(sz_utf8_normalize_cursor_t marks, sz_u8_t const *end,
                                                       sz_normal_form_t form, sz_u8_t visited, sz_rune_t *starter,
                                                       sz_utf8_normalize_out_t *out) {
    sz_rune_t mark, composed;
    sz_u8_t mark_class;
    sz_bool_t blocked = sz_false_k;
    do {
        mark_class = sz_utf8_normalize_next_mark_(&marks, end, form, &mark);
        composed = mark_class == visited && !blocked ? sz_utf8_normalize_compose_pair_(*starter, mark) : 0;
        if (composed) *starter = composed;
        else if (mark_class == visited) blocked = sz_true_k;
        if (mark_class == visited && !composed && out) sz_utf8_normalize_emit_(out, mark);
    } while (mark_class && (out || !blocked));
}

/**
 *  @brief Orders, optionally composes, and emits a segment that outgrows the buffer, given its
 *      @p starter , if it has one, and the @p count of runes read so far, up to @p position .
 *      Returns where its marks end.
 *
 *  Canonical order is a stable sort by combining class, so the marks are read once for every class
 *  they have. The starter goes first but depends on them all, so composing takes a round ahead.
 */
STRINGZILLA_OUTLINED sz_u8_t const *sz_utf8_normalize_flush_long_( //
    sz_u8_t const *position, sz_size_t count, sz_u8_t const *end, sz_normal_form_t form, sz_rune_t starter,
    sz_bool_t has_starter, sz_utf8_normalize_out_t *out) {
    sz_bool_t const compose = (sz_bool_t)(has_starter && form != sz_normal_form_nfd_k && form != sz_normal_form_nfkd_k);
    sz_rune_t rune = 0, composite = starter, decomposed[sz_utf8_normalize_decomp_max_k];
    sz_u8_t classes[sz_utf8_normalize_decomp_max_k], mark_class;
    sz_byteset_t present;
    sz_byteset_init(&present);
    sz_utf8_normalize_cursor_t first = {position, 0}, marks;
    // Step back to the first mark, which costs ordinary text less than remembering it.
    for (count -= has_starter; count;) {
        do --first.position;
        while (sz_utf8_is_continuation_(*first.position));
        sz_rune_decode((sz_cptr_t)first.position, (sz_cptr_t)end, &rune);
        sz_size_t const parts = sz_utf8_normalize_decompose_rune_(rune, form, decomposed, classes);
        first.part = parts > count ? parts - count : 0, count -= parts - first.part;
    }
    marks = first;
    do {
        mark_class = sz_utf8_normalize_next_mark_(&marks, end, form, &rune);
        sz_byteset_add_u8(&present, mark_class);
    } while (mark_class);
    position = marks.position;
    // The starter goes out first, though every class may still change it, so it is composed ahead.
    for (unsigned visited = 1; compose && visited != sz_utf8_normalize_class_erased_k; ++visited)
        if (sz_byteset_contains_u8(&present, (sz_u8_t)visited))
            sz_utf8_normalize_flush_class_(first, end, form, (sz_u8_t)visited, &composite, STRINGZILLA_NULL);
    if (has_starter) sz_utf8_normalize_emit_(out, composite);
    if (!compose) starter = 0;
    for (unsigned visited = 1; visited != sz_utf8_normalize_class_erased_k; ++visited)
        if (sz_byteset_contains_u8(&present, (sz_u8_t)visited))
            sz_utf8_normalize_flush_class_(first, end, form, (sz_u8_t)visited, &starter, out);
    return position;
}

/** Core normalization engine, shared by the write and compare entry points. */
STRINGZILLA_INLINE void sz_utf8_normalize_run_(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                               sz_utf8_normalize_out_t *out) {
    sz_bool_t compose = (form == sz_normal_form_nfd_k || form == sz_normal_form_nfkd_k) ? sz_false_k : sz_true_k;

    sz_u8_t const *source_ptr = (sz_u8_t const *)source;
    sz_u8_t const *source_end = source_ptr + source_length;

    sz_rune_t segment[sz_utf8_normalize_seg_cap_k];
    sz_u8_t segment_canonical_combining_classes[sz_utf8_normalize_seg_cap_k];
    sz_size_t segment_length = 0;

    sz_rune_t decomposed[sz_utf8_normalize_decomp_max_k];
    sz_u8_t decomposed_canonical_combining_classes[sz_utf8_normalize_decomp_max_k];
    sz_bool_t follows_malformed = sz_false_k;
    while (source_ptr < source_end) {
        sz_rune_t rune;
        sz_rune_length_t rune_length = sz_rune_decode((sz_cptr_t)source_ptr, (sz_cptr_t)source_end, &rune);
        if (rune_length == sz_rune_invalid_k) {
            // A malformed byte is an opaque 1-byte barrier: flush the buffered segment so the valid
            // runes before it order/compose normally, emit the byte verbatim, and resync one byte.
            sz_utf8_normalize_flush_(segment, segment_canonical_combining_classes, segment_length, compose, out);
            segment_length = 0;
            sz_utf8_normalize_emit_byte_(out, *source_ptr);
            ++source_ptr, follows_malformed = sz_true_k;
            continue;
        }
        source_ptr += rune_length;

        sz_size_t parts = sz_utf8_normalize_decompose_rune_(rune, form, decomposed,
                                                            decomposed_canonical_combining_classes);
        // Erasing the codepoint after a malformed byte could fuse that byte with the next ones.
        if (parts == 0 && follows_malformed)
            parts = sz_utf8_normalize_decompose_rune_(rune, sz_normal_form_nfd_k, decomposed,
                                                      decomposed_canonical_combining_classes);
        follows_malformed = sz_false_k;
        // A codepoint whose first part is a mark has marks alone, too many for the buffer here.
        if (segment_length + parts > sz_utf8_normalize_seg_cap_k && parts &&
            decomposed_canonical_combining_classes[0]) {
            source_ptr = sz_utf8_normalize_flush_long_(source_ptr, segment_length + parts, source_end, form, segment[0],
                                                       (sz_bool_t)!segment_canonical_combining_classes[0], out);
            segment_length = 0, parts = 0;
        }
        for (sz_size_t p = 0; p != parts; ++p) {
            sz_rune_t rune_part = decomposed[p];
            sz_u8_t canonical_combining_class = decomposed_canonical_combining_classes[p];
            // A starter merges with a lone adjacent starter, or else ends the current segment.
            sz_rune_t const merged = compose && canonical_combining_class == 0 && segment_length == 1 &&
                                             segment_canonical_combining_classes[0] == 0
                                         ? sz_utf8_normalize_compose_pair_(segment[0], rune_part)
                                         : 0;
            if (merged) {
                segment[0] = merged;
                continue;
            }
            if (canonical_combining_class == 0) {
                sz_utf8_normalize_flush_(segment, segment_canonical_combining_classes, segment_length, compose, out);
                segment_length = 0;
            }
            segment[segment_length] = rune_part;
            segment_canonical_combining_classes[segment_length] = canonical_combining_class, ++segment_length;
        }
    }
    sz_utf8_normalize_flush_(segment, segment_canonical_combining_classes, segment_length, compose, out);
}

/**
 *  @brief Is @p codepoint a normalization-safe break boundary for @p form?
 *
 *  A boundary is safe to split before iff @p codepoint is a starter, with a canonical combining
 *  class of 0, and its Quick_Check for the form is Yes. The Quick_Check=Yes condition is essential:
 *  a starter that is QC=Maybe, such as a Hangul vowel or trailing jamo that composes backward, must
 *  not be a split point, or <tt>가</tt> + <tt>ᆨ</tt> would be separated mid-composition.
 */
STRINGZILLA_INLINE sz_bool_t sz_utf8_normalize_is_safe_boundary_(sz_rune_t codepoint, sz_normal_form_t form) {
    sz_bool_t hangul = (codepoint >= sz_utf8_normalize_hangul_s_base_k &&
                        codepoint < sz_utf8_normalize_hangul_s_base_k + sz_utf8_normalize_hangul_s_count_k)
                           ? sz_true_k
                           : sz_false_k;
    sz_utf8_normalize_props_t properties = sz_utf8_normalize_lookup_(codepoint);
    if (properties.canonical_combining_class != 0) return sz_false_k;
    switch (form) {
    case sz_normal_form_nfc_k: return (properties.quick_check & 3) ? sz_false_k : sz_true_k;   // NFC_QC == Yes
    case sz_normal_form_nfkc_k: return (properties.quick_check & 12) ? sz_false_k : sz_true_k; // NFKC_QC == Yes
    case sz_normal_form_nfkc_casefold_k: return (properties.quick_check & 16) ? sz_false_k : sz_true_k; // inert
    case sz_normal_form_nfd_k: return (properties.nfd || hangul) ? sz_false_k : sz_true_k; // no canonical decomp
    default: return (properties.nfkd || hangul) ? sz_false_k : sz_true_k;                  // no compat decomp
    }
}

/**
 *  @brief The scan primitive both public entry points share, and the one point a
 *      NEON backend overrides.
 *
 *  Returns the first byte that begins a codepoint that is not provably inert for @p form - one
 *  whose quick-check is not Yes, whose canonical combining class is nonzero, or that has a relevant
 *  decomposition for the D-forms - or @b STRINGZILLA_NULL_CHAR if the whole span is inert. This is
 *  the scalar reference; the NEON backend replaces just this with a @c vqtbl4q lead-classify plus a
 *  64-byte gate. It reads the unified props trie and depends on no <tt>utf8_*</tt> segmentation module.
 */
STRINGZILLA_OUTLINED sz_cptr_t sz_utf8_normalize_classify_serial_(sz_cptr_t text, sz_size_t length,
                                                                  sz_normal_form_t form) {
    sz_u8_t const *ptr = (sz_u8_t const *)text;
    sz_u8_t const *end = ptr + length;
    while (ptr < end) {
        sz_rune_t rune;
        sz_rune_length_t rune_length = sz_rune_decode((sz_cptr_t)ptr, (sz_cptr_t)end, &rune);
        if (rune_length == sz_rune_invalid_k) {
            ++ptr;
            continue;
        } // malformed byte: inert, passed through

        sz_bool_t hangul = (rune >= sz_utf8_normalize_hangul_s_base_k &&
                            rune < sz_utf8_normalize_hangul_s_base_k + sz_utf8_normalize_hangul_s_count_k)
                               ? sz_true_k
                               : sz_false_k;
        sz_utf8_normalize_props_t properties = sz_utf8_normalize_lookup_(rune);
        switch (form) {
        case sz_normal_form_nfc_k:
            if ((properties.quick_check & 3) || properties.canonical_combining_class != 0) return (sz_cptr_t)ptr;
            break;
        case sz_normal_form_nfkc_k:
            if ((properties.quick_check & 12) || properties.canonical_combining_class != 0) return (sz_cptr_t)ptr;
            break;
        case sz_normal_form_nfkc_casefold_k:
            if ((properties.quick_check & 16) || properties.canonical_combining_class != 0) return (sz_cptr_t)ptr;
            break;
        case sz_normal_form_nfd_k:
            if (properties.nfd || hangul || properties.canonical_combining_class != 0) return (sz_cptr_t)ptr;
            break;
        default: // sz_normal_form_nfkd_k
            if (properties.nfkd || hangul || properties.canonical_combining_class != 0) return (sz_cptr_t)ptr;
            break;
        }
        ptr += rune_length;
    }
    return STRINGZILLA_NULL_CHAR;
}

/** Map a normalization form to its hot-path <tt>sz_utf8_normalize_quick_check_k*</tt> flag bit. */
STRINGZILLA_CONSTEXPR sz_u8_t sz_utf8_normalize_form_flag_(sz_normal_form_t form) {
    switch (form) {
    case sz_normal_form_nfc_k: return sz_utf8_normalize_quick_check_nfc_k;
    case sz_normal_form_nfkc_k: return sz_utf8_normalize_quick_check_nfkc_k;
    case sz_normal_form_nfkc_casefold_k: return sz_utf8_normalize_quick_check_nfkc_casefold_k;
    case sz_normal_form_nfd_k: return sz_utf8_normalize_quick_check_nfd_k;
    default: return sz_utf8_normalize_quick_check_nfkd_k;
    }
}

/**
 *  @brief Cold per-codepoint verify shared by every vector scanner.
 *
 *  Walks from the byte @p position_io points at up to @p block_end and returns the first byte that
 *  begins a non-inert codepoint for @p form_flag, meaning a canonical-ordering violation or a
 *  quick-check No or Maybe, else @b STRINGZILLA_NULL_CHAR. Updates <tt>*position_io</tt> to where it
 *  stopped and carries <tt>*previous_canonical_combining_class_io</tt> across SIMD-block boundaries.
 *
 *  ASCII resets the combining class; 2-byte runes use the flat @c sz_utf8_normalize_twobyte_
 *  table, one load with no general parse; 3- and 4-byte runes parse and read
 *  @c sz_utf8_normalize_value_. This is the exact body the NEON backend ran inline, lifted here so
 *  all backends share one copy of the carry-sensitive logic. A malformed byte is an opaque 1-byte
 *  barrier: it is inert, never flagged and passed through unchanged, and resets the carried
 *  combining class, exactly like ASCII.
 */
STRINGZILLA_CONSTEXPR sz_cptr_t sz_utf8_normalize_verify_block_(sz_u8_t const **position_io, sz_u8_t const *block_end,
                                                                sz_u8_t const *end, sz_u8_t form_flag,
                                                                sz_u8_t *previous_canonical_combining_class_io) {
    sz_u8_t const *position = *position_io;
    sz_u8_t previous_canonical_combining_class = *previous_canonical_combining_class_io;
    while (position < block_end) {
        sz_u8_t const *codepoint_start = position;
        sz_u8_t lead = *position;
        sz_u16_t value;
        if (sz_utf8_is_ascii_(lead)) {
            previous_canonical_combining_class = 0, ++position;
            continue;
        }
        else if (lead >= 0xE0) { // 3-/4-byte: validating parse + props trie
            sz_rune_t rune;
            sz_rune_length_t rune_length = sz_rune_decode((sz_cptr_t)position, (sz_cptr_t)end, &rune);
            if (rune_length == sz_rune_invalid_k) {
                previous_canonical_combining_class = 0, ++position;
                continue;
            }
            value = sz_utf8_normalize_value_(rune);
            position += rune_length;
        }
        else if (position + 2 <= end && (position[1] & 0xC0u) == 0x80u && lead >= 0xC2u) {
            // 2-byte well-formed: inlined decode + flat lookup (one load, no parse)
            value = sz_utf8_normalize_twobyte_[((sz_rune_t)(lead & 0x1Fu) << 6) | (position[1] & 0x3Fu)];
            position += 2;
        }
        else { // malformed lead/continuation or truncated 2-byte: a 1-byte barrier, passed through
            previous_canonical_combining_class = 0, ++position;
            continue;
        }
        sz_u8_t canonical_combining_class = (sz_u8_t)(value & 0xFFu);
        if ((canonical_combining_class != 0 && canonical_combining_class < previous_canonical_combining_class) ||
            ((sz_u8_t)(value >> 8) & form_flag)) {
            *position_io = position;
            *previous_canonical_combining_class_io = previous_canonical_combining_class;
            return (sz_cptr_t)codepoint_start;
        }
        previous_canonical_combining_class = canonical_combining_class;
    }
    *position_io = position;
    *previous_canonical_combining_class_io = previous_canonical_combining_class;
    return STRINGZILLA_NULL_CHAR;
}

/**
 *  @brief A scan primitive: returns the first non-inert byte for @p form, or
 *      @b STRINGZILLA_NULL_CHAR if the span is provably already normalized. The single ISA-specific
 *      point both engines force-inline.
 *
 *  @c sz_utf8_normalize_classify_serial_ is the scalar reference;
 *  @c sz_utf8_normalize_classify_neon_ in <tt>neon.h</tt> is the vectorized override. Passing a constant
 *  function address into the always-inline @c STRINGZILLA_CONSTEXPR engines below devirtualizes the
 *  call at -O2 and -O3, so each backend pays no indirection - the same force-inlined
 *  function-pointer idiom the case-folding family uses.
 */
typedef sz_cptr_t (*sz_utf8_normalize_scan_t_)(sz_cptr_t, sz_size_t, sz_normal_form_t);

/** A clean-run kernel: writes what an inert run normalizes to and returns its length, with the
 *  signature of the @c utf8_uncased_fold kernels NFKC_Casefold passes. */
typedef sz_size_t (*sz_utf8_normalize_clean_t_)(sz_cptr_t, sz_size_t, sz_ptr_t);

/** The clean-run kernel of the four UAX #15 forms, whose inert runs are already normalized. */
STRINGZILLA_INLINE sz_size_t sz_utf8_normalize_copy_(sz_cptr_t source, sz_size_t source_length, sz_ptr_t target) {
    memcpy(target, source, source_length);
    return source_length;
}

/**
 *  @brief First codepoint from @p position to @p end that @p fold rewrites, or
 *      @b STRINGZILLA_NULL_CHAR if the run folds to itself, as an NFKC_Casefold clean run must.
 *
 *  Folds a chunk at a time into a stack buffer. The first byte that differs lies in the culprit,
 *  since every byte before it folded to itself.
 */
STRINGZILLA_INLINE sz_cptr_t sz_utf8_normalize_find_unfolded_(sz_u8_t const *position, sz_u8_t const *end,
                                                              sz_utf8_normalize_clean_t_ fold) {
    sz_u8_t folded[(sz_size_t)sz_utf8_normalize_fold_chunk_k * sz_utf8_fold_max_expansion_k];
    while (position < end) {
        sz_u8_t const *chunk_end = (sz_size_t)(end - position) > sz_utf8_normalize_fold_chunk_k
                                       ? position + sz_utf8_normalize_fold_chunk_k
                                       : end;
        // Never split a well-formed codepoint, which has at most three continuation bytes.
        for (sz_size_t step = 0; step != 3 && chunk_end != end && (*chunk_end & 0xC0u) == 0x80u; ++step) --chunk_end;
        sz_size_t const length = (sz_size_t)(chunk_end - position);
        sz_size_t const folded_length = fold((sz_cptr_t)position, length, (sz_ptr_t)folded);
        sz_size_t common = 0;
        while (common != length && common != folded_length && folded[common] == position[common]) ++common;
        if (common != length || folded_length != length) {
            sz_u8_t const *const changed = position + (common != length ? common : length - 1);
            for (;;) {
                sz_rune_t rune;
                sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)position, (sz_cptr_t)end, &rune);
                sz_u8_t const *const next = position + (rune_length == sz_rune_invalid_k ? 1 : rune_length);
                if (next > changed) return (sz_cptr_t)position;
                position = next;
            }
        }
        position = chunk_end;
    }
    return STRINGZILLA_NULL_CHAR;
}

/**
 *  @brief Does the codepoint or malformed byte at @p position open a safe split boundary
 *      for @p form?
 *
 *  A malformed byte is an opaque 1-byte barrier that never decomposes, composes or reorders, so it
 *  is always a safe boundary. A well-formed rune defers to @c sz_utf8_normalize_is_safe_boundary_.
 */
STRINGZILLA_INLINE sz_bool_t sz_utf8_normalize_boundary_at_(sz_u8_t const *position, sz_u8_t const *end,
                                                            sz_normal_form_t form) {
    sz_rune_t rune;
    sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)position, (sz_cptr_t)end, &rune);
    if (rune_length == sz_rune_invalid_k) return sz_true_k; // malformed byte: opaque barrier
    return sz_utf8_normalize_is_safe_boundary_(rune, form);
}

/**
 *  @brief Step @p position back to the start of the preceding codepoint, never crossing @p begin.
 *
 *  A backward UTF-8 scan that is malformed-safe: a continuation run that does not resolve to a
 *  well-formed lead, or that would cross @p begin, is treated as single literal bytes, so the
 *  cursor retreats exactly one byte rather than over-reading.
 */
STRINGZILLA_INLINE sz_u8_t const *sz_utf8_normalize_step_back_(sz_u8_t const *position, sz_u8_t const *begin) {
    sz_u8_t const *probe = position - 1;
    while (probe > begin && (*probe & 0xC0u) == 0x80u && (position - probe) < 4) --probe;
    sz_rune_t rune;
    sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)probe, (sz_cptr_t)position, &rune);
    // A clean rune ending exactly at `position` is the real predecessor; otherwise
    // retreat one byte.
    if (rune_length != sz_rune_invalid_k && probe + rune_length == position) return probe;
    return position - 1;
}

/** Normalize via skip-and-fix: copy the already-normalized runs verbatim, or @p fold them for
 *  NFKC_Casefold, located by the @p scan primitive, and run the decompose, reorder and compose
 *  engine only on the short dirty regions, each delimited by safe boundaries so composition never
 *  crosses a split. Shared across ISAs. */
STRINGZILLA_INLINE sz_size_t sz_utf8_normalize_engine_(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                       sz_ptr_t destination, sz_utf8_normalize_scan_t_ scan,
                                                       sz_utf8_normalize_clean_t_ fold) {
    sz_u8_t const *const begin = (sz_u8_t const *)source;
    sz_u8_t const *const end = begin + source_length;
    sz_u8_t *out = (sz_u8_t *)destination;
    sz_u8_t const *ptr = begin;
    sz_utf8_normalize_clean_t_ const clean = form == sz_normal_form_nfkc_casefold_k ? fold : &sz_utf8_normalize_copy_;

    while (ptr < end) {
        sz_cptr_t dirty = scan((sz_cptr_t)ptr, (sz_size_t)(end - ptr), form);
        if (dirty == STRINGZILLA_NULL_CHAR) { // rest is provably inert
            out += clean((sz_cptr_t)ptr, (sz_size_t)(end - ptr), (sz_ptr_t)out);
            break;
        }
        sz_u8_t const *dirty_ptr = (sz_u8_t const *)dirty;

        // Back up to the safe boundary that begins the affected segment (a Yes-starter, or a
        // malformed barrier, at/before dirty_ptr).
        sz_u8_t const *segment = dirty_ptr;
        while (segment > ptr) {
            if (sz_utf8_normalize_boundary_at_(segment, end, form)) break;
            segment = sz_utf8_normalize_step_back_(segment, ptr);
        }

        // Find the next safe boundary strictly after dirty_ptr - the end of the dirty region.
        sz_u8_t const *tail = dirty_ptr;
        {
            sz_rune_t rune;
            sz_rune_length_t rune_length = sz_rune_decode((sz_cptr_t)tail, (sz_cptr_t)end, &rune);
            tail += rune_length == sz_rune_invalid_k ? 1 : rune_length;
        }
        while (tail < end) {
            if (sz_utf8_normalize_boundary_at_(tail, end, form)) break;
            sz_rune_t rune;
            sz_rune_length_t rune_length = sz_rune_decode((sz_cptr_t)tail, (sz_cptr_t)end, &rune);
            tail += rune_length == sz_rune_invalid_k ? 1 : rune_length;
        }

        // Emit the clean prefix through its kernel, then normalize the bounded dirty region.
        out += clean((sz_cptr_t)ptr, (sz_size_t)(segment - ptr), (sz_ptr_t)out);
        sz_utf8_normalize_out_t sink;
        sink.dst = out;
        sink.cmp = STRINGZILLA_NULL, sink.cmp_end = STRINGZILLA_NULL;
        sink.written = 0, sink.matches = sz_true_k;
        sz_utf8_normalize_run_((sz_cptr_t)segment, (sz_size_t)(tail - segment), form, &sink);
        out += sink.written;
        ptr = tail;
    }
    sz_size_t const normalized_length = (sz_size_t)(out - (sz_u8_t *)destination);
    sz_assert_(normalized_length <= sz_utf8_normalize_target_capacity(source_length, form) &&
               "Normalizing outgrew the per-form bound");
    sz_assert_no_overlap_(destination, normalized_length, source, source_length);
    return normalized_length;
}

/**
 *  @brief Find the first byte that proves @p source is not in @p form, or @b STRINGZILLA_NULL_CHAR
 *      if it is.
 *
 *  Shared across ISAs; the dirty runs are located by the @p scan primitive. That scanner is a
 *  conservative superset, flagging every byte with a nonzero canonical combining class so the
 *  normalizer can blindly re-fix, so a stop is not by itself a violation - a well-ordered bare
 *  combining mark is valid NFD. We therefore verify exactly: a combining segment, delimited by safe
 *  boundaries so the check is compositional, is in @p form @b iff normalizing it reproduces it
 *  byte-for-byte. If it changes, it holds the violation; otherwise we skip it and keep scanning.
 *  This single rule is exact for all five forms, subsuming the No, Maybe and order cases.
 *  NFKC_Casefold leaves case-only changes to its clean runs, so each of them must also @p fold to
 *  itself, and the first codepoint that does not, always a safe boundary, is the violation.
 *
 *  We return the first codepoint of that segment with a non-Yes quick-check or out of canonical
 *  order, not the @p scan stop. This is backend-independent, as a conservative serial scan and an
 *  exact NEON scan walk past the same benign segments and back up to the same boundary, and every
 *  byte before the returned pointer is in @p form. It may compose or reorder backwards, so a
 *  caller normalizing from there on must back up to the starter before it.
 */
STRINGZILLA_INLINE sz_cptr_t sz_utf8_find_denormalized_engine_(sz_cptr_t source, sz_size_t source_length,
                                                               sz_normal_form_t form, sz_utf8_normalize_scan_t_ scan,
                                                               sz_utf8_normalize_clean_t_ fold) {
    sz_u8_t const *const end = (sz_u8_t const *)source + source_length;
    sz_u8_t const *cur = (sz_u8_t const *)source;

    while (cur < end) {
        // Fast path: the scanner spans the already-normalized run (NEON: 26-94 GB/s).
        sz_cptr_t stop = scan((sz_cptr_t)cur, (sz_size_t)(end - cur), form);
        if (form == sz_normal_form_nfkc_casefold_k) {
            sz_cptr_t const unfolded = sz_utf8_normalize_find_unfolded_(
                cur, stop == STRINGZILLA_NULL_CHAR ? end : (sz_u8_t const *)stop, fold);
            if (unfolded != STRINGZILLA_NULL_CHAR) return unfolded;
        }
        if (stop == STRINGZILLA_NULL_CHAR) return STRINGZILLA_NULL_CHAR;

        // Resolve the flagged byte exactly by normalizing its combining segment and comparing.
        sz_u8_t const *stop_ptr = (sz_u8_t const *)stop;
        sz_u8_t const *segment = stop_ptr;
        while (segment > cur) {
            if (sz_utf8_normalize_boundary_at_(segment, end, form)) break;
            segment = sz_utf8_normalize_step_back_(segment, cur);
        }
        // The next safe boundary strictly after the flagged codepoint ends the segment.
        sz_u8_t const *tail = stop_ptr;
        {
            sz_rune_t rune;
            sz_rune_length_t rune_length = sz_rune_decode((sz_cptr_t)tail, (sz_cptr_t)end, &rune);
            tail += rune_length == sz_rune_invalid_k ? 1 : rune_length;
        }
        while (tail < end) {
            if (sz_utf8_normalize_boundary_at_(tail, end, form)) break;
            sz_rune_t rune;
            sz_rune_length_t rune_length = sz_rune_decode((sz_cptr_t)tail, (sz_cptr_t)end, &rune);
            tail += rune_length == sz_rune_invalid_k ? 1 : rune_length;
        }
        sz_utf8_normalize_out_t out;
        out.dst = STRINGZILLA_NULL;
        out.cmp = segment, out.cmp_end = tail;
        out.written = 0, out.matches = sz_true_k;
        sz_utf8_normalize_run_((sz_cptr_t)segment, (sz_size_t)(tail - segment), form, &out);
        if (!out.matches || out.cmp != tail) {
            sz_u8_t previous_canonical_combining_class = 0;
            sz_cptr_t const violation = sz_utf8_normalize_verify_block_(
                &segment, tail, end, sz_utf8_normalize_form_flag_(form), &previous_canonical_combining_class);
            sz_assert_(violation != STRINGZILLA_NULL_CHAR &&
                       "A segment that changes has a codepoint breaking the form");
            return violation;
        }
        cur = tail; // already-normalized here; keep scanning
    }
    return STRINGZILLA_NULL_CHAR;
}

#if STRINGZILLA_TARGET_SERIAL
#if STRINGZILLA_FAMILY_UTF8_NORMALIZE

STRINGZILLA_API sz_status_t sz_utf8_normalize_serial(sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form,
                                                     sz_ptr_t target, sz_size_t *target_length, sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *target_length = sz_utf8_normalize_engine_(source, source_length, form, target, &sz_utf8_normalize_classify_serial_,
                                               &sz_utf8_uncased_fold_serial_);
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_utf8_find_denormalized_serial(sz_cptr_t source, sz_size_t source_length,
                                                             sz_normal_form_t form, sz_cptr_t *match,
                                                             sz_stream_t stream) {
    sz_assert_(stream == STRINGZILLA_NULL);
    *match = sz_utf8_find_denormalized_engine_(source, source_length, form, &sz_utf8_normalize_classify_serial_,
                                               &sz_utf8_uncased_fold_serial_);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_UTF8_NORMALIZE

#endif // STRINGZILLA_TARGET_SERIAL

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_UTF8_NORMALIZE_SERIAL_H_
