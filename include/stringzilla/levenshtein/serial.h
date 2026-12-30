/**
 *  @file include/stringzilla/levenshtein/serial.h
 *  @author Ash Vardanian
 *  @date September 6, 2023
 *  @brief Serial backend for Levenshtein edit distances with Myers' bit-parallel algorithm.
 *
 *  It scores a batch of prepared queries against a batch of candidates, over bytes or over UTF-8
 *  runes, and holds the cross-product engine every backend scores through and the step primitives
 *  every SIMD backend mirrors.
 *
 *  @sa c/stringzilla/levenshtein.h
 */
#ifndef STRINGZILLA_LEVENSHTEIN_SERIAL_H_
#define STRINGZILLA_LEVENSHTEIN_SERIAL_H_

#include "stringzilla/types.h"             // `sz_u64_t`
#include "stringzilla/capabilities.h"      // `sz_cap_cpus_k`
#include "stringzilla/utf8_runes/serial.h" // `sz_rune_decode`, `sz_utf8_first_continuation_ok_`

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Generic Public Helpers

/** One query's bit-parallel state, prepared once and read by every candidate: every symbol maps to
 *  a class that indexes the match masks, a view over caller-owned memory with no length ceiling. */
typedef struct sz_levenshtein_query_t {

    /** Entry @c word * stride + class on a host tier, @c class * stride + word on a device; bit
     *  @c i of either: symbol @c word * 64 + i is that class. */
    sz_u64_t const *masks;

    /** Bytes only: the mask row each of the 256 byte values reads. */
    sz_u8_t const *byte_to_class;

    /** Bytes only, or null: when the query's present bytes differ in their low nibbles, the byte
     *  each low-nibble slot holds, then each slot's class, then the absent class, sixteen, sixteen
     *  and one entries, so two nibble shuffles class any byte. */
    sz_u8_t const *byte_slots;

    /** UTF-8 only: class row per 256-rune page, zero for a page the query lacks. */
    sz_u16_t const *page_rows;

    /** UTF-8 only: the rows the page table indexes, 256 classes each. */
    sz_u32_t const *class_rows;

    /** Mask rows: one per distinct symbol, plus the row an absent symbol reads; on a host tier as
     *  many as a word's table holds, the rows past the query's own reading zero. */
    sz_size_t classes;

    /** The classes of one word's table on a host tier, @ref sz_levenshtein_table_width ; the
     *  words of one class's row on a device, warp padded. */
    sz_size_t stride;

    /** In symbols: bytes, or runes for a UTF-8 query. */
    sz_size_t length;
} sz_levenshtein_query_t;

/** Byte values, which is both the byte-to-class map's length and the most classes a byte
 *  query can take. */
enum { sz_levenshtein_byte_classes_k = 256 };

/** Words a class row is padded to: a warp's width, so a lane reading its own word skewed owns
 *  its own bank. */
enum { sz_levenshtein_words_stride_k = 32 };

/** Words from one class's mask row to the next: the query's words, padded
 *  to @c sz_levenshtein_words_stride_k. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_query_stride(sz_size_t length) {
    return (sz_levenshtein_query_words(length) + sz_levenshtein_words_stride_k - 1) &
           ~(sz_size_t)(sz_levenshtein_words_stride_k - 1);
}

/** Words from one class's mask row to the next for a query a walk prepares in its own span: odd, so
 *  lanes stepping different classes' rows at the same word spread over every bank pair. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_walk_stride(sz_size_t words) { return words | 1; }

/** Classes one word's mask table holds on a host tier: the query's classes rounded up to the
 *  next of 8, 32 and 64 a register table takes, so a lookup is one, two or four table shuffles,
 *  or to a multiple of 8 past 64, read by loads. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_table_width(sz_size_t classes) {
    return classes <= 8 ? 8 : classes <= 32 ? 32 : classes <= 64 ? 64 : sz_size_divide_round_up(classes, 8) * 8;
}

/** The stride of the mask plane of a query of @p length symbols and @p classes classes prepared for
 *  @p capability : a host tier reads a word's classes side by side, a device a class's words. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_plane_stride_(sz_capability_t capability, sz_size_t length,
                                                             sz_size_t classes) {
    return (capability & sz_cap_cpus_k) != 0 ? sz_levenshtein_table_width(classes)
                                             : sz_levenshtein_query_stride(length);
}

/** Entries the mask plane of a query of @p length symbols and @p classes classes takes on
 *  @p capability . */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_plane_entries_(sz_capability_t capability, sz_size_t length,
                                                              sz_size_t classes) {
    return (capability & sz_cap_cpus_k) != 0 ? sz_levenshtein_query_words(length) * sz_levenshtein_table_width(classes)
                                             : classes * sz_levenshtein_query_stride(length);
}

/** The entry of @p class_id 's mask at @p word in a plane of @p stride for @p capability . */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_plane_entry_(sz_capability_t capability, sz_size_t stride,
                                                            sz_size_t class_id, sz_size_t word) {
    return (capability & sz_cap_cpus_k) != 0 ? word * stride + class_id : class_id * stride + word;
}

/** Mask entries a byte query of @p length bytes can take on the host: a word's table holding a
 *  class per distinct byte, plus the absent byte's. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_query_mask_entries(sz_size_t length) {
    return sz_levenshtein_plane_entries_(sz_cap_serial_k, length,
                                         sz_min_of_two(length + 1, (sz_size_t)sz_levenshtein_byte_classes_k));
}

/** Mask entries a UTF-8 query of @p runes runes can take on the host: a word's table holding a
 *  class per distinct rune, plus the absent rune's. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_query_mask_entries_utf8(sz_size_t runes) {
    return sz_levenshtein_plane_entries_(sz_cap_serial_k, runes, runes + 1);
}

/**
 *  @brief Builds the match masks of the byte string @p text into @p masks, a host tier's word-major
 *      tables, and points @p query at them.
 *  @param[out] masks Caller-owned, @c sz_levenshtein_query_mask_entries(length) entries, of which
 *      the first @c words × stride are written.
 *  @param[out] byte_to_class Caller-owned, @c sz_levenshtein_byte_classes_k entries; the
 *      transposes read it.
 *  @return @c sz_success_k, or @c sz_unexpected_dimensions_k for an empty query, whose distance is
 *      every candidate's length.
 */
STRINGZILLA_CONSTEXPR sz_status_t sz_levenshtein_query_prepare_(sz_cptr_t text, sz_size_t length,
                                                                sz_capability_t capability, sz_u64_t *masks,
                                                                sz_u8_t *byte_to_class, sz_levenshtein_query_t *query) {
    if (length == 0) return sz_unexpected_dimensions_k;
    // First pass: flag the byte values the query holds, then hand them dense classes in byte order. The row past
    // them is what a byte the query lacks reads, and a query holding all 256 values has no such byte.
    for (sz_size_t byte = 0; byte != sz_levenshtein_byte_classes_k; ++byte) byte_to_class[byte] = 0;
    for (sz_size_t position = 0; position != length; ++position) byte_to_class[(sz_u8_t)text[position]] = 1;
    sz_size_t distinct = 0;
    for (sz_size_t byte = 0; byte != sz_levenshtein_byte_classes_k; ++byte) distinct += byte_to_class[byte];
    sz_size_t const classes = sz_min_of_two(distinct + 1, (sz_size_t)sz_levenshtein_byte_classes_k);
    for (sz_size_t byte = 0, next_class = 0; byte != sz_levenshtein_byte_classes_k; ++byte)
        byte_to_class[byte] = byte_to_class[byte] ? (sz_u8_t)next_class++ : (sz_u8_t)(classes - 1);
    // Second pass: the plane's stride is known, so every byte sets its bit in its class's mask.
    sz_size_t const stride = sz_levenshtein_plane_stride_(capability, length, classes);
    sz_size_t const entries = sz_levenshtein_plane_entries_(capability, length, classes);
    for (sz_size_t entry = 0; entry != entries; ++entry) masks[entry] = 0;
    for (sz_size_t position = 0; position != length; ++position)
        masks[sz_levenshtein_plane_entry_(capability, stride, byte_to_class[(sz_u8_t)text[position]], position >> 6)] |=
            (sz_u64_t)1 << (position & 63);
    query->masks = masks;
    query->byte_to_class = byte_to_class;
    query->byte_slots = STRINGZILLA_NULL;
    query->page_rows = STRINGZILLA_NULL;
    query->class_rows = STRINGZILLA_NULL;
    query->classes = (capability & sz_cap_cpus_k) != 0 ? stride : classes;
    query->stride = stride;
    query->length = length;
    return sz_success_k;
}

STRINGZILLA_CONSTEXPR sz_status_t sz_levenshtein_query_prepare(sz_cptr_t text, sz_size_t length, sz_u64_t *masks,
                                                               sz_u8_t *byte_to_class, sz_levenshtein_query_t *query) {
    return sz_levenshtein_query_prepare_(text, length, sz_cap_serial_k, masks, byte_to_class, query);
}

/** Unicode as 256-rune pages: the page table a UTF-8 query indexes by @c rune >> 8. Its
 *  @c u16 entries fill a whole number of cache lines, so the class rows follow it at a
 *  constant aligned offset. */
enum { sz_levenshtein_utf8_pages_k = 0x110000 / 256 };
sz_static_assert_(sz_levenshtein_utf8_pages_k * sizeof(sz_u16_t) % 64 == 0,
                  sz_levenshtein_utf8_page_table_fills_cache_lines);

/** The class of @p rune under a UTF-8 @p query: two loads through the page table, zero for a rune
 *  the query lacks. */
STRINGZILLA_CONSTEXPR sz_u32_t sz_levenshtein_utf8_class(sz_levenshtein_query_t const *query, sz_rune_t rune) {
    return query->class_rows[(sz_size_t)query->page_rows[rune >> 8] * 256 + (rune & 255)];
}

/** The rune at @p position of @p text, advancing it past the rune, or past the maximal ill-formed
 *  subpart that reads as one @c U+FFFD, as every @c sz_utf8_decode backend splits a text. */
STRINGZILLA_CONSTEXPR sz_rune_t sz_levenshtein_next_rune_(sz_cptr_t text, sz_size_t length, sz_size_t *position) {
    if (*position >= length) return 0;
    sz_rune_t rune;
    sz_rune_length_t const consumed = sz_rune_decode(text + *position, text + length, &rune);
    if (consumed != sz_rune_invalid_k) {
        *position += consumed;
        return rune;
    }
    // Two flags, not `sz_utf8_maximal_subpart_`, whose inlined branches slow the well-formed path.
    sz_u8_t const lead = (sz_u8_t)text[*position];
    sz_size_t const available = length - *position;
    sz_size_t const second = available > 1 && lead >= 0xE0 && lead <= 0xF4 &&
                             sz_utf8_first_continuation_ok_(lead, (sz_u8_t)text[*position + 1]);
    sz_size_t const third = second && available > 2 && sz_utf8_is_continuation_((sz_u8_t)text[*position + 2]);
    *position += 1 + second + third;
    return (sz_rune_t)sz_rune_replacement_k;
}

STRINGZILLA_INLINE sz_size_t sz_levenshtein_utf8_runes_(sz_cptr_t text, sz_size_t length) {
    sz_size_t runes = 0;
    for (sz_size_t position = 0; position < length; ++runes) sz_levenshtein_next_rune_(text, length, &position);
    return runes;
}

/** Runes in @p text under the decoding the family applies: one @c U+FFFD per maximal ill-formed
 *  subpart, as @c sz_utf8_decode_serial emits them. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_utf8_runes(sz_cptr_t text, sz_size_t length) {
    return sz_levenshtein_utf8_runes_(text, length);
}

/** The fewest edits between a query of @p query_length symbols and a text of @p bytes bytes
 *  under @p symbol: their lengths' difference, as a UTF-8 text holds between a quarter of its
 *  bytes and all of them in runes. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_length_gap(sz_levenshtein_symbol_t symbol, sz_size_t query_length,
                                                          sz_size_t bytes) {
    sz_size_t const fewest = symbol == sz_levenshtein_runes_k ? sz_size_divide_round_up(bytes, 4) : bytes;
    return fewest > query_length ? fewest - query_length : query_length > bytes ? query_length - bytes : 0;
}

STRINGZILLA_INLINE sz_size_t sz_levenshtein_utf8_pages_bytes_(sz_size_t runes) {
    sz_size_t const rows = sz_min_of_two(runes, (sz_size_t)sz_levenshtein_utf8_pages_k) + 1;
    return sz_levenshtein_utf8_pages_k * sizeof(sz_u16_t) + rows * 256 * sizeof(sz_u32_t);
}

/** Bytes ahead of the page table in a device walk's UTF-8 query span: the classes, the page rows
 *  and the runes, which one lane counts and every lane reads. */
enum { sz_levenshtein_utf8_span_header_k = 16 };

/** Scratch the page table of a @p runes -rune query takes: the page index, then one class row per
 *  page the query can touch plus the all-zero row. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_utf8_pages_bytes(sz_size_t runes) {
    return sz_levenshtein_utf8_pages_bytes_(runes);
}

STRINGZILLA_INLINE sz_status_t sz_levenshtein_query_prepare_utf8_(sz_cptr_t text, sz_size_t length,
                                                                  sz_capability_t capability, sz_u64_t *masks,
                                                                  void *pages, sz_levenshtein_query_t *query) {
    if (length == 0) return sz_unexpected_dimensions_k;
    sz_u16_t *const page_rows = (sz_u16_t *)pages;
    sz_u32_t *const class_rows = (sz_u32_t *)(page_rows + sz_levenshtein_utf8_pages_k);
    for (sz_size_t page = 0; page != sz_levenshtein_utf8_pages_k; ++page) page_rows[page] = 0;
    for (sz_size_t entry = 0; entry != 256; ++entry) class_rows[entry] = 0;
    // First pass: a fresh row for every page first seen, a fresh class for every rune first seen.
    sz_size_t count = 0, rows = 1, classes = 1;
    for (sz_size_t position = 0; position < length; ++count) {
        sz_rune_t const rune = sz_levenshtein_next_rune_(text, length, &position);
        if (page_rows[rune >> 8] == 0) {
            page_rows[rune >> 8] = (sz_u16_t)rows++;
            for (sz_size_t entry = 0; entry != 256; ++entry) class_rows[page_rows[rune >> 8] * 256 + entry] = 0;
        }
        sz_u32_t *const class_slot = class_rows + (sz_size_t)page_rows[rune >> 8] * 256 + (rune & 255);
        if (*class_slot == 0) *class_slot = (sz_u32_t)classes++;
    }
    query->page_rows = page_rows;
    query->class_rows = class_rows;
    sz_size_t const stride = sz_levenshtein_plane_stride_(capability, count, classes);
    sz_size_t const entries = sz_levenshtein_plane_entries_(capability, count, classes);
    query->classes = (capability & sz_cap_cpus_k) != 0 ? stride : classes;
    for (sz_size_t entry = 0; entry != entries; ++entry) masks[entry] = 0;
    // Second pass: the plane's stride is known, so every rune sets its bit in its class's mask.
    sz_size_t rune_index = 0;
    for (sz_size_t position = 0; position < length; ++rune_index) {
        sz_rune_t const rune = sz_levenshtein_next_rune_(text, length, &position);
        masks[sz_levenshtein_plane_entry_(capability, stride, sz_levenshtein_utf8_class(query, rune),
                                          rune_index >> 6)] |= (sz_u64_t)1 << (rune_index & 63);
    }
    query->masks = masks;
    query->byte_to_class = STRINGZILLA_NULL;
    query->byte_slots = STRINGZILLA_NULL;
    query->stride = stride;
    query->length = count;
    return sz_success_k;
}

/**
 *  @brief Builds the match masks of the UTF-8 string @p text into @p masks, a host tier's
 *      word-major tables, its rune classes into the page table at @p pages, and points @p query at
 *      both. Classes follow first appearance.
 *  @param[in] text The UTF-8 bytes of the query.
 *  @param[in] length Number of bytes in @p text.
 *  @param[out] masks Caller-owned, @c sz_levenshtein_query_mask_entries_utf8(runes) entries for a
 *      query of @c runes runes, of which the first @c words × stride are written.
 *  @param[out] pages Caller-owned, @c sz_levenshtein_utf8_pages_bytes(runes)
 *      bytes, cache-line aligned.
 *  @param[out] query The prepared query, pointing at @p masks and @p pages.
 *  @return @c sz_success_k, or @c sz_unexpected_dimensions_k for an empty query, whose distance is
 *      every candidate's rune count.
 */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_query_prepare_utf8(sz_cptr_t text, sz_size_t length, sz_u64_t *masks,
                                                                 void *pages, sz_levenshtein_query_t *query) {
    return sz_levenshtein_query_prepare_utf8_(text, length, sz_cap_serial_k, masks, pages, query);
}

/** Positions one transpose spans: a candidate's classes are emitted this many at
 *  a time, transposed. */
enum { sz_levenshtein_positions_per_transpose_k = 256 };

/** How wide a transpose's class ids are: bytes are their own classes and fit a byte, rune
 *  classes need four. */
typedef enum sz_levenshtein_classes_width_t {
    sz_levenshtein_classes_u8_k = 1,
    sz_levenshtein_classes_u32_k = 4,
} sz_levenshtein_classes_width_t;

/**
 *  @brief Transposes the next @p positions symbols of each of @p candidates texts into class ids.
 *
 *  The symbol at transpose position @c p of candidate @c c lands at p × candidates + c, and a
 *  candidate past its text reads as class zero. Returns the positions filled, below @p positions
 *  only once every candidate has run dry.
 *
 *  A candidate that runs dry inside the transpose writes its exact symbol count to
 *  @p symbol_counts; until then the entry keeps the byte count the caller seeded.
 *
 *  @param[in,out] cursors Byte offsets into each candidate's text, advanced past what was emitted.
 *  @param[in] transpose_start The absolute position of the transpose's first symbol.
 *  @param[out] transpose_classes @c positions × candidates class ids, of which the rows filled are
 *      written, @c sz_u32_t for the transposes here.
 */
typedef sz_size_t (*sz_levenshtein_transpose_t_)(sz_levenshtein_query_t const *query, sz_cptr_t const *texts,
                                                 sz_u64_t const *byte_counts, sz_size_t candidates, sz_size_t *cursors,
                                                 sz_u64_t *symbol_counts, sz_size_t transpose_start,
                                                 sz_size_t positions, void *transpose_classes);

STRINGZILLA_INLINE sz_size_t sz_levenshtein_transpose_(sz_levenshtein_query_t const *query, sz_cptr_t const *texts,
                                                       sz_u64_t const *byte_counts, sz_size_t candidates,
                                                       sz_size_t *cursors, sz_u64_t *symbol_counts,
                                                       sz_size_t transpose_start, sz_size_t positions,
                                                       void *transpose_classes) {
    sz_unused_(symbol_counts), sz_unused_(transpose_start);
    sz_u8_t const *const byte_to_class = query->byte_to_class;
    sz_u32_t *const classes = (sz_u32_t *)transpose_classes;
    sz_size_t filled = 0;
    for (sz_size_t candidate = 0; candidate != candidates; ++candidate)
        filled = sz_max_of_two(filled,
                               sz_min_of_two(positions, (sz_size_t)byte_counts[candidate] - cursors[candidate]));
    for (sz_size_t position = 0; position != filled; ++position)
        for (sz_size_t candidate = 0; candidate != candidates; ++candidate)
            classes[position * candidates + candidate] =
                cursors[candidate] < byte_counts[candidate]
                    ? byte_to_class[(sz_u8_t)texts[candidate][cursors[candidate]++]]
                    : 0;
    return filled;
}

/** The byte transpose: every byte takes the class the query gave it, and the byte count is
 *  the symbol count. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_transpose(sz_levenshtein_query_t const *query, sz_cptr_t const *texts,
                                                      sz_u64_t const *byte_counts, sz_size_t candidates,
                                                      sz_size_t *cursors, sz_u64_t *symbol_counts,
                                                      sz_size_t transpose_start, sz_size_t positions,
                                                      void *transpose_classes) {
    return sz_levenshtein_transpose_(query, texts, byte_counts, candidates, cursors, symbol_counts, transpose_start,
                                     positions, transpose_classes);
}

STRINGZILLA_INLINE sz_size_t sz_levenshtein_transpose_utf8_(sz_levenshtein_query_t const *query, sz_cptr_t const *texts,
                                                            sz_u64_t const *byte_counts, sz_size_t candidates,
                                                            sz_size_t *cursors, sz_u64_t *symbol_counts,
                                                            sz_size_t transpose_start, sz_size_t positions,
                                                            void *transpose_classes) {
    sz_u32_t *const classes = (sz_u32_t *)transpose_classes;
    sz_size_t filled = 0;
    for (sz_size_t candidate = 0; candidate != candidates; ++candidate) {
        sz_size_t emitted = 0;
        for (; emitted != positions && cursors[candidate] < byte_counts[candidate]; ++emitted)
            classes[emitted * candidates + candidate] = sz_levenshtein_utf8_class(
                query, sz_levenshtein_next_rune_(texts[candidate], byte_counts[candidate], cursors + candidate));
        if (emitted != 0 && cursors[candidate] == byte_counts[candidate])
            symbol_counts[candidate] = transpose_start + emitted;
        // Pads rows below `filled` row by row, as compilers turn a padded column into scatters.
        for (sz_size_t position = filled; position < emitted; ++position)
            for (sz_size_t earlier = 0; earlier != candidate; ++earlier) classes[position * candidates + earlier] = 0;
        filled = sz_max_of_two(filled, emitted);
        for (sz_size_t position = emitted; position != filled; ++position)
            classes[position * candidates + candidate] = 0;
    }
    return filled;
}

/** The UTF-8 transpose: every rune decodes and takes the class the query gave it. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_transpose_utf8(sz_levenshtein_query_t const *query, sz_cptr_t const *texts,
                                                           sz_u64_t const *byte_counts, sz_size_t candidates,
                                                           sz_size_t *cursors, sz_u64_t *symbol_counts,
                                                           sz_size_t transpose_start, sz_size_t positions,
                                                           void *transpose_classes) {
    return sz_levenshtein_transpose_utf8_(query, texts, byte_counts, candidates, cursors, symbol_counts,
                                          transpose_start, positions, transpose_classes);
}

STRINGZILLA_INLINE sz_size_t sz_levenshtein_transpose_runes_(sz_levenshtein_query_t const *query,
                                                             sz_cptr_t const *texts, sz_u64_t const *byte_counts,
                                                             sz_size_t candidates, sz_size_t *cursors,
                                                             sz_u64_t *symbol_counts, sz_size_t transpose_start,
                                                             sz_size_t positions, void *transpose_classes) {
    sz_unused_(symbol_counts), sz_unused_(transpose_start);
    sz_u32_t *const classes = (sz_u32_t *)transpose_classes;
    sz_size_t filled = 0;
    for (sz_size_t candidate = 0; candidate != candidates; ++candidate)
        filled = sz_max_of_two(
            filled,
            sz_min_of_two(positions, (sz_size_t)(byte_counts[candidate] - cursors[candidate]) / sizeof(sz_rune_t)));
    for (sz_size_t candidate = 0; candidate != candidates; ++candidate) {
        sz_rune_t const *const runes = (sz_rune_t const *)sz_advance_bytes_const_(texts[candidate], cursors[candidate]);
        sz_size_t const taken = sz_min_of_two(
            filled, (sz_size_t)(byte_counts[candidate] - cursors[candidate]) / sizeof(sz_rune_t));
        for (sz_size_t position = 0; position != taken; ++position)
            classes[position * candidates + candidate] = sz_levenshtein_utf8_class(query, runes[position]);
        for (sz_size_t position = taken; position != filled; ++position) classes[position * candidates + candidate] = 0;
        cursors[candidate] += taken * sizeof(sz_rune_t);
    }
    return filled;
}

/** The decoded-rune transpose: every text is runes already decoded, its byte count four per rune,
 *  and every rune takes the class the query gave it. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_transpose_runes(sz_levenshtein_query_t const *query, sz_cptr_t const *texts,
                                                            sz_u64_t const *byte_counts, sz_size_t candidates,
                                                            sz_size_t *cursors, sz_u64_t *symbol_counts,
                                                            sz_size_t transpose_start, sz_size_t positions,
                                                            void *transpose_classes) {
    return sz_levenshtein_transpose_runes_(query, texts, byte_counts, candidates, cursors, symbol_counts,
                                           transpose_start, positions, transpose_classes);
}

/** Symbols one side of a tile of the device wavefront spans. */
enum { sz_levenshtein_tile_side_k = 128 };

/** Lanes a warped candidate is spread across, which is a warp or a simdgroup, and the query words
 *  one lane keeps verticals for, so a warp at its widest reaches the family's word limit. */
enum {
    sz_levenshtein_gpu_warp_lanes_k = 32,
    sz_levenshtein_gpu_warp_words_per_lane_max_k = (int)sz_levenshtein_gpu_words_max_k /
        sz_levenshtein_gpu_warp_lanes_k,
};

/** Query words from which the warped rung is launched rather than the threaded one, since a
 *  threaded warp costs the longest of its thirty-two candidates while a warped candidate costs its
 *  own, so the two cross with the longest candidate rather than with the query. */
enum { sz_levenshtein_gpu_warp_words_min_k = 16 };

/** Rows one launch's query axis spans, past which a rung is cut into several launches of the
 *  same kernel. */
enum { sz_levenshtein_gpu_grid_rows_max_k = 65535 };

/** Times over the device's resident threads a batch must reach before a narrow rung is
 *  launched at all. Below it neither rung's grid fills the device and the narrower one loses
 *  the latency it cannot hide; swept on XLSum words, the two cross between two and four
 *  million candidates on a 188-multiprocessor device, at both lane widths rather than at a
 *  count that scales with the lanes. */
enum { sz_levenshtein_gpu_lanes_waves_min_k = 12 };

#pragma endregion Generic Public Helpers

#pragma region Generic Internal Helpers

/** Empty strings and power-of-two length ranges across the full size type. */
enum { sz_levenshtein_length_buckets_k = sizeof(sz_size_t) * 8 + 2 };

/** One contiguous group of original indices with similar string lengths. */
typedef struct sz_levenshtein_length_bucket_t {

    /** First index in the reordered index array. */
    sz_size_t offset;

    /** Number of indices in the bucket. */
    sz_size_t count;

    /** Maximum string length in the bucket. */
    sz_size_t length_max;
} sz_levenshtein_length_bucket_t;

/** Maps lengths to buckets: empty, one, two, three through four, five through eight, and so on. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_length_bucket_(sz_size_t length) {
    return length <= 1 ? length : sz_size_log2i_nonzero(length - 1) + 2;
}

/** The bit of the query's last symbol within its last word: where the score deltas are read. */
STRINGZILLA_CONSTEXPR sz_u64_t sz_levenshtein_last_symbol_bit_(sz_size_t length) {
    return (sz_u64_t)1 << ((length - 1) & 63);
}

/** The shift that turns that bit into a one. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_last_symbol_shift_(sz_size_t length) { return (length - 1) & 63; }

/** When a walk must next read scores, and whose: one compare a position, and a scan
 *  with no test. */
typedef struct sz_levenshtein_deadline_t {

    /** The earliest position, in the walk's own coordinates, at which a candidate ends. */
    sz_size_t position;

    /** The candidates whose text ends at that position, one bit each, at most one per lane. */
    sz_u64_t retiring;
} sz_levenshtein_deadline_t;

/** The next deadline over the candidates still @p unread, whose symbol counts @p counts holds. */
STRINGZILLA_INLINE sz_levenshtein_deadline_t sz_levenshtein_deadline_(sz_u64_t unread, sz_u64_t const *counts) {
    sz_levenshtein_deadline_t deadline;
    deadline.position = STRINGZILLA_SIZE_MAX, deadline.retiring = 0;
    for (sz_u64_t pending = unread; pending; pending &= pending - 1) {
        sz_size_t const candidate = (sz_size_t)sz_u64_ctz(pending);
        sz_size_t const ends_at = (sz_size_t)counts[candidate];
        if (ends_at < deadline.position) deadline.position = ends_at, deadline.retiring = (sz_u64_t)1 << candidate;
        else if (ends_at == deadline.position) deadline.retiring |= (sz_u64_t)1 << candidate;
    }
    return deadline;
}

/** Positions between radius freeze tests, which a walk folds into its deadline: a test costs a
 *  fraction of a step, and a walk past the radius still stops within a few symbols. */
enum { sz_levenshtein_freeze_positions_k = 16 };

/** The first freeze test of a walk, or never when @p radius bounds nothing. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_freeze_start_(sz_ssize_t radius) {
    return radius < STRINGZILLA_SSIZE_MAX ? (sz_size_t)sz_levenshtein_freeze_positions_k : STRINGZILLA_SIZE_MAX;
}

/** The radius a walk's freeze tests compare against: @p bound, or @c STRINGZILLA_SSIZE_MAX, which
 *  turns them off, for a bound no signed size reaches. */
STRINGZILLA_CONSTEXPR sz_ssize_t sz_levenshtein_radius_(sz_size_t bound) {
    return bound < (sz_size_t)STRINGZILLA_SSIZE_MAX ? (sz_ssize_t)bound : STRINGZILLA_SSIZE_MAX;
}

/** What a candidate at @p distance reports under @p bound: the distance within it,
 *  and @p bound + 1 past it. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_bounded_(sz_size_t distance, sz_size_t bound) {
    return distance > bound ? bound + 1 : distance;
}

/** Rounds @p bytes up to a cache line, so every scratch area below starts aligned. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_align64_(sz_size_t bytes) { return (bytes + 63) & ~(sz_size_t)63; }

/** Eight bytes as their eight classes, packed the same way, so a transpose's byte transposes
 *  stay byte transposes. */
STRINGZILLA_INLINE sz_u64_t sz_levenshtein_octet_classes_(sz_u8_t const *byte_to_class, sz_u64_t octet) {
    sz_u64_t classes = 0;
    for (sz_size_t byte = 0; byte != 8; ++byte)
        classes |= (sz_u64_t)byte_to_class[(sz_u8_t)(octet >> (byte * 8))] << (byte * 8);
    return classes;
}

/** The eight bytes of a @p length -byte @p text from @p cursor on, zeros past its end, never read
 *  outside it: a text of eight bytes or more loads the eight that end at its own end once the
 *  cursor nears it, and shifts the ones already passed out. */
STRINGZILLA_INLINE sz_u64_t sz_levenshtein_octet_(sz_cptr_t text, sz_size_t length, sz_size_t cursor) {
    if (length < 8) {
        sz_u64_t octet = 0;
        for (sz_size_t byte = cursor; byte < length; ++byte)
            octet |= (sz_u64_t)(sz_u8_t)text[byte] << ((byte - cursor) * 8);
        return octet;
    }
    sz_size_t const start = sz_min_of_two(cursor, length - 8);
    sz_size_t const passed = sz_min_of_two(cursor, length) - start;
    // Two half shifts, as eight bytes passed shift a whole word out.
    sz_u64_t const octet = sz_u64_load(text + start).u64;
    return (octet >> (passed * 4)) >> (passed * 4);
}

#pragma endregion Generic Internal Helpers

#pragma region Cross Product Engine

/** One query's shape, measured before the block that holds it exists. */
typedef struct sz_levenshtein_engine_shape_t {

    /** Symbols the query spans: bytes, or runes under @c sz_levenshtein_runes_k. */
    sz_u32_t length;

    /** Mask rows its plane takes, the row an absent symbol reads included, zero if empty. */
    sz_u32_t classes;

    /** Class rows its page table takes, which is zero under @c sz_levenshtein_bytes_k. */
    sz_u32_t rows;
} sz_levenshtein_engine_shape_t;

/** Where a batch's tensors sit inside one block, so the sizing pass and the filling pass
 *  agree by construction. */
typedef struct sz_levenshtein_engine_layout_t {

    /** Bytes the block opens with, which only the tier that asked for them reads. */
    sz_size_t head_bytes;

    /** Byte offset of the mask planes, which is the head rounded to a cache line. */
    sz_size_t masks_offset;

    /** Words every plane spans together. */
    sz_size_t masks_words;

    /** Byte offset of the @b [count+1] plane offsets. */
    sz_size_t offsets_offset;

    /** Byte offset of the @b [count] symbol counts. */
    sz_size_t lengths_offset;

    /** Byte offset of the class map, laid out as the alphabet spells it. */
    sz_size_t classes_offset;

    /** Bytes that map spans. */
    sz_size_t classes_bytes;

    /** Bytes the whole block takes. */
    sz_size_t total_bytes;
} sz_levenshtein_engine_layout_t;

/** Materializes one row of the batch as the kit's own query type: base pointers and
 *  arithmetic, no storage. */
STRINGZILLA_CONSTEXPR sz_levenshtein_query_t sz_levenshtein_engine_row_(sz_levenshtein_engine_t const *engine,
                                                                        sz_size_t index) {
    sz_levenshtein_query_t row = {
        STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL, 0, 0, 0};
    row.masks = engine->masks + engine->masks_offsets[index];
    row.length = engine->lengths[index];
    // A host plane holds a table per query word, a device plane a row per class.
    sz_size_t const entries = engine->masks_offsets[index + 1] - engine->masks_offsets[index];
    sz_size_t const words = sz_levenshtein_query_words(row.length);
    if ((engine->capability & sz_cap_cpus_k) != 0) row.stride = words ? entries / words : 0, row.classes = row.stride;
    else row.stride = sz_levenshtein_query_stride(row.length), row.classes = row.stride ? entries / row.stride : 0;
    if (engine->symbol == sz_levenshtein_bytes_k) {
        row.byte_to_class = (sz_u8_t const *)engine->symbol_to_class + index * sz_levenshtein_byte_classes_k;
        row.page_rows = STRINGZILLA_NULL, row.class_rows = STRINGZILLA_NULL;
    }
    else {
        // The rune alphabet keeps one page table per query, its offset heading the class map.
        sz_size_t const *const pages_offsets = (sz_size_t const *)engine->symbol_to_class;
        row.byte_to_class = STRINGZILLA_NULL;
        row.page_rows = (sz_u16_t const *)sz_advance_bytes_const_(engine->symbol_to_class, pages_offsets[index]);
        row.class_rows = (sz_u32_t const *)(row.page_rows + sz_levenshtein_utf8_pages_k);
    }
    return row;
}

/** The widest word count the batch holds, which is what one round's verticals are sized for. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_engine_words_max_(sz_levenshtein_engine_t const *engine) {
    sz_size_t words = 0;
    for (sz_size_t index = 0; index != engine->count; ++index)
        words = sz_max_of_two(words, sz_levenshtein_query_words(engine->lengths[index]));
    return words;
}

/** Every candidate's distance to an empty query: its symbol count, the caller's @p symbol_counts
 *  when it has them and the byte count otherwise, under @p bound. */
STRINGZILLA_INLINE void sz_levenshtein_engine_empty_(sz_strings_view_t const *candidates,
                                                     sz_size_t const *symbol_counts, sz_size_t bound,
                                                     sz_size_t *distances) {
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t block_start = 0; block_start < candidates->count; block_start += sz_strings_block_views_k) {
        sz_size_t const block_count = sz_strings_get_block_(candidates, block_start, views);
        for (sz_size_t position = 0; position != block_count; ++position) {
            sz_size_t const candidate = block_start + position;
            sz_size_t const length = symbol_counts ? symbol_counts[candidate] : views[position].length;
            distances[candidate] = sz_levenshtein_bounded_(length, bound);
        }
    }
}

/** Bytes one round's verticals take: a cache line to align on, then one set per
 *  register of candidates. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_engine_verticals_bytes_(sz_size_t registers_per_position,
                                                                       sz_size_t words, sz_size_t vertical_bytes) {
    return 64 + registers_per_position * words * vertical_bytes;
}

/** Bytes one round's scratch takes: the aligned verticals, then the candidates' byte lengths and
 *  the two halves their ascending order bounces between, unless the caller brought its own
 *  @p order. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_engine_round_bytes_(sz_size_t verticals_bytes,
                                                                   sz_size_t candidates_count, sz_size_t const *order) {
    sz_size_t const aligned_verticals = sz_levenshtein_align64_(verticals_bytes);
    return aligned_verticals + (order ? 0 : 3 * candidates_count * sizeof(sz_size_t));
}

/** Bytes a round over up to @p candidates_count candidates of @p candidates_bytes bytes together
 *  takes from the caller's workspace, whatever order it is given: its @p verticals_bytes, an order
 *  of its own, and on a rune engine the candidates decoded. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_workspace_(sz_levenshtein_engine_t const *engine,
                                                                sz_size_t verticals_bytes, sz_size_t candidates_count,
                                                                sz_size_t candidates_bytes, sz_workspace_t *workspace) {
    if (candidates_count > STRINGZILLA_SIZE_MAX / sizeof(sz_u64_t) / 3 - 1) return sz_unexpected_dimensions_k;
    sz_size_t bytes = sz_levenshtein_align64_(verticals_bytes);
    if (3 * candidates_count * sizeof(sz_size_t) > STRINGZILLA_SIZE_MAX - bytes) return sz_unexpected_dimensions_k;
    bytes += 3 * candidates_count * sizeof(sz_size_t);
    if (engine->symbol == sz_levenshtein_runes_k) {
        sz_size_t const offsets_bytes = (2 * candidates_count + 1) * sizeof(sz_u64_t);
        if (candidates_bytes > STRINGZILLA_SIZE_MAX / sizeof(sz_rune_t)) return sz_unexpected_dimensions_k;
        if (offsets_bytes > STRINGZILLA_SIZE_MAX - bytes) return sz_unexpected_dimensions_k;
        bytes += offsets_bytes;
        if (candidates_bytes * sizeof(sz_rune_t) > STRINGZILLA_SIZE_MAX - bytes) return sz_unexpected_dimensions_k;
        bytes += candidates_bytes * sizeof(sz_rune_t);
    }
    sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return sz_success_k;
}

/** Signature of the UTF-8 decoders a rune round decodes its candidates with, such as
 *  @c sz_utf8_decode_serial_ : up to @p capacity runes of @p text, answering where they stop. */
typedef sz_cptr_t (*sz_levenshtein_decode_t_)(sz_cptr_t text, sz_size_t length, sz_rune_t *runes, sz_size_t capacity,
                                              sz_size_t *runes_count);

/** Bytes a rune round's candidates take decoded, past the rest of its scratch: the offsets of a
 *  tape over their runes and their rune counts, then a rune per byte of @p candidates at most. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_engine_decoded_bytes_(sz_strings_view_t const *candidates) {
    sz_size_t bytes = 0;
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t block_start = 0; block_start < candidates->count; block_start += sz_strings_block_views_k) {
        sz_size_t const block_count = sz_strings_get_block_(candidates, block_start, views);
        for (sz_size_t position = 0; position != block_count; ++position) bytes += views[position].length;
    }
    return (2 * candidates->count + 1) * sizeof(sz_u64_t) + bytes * sizeof(sz_rune_t);
}

/** Decodes every candidate once by @p decode into @p area, which
 *  @ref sz_levenshtein_engine_decoded_bytes_ sized, and views the runes as @p decoded, a tape whose
 *  every text is its candidate's runes, four bytes each, answering their rune counts. */
STRINGZILLA_INLINE sz_size_t const *sz_levenshtein_engine_decode_(sz_strings_view_t const *candidates,
                                                                  sz_levenshtein_decode_t_ decode, void *area,
                                                                  sz_strings_view_t *decoded) {
    sz_size_t const count = candidates->count;
    sz_u64_t *const offsets = (sz_u64_t *)area;
    sz_size_t *const rune_counts = (sz_size_t *)(offsets + count + 1);
    sz_rune_t *const runes = (sz_rune_t *)(rune_counts + count);
    sz_size_t written = 0;
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t block_start = 0; block_start < count; block_start += sz_strings_block_views_k) {
        sz_size_t const block_count = sz_strings_get_block_(candidates, block_start, views);
        for (sz_size_t position = 0; position != block_count; ++position) {
            sz_size_t runes_count = 0;
            decode(views[position].start, views[position].length, runes + written, views[position].length,
                   &runes_count);
            offsets[block_start + position] = written * sizeof(sz_rune_t);
            rune_counts[block_start + position] = runes_count;
            written += runes_count;
        }
    }
    offsets[count] = written * sizeof(sz_rune_t);
    decoded->layout = sz_strings_u64_tape_k, decoded->count = count;
    decoded->data.u64_tape.data = (sz_cptr_t)runes, decoded->data.u64_tape.offsets = offsets;
    return rune_counts;
}

/** A batch of candidates laid out in the caller's workspace for every query of an engine. */
typedef struct sz_levenshtein_round_t {

    /** The caller's candidates on a byte engine, their decoded runes on a rune engine. */
    sz_strings_view_t scored;

    /** The caller's counts, or the exact rune counts a rune engine decoded. */
    sz_size_t const *symbol_counts;

    /** The caller's order, or the round's own by length. */
    sz_size_t const *order;

    /** The verticals of the widest query, cache-line aligned. */
    void *verticals;

    /** Entries from one query's distances to the next. */
    sz_size_t distances_stride;
} sz_levenshtein_round_t;

/**
 *  @brief Lays @p round out in the caller's @p workspace : its verticals, its visiting order, and
 *      on a rune engine its candidates decoded once by @p decode, so every query of the batch and
 *      every walk reads runes rather than decoding them again.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k A null or short @p workspace, or a @p distances_stride that is
 *    not a whole number of entries or under the candidates' bytes.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_round_(sz_levenshtein_engine_t const *engine,
                                                            sz_strings_view_t const *candidates,
                                                            sz_size_t const *symbol_counts, sz_size_t const *order,
                                                            sz_size_t distances_stride, sz_size_t verticals_bytes,
                                                            sz_levenshtein_decode_t_ decode, void *workspace,
                                                            sz_size_t workspace_bytes, sz_levenshtein_round_t *round) {
    sz_status_t const strided = sz_stride_entries_(distances_stride, sizeof(sz_size_t), candidates->count,
                                                   &round->distances_stride);
    if (strided != sz_success_k) return strided;
    sz_size_t const round_bytes = sz_levenshtein_engine_round_bytes_(verticals_bytes, candidates->count, order);
    sz_size_t const decoded_bytes = engine->symbol == sz_levenshtein_runes_k
                                        ? sz_levenshtein_engine_decoded_bytes_(candidates)
                                        : 0;
    if (!workspace) return sz_unexpected_dimensions_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    if (round_bytes > workspace_bytes || decoded_bytes > workspace_bytes - round_bytes)
        return sz_unexpected_dimensions_k;
    round->scored = *candidates, round->symbol_counts = symbol_counts;
    if (engine->symbol == sz_levenshtein_runes_k)
        round->symbol_counts = sz_levenshtein_engine_decode_(candidates, decode, (sz_ptr_t)workspace + round_bytes,
                                                             &round->scored);
    round->verticals = (void *)sz_levenshtein_align64_((sz_size_t)workspace);
    round->order = order ? order
                         : sz_strings_order_by_length_(
                               &round->scored,
                               (sz_size_t *)sz_advance_bytes_(workspace, sz_levenshtein_align64_(verticals_bytes)));
    return sz_success_k;
}

/** Flags the distinct byte values of @p text into @p seen and answers the mask rows they take, the
 *  absent one too. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_engine_byte_classes_(sz_cptr_t text, sz_size_t length, sz_u8_t *seen) {
    sz_size_t distinct = 0;
    for (sz_size_t byte = 0; byte != sz_levenshtein_byte_classes_k; ++byte) seen[byte] = 0;
    for (sz_size_t position = 0; position != length; ++position) seen[(sz_u8_t)text[position]] = 1;
    for (sz_size_t byte = 0; byte != sz_levenshtein_byte_classes_k; ++byte) distinct += seen[byte];
    return sz_min_of_two(distinct + 1, (sz_size_t)sz_levenshtein_byte_classes_k);
}

/**
 *  @brief Counts the runes, the classes and the page rows of @p text without building a mask
 *      plane for it.
 *  @param[out] page_rows Caller-owned, @c sz_levenshtein_utf8_pages_k entries, rewritten
 *      on every call.
 *  @param[out] class_rows Caller-owned, one row of 256 per page the text can touch plus
 *      the all-zero row.
 *  @param[out] shape The counts a batch is sized from, all three zero for an empty text.
 */
STRINGZILLA_INLINE void sz_levenshtein_engine_rune_classes_(sz_cptr_t text, sz_size_t length, sz_u16_t *page_rows,
                                                            sz_u32_t *class_rows,
                                                            sz_levenshtein_engine_shape_t *shape) {
    for (sz_size_t page = 0; page != sz_levenshtein_utf8_pages_k; ++page) page_rows[page] = 0;
    for (sz_size_t entry = 0; entry != 256; ++entry) class_rows[entry] = 0;
    sz_size_t runes = 0, rows = 1, classes = 1;
    for (sz_size_t position = 0; position < length; ++runes) {
        sz_rune_t const rune = sz_levenshtein_next_rune_(text, length, &position);
        if (page_rows[rune >> 8] == 0) {
            page_rows[rune >> 8] = (sz_u16_t)rows++;
            for (sz_size_t entry = 0; entry != 256; ++entry) class_rows[page_rows[rune >> 8] * 256 + entry] = 0;
        }
        sz_u32_t *const class_slot = class_rows + (sz_size_t)page_rows[rune >> 8] * 256 + (rune & 255);
        if (*class_slot == 0) *class_slot = (sz_u32_t)classes++;
    }
    shape->length = (sz_u32_t)runes;
    shape->classes = runes != 0 ? (sz_u32_t)classes : 0;
    shape->rows = runes != 0 ? (sz_u32_t)rows : 0;
}

/** Measures every query of @p queries, which is what sizes the block they are
 *  then prepared into. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_measure_(sz_strings_view_t const *queries,
                                                              sz_levenshtein_symbol_t symbol,
                                                              sz_allocator_t const *allocator, sz_stream_t stream,
                                                              sz_levenshtein_engine_shape_t *shapes) {
    if (queries->count == 0) return sz_success_k;
    sz_string_view_t views[sz_strings_block_views_k];
    if (symbol == sz_levenshtein_bytes_k) {
        sz_u8_t seen[sz_levenshtein_byte_classes_k];
        for (sz_size_t block_start = 0; block_start < queries->count; block_start += sz_strings_block_views_k) {
            sz_size_t const block_count = sz_strings_get_block_(queries, block_start, views);
            for (sz_size_t position = 0; position != block_count; ++position) {
                sz_levenshtein_engine_shape_t *const shape = shapes + block_start + position;
                sz_size_t const length = views[position].length;
                if (length > 0xFFFFFFFFu) return sz_unexpected_dimensions_k;
                shape->length = (sz_u32_t)length;
                shape->classes = length != 0 ? (sz_u32_t)sz_levenshtein_engine_byte_classes_(views[position].start,
                                                                                             length, seen)
                                             : 0;
                shape->rows = 0;
            }
        }
        return sz_success_k;
    }
    // Runes never outnumber bytes, so the longest text bounds the page table every measurement reuses.
    sz_size_t longest = 0;
    for (sz_size_t block_start = 0; block_start < queries->count; block_start += sz_strings_block_views_k) {
        sz_size_t const block_count = sz_strings_get_block_(queries, block_start, views);
        for (sz_size_t position = 0; position != block_count; ++position) {
            sz_size_t const length = views[position].length;
            if (length > 0xFFFFFFFFu) return sz_unexpected_dimensions_k;
            shapes[block_start + position].length = (sz_u32_t)length;
            longest = sz_max_of_two(longest, length);
        }
    }
    sz_size_t const pages_bytes = sz_levenshtein_utf8_pages_bytes_(longest);
    sz_u16_t *const page_rows = (sz_u16_t *)allocator->allocate(pages_bytes, allocator->handle, stream);
    if (!page_rows) return sz_bad_alloc_k;
    sz_u32_t *const class_rows = (sz_u32_t *)(page_rows + sz_levenshtein_utf8_pages_k);
    for (sz_size_t block_start = 0; block_start < queries->count; block_start += sz_strings_block_views_k) {
        sz_size_t const block_count = sz_strings_get_block_(queries, block_start, views);
        for (sz_size_t position = 0; position != block_count; ++position) {
            sz_levenshtein_engine_shape_t *const shape = shapes + block_start + position;
            sz_levenshtein_engine_rune_classes_(views[position].start, shape->length, page_rows, class_rows, shape);
        }
    }
    allocator->free(page_rows, pages_bytes, allocator->handle, stream);
    return sz_success_k;
}

STRINGZILLA_CONSTEXPR sz_bool_t sz_levenshtein_engine_layout_add_(sz_size_t bytes, sz_size_t *offset) {
    if (bytes > STRINGZILLA_SIZE_MAX - 63) return sz_false_k;
    sz_size_t const aligned = sz_levenshtein_align64_(bytes);
    if (aligned > STRINGZILLA_SIZE_MAX - *offset) return sz_false_k;
    *offset += aligned;
    return sz_true_k;
}

/** Lays @p count queries of the given @p shapes out inside one block, after a tier's
 *  own @p head_bytes, their mask planes as @p capability reads them. */
STRINGZILLA_CONSTEXPR sz_bool_t sz_levenshtein_engine_layout_(sz_size_t count, sz_levenshtein_symbol_t symbol,
                                                              sz_capability_t capability,
                                                              sz_levenshtein_engine_shape_t const *shapes,
                                                              sz_size_t head_bytes,
                                                              sz_levenshtein_engine_layout_t *layout) {
    if (count > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t) - 1) return sz_false_k;
    sz_size_t words = 0, rows = 0;
    for (sz_size_t index = 0; index != count; ++index) {
        sz_size_t const entries = sz_levenshtein_plane_entries_(capability, shapes[index].length,
                                                                shapes[index].classes);
        if (entries > STRINGZILLA_SIZE_MAX / sizeof(sz_u64_t) - words) return sz_false_k;
        words += entries;
        if (shapes[index].rows > STRINGZILLA_SIZE_MAX / (256 * sizeof(sz_u32_t)) - rows) return sz_false_k;
        rows += shapes[index].rows;
    }
    sz_size_t classes_bytes;
    if (symbol == sz_levenshtein_bytes_k) {
        if (count > STRINGZILLA_SIZE_MAX / sz_levenshtein_byte_classes_k) return sz_false_k;
        classes_bytes = count * sz_levenshtein_byte_classes_k;
    }
    else {
        classes_bytes = (count + 1) * sizeof(sz_size_t);
        sz_size_t const pages_bytes = sz_levenshtein_utf8_pages_k * sizeof(sz_u16_t);
        if (count > (STRINGZILLA_SIZE_MAX - classes_bytes) / pages_bytes) return sz_false_k;
        classes_bytes += count * pages_bytes;
        if (rows > (STRINGZILLA_SIZE_MAX - classes_bytes) / (256 * sizeof(sz_u32_t))) return sz_false_k;
        classes_bytes += rows * 256 * sizeof(sz_u32_t);
    }
    sz_size_t offset = 0;
    if (!sz_levenshtein_engine_layout_add_(head_bytes, &offset)) return sz_false_k;
    layout->head_bytes = offset;
    layout->masks_offset = offset;
    layout->masks_words = words;
    if (!sz_levenshtein_engine_layout_add_(words * sizeof(sz_u64_t), &offset)) return sz_false_k;
    layout->offsets_offset = offset;
    if (!sz_levenshtein_engine_layout_add_((count + 1) * sizeof(sz_size_t), &offset)) return sz_false_k;
    layout->lengths_offset = offset;
    if (!sz_levenshtein_engine_layout_add_(count * sizeof(sz_u32_t), &offset)) return sz_false_k;
    layout->classes_offset = offset;
    if (!sz_levenshtein_engine_layout_add_(classes_bytes, &offset)) return sz_false_k;
    layout->classes_bytes = classes_bytes;
    layout->total_bytes = offset;
    return sz_true_k;
}

/** Points @p engine 's tensors into its block and writes the offsets and lengths the
 *  @p shapes imply. */
STRINGZILLA_INLINE void sz_levenshtein_engine_bind_(sz_levenshtein_engine_t *engine,
                                                    sz_levenshtein_engine_layout_t const *layout,
                                                    sz_levenshtein_engine_shape_t const *shapes) {
    sz_ptr_t const block = (sz_ptr_t)engine->tables.host;
    sz_size_t *const offsets = (sz_size_t *)sz_advance_bytes_(block, layout->offsets_offset);
    sz_u32_t *const lengths = (sz_u32_t *)sz_advance_bytes_(block, layout->lengths_offset);
    sz_size_t words = 0;
    for (sz_size_t index = 0; index != engine->count; ++index) {
        offsets[index] = words;
        lengths[index] = shapes[index].length;
        words += sz_levenshtein_plane_entries_(engine->capability, shapes[index].length, shapes[index].classes);
    }
    offsets[engine->count] = words;
    engine->masks = (sz_u64_t const *)sz_advance_bytes_const_(block, layout->masks_offset);
    engine->masks_offsets = offsets;
    engine->lengths = lengths;
    engine->symbol_to_class = block + layout->classes_offset;
    if (engine->symbol == sz_levenshtein_bytes_k) return;
    // A rune query's page table and its class rows sit together, which is the block `_prepare_utf8` fills.
    sz_size_t *const pages_offsets = (sz_size_t *)sz_advance_bytes_(block, layout->classes_offset);
    sz_size_t taken = (engine->count + 1) * sizeof(sz_size_t);
    for (sz_size_t index = 0; index != engine->count; ++index) {
        pages_offsets[index] = taken;
        taken += sz_levenshtein_utf8_pages_k * sizeof(sz_u16_t) +
                 (sz_size_t)shapes[index].rows * 256 * sizeof(sz_u32_t);
    }
    pages_offsets[engine->count] = taken;
}

/** Builds every query's plane on the host, into the block
 *  @ref sz_levenshtein_engine_bind_ addressed. */
STRINGZILLA_INLINE void sz_levenshtein_engine_fill_(sz_levenshtein_engine_t *engine, sz_strings_view_t const *queries) {
    sz_u64_t *const masks = (sz_u64_t *)engine->masks;
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t block_start = 0; block_start < engine->count; block_start += sz_strings_block_views_k) {
        sz_size_t const block_count = sz_strings_get_block_(queries, block_start, views);
        for (sz_size_t position = 0; position != block_count; ++position) {
            sz_size_t const index = block_start + position;
            if (engine->lengths[index] == 0) continue;
            sz_cptr_t const text = views[position].start;
            sz_size_t const bytes = views[position].length;
            sz_u64_t *const plane = masks + engine->masks_offsets[index];
            sz_levenshtein_query_t prepared = {
                STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL, 0, 0, 0};
            if (engine->symbol == sz_levenshtein_bytes_k) {
                sz_u8_t *const byte_to_class = (sz_u8_t *)engine->symbol_to_class +
                                               index * sz_levenshtein_byte_classes_k;
                sz_unused_(
                    sz_levenshtein_query_prepare_(text, bytes, engine->capability, plane, byte_to_class, &prepared));
                continue;
            }
            sz_levenshtein_query_t const row = sz_levenshtein_engine_row_(engine, index);
            sz_unused_(sz_levenshtein_query_prepare_utf8_(text, bytes, engine->capability, plane, (void *)row.page_rows,
                                                          &prepared));
        }
    }
}

/** Sizes @p engine 's batch block through @p allocator and binds its tensors, leaving the planes
 *  unwritten and laid out as @p capability , which the engine records, reads them. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_init_(sz_strings_view_t const *queries,
                                                           sz_levenshtein_symbol_t symbol, sz_capability_t capability,
                                                           sz_size_t head_bytes, sz_allocator_t const *allocator,
                                                           sz_stream_t stream, sz_levenshtein_engine_t *engine) {
    sz_size_t const count = queries->count;
    if (count > STRINGZILLA_SIZE_MAX / sizeof(sz_levenshtein_engine_shape_t)) return sz_unexpected_dimensions_k;
    sz_size_t const shapes_bytes = (count != 0 ? count : 1) * sizeof(sz_levenshtein_engine_shape_t);
    sz_levenshtein_engine_shape_t *const shapes = (sz_levenshtein_engine_shape_t *)allocator->allocate(
        shapes_bytes, allocator->handle, stream);
    if (!shapes) return sz_bad_alloc_k;
    sz_status_t const measured = sz_levenshtein_engine_measure_(queries, symbol, allocator, stream, shapes);
    if (measured != sz_success_k) {
        allocator->free(shapes, shapes_bytes, allocator->handle, stream);
        return measured;
    }

    sz_levenshtein_engine_layout_t layout;
    if (!sz_levenshtein_engine_layout_(count, symbol, capability, shapes, head_bytes, &layout)) {
        allocator->free(shapes, shapes_bytes, allocator->handle, stream);
        return sz_unexpected_dimensions_k;
    }
    void *const block = allocator->allocate(layout.total_bytes, allocator->handle, stream);
    if (!block) {
        allocator->free(shapes, shapes_bytes, allocator->handle, stream);
        return sz_bad_alloc_k;
    }

    engine->count = count;
    engine->symbol = symbol;
    engine->capability = capability;
    engine->tables.allocator = *allocator;
    engine->tables.host = block;
    engine->tables.bytes = layout.total_bytes;
    engine->tables.device = STRINGZILLA_NULL;
    sz_levenshtein_engine_bind_(engine, &layout, shapes);
    allocator->free(shapes, shapes_bytes, allocator->handle, stream);
    return sz_success_k;
}

/** Prepares @p queries on the host for @p capability, the one CPU capability whose kernels then
 *  score it, which is every CPU init kernel. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_init_cpu_(sz_levenshtein_engine_t *engine,
                                                               sz_strings_view_t const *queries,
                                                               sz_levenshtein_symbol_t symbol,
                                                               sz_capability_t capability, sz_allocator_t *allocator,
                                                               sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    sz_allocator_t host;
    if (allocator) host = *allocator;
    else {
        sz_status_t const status = sz_allocator_init_heap(&host);
        if (status != sz_success_k) return status;
    }
    sz_status_t const built = sz_levenshtein_engine_init_(queries, symbol, capability, 0, &host, stream, engine);
    if (built != sz_success_k) return built;
    sz_levenshtein_engine_fill_(engine, queries);
    return sz_success_k;
}

/** Returns @p engine 's block to the allocator it was built with, once the work queued on
 *  @p stream is done with it, and leaves it empty. */
STRINGZILLA_INLINE void sz_levenshtein_engine_free_(sz_levenshtein_engine_t *engine, sz_stream_t stream) {
    if (engine->tables.host)
        engine->tables.allocator.free(engine->tables.host, engine->tables.bytes, engine->tables.allocator.handle,
                                      stream);
    memset(engine, 0, sizeof(*engine));
}

/** @p engine as kernels read it: its block and every table moved onto @c tables.device. */
STRINGZILLA_INLINE sz_levenshtein_engine_t sz_levenshtein_engine_on_device_(sz_levenshtein_engine_t const *engine) {
    sz_levenshtein_engine_t moved = *engine;
    sz_size_t const shift = (sz_size_t)engine->tables.device - (sz_size_t)engine->tables.host;
    if (!engine->tables.host) return moved;
    moved.tables.host = engine->tables.device;
    moved.masks = (sz_u64_t const *)((sz_size_t)engine->masks + shift);
    moved.masks_offsets = (sz_size_t const *)((sz_size_t)engine->masks_offsets + shift);
    moved.symbol_to_class = (sz_cptr_t)((sz_size_t)engine->symbol_to_class + shift);
    moved.lengths = (sz_u32_t const *)((sz_size_t)engine->lengths + shift);
    return moved;
}

#pragma endregion Cross Product Engine

#pragma region Serial Implementation

/** One candidate's running score. */
typedef struct sz_levenshtein_state_u64x1_serial_t {

    /** The running edit distance. */
    sz_u64_t score;
} sz_levenshtein_state_u64x1_serial_t;

/** One query word of one candidate's Myers state - its vertical deltas. */
typedef struct sz_levenshtein_vertical_u64x1_serial_t {

    /** Myers' VP. */
    sz_u64_t positive;

    /** Myers' VN. */
    sz_u64_t negative;
} sz_levenshtein_vertical_u64x1_serial_t;

/** Starts one candidate: the score at the query's length, and @p words verticals at
 *  the top boundary. */
STRINGZILLA_CONSTEXPR void sz_levenshtein_init_u64x1_serial(sz_levenshtein_state_u64x1_serial_t *state,
                                                            sz_levenshtein_vertical_u64x1_serial_t *verticals,
                                                            sz_size_t words, sz_levenshtein_query_t const *query) {
    state->score = query->length;
    for (sz_size_t word = 0; word != words; ++word)
        verticals[word].positive = ~(sz_u64_t)0, verticals[word].negative = 0;
}

/** The step of @ref sz_levenshtein_step_u64x1_serial over one class's @p masks, a word's mask
 *  @p word_stride entries past the last: a host plane's stride, or one on a device's class rows. */
STRINGZILLA_CONSTEXPR void sz_levenshtein_step_masks_u64x1_serial_(sz_levenshtein_state_u64x1_serial_t *state,
                                                                   sz_levenshtein_vertical_u64x1_serial_t *verticals,
                                                                   sz_size_t words, sz_levenshtein_query_t const *query,
                                                                   sz_u64_t const *masks, sz_size_t word_stride) {
    sz_u64_t const last_symbol_bit = sz_levenshtein_last_symbol_bit_(query->length);
    // The top boundary: the row above the first word is one edit higher than the cell to its left.
    sz_u64_t positive_carry = 1, negative_carry = 0;
    for (sz_size_t word = 0; word != words; ++word) {
        sz_levenshtein_vertical_u64x1_serial_t *const vertical = verticals + word;
        sz_u64_t const equality = masks[word * word_stride];
        sz_u64_t const vertical_carry = equality | vertical->negative;
        sz_u64_t const matched = equality | negative_carry;
        sz_u64_t const diagonal = (((matched & vertical->positive) + vertical->positive) ^ vertical->positive) |
                                  matched;
        sz_u64_t horizontal_positive = vertical->negative | ~(diagonal | vertical->positive);
        sz_u64_t horizontal_negative = vertical->positive & diagonal;
        if (word + 1 == words) {
            state->score += (horizontal_positive & last_symbol_bit) != 0;
            state->score -= (horizontal_negative & last_symbol_bit) != 0;
        }
        sz_u64_t const next_positive_carry = horizontal_positive >> 63;
        sz_u64_t const next_negative_carry = horizontal_negative >> 63;
        horizontal_positive = (horizontal_positive << 1) | positive_carry;
        horizontal_negative = (horizontal_negative << 1) | negative_carry;
        positive_carry = next_positive_carry, negative_carry = next_negative_carry;
        vertical->positive = horizontal_negative | ~(vertical_carry | horizontal_positive);
        vertical->negative = horizontal_positive & vertical_carry;
    }
}

/**
 *  @brief Advances one candidate by one symbol through exactly @p words verticals, chaining the
 *      horizontal deltas from each word into the next; the score moves on the last word.
 *
 *  There is no candidate mask: a candidate past its text keeps stepping whatever class the
 *  transpose emits, and its score is read where its text ends.
 *
 *  @param[in,out] state The candidate's score and carries, advanced by one symbol.
 *  @param[in,out] verticals The candidate's vertical deltas, one per word.
 *  @param[in] words Exactly <tt>sz_levenshtein_query_words(query->length)</tt>; a constant keeps
 *      verticals in registers.
 *  @param[in] query A host tier's query, its word-major tables side by side.
 *  @param[in] class_id The candidate's class at this position, as the transpose emitted it.
 */
STRINGZILLA_CONSTEXPR void sz_levenshtein_step_u64x1_serial(sz_levenshtein_state_u64x1_serial_t *state,
                                                            sz_levenshtein_vertical_u64x1_serial_t *verticals,
                                                            sz_size_t words, sz_levenshtein_query_t const *query,
                                                            sz_u32_t class_id) {
    sz_levenshtein_step_masks_u64x1_serial_(state, verticals, words, query, query->masks + class_id, query->stride);
}

/** Whether the candidate can still come under @p radius at @p position: its score falls by
 *  at most one per remaining symbol. Monotone, so once false it stays false;
 *  @c STRINGZILLA_SSIZE_MAX bounds nothing. */
STRINGZILLA_CONSTEXPR sz_bool_t sz_levenshtein_any_active_u64x1_serial(sz_levenshtein_state_u64x1_serial_t const *state,
                                                                       sz_u64_t symbol_count, sz_size_t position,
                                                                       sz_ssize_t radius) {
    if (position >= symbol_count) return sz_false_k;
    return (sz_ssize_t)state->score - (sz_ssize_t)(symbol_count - position) <= radius ? sz_true_k : sz_false_k;
}

/** The running score of @p candidate, read at the position where that candidate's text ends. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_score_u64x1_serial(sz_levenshtein_state_u64x1_serial_t const *state,
                                                                  sz_size_t candidate) {
    return sz_unused_(candidate), state->score;
}

/** Scalar candidates advanced per position: one word's recurrence is a dependency chain, and only
 *  independent candidates fill the pipeline behind it. */
enum {
    sz_levenshtein_candidates_per_step_u64x1_serial_k = 1,
    sz_levenshtein_registers_per_position_u64x1_serial_k = 8
};

/** Steps the @p stepping_count candidates @p stepping lists by one position, @p classes theirs. */
STRINGZILLA_INLINE void sz_levenshtein_steps_u64x1_serial_(sz_levenshtein_state_u64x1_serial_t *states,
                                                           sz_levenshtein_vertical_u64x1_serial_t *verticals,
                                                           sz_size_t words, sz_levenshtein_query_t const *query,
                                                           sz_u32_t const *classes, sz_size_t const *stepping,
                                                           sz_size_t stepping_count) {
    for (sz_size_t slot = 0; slot != stepping_count; ++slot)
        sz_levenshtein_step_u64x1_serial(&states[stepping[slot]], verticals + stepping[slot] * words, words, query,
                                         classes[stepping[slot]]);
}

/** Writes the running score of every candidate in the mask @p ending into @p distances. */
STRINGZILLA_INLINE void sz_levenshtein_scores_u64x1_serial_(sz_levenshtein_state_u64x1_serial_t const *states,
                                                            sz_u64_t ending, sz_size_t *distances) {
    for (; ending; ending &= ending - 1) {
        sz_size_t const candidate = (sz_size_t)sz_u64_ctz(ending);
        distances[candidate] = sz_levenshtein_score_u64x1_serial(&states[candidate], candidate);
    }
}

/** Walks up to eight candidates through every transpose with @p words verticals each - a constant
 *  keeps a one- or two-word query's verticals register-resident. Each transpose is consumed in runs
 *  that step every unread candidate unconditionally from one event to the next: a candidate's text
 *  ending, where its score is read, or a freeze test, which ends the walk once every unread
 *  candidate is past @p radius. Whatever is still unread then reads its running score. */
STRINGZILLA_INLINE void sz_levenshtein_walk_u64x1_serial_(sz_levenshtein_query_t const *shared_query,
                                                          sz_cptr_t const *texts, sz_u64_t const *byte_counts,
                                                          sz_u64_t *symbol_counts, sz_size_t walk_count,
                                                          sz_levenshtein_transpose_t_ transpose, sz_ssize_t radius,
                                                          sz_levenshtein_vertical_u64x1_serial_t *verticals,
                                                          sz_size_t words, sz_size_t *distances) {
    enum {
        candidates_per_position_k = sz_levenshtein_candidates_per_step_u64x1_serial_k *
                                    sz_levenshtein_registers_per_position_u64x1_serial_k,
        positions_per_transpose_k = sz_levenshtein_positions_per_transpose_k,
    };
    // A local copy: nothing stored through the verticals can alias it, so the step keeps its fields in registers.
    sz_levenshtein_query_t const local_query = *shared_query;
    sz_levenshtein_query_t const *const query = &local_query;
    sz_size_t cursors[candidates_per_position_k] = {0};
    sz_levenshtein_state_u64x1_serial_t states[candidates_per_position_k];
    for (sz_size_t candidate = 0; candidate != candidates_per_position_k; ++candidate)
        sz_levenshtein_init_u64x1_serial(&states[candidate], verticals + candidate * words, words, query);
    sz_u64_t unread = sz_u64_mask_until_serial_(walk_count);
    // The unread candidates, which a run steps without testing any of them.
    sz_size_t stepping[candidates_per_position_k], stepping_count = 0;
    for (sz_u64_t pending = unread; pending; pending &= pending - 1)
        stepping[stepping_count++] = (sz_size_t)sz_u64_ctz(pending);
    sz_u32_t transpose_classes[positions_per_transpose_k][candidates_per_position_k];
    sz_size_t freeze_position = sz_levenshtein_freeze_start_(radius);
    for (sz_size_t transpose_start = 0, filled = positions_per_transpose_k; filled == positions_per_transpose_k;
         transpose_start += filled) {
        filled = transpose(query, texts, byte_counts, candidates_per_position_k, cursors, symbol_counts,
                           transpose_start, positions_per_transpose_k, &transpose_classes[0][0]);
        // A local copy: the transpose may refine the counts, and stores into `distances` must not force reloads.
        sz_u64_t counts[candidates_per_position_k];
        for (sz_size_t candidate = 0; candidate != candidates_per_position_k; ++candidate)
            counts[candidate] = symbol_counts[candidate];
        sz_levenshtein_deadline_t deadline = sz_levenshtein_deadline_(unread, counts);
        for (sz_size_t position = 0;;) {
            sz_size_t const event = sz_min_of_two(deadline.position, freeze_position);
            sz_size_t const run_end = sz_min_of_two(event - transpose_start, filled);
            for (; position != run_end; ++position)
                sz_levenshtein_steps_u64x1_serial_(states, verticals, words, query, transpose_classes[position],
                                                   stepping, stepping_count);
            if (position == filled) break;
            if (event == deadline.position) {
                sz_levenshtein_scores_u64x1_serial_(states, deadline.retiring, distances);
                unread &= ~deadline.retiring;
                stepping_count = 0;
                for (sz_u64_t pending = unread; pending; pending &= pending - 1)
                    stepping[stepping_count++] = (sz_size_t)sz_u64_ctz(pending);
                deadline = sz_levenshtein_deadline_(unread, counts);
            }
            if (event != freeze_position) continue;
            sz_size_t active = 0;
            for (sz_size_t slot = 0; slot != stepping_count; ++slot)
                active += sz_levenshtein_any_active_u64x1_serial(&states[stepping[slot]], counts[stepping[slot]], event,
                                                                 radius) == sz_true_k;
            // A zero fill ends the transposes, as when every candidate runs dry.
            if (active == 0) {
                filled = 0;
                break;
            }
            freeze_position += sz_levenshtein_freeze_positions_k;
        }
    }
    // Unread candidates end where the transposes ran dry, or froze and read their running score.
    sz_levenshtein_scores_u64x1_serial_(states, unread, distances);
}

/** Seeds one walk with up to @p capacity of @p candidates, taken in @p order from @p next_rank on
 *  and advancing it, answering how many it holds: their texts, their byte counts, and their symbol
 *  counts, the caller's when it has them and the byte counts otherwise. A candidate whose length
 *  alone puts it past @p bound from @p query reports @p bound + 1 into @p distances instead, and
 *  the next one in order takes its lane, so only the last walk runs short. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_walk_seed_(sz_strings_view_t const *candidates,
                                                       sz_size_t const *symbol_counts, sz_size_t const *order,
                                                       sz_levenshtein_query_t const *query, sz_size_t bound,
                                                       sz_size_t *next_rank, sz_size_t capacity, sz_size_t *indices,
                                                       sz_cptr_t *texts, sz_u64_t *byte_counts,
                                                       sz_u64_t *walk_symbol_counts, sz_size_t *distances) {
    sz_levenshtein_symbol_t const symbol = query->page_rows ? sz_levenshtein_runes_k : sz_levenshtein_bytes_k;
    sz_size_t const count = candidates->count;
    sz_size_t offered_indices[64];
    sz_string_view_t views[64];
    sz_size_t walk_count = 0;
    while (walk_count != capacity && *next_rank != count) {
        sz_size_t const offered = sz_min_of_two(capacity - walk_count, count - *next_rank);
        for (sz_size_t lane = 0; lane != offered; ++lane)
            offered_indices[lane] = order ? order[*next_rank + lane] : *next_rank + lane;
        sz_strings_get_(candidates, offered_indices, offered, views);
        *next_rank += offered;
        for (sz_size_t lane = 0; lane != offered; ++lane) {
            sz_size_t const candidate = offered_indices[lane];
            sz_size_t const gap = symbol_counts ? (symbol_counts[candidate] > query->length
                                                       ? symbol_counts[candidate] - query->length
                                                       : query->length - symbol_counts[candidate])
                                                : sz_levenshtein_length_gap(symbol, query->length, views[lane].length);
            if (gap > bound) {
                distances[candidate] = bound + 1;
                continue;
            }
            indices[walk_count] = candidate, texts[walk_count] = views[lane].start;
            byte_counts[walk_count] = views[lane].length;
            walk_symbol_counts[walk_count] = symbol_counts ? symbol_counts[candidate] : views[lane].length;
            ++walk_count;
        }
    }
    for (sz_size_t lane = walk_count; lane != capacity; ++lane)
        texts[lane] = STRINGZILLA_NULL, byte_counts[lane] = 0, walk_symbol_counts[lane] = 0;
    return walk_count;
}

/** Streams every candidate through a prepared @p query, @c candidates_per_position_k at a time in
 *  @p order, with @p transpose emitting their classes, each distance under @p bound; @p verticals
 *  holds enough for a runtime number of query words. */
STRINGZILLA_INLINE void sz_levenshtein_distances_u64x1_serial_(sz_levenshtein_query_t const *query,
                                                               sz_strings_view_t const *candidates,
                                                               sz_size_t const *symbol_counts, sz_size_t const *order,
                                                               sz_levenshtein_transpose_t_ transpose, sz_size_t bound,
                                                               sz_levenshtein_vertical_u64x1_serial_t *verticals,
                                                               sz_size_t *distances) {
    enum {
        candidates_per_position_k = sz_levenshtein_candidates_per_step_u64x1_serial_k *
                                    sz_levenshtein_registers_per_position_u64x1_serial_k
    };
    sz_size_t const words = sz_levenshtein_query_words(query->length);
    sz_ssize_t const radius = sz_levenshtein_radius_(bound);
    sz_levenshtein_vertical_u64x1_serial_t resident_verticals[candidates_per_position_k * 2];
    for (sz_size_t next_rank = 0; next_rank != candidates->count;) {
        sz_cptr_t texts[candidates_per_position_k];
        sz_u64_t byte_counts[candidates_per_position_k], walk_symbol_counts[candidates_per_position_k];
        sz_size_t indices[candidates_per_position_k], walk_distances[candidates_per_position_k] = {0};
        sz_size_t const walk_count = sz_levenshtein_walk_seed_(candidates, symbol_counts, order, query, bound,
                                                               &next_rank, candidates_per_position_k, indices, texts,
                                                               byte_counts, walk_symbol_counts, distances);
        if (!walk_count) break;
        if (words == 1)
            sz_levenshtein_walk_u64x1_serial_(query, texts, byte_counts, walk_symbol_counts, walk_count, transpose,
                                              radius, resident_verticals, 1, walk_distances);
        else if (words == 2)
            sz_levenshtein_walk_u64x1_serial_(query, texts, byte_counts, walk_symbol_counts, walk_count, transpose,
                                              radius, resident_verticals, 2, walk_distances);
        else
            sz_levenshtein_walk_u64x1_serial_(query, texts, byte_counts, walk_symbol_counts, walk_count, transpose,
                                              radius, verticals, words, walk_distances);
        for (sz_size_t candidate = 0; candidate != walk_count; ++candidate)
            distances[indices[candidate]] = sz_levenshtein_bounded_(walk_distances[candidate], bound);
    }
}

#if STRINGZILLA_TARGET_SERIAL

#if STRINGZILLA_FAMILY_LEVENSHTEIN
STRINGZILLA_API sz_status_t sz_levenshtein_engine_init_serial(sz_levenshtein_engine_t *engine,
                                                              sz_strings_view_t const *queries,
                                                              sz_levenshtein_symbol_t symbol, sz_allocator_t *allocator,
                                                              sz_stream_t stream) {
    return sz_levenshtein_engine_init_cpu_(engine, queries, symbol, sz_cap_serial_k, allocator, stream);
}

/** Scores every candidate against @p engine 's query @p index.
 *  An empty query uses each candidate's own symbol count as its distance,
 *  then applies the same bound used for nonempty queries to produce the
 *  caller's distance results. */
STRINGZILLA_INLINE void sz_levenshtein_run_serial_(sz_levenshtein_engine_t const *engine, sz_size_t index,
                                                   sz_strings_view_t const *scored, sz_size_t const *symbol_counts,
                                                   sz_size_t const *order, sz_size_t bound,
                                                   sz_levenshtein_vertical_u64x1_serial_t *verticals,
                                                   sz_size_t *distances) {
    if (engine->lengths[index] == 0) {
        sz_levenshtein_engine_empty_(scored, symbol_counts, bound, distances);
        return;
    }
    sz_levenshtein_query_t const query = sz_levenshtein_engine_row_(engine, index);
    sz_levenshtein_transpose_t_ const transpose = engine->symbol == sz_levenshtein_bytes_k
                                                      ? sz_levenshtein_transpose_
                                                      : sz_levenshtein_transpose_runes_;
    sz_levenshtein_distances_u64x1_serial_(&query, scored, symbol_counts, order, transpose, bound, verticals,
                                           distances);
}

/** Bytes one round's single-word verticals take, sized for the batch's widest query. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_verticals_bytes_serial_(sz_levenshtein_engine_t const *engine) {
    return sz_levenshtein_engine_verticals_bytes_(sz_levenshtein_registers_per_position_u64x1_serial_k,
                                                  sz_levenshtein_engine_words_max_(engine),
                                                  sizeof(sz_levenshtein_vertical_u64x1_serial_t));
}

STRINGZILLA_API sz_status_t sz_levenshtein_distances_workspace_serial(sz_levenshtein_engine_t const *engine,
                                                                      sz_size_t candidates_count,
                                                                      sz_size_t candidates_bytes,
                                                                      sz_workspace_t *workspace, sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (engine->capability != sz_cap_serial_k) return sz_device_code_mismatch_k;
    return sz_levenshtein_engine_workspace_(engine, sz_levenshtein_verticals_bytes_serial_(engine), candidates_count,
                                            candidates_bytes, workspace);
}

STRINGZILLA_API sz_status_t sz_levenshtein_distances_serial(sz_levenshtein_engine_t const *engine,
                                                            sz_strings_view_t const *candidates,
                                                            sz_size_t const *symbol_counts, sz_size_t const *order,
                                                            sz_size_t bound, sz_size_t *distances,
                                                            sz_size_t distances_stride, void *workspace,
                                                            sz_size_t workspace_bytes, sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (engine->capability != sz_cap_serial_k) return sz_device_code_mismatch_k;
    sz_levenshtein_round_t round;
    sz_status_t const prepared = sz_levenshtein_engine_round_(
        engine, candidates, symbol_counts, order, distances_stride, sz_levenshtein_verticals_bytes_serial_(engine),
        sz_utf8_decode_serial_, workspace, workspace_bytes, &round);
    if (prepared != sz_success_k) return prepared;
    for (sz_size_t index = 0; index != engine->count; ++index)
        sz_levenshtein_run_serial_(engine, index, &round.scored, round.symbol_counts, round.order, bound,
                                   (sz_levenshtein_vertical_u64x1_serial_t *)round.verticals,
                                   distances + index * round.distances_stride);
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_LEVENSHTEIN

#endif // STRINGZILLA_TARGET_SERIAL

#pragma endregion Serial Implementation

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_LEVENSHTEIN_SERIAL_H_
