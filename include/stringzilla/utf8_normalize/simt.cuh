/**
 *  @file include/stringzilla/utf8_normalize/simt.cuh
 *  @author Ash Vardanian
 *  @date October 2, 2026
 *  @brief The kernel and launch CUDA and ROCm share for Unicode normalization: a text cut into
 *      tiles at safe boundaries, every thread normalizing one stretch twice, once to measure it
 *      and once to write it where the tiles before it end.
 *
 *  The tables are the serial tier's own: each stream record queues one copy per table, straight
 *  from the host arrays into one block of its device's memory laid out by
 *  @c sz_utf8_normalize_tables_place_simt_, so <tt>tables.h</tt> stays their only definition, and the
 *  lookups read them as plain global loads through the bundle a kernel takes.
 *
 *  A stretch begins and ends on a safe boundary, a starter whose quick-check is Yes or a malformed
 *  byte, which is where the serial engine splits its dirty regions too, so stretches normalize
 *  independently. Within one, the clean runs are copied and only the dirty ones decompose, reorder
 *  and compose, as in @c sz_utf8_normalize_engine_. A tile learns where its output begins through
 *  the @b Chained @b Tiles of <tt>types.cuh</tt>.
 *
 *  Written in C, as every <tt>.cuh</tt> in this library is. Each vendor uploads the tables and hands
 *  its own runtime steps to the launch.
 *
 *  @sa c/stringzilla/utf8_normalize.h
 *  @sa include/stringzilla/utf8_normalize/cuda.cuh
 *  @sa include/stringzilla/utf8_normalize/rocm.cuh
 */
#ifndef STRINGZILLA_UTF8_NORMALIZE_SIMT_CUH_
#define STRINGZILLA_UTF8_NORMALIZE_SIMT_CUH_

#include "stringzilla/types.cuh" // `sz_chain_utf8_cut_simt_`

#include "stringzilla/utf8_normalize/serial.h" // `sz_size_t`

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

#ifdef __cplusplus
extern "C" {
#endif

/*  The serial tier's table-reading steps, spelled again over the device's copies; everything that
 *  reads no table, like the canonical ordering, is the serial tier's own. */
#pragma region Device Lookups

/** The device's copies of the serial tier's tables, each member pointing at the copy of the
 *  @c sz_utf8_normalize_<member>_ table, which every lookup reads through. */
typedef struct sz_utf8_normalize_tables_simt_t {
    sz_u16_t const *stage1;
    sz_u16_t const *stage2;
    sz_u16_t const *stage3;
    sz_utf8_normalize_props_t const *props;
    sz_utf8_normalize_decomp_t const *decomp;
    sz_u16_t const *pool;
    sz_rune_t const *pool_astral;
    sz_utf8_normalize_compose_starter_t const *compose_starters;
    sz_u16_t const *compose_partner;
    sz_rune_t const *compose_value;
} sz_utf8_normalize_tables_simt_t;

/** What a strings normalization kernel takes beside its strings: the form and the tables. */
typedef struct sz_utf8_normalize_launch_simt_t {
    sz_normal_form_t form;
    sz_utf8_normalize_tables_simt_t tables;
} sz_utf8_normalize_launch_simt_t;

/** One serial table's place in the device block: its source host array, its bytes and offset. */
typedef struct sz_utf8_normalize_table_copy_simt_t {
    void const *source;
    sz_size_t bytes;
    sz_size_t offset;
} sz_utf8_normalize_table_copy_simt_t;

/**
 *  @brief Lays every table a lookup reads into one block, each on 16 bytes.
 *  @param[in] block The device block holding the tables, or null; if set, @p tables points into it.
 *  @param[out] copies The 10 copies that fill the block from the serial tables, or null.
 *  @return The bytes of the block.
 */
STRINGZILLA_INLINE sz_size_t sz_utf8_normalize_tables_place_simt_(char const *block,
                                                                  sz_utf8_normalize_tables_simt_t *tables,
                                                                  sz_utf8_normalize_table_copy_simt_t *copies) {
    void const *const sources[10] = {
        sz_utf8_normalize_stage1_,        sz_utf8_normalize_stage2_,           sz_utf8_normalize_stage3_,
        sz_utf8_normalize_props_,         sz_utf8_normalize_decomp_,           sz_utf8_normalize_pool_,
        sz_utf8_normalize_pool_astral_,   sz_utf8_normalize_compose_starters_, sz_utf8_normalize_compose_partner_,
        sz_utf8_normalize_compose_value_,
    };
    sz_size_t const sizes[10] = {
        sizeof(sz_utf8_normalize_stage1_),          sizeof(sz_utf8_normalize_stage2_),
        sizeof(sz_utf8_normalize_stage3_),          sizeof(sz_utf8_normalize_props_),
        sizeof(sz_utf8_normalize_decomp_),          sizeof(sz_utf8_normalize_pool_),
        sizeof(sz_utf8_normalize_pool_astral_),     sizeof(sz_utf8_normalize_compose_starters_),
        sizeof(sz_utf8_normalize_compose_partner_), sizeof(sz_utf8_normalize_compose_value_),
    };
    sz_size_t offsets[10], bytes = 0;
    for (sz_size_t index = 0; index != 10; ++index) {
        offsets[index] = bytes, bytes += (sizes[index] + 15) & ~(sz_size_t)15;
        if (copies)
            copies[index].source = sources[index], copies[index].bytes = sizes[index],
            copies[index].offset = offsets[index];
    }
    if (!block) return bytes;
    tables->stage1 = (sz_u16_t const *)sz_advance_bytes_const_(block, offsets[0]);
    tables->stage2 = (sz_u16_t const *)sz_advance_bytes_const_(block, offsets[1]);
    tables->stage3 = (sz_u16_t const *)sz_advance_bytes_const_(block, offsets[2]);
    tables->props = (sz_utf8_normalize_props_t const *)sz_advance_bytes_const_(block, offsets[3]);
    tables->decomp = (sz_utf8_normalize_decomp_t const *)sz_advance_bytes_const_(block, offsets[4]);
    tables->pool = (sz_u16_t const *)sz_advance_bytes_const_(block, offsets[5]);
    tables->pool_astral = (sz_rune_t const *)sz_advance_bytes_const_(block, offsets[6]);
    tables->compose_starters = (sz_utf8_normalize_compose_starter_t const *)sz_advance_bytes_const_(block, offsets[7]);
    tables->compose_partner = (sz_u16_t const *)sz_advance_bytes_const_(block, offsets[8]);
    tables->compose_value = (sz_rune_t const *)sz_advance_bytes_const_(block, offsets[9]);
    return bytes;
}

/** The properties of @p codepoint, @c sz_utf8_normalize_lookup_ over the device's copies. */
STRINGZILLA_DEVICE sz_utf8_normalize_props_t
sz_utf8_normalize_lookup_simt_(sz_utf8_normalize_tables_simt_t const *tables, sz_rune_t codepoint) {
    if (codepoint >= sz_utf8_normalize_table_max_k) codepoint = (codepoint >> 12) == 0xE0 ? 0xAD : 0;
    sz_size_t const leaf = codepoint >> sz_utf8_normalize_low_bits_k;
    sz_size_t const middle = tables->stage1[leaf >> sz_utf8_normalize_mid_bits_k];
    sz_size_t const block = tables->stage2[middle * sz_utf8_normalize_mid_k + (leaf & sz_utf8_normalize_mid_mask_k)];
    sz_size_t const index =
        tables->stage3[block * sz_utf8_normalize_low_k + (codepoint & sz_utf8_normalize_low_mask_k)];
    return tables->props[index];
}

/** Whether @p codepoint is a Hangul syllable, which decomposes algorithmically. */
STRINGZILLA_DEVICE sz_bool_t sz_utf8_normalize_hangul_simt_(sz_rune_t codepoint) {
    return (sz_bool_t)(codepoint >= sz_utf8_normalize_hangul_s_base_k &&
                       codepoint < sz_utf8_normalize_hangul_s_base_k + sz_utf8_normalize_hangul_s_count_k);
}

/** Whether a split before @p codepoint, of @p properties, is safe for @p form, as
 *  @c sz_utf8_normalize_is_safe_boundary_ answers. */
STRINGZILLA_DEVICE sz_bool_t sz_utf8_normalize_boundary_simt_(sz_rune_t codepoint, sz_utf8_normalize_props_t properties,
                                                              sz_normal_form_t form) {
    if (properties.canonical_combining_class != 0) return sz_false_k;
    switch (form) {
    case sz_normal_form_nfc_k: return (sz_bool_t)((properties.quick_check & 3) == 0);
    case sz_normal_form_nfkc_k: return (sz_bool_t)((properties.quick_check & 12) == 0);
    case sz_normal_form_nfkc_casefold_k: return (sz_bool_t)((properties.quick_check & 16) == 0);
    case sz_normal_form_nfd_k: return (sz_bool_t)(!properties.nfd && !sz_utf8_normalize_hangul_simt_(codepoint));
    default: return (sz_bool_t)(!properties.nfkd && !sz_utf8_normalize_hangul_simt_(codepoint));
    }
}

/** Whether @p codepoint, of @p properties, may change under @p form, as
 *  @c sz_utf8_normalize_classify_serial_ flags it, or as the case folding of NFKC_Casefold's clean
 *  runs would change it, which the device leaves to the normalizing runs instead. */
STRINGZILLA_DEVICE sz_bool_t sz_utf8_normalize_dirty_simt_(sz_rune_t codepoint, sz_utf8_normalize_props_t properties,
                                                           sz_normal_form_t form) {
    if (properties.canonical_combining_class != 0) return sz_true_k;
    switch (form) {
    case sz_normal_form_nfc_k: return (sz_bool_t)((properties.quick_check & 3) != 0);
    case sz_normal_form_nfkc_k: return (sz_bool_t)((properties.quick_check & 12) != 0);
    case sz_normal_form_nfkc_casefold_k:
        return (sz_bool_t)((properties.quick_check & 16) != 0 || properties.nfkc_casefold != properties.nfd);
    case sz_normal_form_nfd_k: return (sz_bool_t)(properties.nfd || sz_utf8_normalize_hangul_simt_(codepoint));
    default: return (sz_bool_t)(properties.nfkd || sz_utf8_normalize_hangul_simt_(codepoint));
    }
}

/** @c sz_utf8_normalize_decompose_rune_ over the device's copies. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_normalize_decompose_rune_simt_(sz_utf8_normalize_tables_simt_t const *tables,
                                                                    sz_rune_t codepoint, sz_normal_form_t form,
                                                                    sz_rune_t *out,
                                                                    sz_u8_t *out_canonical_combining_class) {
    if (sz_utf8_normalize_hangul_simt_(codepoint)) {
        sz_u32_t const syllable = codepoint - sz_utf8_normalize_hangul_s_base_k;
        sz_u32_t const trailing = syllable % sz_utf8_normalize_hangul_t_count_k;
        out[0] = sz_utf8_normalize_hangul_l_base_k + syllable / sz_utf8_normalize_hangul_n_count_k;
        out[1] = sz_utf8_normalize_hangul_v_base_k +
                 (syllable % sz_utf8_normalize_hangul_n_count_k) / sz_utf8_normalize_hangul_t_count_k;
        out_canonical_combining_class[0] = 0, out_canonical_combining_class[1] = 0;
        if (!trailing) return 2;
        out[2] = sz_utf8_normalize_hangul_t_base_k + trailing, out_canonical_combining_class[2] = 0;
        return 3;
    }
    sz_utf8_normalize_props_t const properties = sz_utf8_normalize_lookup_simt_(tables, codepoint);
    sz_u16_t index = properties.nfd;
    if (form == sz_normal_form_nfkd_k || form == sz_normal_form_nfkc_k) index = properties.nfkd;
    else if (form == sz_normal_form_nfkc_casefold_k) index = properties.nfkc_casefold;
    if (index == 0) {
        out[0] = codepoint, out_canonical_combining_class[0] = properties.canonical_combining_class;
        return 1;
    }
    sz_utf8_normalize_decomp_t const decomposition = tables->decomp[index];
    for (sz_size_t i = 0; i != decomposition.length; ++i) {
        sz_u16_t const value = tables->pool[decomposition.offset + i];
        sz_rune_t const rune = value < sz_utf8_normalize_pool_astral_k
                                   ? (sz_rune_t)value
                                   : tables->pool_astral[value - sz_utf8_normalize_pool_astral_k];
        out[i] = rune,
        out_canonical_combining_class[i] = sz_utf8_normalize_lookup_simt_(tables, rune).canonical_combining_class;
    }
    return decomposition.length;
}

/** @c sz_utf8_normalize_compose_pair_ over the device's copies. */
STRINGZILLA_DEVICE sz_rune_t sz_utf8_normalize_compose_pair_simt_(sz_utf8_normalize_tables_simt_t const *tables,
                                                                  sz_rune_t a, sz_rune_t b) {
    if (a >= sz_utf8_normalize_hangul_l_base_k &&
        a < sz_utf8_normalize_hangul_l_base_k + sz_utf8_normalize_hangul_l_count_k &&
        b >= sz_utf8_normalize_hangul_v_base_k &&
        b < sz_utf8_normalize_hangul_v_base_k + sz_utf8_normalize_hangul_v_count_k)
        return sz_utf8_normalize_hangul_s_base_k +
               ((a - sz_utf8_normalize_hangul_l_base_k) * sz_utf8_normalize_hangul_v_count_k +
                (b - sz_utf8_normalize_hangul_v_base_k)) *
                   sz_utf8_normalize_hangul_t_count_k;
    if (sz_utf8_normalize_hangul_simt_(a) &&
        (a - sz_utf8_normalize_hangul_s_base_k) % sz_utf8_normalize_hangul_t_count_k == 0 &&
        b > sz_utf8_normalize_hangul_t_base_k &&
        b < sz_utf8_normalize_hangul_t_base_k + sz_utf8_normalize_hangul_t_count_k)
        return a + (b - sz_utf8_normalize_hangul_t_base_k);

    sz_utf8_normalize_props_t const properties_a = sz_utf8_normalize_lookup_simt_(tables, a),
                                    properties_b = sz_utf8_normalize_lookup_simt_(tables, b);
    if (properties_a.starter == 0xFFFF || properties_b.partner == 0xFFFF) return 0;
    sz_utf8_normalize_compose_starter_t const starter = tables->compose_starters[properties_a.starter];
    sz_size_t low = starter.offset, high = (sz_size_t)starter.offset + starter.count;
    while (low < high) {
        sz_size_t const middle = low + ((high - low) >> 1);
        if (tables->compose_partner[middle] < properties_b.partner) low = middle + 1;
        else high = middle;
    }
    if (low < (sz_size_t)starter.offset + starter.count && tables->compose_partner[low] == properties_b.partner)
        return tables->compose_value[low];
    return 0;
}

#pragma endregion Device Lookups

#pragma region Normalize Kernel

/** Threads one block normalizes a tile with, which each vendor launches as its block size. */
enum { sz_utf8_normalize_threads_simt_k = 256 };

/** Appends @p rune's UTF-8 at @p written bytes into @p target, or only counts it when @p target is
 *  null, and returns its length. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_normalize_emit_simt_(sz_u8_t *target, sz_size_t written, sz_rune_t rune) {
    if (target) return (sz_size_t)sz_rune_encode(rune, target + written);
    return 1 + (rune > 0x7F) + (rune > 0x7FF) + (rune > 0xFFFF);
}

/** @c sz_utf8_normalize_flush_ over the device's copies: orders, optionally composes, and emits one
 *  segment, returning the bytes it took. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_normalize_flush_simt_(sz_utf8_normalize_tables_simt_t const *tables,
                                                           sz_rune_t *runes, sz_u8_t *canonical_combining_classes,
                                                           sz_size_t count, sz_bool_t compose, sz_u8_t *target,
                                                           sz_size_t written) {
    sz_size_t const before = written;
    if (count == 0) return 0;
    sz_utf8_normalize_canonical_order_(runes, canonical_combining_classes, count);
    if (compose && canonical_combining_classes[0] == 0) {
        sz_rune_t starter = runes[0];
        sz_size_t produced = 1;
        int last_canonical_combining_class = 0;
        for (sz_size_t i = 1; i < count; ++i) {
            sz_rune_t const codepoint = runes[i];
            sz_u8_t const canonical_combining_class = canonical_combining_classes[i];
            sz_rune_t const composed = last_canonical_combining_class < (int)canonical_combining_class ||
                                               last_canonical_combining_class == 0
                                           ? sz_utf8_normalize_compose_pair_simt_(tables, starter, codepoint)
                                           : 0;
            if (composed) {
                starter = composed, runes[0] = composed;
                continue;
            }
            last_canonical_combining_class = canonical_combining_class;
            runes[produced] = codepoint, canonical_combining_classes[produced] = canonical_combining_class;
            ++produced;
        }
        count = produced;
    }
    for (sz_size_t i = 0; i < count; ++i) written += sz_utf8_normalize_emit_simt_(target, written, runes[i]);
    return written - before;
}

/** @c sz_utf8_normalize_next_mark_ over the device's copies, out of line to save registers. */
static STRINGZILLA_DEVICE_NOINLINE sz_u8_t
sz_utf8_normalize_next_mark_simt_(sz_utf8_normalize_tables_simt_t const *tables, sz_utf8_normalize_cursor_t *cursor,
                                  sz_u8_t const *end, sz_normal_form_t form, sz_rune_t *mark) {
    sz_rune_t rune, decomposed[sz_utf8_normalize_decomp_max_k];
    sz_u8_t classes[sz_utf8_normalize_decomp_max_k];
    sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)cursor->position, (sz_cptr_t)end, &rune);
    sz_size_t const parts = rune_length
                                ? sz_utf8_normalize_decompose_rune_simt_(tables, rune, form, decomposed, classes)
                                : 0;
    sz_u8_t mark_class = rune_length ? sz_utf8_normalize_class_erased_k : 0;
    if (cursor->part < parts) mark_class = classes[cursor->part], *mark = decomposed[cursor->part];
    if (mark_class && cursor->part + 1 < parts) ++cursor->part;
    else if (mark_class) cursor->position += rune_length, cursor->part = 0;
    return mark_class;
}

/** @c sz_utf8_normalize_flush_class_ over the device's copies. Emits nothing if @p written is
 *  null, and only measures if @p target is. */
STRINGZILLA_DEVICE void sz_utf8_normalize_flush_class_simt_( //
    sz_utf8_normalize_tables_simt_t const *tables, sz_utf8_normalize_cursor_t marks, sz_u8_t const *end,
    sz_normal_form_t form, sz_u8_t visited, sz_rune_t *starter, sz_u8_t *target, sz_size_t *written) {
    sz_rune_t mark, composed;
    sz_u8_t mark_class;
    sz_bool_t blocked = sz_false_k;
    do {
        mark_class = sz_utf8_normalize_next_mark_simt_(tables, &marks, end, form, &mark);
        composed = mark_class == visited && !blocked ? sz_utf8_normalize_compose_pair_simt_(tables, *starter, mark) : 0;
        if (composed) *starter = composed;
        else if (mark_class == visited) blocked = sz_true_k;
        if (mark_class == visited && !composed && written)
            *written += sz_utf8_normalize_emit_simt_(target, *written, mark);
    } while (mark_class && (written || !blocked));
}

/** @c sz_utf8_normalize_flush_long_ over the device's copies, adding its bytes to @p written . */
STRINGZILLA_DEVICE sz_u8_t const *sz_utf8_normalize_flush_long_simt_( //
    sz_utf8_normalize_tables_simt_t const *tables, sz_u8_t const *position, sz_size_t count, sz_u8_t const *end,
    sz_normal_form_t form, sz_rune_t starter, sz_bool_t has_starter, sz_u8_t *target, sz_size_t *written) {
    sz_bool_t const compose = (sz_bool_t)(has_starter && form != sz_normal_form_nfd_k && form != sz_normal_form_nfkd_k);
    sz_rune_t rune = 0, composite = starter, decomposed[sz_utf8_normalize_decomp_max_k];
    sz_u8_t classes[sz_utf8_normalize_decomp_max_k], mark_class;
    sz_byteset_t present;
    sz_byteset_init(&present);
    sz_utf8_normalize_cursor_t first = {position, 0}, marks;
    for (count -= has_starter; count;) {
        do --first.position;
        while (sz_utf8_is_continuation_(*first.position));
        sz_rune_decode((sz_cptr_t)first.position, (sz_cptr_t)end, &rune);
        sz_size_t const parts = sz_utf8_normalize_decompose_rune_simt_(tables, rune, form, decomposed, classes);
        first.part = parts > count ? parts - count : 0, count -= parts - first.part;
    }
    marks = first;
    do {
        mark_class = sz_utf8_normalize_next_mark_simt_(tables, &marks, end, form, &rune);
        sz_byteset_add_u8(&present, mark_class);
    } while (mark_class);
    position = marks.position;
    for (unsigned visited = 1; compose && visited != sz_utf8_normalize_class_erased_k; ++visited)
        if (sz_byteset_contains_u8(&present, (sz_u8_t)visited))
            sz_utf8_normalize_flush_class_simt_(tables, first, end, form, (sz_u8_t)visited, &composite,
                                                STRINGZILLA_NULL, STRINGZILLA_NULL);
    if (has_starter) *written += sz_utf8_normalize_emit_simt_(target, *written, composite);
    if (!compose) starter = 0;
    for (unsigned visited = 1; visited != sz_utf8_normalize_class_erased_k; ++visited)
        if (sz_byteset_contains_u8(&present, (sz_u8_t)visited))
            sz_utf8_normalize_flush_class_simt_(tables, first, end, form, (sz_u8_t)visited, &starter, target, written);
    return position;
}

/** @c sz_utf8_normalize_run_ over the device's copies: normalizes @p length bytes of @p source at
 *  @p written bytes into @p target, or only measures them, returning the bytes they took. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_normalize_run_simt_(sz_utf8_normalize_tables_simt_t const *tables,
                                                         sz_u8_t const *source, sz_size_t length, sz_normal_form_t form,
                                                         sz_u8_t *target, sz_size_t written) {
    sz_bool_t const compose = (sz_bool_t)(form != sz_normal_form_nfd_k && form != sz_normal_form_nfkd_k);
    sz_u8_t const *position = source, *const end = source + length;
    sz_rune_t segment[sz_utf8_normalize_seg_cap_k], decomposed[sz_utf8_normalize_decomp_max_k];
    sz_u8_t segment_classes[sz_utf8_normalize_seg_cap_k], decomposed_classes[sz_utf8_normalize_decomp_max_k];
    sz_size_t segment_length = 0, parts, part;
    sz_size_t const before = written;
    sz_bool_t follows_malformed = sz_false_k;
    while (position < end) {
        sz_rune_t rune;
        sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)position, (sz_cptr_t)end, &rune);
        if (rune_length == sz_rune_invalid_k) {
            // A malformed byte is an opaque barrier, emitted verbatim between the segments.
            written += sz_utf8_normalize_flush_simt_(tables, segment, segment_classes, segment_length, compose, target,
                                                     written);
            segment_length = 0;
            if (target) target[written] = *position;
            ++written, ++position, follows_malformed = sz_true_k;
            continue;
        }
        position += rune_length;
        parts = sz_utf8_normalize_decompose_rune_simt_(tables, rune, form, decomposed, decomposed_classes);
        if (parts == 0 && follows_malformed)
            parts = sz_utf8_normalize_decompose_rune_simt_(tables, rune, sz_normal_form_nfd_k, decomposed,
                                                           decomposed_classes);
        follows_malformed = sz_false_k;
        // A codepoint whose first part is a mark has marks alone, too many for the buffer here.
        if (segment_length + parts > sz_utf8_normalize_seg_cap_k && parts && decomposed_classes[0]) {
            position = sz_utf8_normalize_flush_long_simt_(tables, position, segment_length + parts, end, form,
                                                          segment[0], (sz_bool_t)!segment_classes[0], target, &written);
            segment_length = 0, parts = 0;
        }
        for (part = 0; part != parts; ++part) {
            sz_rune_t const merged = compose && decomposed_classes[part] == 0 && segment_length == 1 &&
                                             segment_classes[0] == 0
                                         ? sz_utf8_normalize_compose_pair_simt_(tables, segment[0], decomposed[part])
                                         : 0;
            if (merged) {
                segment[0] = merged;
                continue;
            }
            if (decomposed_classes[part] == 0) {
                written += sz_utf8_normalize_flush_simt_(tables, segment, segment_classes, segment_length, compose,
                                                         target, written);
                segment_length = 0;
            }
            segment[segment_length] = decomposed[part], segment_classes[segment_length] = decomposed_classes[part];
            ++segment_length;
        }
    }
    written += sz_utf8_normalize_flush_simt_(tables, segment, segment_classes, segment_length, compose, target,
                                             written);
    return written - before;
}

/** Bytes the codepoint or malformed byte at @p position takes, and whether a split before it is
 *  safe for @p form, decoding against the whole text's @p length. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_normalize_step_simt_(sz_utf8_normalize_tables_simt_t const *tables,
                                                          sz_u8_t const *text, sz_size_t length, sz_size_t position,
                                                          sz_normal_form_t form, sz_bool_t *boundary) {
    sz_rune_t rune;
    sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)text + position, (sz_cptr_t)text + length, &rune);
    if (rune_length == sz_rune_invalid_k) {
        *boundary = sz_true_k;
        return 1;
    }
    *boundary = sz_utf8_normalize_boundary_simt_(rune, sz_utf8_normalize_lookup_simt_(tables, rune), form);
    return rune_length;
}

/** The first safe boundary for @p form at or after @p position, which is where both neighbours of
 *  a cut agree to split. */
STRINGZILLA_DEVICE sz_size_t sz_utf8_normalize_cut_simt_(sz_utf8_normalize_tables_simt_t const *tables,
                                                         sz_u8_t const *text, sz_size_t length, sz_size_t position,
                                                         sz_normal_form_t form) {
    sz_bool_t boundary = sz_false_k;
    position = sz_chain_utf8_cut_simt_(text, length, position);
    while (position != 0 && position < length) {
        sz_size_t const step = sz_utf8_normalize_step_simt_(tables, text, length, position, form, &boundary);
        if (boundary) break;
        position += step;
    }
    return position;
}

/**
 *  @brief Normalizes @p text from @p begin to @p end, both safe boundaries, into @p target, or only
 *      measures it when @p target is null; @c sz_utf8_normalize_engine_ over that stretch.
 *
 *  Walking forward, the last safe boundary seen is where a dirty codepoint's region begins,
 *  which is where the serial engine's backward search for it stops, and the region ends at the
 *  next safe boundary after it.
 */
STRINGZILLA_DEVICE sz_size_t sz_utf8_normalize_span_simt_(sz_utf8_normalize_tables_simt_t const *tables,
                                                          sz_u8_t const *text, sz_size_t length, sz_size_t begin,
                                                          sz_size_t end, sz_normal_form_t form, sz_u8_t *target) {
    sz_size_t written = 0, clean_from = begin, segment = begin, position = begin, tail, index;
    sz_bool_t boundary;
    while (position < end) {
        sz_rune_t rune;
        sz_rune_length_t const rune_length = sz_rune_decode((sz_cptr_t)text + position, (sz_cptr_t)text + length,
                                                            &rune);
        sz_utf8_normalize_props_t properties;
        if (rune_length == sz_rune_invalid_k) {
            segment = position++;
            continue;
        }
        properties = sz_utf8_normalize_lookup_simt_(tables, rune);
        if (sz_utf8_normalize_boundary_simt_(rune, properties, form)) segment = position;
        if (!sz_utf8_normalize_dirty_simt_(rune, properties, form)) {
            position += rune_length;
            continue;
        }
        tail = position + rune_length;
        while (tail < end) {
            sz_size_t const step = sz_utf8_normalize_step_simt_(tables, text, length, tail, form, &boundary);
            if (boundary) break;
            tail += step;
        }
        if (target)
            for (index = clean_from; index != segment; ++index) target[written + index - clean_from] = text[index];
        written += segment - clean_from;
        written += sz_utf8_normalize_run_simt_(tables, text + segment, tail - segment, form, target, written);
        clean_from = segment = position = tail;
    }
    if (target)
        for (index = clean_from; index != end; ++index) target[written + index - clean_from] = text[index];
    return written + (end - clean_from);
}

/** Normalizes one tile of @p text, @p tile_bytes wide, of the @p tiles a round cuts it into,
 *  measuring each thread's stretch first, then writing it once the chain says where it begins; the
 *  stretches scan with @p block_scan. */
STRINGZILLA_DEVICE void sz_utf8_normalize_tile_simt_(sz_utf8_normalize_tables_simt_t const *tables, sz_u8_t const *text,
                                                     sz_size_t length, sz_normal_form_t form, sz_size_t tile_bytes,
                                                     sz_size_t tiles, sz_u8_t *target, sz_size_t *target_length,
                                                     sz_size_t (*block_scan)(sz_size_t, sz_size_t *, sz_size_t *,
                                                                             unsigned)) {
    __shared__ sz_size_t shared[sz_utf8_normalize_threads_simt_k];
    sz_size_t const ticket = sz_chain_ticket_simt_(target_length);
    sz_size_t const tile_begin = ticket * tile_bytes, tile_end = sz_min_of_two(tile_begin + tile_bytes, length);
    sz_size_t const thread_bytes = sz_size_divide_round_up(tile_end - tile_begin, (sz_size_t)blockDim.x);
    sz_size_t const begin = sz_utf8_normalize_cut_simt_(
        tables, text, length, sz_min_of_two(tile_begin + threadIdx.x * thread_bytes, tile_end), form);
    sz_size_t const end = sz_utf8_normalize_cut_simt_(
        tables, text, length, sz_min_of_two(tile_begin + (threadIdx.x + 1) * thread_bytes, tile_end), form);
    sz_size_t tile_total;
    sz_size_t const preceding = block_scan(
        sz_utf8_normalize_span_simt_(tables, text, length, begin, end, form, STRINGZILLA_NULL), shared, &tile_total,
        sz_utf8_normalize_threads_simt_k);
    sz_size_t const tile_offset = sz_chain_offset_simt_(target_length, ticket, tiles, tile_total);
    sz_utf8_normalize_span_simt_(tables, text, length, begin, end, form, target + tile_offset + preceding);
}

#pragma endregion Normalize Kernel

#pragma region Normalize Launch

/** Bytes one thread normalizes at the least, which keeps a short text to few tiles. */
enum { sz_utf8_normalize_thread_bytes_simt_k = 64 };

/**
 *  @brief Normalizes @p source into @p target on the caller's current device, the length landing in
 *      @p target_length once @p stream is joined.
 *  @return @c sz_success_k once enqueued, @c sz_unexpected_dimensions_k for a text whose
 *      normalization the length slot cannot count, or @c sz_device_memory_mismatch_k when a buffer
 *      or the slot is not memory the device reaches.
 *  @param[in] tables The stream record's copies of the tables the device lookups read.
 *  @note Joins nothing and allocates nothing.
 */
STRINGZILLA_INLINE sz_status_t sz_utf8_normalize_launch_simt_(
    sz_cptr_t source, sz_size_t source_length, sz_normal_form_t form, sz_ptr_t target, sz_size_t *target_length,
    sz_utf8_normalize_tables_simt_t tables, void const *kernel, sz_memory_accessible_simt_t memory_accessible,
    sz_fill_simt_t fill, sz_launch_simt_t launch, sz_stream_t stream) {
    sz_u8_t const *launch_source = (sz_u8_t const *)source;
    sz_u8_t *launch_target = (sz_u8_t *)target;
    sz_size_t *launch_target_length = target_length;
    sz_size_t launch_length = source_length, tile_bytes, tiles;
    sz_normal_form_t launch_form = form;
    void *arguments[8];
    dim3 grid, block;
    sz_status_t status;
    sz_size_t const capacity = sz_utf8_normalize_target_capacity(source_length, form);
    if ((sz_u64_t)capacity > ((sz_u64_t)1 << sz_chain_chained_shift_k)) return sz_unexpected_dimensions_k;
    if (!memory_accessible(target_length, sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    if (source_length && (!memory_accessible(source, source_length) || !memory_accessible(target, capacity)))
        return sz_device_memory_mismatch_k;
    status = fill(target_length, sizeof(sz_size_t), 0, stream);
    if (status != sz_success_k || !source_length) return status;

    tiles = sz_chain_tiles_simt_(source_length,
                                 (sz_size_t)sz_utf8_normalize_threads_simt_k * sz_utf8_normalize_thread_bytes_simt_k,
                                 &tile_bytes);
    grid.x = (unsigned)tiles, grid.y = 1, grid.z = 1;
    block.x = sz_utf8_normalize_threads_simt_k, block.y = 1, block.z = 1;
    arguments[0] = &launch_source, arguments[1] = &launch_length, arguments[2] = &launch_form;
    arguments[3] = &tile_bytes, arguments[4] = &tiles, arguments[5] = &launch_target;
    arguments[6] = &launch_target_length, arguments[7] = &tables;
    return launch(kernel, grid, block, arguments, 0, stream);
}

#pragma endregion Normalize Launch

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_UTF8_NORMALIZE_SIMT_CUH_
