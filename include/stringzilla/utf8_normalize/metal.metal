/**
 *  @file include/stringzilla/utf8_normalize/metal.metal
 *  @author Ash Vardanian
 *  @date October 4, 2026
 *  @brief Metal Unicode normalization with shared decomposition and composition tables.
 */
enum {
    sz_normal_form_nfd_k = 0,
    sz_normal_form_nfc_k = 1,
    sz_normal_form_nfkd_k = 2,
    sz_normal_form_nfkc_k = 3,
    sz_normal_form_nfkc_casefold_k = 4,
};
enum {
    sz_utf8_normalize_table_max_k = 0x30000,
    sz_utf8_normalize_low_bits_k = 3,
    sz_utf8_normalize_low_k = 1 << sz_utf8_normalize_low_bits_k,
    sz_utf8_normalize_low_mask_k = sz_utf8_normalize_low_k - 1,
    sz_utf8_normalize_mid_bits_k = 5,
    sz_utf8_normalize_mid_k = 1 << sz_utf8_normalize_mid_bits_k,
    sz_utf8_normalize_mid_mask_k = sz_utf8_normalize_mid_k - 1,
    sz_utf8_normalize_pool_astral_k = 0xD800,
};

enum {

    sz_utf8_normalize_seg_cap_k = 31,

    sz_utf8_normalize_class_erased_k = 255,

    sz_utf8_normalize_decomp_max_k = 18
};

enum {
    sz_utf8_normalize_hangul_s_base_k = 0xAC00,
    sz_utf8_normalize_hangul_l_base_k = 0x1100,
    sz_utf8_normalize_hangul_v_base_k = 0x1161,
    sz_utf8_normalize_hangul_t_base_k = 0x11A7,
    sz_utf8_normalize_hangul_l_count_k = 19,
    sz_utf8_normalize_hangul_v_count_k = 21,
    sz_utf8_normalize_hangul_t_count_k = 28,
    sz_utf8_normalize_hangul_n_count_k = sz_utf8_normalize_hangul_v_count_k * sz_utf8_normalize_hangul_t_count_k,
    sz_utf8_normalize_hangul_s_count_k = sz_utf8_normalize_hangul_l_count_k * sz_utf8_normalize_hangul_n_count_k,
};

inline void sz_utf8_normalize_canonical_order_metal_(thread uint *runes, thread uchar *canonical_combining_classes,
                                                     ulong count) {
    for (ulong i = 1; i < count; ++i) {
        uint rune = runes[i];
        uchar canonical_combining_class = canonical_combining_classes[i];
        if (canonical_combining_class == 0) continue;

        ulong j = i;
        while (j > 0 && canonical_combining_classes[j - 1] > canonical_combining_class) --j;
        for (ulong k = i; k > j; --k)
            runes[k] = runes[k - 1], canonical_combining_classes[k] = canonical_combining_classes[k - 1];
        runes[j] = rune;
        canonical_combining_classes[j] = canonical_combining_class;
    }
}

inline ulong sz_utf8_normalize_encode_metal_(uint rune, device uchar *target) {
    if (rune < 0x80) {
        target[0] = (uchar)rune;
        return 1;
    }
    if (rune < 0x800) {
        target[0] = (uchar)(0xC0 | (rune >> 6));
        target[1] = (uchar)(0x80 | (rune & 63));
        return 2;
    }
    if (rune < 0x10000) {
        target[0] = (uchar)(0xE0 | (rune >> 12));
        target[1] = (uchar)(0x80 | ((rune >> 6) & 63));
        target[2] = (uchar)(0x80 | (rune & 63));
        return 3;
    }
    target[0] = (uchar)(0xF0 | (rune >> 18));
    target[1] = (uchar)(0x80 | ((rune >> 12) & 63));
    target[2] = (uchar)(0x80 | ((rune >> 6) & 63));
    target[3] = (uchar)(0x80 | (rune & 63));
    return 4;
}

inline sz_utf8_normalize_props_t sz_utf8_normalize_lookup_metal_(uint codepoint) {
    if (codepoint >= sz_utf8_normalize_table_max_k) codepoint = (codepoint >> 12) == 0xE0 ? 0xAD : 0;
    ulong const leaf = codepoint >> sz_utf8_normalize_low_bits_k;
    ulong const middle = sz_utf8_normalize_stage1_[leaf >> sz_utf8_normalize_mid_bits_k];
    ulong const block =
        sz_utf8_normalize_stage2_[middle * sz_utf8_normalize_mid_k + (leaf & sz_utf8_normalize_mid_mask_k)];
    ulong const index =
        sz_utf8_normalize_stage3_[block * sz_utf8_normalize_low_k + (codepoint & sz_utf8_normalize_low_mask_k)];
    return sz_utf8_normalize_props_[index];
}

inline bool sz_utf8_normalize_hangul_metal_(uint codepoint) {
    return (codepoint >= sz_utf8_normalize_hangul_s_base_k &&
            codepoint < sz_utf8_normalize_hangul_s_base_k + sz_utf8_normalize_hangul_s_count_k);
}

inline bool sz_utf8_normalize_dirty_metal_(uint codepoint, sz_utf8_normalize_props_t properties, uint form) {
    if (properties.canonical_combining_class != 0) return true;
    switch (form) {
    case sz_normal_form_nfc_k: return ((properties.quick_check & 3) != 0);
    case sz_normal_form_nfkc_k: return ((properties.quick_check & 12) != 0);
    case sz_normal_form_nfkc_casefold_k:
        return ((properties.quick_check & 16) != 0 || properties.nfkc_casefold != properties.nfd);
    case sz_normal_form_nfd_k: return (properties.nfd || sz_utf8_normalize_hangul_metal_(codepoint));
    default: return (properties.nfkd || sz_utf8_normalize_hangul_metal_(codepoint));
    }
}

inline ulong sz_utf8_normalize_decompose_rune_metal_(uint codepoint, uint form, thread uint *out,
                                                     thread uchar *out_canonical_combining_class) {
    if (sz_utf8_normalize_hangul_metal_(codepoint)) {
        uint const syllable = codepoint - sz_utf8_normalize_hangul_s_base_k;
        uint const trailing = syllable % sz_utf8_normalize_hangul_t_count_k;
        out[0] = sz_utf8_normalize_hangul_l_base_k + syllable / sz_utf8_normalize_hangul_n_count_k;
        out[1] = sz_utf8_normalize_hangul_v_base_k +
                 (syllable % sz_utf8_normalize_hangul_n_count_k) / sz_utf8_normalize_hangul_t_count_k;
        out_canonical_combining_class[0] = 0, out_canonical_combining_class[1] = 0;
        if (!trailing) return 2;
        out[2] = sz_utf8_normalize_hangul_t_base_k + trailing, out_canonical_combining_class[2] = 0;
        return 3;
    }
    sz_utf8_normalize_props_t const properties = sz_utf8_normalize_lookup_metal_(codepoint);
    ushort index = properties.nfd;
    if (form == sz_normal_form_nfkd_k || form == sz_normal_form_nfkc_k) index = properties.nfkd;
    else if (form == sz_normal_form_nfkc_casefold_k) index = properties.nfkc_casefold;
    if (index == 0) {
        out[0] = codepoint, out_canonical_combining_class[0] = properties.canonical_combining_class;
        return 1;
    }
    sz_utf8_normalize_decomp_t const decomposition = sz_utf8_normalize_decomp_[index];
    for (ulong i = 0; i != decomposition.length; ++i) {
        ushort const value = sz_utf8_normalize_pool_[decomposition.offset + i];
        uint const rune = value < sz_utf8_normalize_pool_astral_k
                              ? (uint)value
                              : sz_utf8_normalize_pool_astral_[value - sz_utf8_normalize_pool_astral_k];
        out[i] = rune,
        out_canonical_combining_class[i] = sz_utf8_normalize_lookup_metal_(rune).canonical_combining_class;
    }
    return decomposition.length;
}

inline uint sz_utf8_normalize_compose_pair_metal_(uint a, uint b) {
    if (a >= sz_utf8_normalize_hangul_l_base_k &&
        a < sz_utf8_normalize_hangul_l_base_k + sz_utf8_normalize_hangul_l_count_k &&
        b >= sz_utf8_normalize_hangul_v_base_k &&
        b < sz_utf8_normalize_hangul_v_base_k + sz_utf8_normalize_hangul_v_count_k)
        return sz_utf8_normalize_hangul_s_base_k +
               ((a - sz_utf8_normalize_hangul_l_base_k) * sz_utf8_normalize_hangul_v_count_k +
                (b - sz_utf8_normalize_hangul_v_base_k)) *
                   sz_utf8_normalize_hangul_t_count_k;
    if (sz_utf8_normalize_hangul_metal_(a) &&
        (a - sz_utf8_normalize_hangul_s_base_k) % sz_utf8_normalize_hangul_t_count_k == 0 &&
        b > sz_utf8_normalize_hangul_t_base_k &&
        b < sz_utf8_normalize_hangul_t_base_k + sz_utf8_normalize_hangul_t_count_k)
        return a + (b - sz_utf8_normalize_hangul_t_base_k);

    sz_utf8_normalize_props_t const properties_a = sz_utf8_normalize_lookup_metal_(a),
                                    properties_b = sz_utf8_normalize_lookup_metal_(b);
    if (properties_a.starter == 0xFFFF || properties_b.partner == 0xFFFF) return 0;
    sz_utf8_normalize_compose_starter_t const starter = sz_utf8_normalize_compose_starters_[properties_a.starter];
    ulong low = starter.offset, high = (ulong)starter.offset + starter.count;
    while (low < high) {
        ulong const middle = low + ((high - low) >> 1);
        if (sz_utf8_normalize_compose_partner_[middle] < properties_b.partner) low = middle + 1;
        else high = middle;
    }
    if (low < (ulong)starter.offset + starter.count && sz_utf8_normalize_compose_partner_[low] == properties_b.partner)
        return sz_utf8_normalize_compose_value_[low];
    return 0;
}

/** @c sz_utf8_decode_rune_metal_ with one way out, at its end. Around the shared one, which returns
 *  early, this kernel lost bytes under Metal's shader validation. */
inline uint sz_utf8_normalize_decode_metal_(device uchar const *text, ulong length, ulong offset, thread uint &rune) {
    ulong const left = offset < length ? length - offset : 0;
    uint const lead = left ? text[offset] : 0xFF;
    uint const needed = lead < 0x80 ? 1 : lead < 0xC2 || lead > 0xF4 ? 0 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    bool const whole = needed != 0 && needed <= left;
    uint const second = whole && needed > 1 ? text[offset + 1] : 0x80;
    uint const third = whole && needed > 2 ? text[offset + 2] : 0x80;
    uint const fourth = whole && needed > 3 ? text[offset + 3] : 0x80;
    bool const formed = whole && (second & 0xC0) == 0x80 && (third & 0xC0) == 0x80 && (fourth & 0xC0) == 0x80 &&
                        !(lead == 0xE0 && second < 0xA0) && !(lead == 0xED && second >= 0xA0) &&
                        !(lead == 0xF0 && second < 0x90) && !(lead == 0xF4 && second >= 0x90);
    uint const value = needed == 1   ? lead
                       : needed == 2 ? (lead & 0x1F) << 6 | (second & 0x3F)
                       : needed == 3
                           ? (lead & 0x0F) << 12 | (second & 0x3F) << 6 | (third & 0x3F)
                           : (lead & 0x07) << 18 | (second & 0x3F) << 12 | (third & 0x3F) << 6 | (fourth & 0x3F);
    rune = formed ? value : rune;
    return formed ? needed : 0;
}

inline ulong sz_utf8_normalize_emit_metal_(device uchar *target, ulong written, uint rune) {
    if (target) return (ulong)sz_utf8_normalize_encode_metal_(rune, target + written);
    return 1 + (rune > 0x7F) + (rune > 0x7FF) + (rune > 0xFFFF);
}

inline ulong sz_utf8_normalize_flush_metal_(thread uint *runes, thread uchar *canonical_combining_classes, ulong count,
                                            uint form, device uchar *target, ulong written) {
    bool const compose = form != sz_normal_form_nfd_k && form != sz_normal_form_nfkd_k;
    ulong const before = written;
    if (count == 0) return 0;
    sz_utf8_normalize_canonical_order_metal_(runes, canonical_combining_classes, count);
    if (compose && canonical_combining_classes[0] == 0) {
        uint starter = runes[0];
        ulong produced = 1;
        int last_canonical_combining_class = 0;
        for (ulong i = 1; i < count; ++i) {
            uint const codepoint = runes[i];
            uchar const canonical_combining_class = canonical_combining_classes[i];
            bool const adjacent = last_canonical_combining_class < (int)canonical_combining_class ||
                                  last_canonical_combining_class == 0;
            uint const composed = adjacent ? sz_utf8_normalize_compose_pair_metal_(starter, codepoint) : 0;
            if (composed) starter = composed, runes[0] = composed;
            else
                last_canonical_combining_class = canonical_combining_class, runes[produced] = codepoint,
                canonical_combining_classes[produced] = canonical_combining_class, ++produced;
        }
        count = produced;
    }
    for (ulong i = 0; i < count; ++i) written += sz_utf8_normalize_emit_metal_(target, written, runes[i]);
    return written - before;
}

/** A place in the source: the codepoint at @c position and a @c part of its decomposition. */
struct sz_utf8_normalize_cursor_metal_t {
    device uchar const *position;
    ulong part;
};

/** Takes the mark at @p cursor into @p mark as @c sz_utf8_normalize_next_mark_ does. */
inline uint sz_utf8_normalize_next_mark_metal_(thread sz_utf8_normalize_cursor_metal_t &cursor, device uchar const *end,
                                               uint form, thread uint &mark) {
    uint rune, decomposed[sz_utf8_normalize_decomp_max_k];
    uchar classes[sz_utf8_normalize_decomp_max_k];
    uint const rune_length = sz_utf8_normalize_decode_metal_(cursor.position, (ulong)(end - cursor.position), 0, rune);
    ulong const parts = rune_length ? sz_utf8_normalize_decompose_rune_metal_(rune, form, decomposed, classes) : 0;
    uint mark_class = rune_length ? sz_utf8_normalize_class_erased_k : 0;
    if (cursor.part < parts) mark_class = classes[cursor.part], mark = decomposed[cursor.part];
    if (mark_class && cursor.part + 1 < parts) ++cursor.part;
    else if (mark_class) cursor.position += rune_length, cursor.part = 0;
    return mark_class;
}

/** @c sz_utf8_normalize_flush_class_ in Metal. Emits nothing if @p written is null, and
 *  only measures if @p target is. */
inline void sz_utf8_normalize_flush_class_metal_(sz_utf8_normalize_cursor_metal_t marks, device uchar const *end,
                                                 uint form, uint visited, thread uint &starter, device uchar *target,
                                                 thread ulong *written) {
    uint mark, mark_class, composed;
    bool blocked = false;
    do {
        mark_class = sz_utf8_normalize_next_mark_metal_(marks, end, form, mark);
        composed = mark_class == visited && !blocked ? sz_utf8_normalize_compose_pair_metal_(starter, mark) : 0;
        if (composed) starter = composed;
        else if (mark_class == visited) blocked = true;
        if (mark_class == visited && !composed && written)
            *written += sz_utf8_normalize_emit_metal_(target, *written, mark);
    } while (mark_class && (written || !blocked));
}

/** @c sz_utf8_normalize_flush_long_ in Metal, adding its bytes to @p written . */
inline device uchar const *sz_utf8_normalize_flush_long_metal_( //
    device uchar const *position, ulong count, device uchar const *end, uint form, uint starter, bool has_starter,
    device uchar *target, thread ulong &written) {
    bool const compose = has_starter && form != sz_normal_form_nfd_k && form != sz_normal_form_nfkd_k;
    uint rune = 0, mark_class, composite = starter, decomposed[sz_utf8_normalize_decomp_max_k];
    uchar classes[sz_utf8_normalize_decomp_max_k];
    ulong present[4] = {0, 0, 0, 0};
    sz_utf8_normalize_cursor_metal_t first = {position, 0}, marks;
    for (count -= has_starter; count;) {
        do --first.position;
        while ((*first.position & 0xC0) == 0x80);
        sz_utf8_normalize_decode_metal_(first.position, (ulong)(end - first.position), 0, rune);
        ulong const parts = sz_utf8_normalize_decompose_rune_metal_(rune, form, decomposed, classes);
        first.part = parts > count ? parts - count : 0, count -= parts - first.part;
    }
    marks = first;
    do {
        mark_class = sz_utf8_normalize_next_mark_metal_(marks, end, form, rune);
        present[mark_class >> 6] |= 1ul << (mark_class & 63);
    } while (mark_class);
    position = marks.position;
    for (uint visited = 1; compose && visited != sz_utf8_normalize_class_erased_k; ++visited)
        if (present[visited >> 6] >> (visited & 63) & 1)
            sz_utf8_normalize_flush_class_metal_(first, end, form, visited, composite, nullptr, nullptr);
    if (has_starter) written += sz_utf8_normalize_emit_metal_(target, written, composite);
    if (!compose) starter = 0;
    for (uint visited = 1; visited != sz_utf8_normalize_class_erased_k; ++visited)
        if (present[visited >> 6] >> (visited & 63) & 1)
            sz_utf8_normalize_flush_class_metal_(first, end, form, visited, starter, target, &written);
    return position;
}

inline ulong sz_utf8_normalize_run_metal_(device uchar const *source, ulong length, uint form, device uchar *target,
                                          ulong written) {
    bool const compose = form != sz_normal_form_nfd_k && form != sz_normal_form_nfkd_k;
    device uchar const *position = source, *const end = source + length;
    uint segment[sz_utf8_normalize_seg_cap_k], decomposed[sz_utf8_normalize_decomp_max_k];
    uchar segment_classes[sz_utf8_normalize_seg_cap_k], decomposed_classes[sz_utf8_normalize_decomp_max_k];
    ulong segment_length = 0, parts, part;
    ulong const before = written;
    bool follows_malformed = false;
    while (position < end) {
        uint rune;
        uint const rune_length = sz_utf8_normalize_decode_metal_(position, (ulong)(end - position), 0, rune);
        if (rune_length == 0) {
            // A malformed byte is an opaque barrier, emitted verbatim between the segments.
            written += sz_utf8_normalize_flush_metal_(segment, segment_classes, segment_length, form, target, written);
            segment_length = 0;
            if (target) target[written] = *position;
            ++written, ++position;
        }
        position += rune_length;
        parts = rune_length ? sz_utf8_normalize_decompose_rune_metal_(rune, form, decomposed, decomposed_classes) : 0;
        if (parts == 0 && rune_length && follows_malformed)
            parts = sz_utf8_normalize_decompose_rune_metal_(rune, sz_normal_form_nfd_k, decomposed, decomposed_classes);
        follows_malformed = rune_length == 0;
        // A codepoint whose first part is a mark has marks alone, too many for the buffer here.
        if (segment_length + parts > sz_utf8_normalize_seg_cap_k && parts && decomposed_classes[0]) {
            position = sz_utf8_normalize_flush_long_metal_(position, segment_length + parts, end, form, segment[0],
                                                           !segment_classes[0], target, written);
            segment_length = 0, parts = 0;
        }
        for (part = 0; part != parts; ++part) {
            uint const merged = compose && decomposed_classes[part] == 0 && segment_length == 1 &&
                                        segment_classes[0] == 0
                                    ? sz_utf8_normalize_compose_pair_metal_(segment[0], decomposed[part])
                                    : 0;
            if (merged) segment_length = 0;
            else if (decomposed_classes[part] == 0) {
                written += sz_utf8_normalize_flush_metal_(segment, segment_classes, segment_length, form, target,
                                                          written);
                segment_length = 0;
            }
            segment[segment_length] = merged ? merged : decomposed[part];
            segment_classes[segment_length] = decomposed_classes[part], ++segment_length;
        }
    }
    written += sz_utf8_normalize_flush_metal_(segment, segment_classes, segment_length, form, target, written);
    return written - before;
}

inline ulong sz_utf8_normalize_step_metal_(device uchar const *text, ulong length, ulong position, uint form,
                                           thread bool *boundary) {
    uint rune;
    uint const rune_length = sz_utf8_normalize_decode_metal_(text, length, position, rune);
    if (rune_length == 0) {
        *boundary = true;
        return 1;
    }
    *boundary = !sz_utf8_normalize_dirty_metal_(rune, sz_utf8_normalize_lookup_metal_(rune), form);
    return rune_length;
}

inline ulong sz_utf8_normalize_cut_metal_(device uchar const *text, ulong length, ulong position, uint form) {
    bool boundary = false;
    position = sz_chain_utf8_cut_metal_(text, length, position);
    while (position != 0 && position < length && !boundary) {
        ulong const step = sz_utf8_normalize_step_metal_(text, length, position, form, &boundary);
        position += boundary ? 0 : step;
    }
    return position;
}

inline ulong sz_utf8_normalize_span_metal_(device uchar const *text, ulong length, ulong begin, ulong end, uint form,
                                           device uchar *target) {
    ulong written = 0, clean_from = begin, segment = begin, position = begin, tail, index;
    bool boundary;
    while (position < end) {
        tail = position + sz_utf8_normalize_step_metal_(text, length, position, form, &boundary);
        if (boundary) segment = position;
        else {
            while (tail < end && !boundary) {
                ulong const step = sz_utf8_normalize_step_metal_(text, length, tail, form, &boundary);
                tail += boundary ? 0 : step;
            }
            for (index = clean_from; target && index != segment; ++index)
                target[written + index - clean_from] = text[index];
            written += segment - clean_from;
            written += sz_utf8_normalize_run_metal_(text + segment, tail - segment, form, target, written);
            clean_from = segment = tail;
        }
        position = tail;
    }
    if (target)
        for (index = clean_from; index != end; ++index) target[written + index - clean_from] = text[index];
    return written + (end - clean_from);
}

struct sz_utf8_normalize_arguments_metal_t {
    ulong length, form, chunks;
};
kernel void sz_utf8_normalize_metal_kernel_(device uchar const *text [[buffer(0)]], device uchar *target [[buffer(1)]],
                                            device ulong *target_length [[buffer(2)]],
                                            constant sz_utf8_normalize_arguments_metal_t &arguments [[buffer(3)]],
                                            uint lane [[thread_index_in_threadgroup]],
                                            uint threads [[threads_per_threadgroup]]) {
    threadgroup ulong offsets[256];
    ulong const length = arguments.length;
    ulong const quotient = length / threads, remainder = length % threads;
    ulong const begin = sz_utf8_normalize_cut_metal_(text, length, lane * quotient + min((ulong)lane, remainder),
                                                     (uint)arguments.form);
    ulong const end = sz_utf8_normalize_cut_metal_(
        text, length, (lane + 1) * quotient + min((ulong)(lane + 1), remainder), (uint)arguments.form);
    offsets[lane] = sz_utf8_normalize_span_metal_(text, length, begin, end, (uint)arguments.form, nullptr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        ulong total = 0;
        for (uint i = 0; i < threads; ++i) {
            ulong const bytes = offsets[i];
            offsets[i] = total;
            total += bytes;
        }
        *target_length = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sz_utf8_normalize_span_metal_(text, length, begin, end, (uint)arguments.form, target + offsets[lane]);
}

struct sz_utf8_normalize_span_metal_t {
    ulong begin, end, offset;
};

kernel void sz_utf8_normalize_count_metal_kernel_(device uchar const *text [[buffer(0)]],
                                                  device sz_utf8_normalize_span_metal_t *spans [[buffer(3)]],
                                                  device ulong *blocks [[buffer(4)]],
                                                  constant sz_utf8_normalize_arguments_metal_t &arguments [[buffer(5)]],
                                                  uint group [[threadgroup_position_in_grid]],
                                                  uint lane [[thread_index_in_threadgroup]]) {
    threadgroup ulong totals[1];
    ulong const index = ulong(group) * 32 + lane, length = arguments.length;
    ulong const begin = sz_utf8_normalize_cut_metal_(text, length, min(index * 64, length), uint(arguments.form));
    ulong const end = sz_utf8_normalize_cut_metal_(text, length, min(index * 64 + 64, length), uint(arguments.form));
    ulong const bytes = sz_utf8_normalize_span_metal_(text, length, begin, end, uint(arguments.form), nullptr);
    ulong total;
    ulong const offset = sz_block_scan_metal_(bytes, totals, total, lane, 32);
    if (index < arguments.chunks) spans[index] = {begin, end, offset};
    if (lane == 0) blocks[group] = total;
}

kernel void sz_utf8_normalize_offsets_metal_kernel_(device ulong *target_length [[buffer(2)]],
                                                    device ulong *blocks [[buffer(4)]],
                                                    constant sz_utf8_normalize_arguments_metal_t &arguments
                                                    [[buffer(5)]],
                                                    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup ulong totals[8];
    ulong const count = sz_size_divide_round_up_metal_<ulong>(arguments.chunks, 32);
    ulong const chunk = sz_size_divide_round_up_metal_<ulong>(count, 256);
    ulong const begin = min(ulong(lane) * chunk, count), end = min(begin + chunk, count);
    ulong sum = 0;
    for (ulong index = begin; index < end; ++index) {
        ulong const bytes = blocks[index];
        blocks[index] = sum;
        sum += bytes;
    }
    ulong total;
    ulong const offset = sz_block_scan_metal_(sum, totals, total, lane, 256);
    for (ulong index = begin; index < end; ++index) blocks[index] += offset;
    if (lane == 0) *target_length = total;
}

kernel void sz_utf8_normalize_write_metal_kernel_(device uchar const *text [[buffer(0)]],
                                                  device uchar *target [[buffer(1)]],
                                                  device sz_utf8_normalize_span_metal_t const *spans [[buffer(3)]],
                                                  device ulong const *blocks [[buffer(4)]],
                                                  constant sz_utf8_normalize_arguments_metal_t &arguments [[buffer(5)]],
                                                  uint group [[threadgroup_position_in_grid]],
                                                  uint lane [[thread_index_in_threadgroup]]) {
    ulong const index = ulong(group) * 32 + lane;
    if (index >= arguments.chunks) return;
    sz_utf8_normalize_span_metal_t const span = spans[index];
    sz_utf8_normalize_span_metal_(text, arguments.length, span.begin, span.end, uint(arguments.form),
                                  target + blocks[group] + span.offset);
}
