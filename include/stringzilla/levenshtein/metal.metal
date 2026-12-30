/**
 *  @file include/stringzilla/levenshtein/metal.metal
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Levenshtein distances on Apple GPUs of Metal family 7, M1 and newer: Myers' bit-parallel
 *      recurrence over a batch of prepared queries, one candidate per thread for a narrow query and
 *      one per simdgroup for a wide one, and a batched tiled wavefront for long byte pairs.
 *
 *  @sa include/stringzilla/levenshtein/metal.h, which embeds and launches this source
 *  @sa include/stringzilla/levenshtein/simt.cuh, the CUDA sibling this mirrors step for step
 *  @sa include/stringzilla/types.metal, the prelude compiled ahead of this source
 *
 *  MSL cannot include the C headers, whose pointers carry no address space, so the three helpers
 *  this needs - the engine's row, the rune decoder and the Myers step - are mirrored here, and the
 *  tests hold every distance equal to serial's.
 *
 *  The engine's planes are host addresses inside its block, turned into the kernel's own by
 *  @ref sz_reach_metal_ against the block's host address, while the candidates' tape and the
 *  distances are bound directly. Template word counts keep verticals in registers, with one
 *  entry point per word count.
 *
 *  A walk scoring one query against scattered candidates prepares that query itself instead, a
 *  simdgroup laying its classes and masks into a span the caller owns, and scores each candidate
 *  with a lone thread or a whole simdgroup, as the CUDA walk's prepared queries do.
 */

/** Unicode as 256-rune pages, as @c sz_levenshtein_utf8_pages_k. */
constant uint sz_levenshtein_utf8_pages_metal_k = 0x110000 / 256;

/** Byte values, each owning a row of a byte query's class map. */
constant uint sz_levenshtein_byte_classes_metal_k = 256;

/** Words a class row is padded to, as @c sz_levenshtein_words_stride_k. */
constant ulong sz_levenshtein_words_stride_metal_k = 32;

/** Lanes a warped candidate is spread across, which is a simdgroup, as
 *  @c sz_levenshtein_gpu_warp_lanes_k. */
constant uint sz_levenshtein_gpu_warp_lanes_metal_k = 32;

/** Words of a query the register rungs reach at most, as @c sz_levenshtein_gpu_words_max_k. */
constant ulong sz_levenshtein_gpu_words_max_metal_k = 256;

/** Which symbols a batch counts, as @c sz_levenshtein_symbol_t numbers them. */
enum sz_levenshtein_symbol_metal_t : uint {
    sz_levenshtein_bytes_metal_k = 0,
    sz_levenshtein_runes_metal_k = 1,
};

/** Whether a group step moves the running score, which only a radius test reads, as
 *  @c sz_levenshtein_tracking_simt_t names it. */
enum sz_levenshtein_tracking_metal_t : uint {
    sz_levenshtein_untracked_metal_k = 0,
    sz_levenshtein_tracked_metal_k = 1,
};

/** The launch record the host copies in: host addresses inside the engine's block, and the round's
 *  shape. */
struct sz_levenshtein_arguments_metal_t {
    ulong engine_host;
    ulong masks, masks_offsets, symbol_to_class, lengths, order;
    ulong candidates_count, distances_stride, bound, candidates_layout;
};

/** One prepared query, as @c sz_levenshtein_engine_row_ materializes it. */
struct sz_levenshtein_query_metal_t {
    device ulong const *masks;
    device uchar const *byte_to_class;
    device ushort const *page_rows;
    device uint const *class_rows;
    ulong stride, length;
};

/** Query @p index of the batch, its class map read as bytes or as a rune page table. */
template <sz_levenshtein_symbol_metal_t symbol_>
inline sz_levenshtein_query_metal_t sz_levenshtein_row_metal_(device uchar *engine,
                                                              constant sz_levenshtein_arguments_metal_t &arguments,
                                                              ulong index) {
    ulong const engine_host = arguments.engine_host;
    device ulong const *offsets = sz_reach_metal_<ulong>(engine, engine_host, arguments.masks_offsets);
    device uint const *lengths = sz_reach_metal_<uint>(engine, engine_host, arguments.lengths);
    device uchar const *classes = sz_reach_metal_<uchar>(engine, engine_host, arguments.symbol_to_class);
    sz_levenshtein_query_metal_t query;
    query.masks = sz_reach_metal_<ulong>(engine, engine_host, arguments.masks) + offsets[index];
    query.length = lengths[index];
    query.stride = (sz_size_divide_round_up_metal_(query.length, 64ul) + sz_levenshtein_words_stride_metal_k - 1) &
                   ~(sz_levenshtein_words_stride_metal_k - 1);
    query.byte_to_class = classes + index * sz_levenshtein_byte_classes_metal_k;
    if (symbol_ == sz_levenshtein_runes_metal_k) {
        // The rune alphabet keeps one page table per query, its offset heading the class map.
        device ulong const *pages_offsets = (device ulong const *)classes;
        query.page_rows = (device ushort const *)sz_advance_bytes_const_metal_(classes, pages_offsets[index]);
        query.class_rows = (device uint const *)(query.page_rows + sz_levenshtein_utf8_pages_metal_k);
    }
    return query;
}

/** The rune at @p position, advancing it, as @c sz_levenshtein_next_rune_ decodes: one @c U+FFFD
 *  per maximal ill-formed subpart, a lead and whichever continuations still fit a rune. */
inline uint sz_levenshtein_next_rune_metal_(device uchar const *text, ulong length, thread ulong &position) {
    uint rune;
    uint const consumed = sz_utf8_decode_rune_metal_(text, length, position, rune);
    if (consumed) {
        position += consumed;
        return rune;
    }
    uint const lead = text[position];
    ulong const available = length - position;
    uint const second = available > 1 ? text[position + 1] : 0;
    bool const second_fits = (second & 0xC0) == 0x80 && !(lead == 0xE0 && second < 0xA0) &&
                             !(lead == 0xED && second >= 0xA0) && !(lead == 0xF0 && second < 0x90) &&
                             !(lead == 0xF4 && second >= 0x90);
    bool const third_fits = available > 2 && (text[position + 2] & 0xC0) == 0x80;
    position += lead < 0xE0 || lead > 0xF4 || !second_fits ? 1 : third_fits ? 3 : 2;
    return 0xFFFD;
}

/** The class of @p rune under a rune query, zero for a rune the query lacks. */
inline ulong sz_levenshtein_rune_class_metal_(thread sz_levenshtein_query_metal_t const &query, uint rune) {
    return query.class_rows[(ulong)query.page_rows[rune >> 8] * 256 + (rune & 255)];
}

/** What a candidate at @p distance stores under @p bound, as @c sz_levenshtein_bounded_ maps it. */
inline ulong sz_levenshtein_bounded_metal_(ulong distance, ulong bound) {
    return distance > bound ? bound + 1 : distance;
}

/**
 *  @brief Advances one lane's @c words_per_lane_ words of a candidate by one symbol, the Myers body
 *      every scorer here steps, chaining the horizontal deltas from each word into the next, as
 *      @c sz_levenshtein_group_step_simt_ does.
 *
 *  @param[in] masks The symbol's class row, from the lane's first word.
 *  @param[in] score_word The lane's word holding the query's last symbol, out of range on every
 *      other lane, so the score moves only on the lane that owns it.
 *  @param[in] tracking Whether to move @p score at all; a literal untracked costs nothing per step.
 *  @param[in,out] positive_carry The positive delta entering the lane's first word, and on return
 *      the one leaving its last.
 *  @param[in,out] negative_carry The negative delta, entering and leaving the same way.
 */
template <uint words_per_lane_>
inline void sz_levenshtein_group_step_metal_(thread ulong *positive, thread ulong *negative, device ulong const *masks,
                                             ulong score_word, ulong last_symbol_bit,
                                             sz_levenshtein_tracking_metal_t tracking, thread ulong &positive_carry,
                                             thread ulong &negative_carry, thread ulong &score) {
    ulong rose = 0, fell = 0;
#pragma unroll words_per_lane_
    for (uint word = 0; word != words_per_lane_; ++word) {
        ulong const equality = masks[word];
        ulong const vertical_carry = equality | negative[word];
        ulong const matched = equality | negative_carry;
        ulong const diagonal = (((matched & positive[word]) + positive[word]) ^ positive[word]) | matched;
        ulong horizontal_positive = negative[word] | ~(diagonal | positive[word]);
        ulong horizontal_negative = positive[word] & diagonal;
        if (tracking == sz_levenshtein_tracked_metal_k && word == score_word)
            rose = horizontal_positive, fell = horizontal_negative;
        ulong const next_positive_carry = horizontal_positive >> 63;
        ulong const next_negative_carry = horizontal_negative >> 63;
        horizontal_positive = (horizontal_positive << 1) | positive_carry;
        horizontal_negative = (horizontal_negative << 1) | negative_carry;
        positive_carry = next_positive_carry, negative_carry = next_negative_carry;
        positive[word] = horizontal_negative | ~(vertical_carry | horizontal_positive);
        negative[word] = horizontal_positive & vertical_carry;
    }
    if (tracking == sz_levenshtein_untracked_metal_k) return;
    score += (rose & last_symbol_bit) != 0;
    score -= (fell & last_symbol_bit) != 0;
}

/** One Myers step over @c words_ verticals against the @p masks row of the stepped symbol's class,
 *  the score moving on the last word, as @c sz_levenshtein_step_u64x1_serial steps. */
template <uint words_>
inline void sz_levenshtein_step_metal_(thread ulong *positive, thread ulong *negative, thread ulong &score,
                                       device ulong const *masks, ulong last_symbol_bit) {
    ulong positive_carry = 1, negative_carry = 0;
    sz_levenshtein_group_step_metal_<words_>(positive, negative, masks, words_ - 1, last_symbol_bit,
                                             sz_levenshtein_tracked_metal_k, positive_carry, negative_carry, score);
}

/**
 *  @brief Builds one byte query's class map and match masks into a simdgroup's @p span, every lane
 *      of the simdgroup taking part, as @c sz_levenshtein_query_prepare_simt_ builds them.
 *
 *  Each lane gathers the bytes it strides over into a 256-bit set and @c simd_or unions them in
 *  every lane's registers, where the CUDA twin meets them in the span. Classes rank the present
 *  bytes in byte order, the absent bytes sharing the last, and a lane owns one word of every class
 *  row, so the masks fill without atomics. The simdgroup is synchronized on entry, as the span may
 *  still serve the previous query, and on return.
 *
 *  @param[in] stride Words from one class row to the next, at least the query's own words, as
 *      @c sz_levenshtein_walk_stride pads them.
 *  @param[out] span Eight-byte aligned: @c sz_levenshtein_byte_classes_metal_k class bytes, then
 *      one row of @p stride words per class, a class per distinct byte plus the absent bytes' one.
 *  @param[out] query The prepared query, complete in every lane.
 *  @param[in] lane The calling lane, below 32.
 */
inline void sz_levenshtein_query_prepare_metal_(device uchar const *text, ulong length, ulong stride,
                                                device uchar *span, thread sz_levenshtein_query_metal_t &query,
                                                uint lane) {
    sz_group_metal_t const group = {sz_levenshtein_gpu_warp_lanes_metal_k, lane};
    device uchar *const byte_to_class = span;
    device ulong *const masks = (device ulong *)sz_advance_bytes_metal_(span, sz_levenshtein_byte_classes_metal_k);
    ulong const words = sz_size_divide_round_up_metal_<ulong>(length, 64);
    group.sync();
    uint present[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (ulong position = lane; position < length; position += sz_levenshtein_gpu_warp_lanes_metal_k) {
        uint const byte = text[position];
        present[byte >> 5] |= 1u << (byte & 31u);
    }
    uint distinct = 0;
    for (uint word = 0; word != 8; ++word) present[word] = simd_or(present[word]), distinct += popcount(present[word]);
    uint const classes = min(distinct + 1, sz_levenshtein_byte_classes_metal_k);
    // Byte `word * 32 + lane` ranks among the present bytes below it.
    uint below = 0;
    for (uint word = 0; word != 8; ++word) {
        uint const rank = below + popcount(present[word] & ((1u << lane) - 1u));
        byte_to_class[word * 32 + lane] = (present[word] >> lane) & 1u ? (uchar)rank : (uchar)(classes - 1);
        below += popcount(present[word]);
    }
    for (ulong entry = lane; entry < classes * stride; entry += sz_levenshtein_gpu_warp_lanes_metal_k) masks[entry] = 0;
    group.sync();
    for (ulong word = lane; word < words; word += sz_levenshtein_gpu_warp_lanes_metal_k)
        for (ulong position = word * 64; position != min(word * 64 + 64, length); ++position)
            masks[(ulong)byte_to_class[text[position]] * stride + word] |= 1ul << (position & 63);
    group.sync();
    query.masks = masks;
    query.byte_to_class = byte_to_class;
    query.page_rows = nullptr;
    query.class_rows = nullptr;
    query.stride = stride;
    query.length = length;
}

/** The class row of rune @p page, opening the next of @p rows with every class absent on the page's
 *  first rune, as lane zero hands them out in first-appearance order. */
inline ulong sz_levenshtein_page_row_metal_(device ushort *page_rows, device uint *class_rows, uint page,
                                            thread uint &rows) {
    if (page_rows[page] != 0) return page_rows[page];
    page_rows[page] = (ushort)rows;
    for (uint entry = 0; entry != 256; ++entry) class_rows[rows * 256 + entry] = 0;
    return rows++;
}

/**
 *  @brief Builds one UTF-8 query's page table, class rows and match masks into a simdgroup's
 *      @p span, every lane of the simdgroup taking part, as
 *      @c sz_levenshtein_query_prepare_utf8_simt_ builds them.
 *
 *  Classes follow first appearance, which only a serial pass hands out, so lane zero decodes the
 *  runes and sets the bits while the simdgroup zeroes the table and the masks. Each class row is
 *  the query's own words long, as @c sz_levenshtein_walk_stride pads them. The simdgroup is
 *  synchronized on entry, as the span may still serve the previous query, and on return.
 *
 *  @param[in] length The query's bytes; the prepared query's length is its runes.
 *  @param[out] span Eight-byte aligned: @c sz_levenshtein_utf8_span_header_k bytes, the
 *      @c sz_levenshtein_utf8_pages_metal_k page rows, a class row of 256 entries per page the
 *      query touches plus the absent pages' one, then one mask row per class at its walk stride.
 *  @param[out] query The prepared query, complete in every lane.
 *  @param[in] lane The calling lane, below 32.
 */
inline void sz_levenshtein_query_prepare_utf8_metal_(device uchar const *text, ulong length, device uchar *span,
                                                     thread sz_levenshtein_query_metal_t &query, uint lane) {
    sz_group_metal_t const group = {sz_levenshtein_gpu_warp_lanes_metal_k, lane};
    uint const lanes = sz_levenshtein_gpu_warp_lanes_metal_k;
    device uint *const header = (device uint *)span;
    // The header holds the classes, the page rows and the runes, which one lane counts and every
    // lane reads, in the 16 bytes of `sz_levenshtein_utf8_span_header_k`.
    device ushort *const page_rows = (device ushort *)sz_advance_bytes_metal_(span, 16);
    device uint *const class_rows = (device uint *)(page_rows + sz_levenshtein_utf8_pages_metal_k);
    group.sync();
    for (uint entry = lane; entry < sz_levenshtein_utf8_pages_metal_k; entry += lanes) page_rows[entry] = 0;
    for (uint entry = lane; entry < 256; entry += lanes) class_rows[entry] = 0;
    group.sync();
    if (lane == 0) {
        uint rows = 1, classes = 1, runes = 0;
        for (ulong position = 0; position < length; ++runes) {
            uint const rune = sz_levenshtein_next_rune_metal_(text, length, position);
            ulong const row = sz_levenshtein_page_row_metal_(page_rows, class_rows, rune >> 8, rows);
            device uint *const class_slot = class_rows + row * 256 + (rune & 255);
            if (*class_slot == 0) *class_slot = classes++;
        }
        header[0] = classes, header[1] = rows, header[2] = runes;
    }
    group.sync();
    ulong const classes = header[0], runes = header[2];
    // Odd, as `sz_levenshtein_walk_stride` pads the words, so rows spread over the banks.
    ulong const stride = sz_size_divide_round_up_metal_<ulong>(runes, 64) | 1;
    device ulong *const masks = (device ulong *)(class_rows + (ulong)header[1] * 256);
    for (ulong entry = lane; entry < classes * stride; entry += lanes) masks[entry] = 0;
    group.sync();
    if (lane == 0) {
        ulong rune_index = 0;
        for (ulong position = 0; position < length; ++rune_index) {
            uint const rune = sz_levenshtein_next_rune_metal_(text, length, position);
            ulong const class_id = class_rows[(ulong)page_rows[rune >> 8] * 256 + (rune & 255)];
            masks[class_id * stride + (rune_index >> 6)] |= 1ul << (rune_index & 63);
        }
    }
    group.sync();
    query.masks = masks;
    query.byte_to_class = nullptr;
    query.page_rows = page_rows;
    query.class_rows = class_rows;
    query.stride = stride;
    query.length = runes;
}

/**
 *  @brief The edit distance from one candidate to a prepared non-empty @p query, in the bytes or
 *      UTF-8 runes @c symbol_ names, scored by a group of @c lanes_ lanes, exact within @p radius
 *      and the running score past it, as @c sz_levenshtein_group_score_simt_ and
 *      @c sz_levenshtein_group_score_utf8_simt_ score it.
 *
 *  A lane owns @c words_per_lane_ consecutive query words and advances the candidate one symbol
 *  behind the lane below it, so the carry out of the lane below's top word was finalized one step
 *  earlier and arrives through a single shuffle up. A group runs @c length+score_lane steps over
 *  bytes, where the score lane owns the query's last word. Over runes lane zero decodes one rune
 *  per step and hands its class up the lanes beside the carry, the class plus one, so zero marks a
 *  step past the candidate's end, and the group stops once such a step reaches the score lane.
 *
 *  Under a radius the score lane tracks a running score, and every
 *  @c sz_levenshtein_group_test_steps_simt_k steps tests whether it less the symbols left can
 *  still come within @p radius, a rune's bounded by the bytes lane zero has not decoded plus the
 *  runes it decoded ahead of the score lane. Without one the distance is the candidate's symbols
 *  plus the verticals' deltas over the query's bits, every step integer and every sum exact.
 *
 *  A lane past the query's last word steps it rather than branching around it, as the recurrence
 *  only carries upward, so with two words to a lane the score lane may read one word past its
 *  class row, which the span then holds.
 *
 *  @param[in] words_per_lane_ For a lone thread, exactly the query's words, up to 15; for a whole
 *      simdgroup, 1 or 2, at least the query's words over 32.
 *  @param[in] lanes_ 1 for a lone thread, or 32 for a simdgroup, every lane of which calls together
 *      with the same candidate.
 *  @param[in] length The candidate's bytes.
 *  @param[in] radius Edits past which the score may stop early; @c LONG_MAX tracks nothing.
 *  @param[in] lane This lane's index within its group.
 *  @return The same on every lane of the group.
 */
template <uint words_per_lane_, uint lanes_, sz_levenshtein_symbol_metal_t symbol_>
inline long sz_levenshtein_group_score_metal_(thread sz_levenshtein_query_metal_t const &query,
                                              device uchar const *text, ulong length, long radius, uint lane) {
    static_assert(lanes_ == 1 || lanes_ == sz_levenshtein_gpu_warp_lanes_metal_k, "a thread or a whole simdgroup");
    bool const grouped = lanes_ != 1;
    bool const over_runes = symbol_ == sz_levenshtein_runes_metal_k;
    ulong const words = sz_size_divide_round_up_metal_<ulong>(query.length, 64);
    ulong const first_word = (ulong)lane * words_per_lane_;
    ulong const score_lane = (words - 1) / words_per_lane_;
    sz_levenshtein_tracking_metal_t const tracking = radius != numeric_limits<long>::max()
                                                         ? sz_levenshtein_tracked_metal_k
                                                         : sz_levenshtein_untracked_metal_k;
    // A lone thread's word count is exact, so its score word is a literal too.
    ulong const score_word = grouped ? words - 1 - first_word : words_per_lane_ - 1;
    ulong const last_symbol_bit = 1ul << ((query.length - 1) & 63);
    device ulong const *const lane_masks = query.masks + first_word;

    ulong positive[words_per_lane_], negative[words_per_lane_];
#pragma unroll words_per_lane_
    for (uint word = 0; word != words_per_lane_; ++word) positive[word] = ~0ul, negative[word] = 0;

    // What a lane hands the lane above: the horizontal positive in bit zero, the negative in bit
    // one, and over runes the class of the rune being stepped. Only lane zero's cursor and rune
    // count are read, it being the decoding lane.
    uint carry = 0, held = 0;
    ulong cursor = 0, runes = 0, score = query.length;
    // A 64-bit value moves between lanes as two 32-bit halves.
    uint2 halves;
    ulong const steps = over_runes ? ~0ul : length + score_lane;
    for (ulong step = 0; step != steps; ++step) {
        uint decoded = 0, received = 0, inherited = 0;
        if (over_runes && lane == 0 && cursor < length) {
            uint const rune = sz_levenshtein_next_rune_metal_(text, length, cursor);
            decoded = (uint)sz_levenshtein_rune_class_metal_(query, rune) + 1, ++runes;
        }
        if (grouped) received = simd_shuffle_up(carry, ushort(1));
        if (grouped && over_runes) inherited = simd_shuffle_up(held, ushort(1));
        held = lane == 0 ? decoded : inherited;

        bool stop = over_runes && step >= score_lane && held == 0;
        // Every eight steps, as `sz_levenshtein_group_test_steps_simt_k` spaces the tests.
        bool const testing = tracking == sz_levenshtein_tracked_metal_k && step % 8 == 0;
        if (testing) {
            // Over runes, lane zero's bytes left bound the symbols left, so it broadcasts them.
            ulong const stepped = step > score_lane ? step - score_lane : 0;
            halves = as_type<uint2>(over_runes ? length - cursor : length - stepped);
            if (grouped && over_runes) halves = simd_shuffle(halves, ushort(0));
            ulong const left = as_type<ulong>(halves) + (over_runes ? score_lane + 1 : 0);
            stop = stop || (long)score - (long)left > radius;
        }
        if (grouped && (over_runes || testing)) stop = simd_shuffle((uint)stop, ushort(score_lane)) != 0;
        if (stop) break;

        long const position = (long)step - (long)lane;
        bool const idle = over_runes ? held == 0 : position < 0 || position >= (long)length;
        if (lane > score_lane || idle) continue;
        ulong const class_id = over_runes ? (ulong)held - 1 : (ulong)query.byte_to_class[text[position]];
        device ulong const *const masks = lane_masks + class_id * query.stride;
        // The row above the query's first word is one edit higher than the cell left of it, which
        // is lane zero's carry at every symbol rather than anything a shuffle brings.
        ulong positive_carry = lane == 0 ? 1 : (ulong)(received & 1u);
        ulong negative_carry = lane == 0 ? 0 : (ulong)((received >> 1) & 1u);
        sz_levenshtein_group_step_metal_<words_per_lane_>(positive, negative, masks, score_word, last_symbol_bit,
                                                          tracking, positive_carry, negative_carry, score);
        carry = (uint)positive_carry | ((uint)negative_carry << 1);
    }

    if (tracking == sz_levenshtein_tracked_metal_k) {
        halves = as_type<uint2>(score);
        if (grouped) halves = simd_shuffle(halves, ushort(score_lane));
        return (long)as_type<ulong>(halves);
    }
    ulong const last_word_live = last_symbol_bit | (last_symbol_bit - 1);
    int deltas = 0;
#pragma unroll words_per_lane_
    for (uint word = 0; word != words_per_lane_; ++word) {
        ulong const index = first_word + word;
        ulong const live = index + 1 < words ? ~0ul : index + 1 == words ? last_word_live : 0;
        deltas += (int)popcount(positive[word] & live) - (int)popcount(negative[word] & live);
    }
    halves = as_type<uint2>(over_runes ? runes : length);
    if (grouped) deltas = simd_sum(deltas), halves = simd_shuffle(halves, ushort(0));
    return (long)as_type<ulong>(halves) + deltas;
}

/** One candidate per thread against one query per grid row, the query's @c words_ verticals in
 *  the thread's registers, as @c sz_levenshtein_walk_simt_ runs on CUDA. */
template <uint words_, sz_levenshtein_symbol_metal_t symbol_>
kernel void sz_levenshtein_threaded_metal_kernel_(device uchar *engine [[buffer(0)]],
                                                  device uchar const *candidates [[buffer(1)]],
                                                  device uchar const *candidates_offsets [[buffer(2)]],
                                                  device ulong *distances [[buffer(3)]],
                                                  device ulong const *candidate_order [[buffer(5)]],
                                                  constant sz_levenshtein_arguments_metal_t &arguments [[buffer(6)]],
                                                  uint2 position [[thread_position_in_grid]]) {
    if (position.x >= arguments.candidates_count) return;
    ulong const candidate = candidate_order[position.x];
    device uint const *order = sz_reach_metal_<uint>(engine, arguments.engine_host, arguments.order);
    ulong const query_index = order[position.y];
    sz_levenshtein_query_metal_t const query = sz_levenshtein_row_metal_<symbol_>(engine, arguments, query_index);
    sz_strings_tape_metal_t const tape = {candidates, candidates_offsets, arguments.candidates_layout};
    device uchar const *text = sz_strings_start_metal_(tape, candidate);
    ulong const text_length = sz_strings_length_metal_(tape, candidate);

    ulong positive[words_], negative[words_];
    for (uint word = 0; word != words_; ++word) positive[word] = ~0ul, negative[word] = 0;
    ulong score = query.length;
    ulong const last_symbol_bit = 1ul << ((query.length - 1) & 63);
    if (symbol_ == sz_levenshtein_runes_metal_k) {
        for (ulong cursor = 0; cursor < text_length;) {
            uint const rune = sz_levenshtein_next_rune_metal_(text, text_length, cursor);
            sz_levenshtein_step_metal_<words_>(
                positive, negative, score, query.masks + sz_levenshtein_rune_class_metal_(query, rune) * query.stride,
                last_symbol_bit);
        }
    }
    else {
        for (ulong cursor = 0; cursor != text_length; ++cursor)
            sz_levenshtein_step_metal_<words_>(positive, negative, score,
                                               query.masks + (ulong)query.byte_to_class[text[cursor]] * query.stride,
                                               last_symbol_bit);
    }
    distances[query_index * arguments.distances_stride + candidate] = sz_levenshtein_bounded_metal_(score,
                                                                                                    arguments.bound);
}

/**
 *  @brief One candidate per simdgroup, @c words_per_lane_ words to a lane, skewed by one symbol per
 *      lane so the carry between words walks one lane per step, as
 *      @c sz_levenshtein_walk_warp_simt_ and its rune twin run on CUDA.
 *
 *  Over bytes every lane indexes the candidate itself. Over runes lane zero decodes one rune per
 *  step and hands its class up the lanes beside the carry, the class plus one, so zero marks a step
 *  past the candidate's end and the simdgroup runs while a live lane still holds a rune. Words past
 *  the query's last are stepped rather than branched around, since the recurrence only carries
 *  upward, and the distance is the candidate's length plus the verticals' deltas over live bits.
 */
template <uint words_per_lane_, sz_levenshtein_symbol_metal_t symbol_>
kernel void sz_levenshtein_warped_metal_kernel_(
    device uchar *engine [[buffer(0)]], device uchar const *candidates [[buffer(1)]],
    device uchar const *candidates_offsets [[buffer(2)]], device ulong *distances [[buffer(3)]],
    constant sz_levenshtein_arguments_metal_t &arguments [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    ulong const candidate = (ulong)group.x * simdgroups + simdgroup;
    // Simdgroup uniform, so the shuffles below still see every lane.
    if (candidate >= arguments.candidates_count) return;
    device uint const *order = sz_reach_metal_<uint>(engine, arguments.engine_host, arguments.order);
    ulong const query_index = order[group.y];
    sz_levenshtein_query_metal_t const query = sz_levenshtein_row_metal_<symbol_>(engine, arguments, query_index);
    sz_strings_tape_metal_t const tape = {candidates, candidates_offsets, arguments.candidates_layout};
    device uchar const *text = sz_strings_start_metal_(tape, candidate);
    ulong const text_length = sz_strings_length_metal_(tape, candidate);
    ulong const words = sz_size_divide_round_up_metal_<ulong>(query.length, 64);
    ulong const live_lanes = sz_size_divide_round_up_metal_<ulong>(words, words_per_lane_);
    ulong const first_word = (ulong)lane * words_per_lane_;
    device ulong const *lane_masks = query.masks + first_word;

    ulong positive[words_per_lane_], negative[words_per_lane_];
    for (uint word = 0; word != words_per_lane_; ++word) positive[word] = ~0ul, negative[word] = 0;

    // What a lane hands the one above: the horizontal positive in bit zero, the negative
    // in bit one.
    uint carry = 0, held = 0;
    ulong cursor = 0, symbols = 0;
    ulong const steps = symbol_ == sz_levenshtein_runes_metal_k ? ~0ul : text_length ? text_length + live_lanes - 1 : 0;
    for (ulong step = 0; step != steps; ++step) {
        uint const received = simd_shuffle_up(carry, 1);
        bool stepping;
        ulong class_id = 0;
        if (symbol_ == sz_levenshtein_runes_metal_k) {
            uint decoded = 0;
            if (lane == 0 && cursor < text_length) {
                uint const rune = sz_levenshtein_next_rune_metal_(text, text_length, cursor);
                decoded = (uint)sz_levenshtein_rune_class_metal_(query, rune) + 1, ++symbols;
            }
            uint const inherited = simd_shuffle_up(held, 1);
            held = lane == 0 ? decoded : inherited;
            stepping = held != 0 && lane < live_lanes;
            if (!simd_any(stepping)) break;
            class_id = held - 1;
        }
        else {
            ulong const position = step >= lane ? step - lane : 0;
            stepping = lane < live_lanes && step >= lane && position < text_length;
            // Every lane loads, clamped: behind `stepping`, the load reads zero on all lanes
            // but the first.
            class_id = query.byte_to_class[text[min(position, text_length - 1)]];
        }
        if (!stepping) continue;

        device ulong const *masks = lane_masks + class_id * query.stride;
        // The row above the query's first word is one edit higher than the cell left of it, which
        // is lane zero's carry at every symbol rather than anything a shuffle brings.
        ulong positive_carry = lane == 0 ? 1 : (ulong)(received & 1u);
        ulong negative_carry = lane == 0 ? 0 : (ulong)((received >> 1) & 1u);
        ulong untracked = 0;
        sz_levenshtein_group_step_metal_<words_per_lane_>(positive, negative, masks, words_per_lane_, 0,
                                                          sz_levenshtein_untracked_metal_k, positive_carry,
                                                          negative_carry, untracked);
        carry = (uint)positive_carry | ((uint)negative_carry << 1);
    }

    ulong const last_symbol_bit = 1ul << ((query.length - 1) & 63);
    ulong const last_word_live = last_symbol_bit | (last_symbol_bit - 1);
    int deltas = 0;
    for (uint word = 0; word != words_per_lane_; ++word) {
        ulong const index = first_word + word;
        ulong const live = index + 1 < words ? ~0ul : index + 1 == words ? last_word_live : 0;
        deltas += (int)popcount(positive[word] & live) - (int)popcount(negative[word] & live);
    }
    deltas = simd_sum(deltas);
    ulong const length = symbol_ == sz_levenshtein_runes_metal_k ? symbols : text_length;
    if (lane == 0)
        distances[query_index * arguments.distances_stride + candidate] = sz_levenshtein_bounded_metal_(
            (ulong)((long)length + deltas), arguments.bound);
}

/*  One threaded entry point per word count below the warped rung, over bytes then runes, named as
 *  the host's tables spell it. */
template [[host_name("sz_levenshtein_distances_w1_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<1, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w2_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<2, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w3_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<3, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w4_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<4, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w5_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<5, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w6_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<6, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w7_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<7, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w8_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<8, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w9_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<9, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_w10_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<10, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_w11_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<11, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_w12_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<12, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_w13_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<13, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_w14_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<14, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_w15_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<15, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_utf8_w1_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<1, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w2_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<2, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w3_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<3, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w4_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<4, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w5_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<5, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w6_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<6, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w7_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<7, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w8_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<8, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w9_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<9, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                       device uchar const *, device ulong *,
                                                                       device ulong const *,
                                                                       constant sz_levenshtein_arguments_metal_t &,
                                                                       uint2);
template [[host_name("sz_levenshtein_distances_utf8_w10_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<10, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_utf8_w11_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<11, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_utf8_w12_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<12, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_utf8_w13_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<13, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_utf8_w14_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<14, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);
template [[host_name("sz_levenshtein_distances_utf8_w15_metal_kernel_")]] kernel void
sz_levenshtein_threaded_metal_kernel_<15, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                        device uchar const *, device ulong *,
                                                                        device ulong const *,
                                                                        constant sz_levenshtein_arguments_metal_t &,
                                                                        uint2);

/*  One warped entry point per words-per-lane above the crossing, over bytes then runes, named as
 *  the host's tables spell it. */
template [[host_name("sz_levenshtein_distances_warp_w1_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<1, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_warp_w2_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<2, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_warp_w3_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<3, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_warp_w4_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<4, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_warp_w5_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<5, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_warp_w6_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<6, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_warp_w7_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<7, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_warp_w8_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<8, sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_utf8_warp_w1_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<1, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_utf8_warp_w2_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<2, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_utf8_warp_w3_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<3, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_utf8_warp_w4_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<4, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_utf8_warp_w5_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<5, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_utf8_warp_w6_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<6, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_utf8_warp_w7_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<7, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);
template [[host_name("sz_levenshtein_distances_utf8_warp_w8_metal_kernel_")]] kernel void
sz_levenshtein_warped_metal_kernel_<8, sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                     device uchar const *, device ulong *,
                                                                     constant sz_levenshtein_arguments_metal_t &, uint2,
                                                                     uint, uint, uint);

/** Launch parameters for the long-query kernels, laid out as the host's record of the same name. */
struct sz_levenshtein_long_arguments_metal_t {
    sz_levenshtein_arguments_metal_t common;
    ulong candidate_first, candidate_count, words_stride;
    ulong query_offsets, query_text, scratch_stride;
};

/** Whether the tiled wavefront takes a pair rather than one thread: both texts longer than the
 *  register rungs reach, and the candidate short enough for the wavefront's 32-bit cells. */
inline bool sz_levenshtein_tiled_pair_metal_(ulong query_length, ulong text_length) {
    ulong const rungs_bytes = sz_levenshtein_gpu_words_max_metal_k * 64;
    return query_length > rungs_bytes && text_length > rungs_bytes && text_length <= 0xFFFFFF00ul;
}

/** One thread per long pair, stepping Myers verticals kept in @p scratch , but for the pairs the
 *  tiled pass takes, as @c sz_levenshtein_long_simt_ runs on CUDA. */
template <sz_levenshtein_symbol_metal_t symbol_>
kernel void sz_levenshtein_long_metal_kernel_(device uchar *engine [[buffer(0)]],
                                              device uchar const *candidates [[buffer(1)]],
                                              device uchar const *candidates_offsets [[buffer(2)]],
                                              device ulong *distances [[buffer(3)]],
                                              device ulong *scratch [[buffer(4)]],
                                              device ulong const *candidate_order [[buffer(5)]],
                                              constant sz_levenshtein_long_arguments_metal_t &arguments [[buffer(6)]],
                                              uint2 position [[thread_position_in_grid]]) {
    if (position.x >= arguments.candidate_count) return;
    device uint const *const order = sz_reach_metal_<uint>(engine, arguments.common.engine_host,
                                                           arguments.common.order);
    ulong const query_index = order[position.y];
    ulong const candidate = candidate_order[arguments.candidate_first + position.x];
    sz_levenshtein_query_metal_t const query = sz_levenshtein_row_metal_<symbol_>(engine, arguments.common,
                                                                                  query_index);
    ulong const words = sz_size_divide_round_up_metal_(query.length, 64ul);
    sz_strings_tape_metal_t const tape = {candidates, candidates_offsets, arguments.common.candidates_layout};
    device uchar const *text = sz_strings_start_metal_(tape, candidate);
    ulong const text_length = sz_strings_length_metal_(tape, candidate);
    if (symbol_ == sz_levenshtein_bytes_metal_k && sz_levenshtein_tiled_pair_metal_(query.length, text_length)) return;
    ulong score = query.length;
    if (!words) {
        if (symbol_ == sz_levenshtein_runes_metal_k) {
            for (ulong cursor = 0; cursor < text_length; ++score)
                sz_levenshtein_next_rune_metal_(text, text_length, cursor);
        }
        else score = text_length;
    }
    else {
        device ulong *positive = scratch + (ulong(position.y) * arguments.candidate_count + position.x) *
                                               arguments.words_stride * 2;
        device ulong *negative = positive + arguments.words_stride;
        for (ulong word = 0; word < words; ++word) positive[word] = ~0ul, negative[word] = 0;
        ulong const last_symbol_bit = 1ul << ((query.length - 1) & 63);
        for (ulong cursor = 0; cursor < text_length;) {
            ulong const symbol_class = symbol_ == sz_levenshtein_runes_metal_k
                                           ? sz_levenshtein_rune_class_metal_(
                                                 query, sz_levenshtein_next_rune_metal_(text, text_length, cursor))
                                           : query.byte_to_class[text[cursor++]];
            device ulong const *masks = query.masks + symbol_class * query.stride;
            ulong positive_carry = 1, negative_carry = 0;
            for (ulong word = 0; word < words; ++word) {
                ulong const equality = masks[word];
                ulong const vertical_carry = equality | negative[word];
                ulong const matched = equality | negative_carry;
                ulong const diagonal = (((matched & positive[word]) + positive[word]) ^ positive[word]) | matched;
                ulong horizontal_positive = negative[word] | ~(diagonal | positive[word]);
                ulong horizontal_negative = positive[word] & diagonal;
                if (word + 1 == words) {
                    score += (horizontal_positive & last_symbol_bit) != 0;
                    score -= (horizontal_negative & last_symbol_bit) != 0;
                }
                ulong const next_positive_carry = horizontal_positive >> 63;
                ulong const next_negative_carry = horizontal_negative >> 63;
                horizontal_positive = (horizontal_positive << 1) | positive_carry;
                horizontal_negative = (horizontal_negative << 1) | negative_carry;
                positive_carry = next_positive_carry, negative_carry = next_negative_carry;
                positive[word] = horizontal_negative | ~(vertical_carry | horizontal_positive);
                negative[word] = horizontal_positive & vertical_carry;
            }
        }
    }
    distances[query_index * arguments.common.distances_stride + candidate] = sz_levenshtein_bounded_metal_(
        score, arguments.common.bound);
}

template [[host_name("sz_levenshtein_long_metal_kernel_")]] kernel void
sz_levenshtein_long_metal_kernel_<sz_levenshtein_bytes_metal_k>(device uchar *, device uchar const *,
                                                                device uchar const *, device ulong *, device ulong *,
                                                                device ulong const *,
                                                                constant sz_levenshtein_long_arguments_metal_t &,
                                                                uint2);
template [[host_name("sz_levenshtein_long_utf8_metal_kernel_")]] kernel void
sz_levenshtein_long_metal_kernel_<sz_levenshtein_runes_metal_k>(device uchar *, device uchar const *,
                                                                device uchar const *, device ulong *, device ulong *,
                                                                device ulong const *,
                                                                constant sz_levenshtein_long_arguments_metal_t &,
                                                                uint2);

/** Simdgroups one tiled threadgroup stages tiles for at most, each marching one tile of a diagonal
 *  at a time, as @c sz_levenshtein_tiled_warps_per_block_simt_k warps share a CUDA block. */
constant uint sz_levenshtein_tiled_simdgroups_metal_k = 8;

/** One pair's geometry on one diagonal of its wavefront, the shorter text along the tile-rows. */
struct sz_levenshtein_tiled_arguments_metal_t {
    uint shorter_length, longer_length, tile_rows, diagonal;
};

inline uint4 sz_levenshtein_edge_load_metal_(device uchar const *edge, uint lane) {
    device char const *differences = (device char const *)edge + 4 + lane * 4;
    int4 const prefix = int4(differences[0], differences[0] + differences[1],
                             differences[0] + differences[1] + differences[2],
                             differences[0] + differences[1] + differences[2] + differences[3]);
    uint const first = *(device uint const *)edge + simd_prefix_exclusive_sum(prefix.w);
    return uint4(prefix) + first;
}

/** Marches the 128-square tile at @p tile_row of the diagonal @p arguments names on one simdgroup,
 *  a 4x4 micro-tile per lane, from the edges the diagonal before left in @p scratch to its own,
 *  staging through the simdgroup's own @p query , @p left and @p outgoing . */
inline void sz_levenshtein_tile_metal_(device uchar const *shorter, device uchar const *longer,
                                       sz_levenshtein_tiled_arguments_metal_t arguments, uint tile_row,
                                       device uchar *scratch, device ulong *distance, ulong bound, uint lane,
                                       threadgroup uchar *query, threadgroup uint *left, threadgroup uint *outgoing) {
    uint const tile_column = arguments.diagonal - tile_row;
    uint const first_row = tile_row * 128, first_column = tile_column * 128;
    ulong const plane_bytes = ulong(arguments.tile_rows) * 132;
    device uchar *right = scratch + ulong(tile_row) * 132;
    device uchar const *incoming = scratch + plane_bytes * (1 + ((arguments.diagonal - 1) & 1)) +
                                   ulong(max(tile_row, 1u) - 1) * 132;
    device uchar *bottom = scratch + plane_bytes * (1 + (arguments.diagonal & 1)) + ulong(tile_row) * 132;
    uint4 const incoming_left = tile_column ? sz_levenshtein_edge_load_metal_(right, lane)
                                            : uint4(first_row + lane * 4) + uint4(1, 2, 3, 4);
    uint4 carry = tile_row ? sz_levenshtein_edge_load_metal_(incoming, lane)
                           : uint4(first_column + lane * 4) + uint4(1, 2, 3, 4);
    uchar target[4];
#pragma unroll 4
    for (uint element = 0; element != 4; ++element) {
        uint const row = first_row + lane * 4 + element, column = first_column + lane * 4 + element;
        query[lane * 4 + element] = row < arguments.shorter_length ? shorter[row] : 0xFE;
        target[element] = column < arguments.longer_length ? longer[column] : 0xFF;
        left[lane * 4 + element + 1] = incoming_left[element];
    }
    uint const top_last = simd_shuffle(carry.w, 31);
    if (lane == 0) {
        left[0] = tile_column ? *(device uint const *)right : first_row;
        outgoing[0] = top_last;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint4 previous_right = uint4(0);
    uint previous_topright = 0;
    // The pair's last cell relative to this tile, 128 or more on a tile short of it.
    uint const last_row = arguments.shorter_length - 1 - first_row;
    uint const last_column = arguments.longer_length - 1 - first_column;
    uint finished = 0;
    for (uint step = 0; step != 63; ++step) {
        uint const micro_row = step - lane;
        uint4 shuffled_right;
#pragma unroll 4
        for (uint element = 0; element != 4; ++element)
            shuffled_right[element] = simd_shuffle_up(previous_right[element], 1);
        uint const shuffled_topright = simd_shuffle_up(previous_topright, 1);
        if (micro_row >= 32) continue;
        uint4 const left_column = lane ? shuffled_right
                                       : uint4(left[micro_row * 4 + 1], left[micro_row * 4 + 2],
                                               left[micro_row * 4 + 3], left[micro_row * 4 + 4]);
        uint const corner = lane ? shuffled_topright : left[micro_row * 4];
        uint const topright = carry.w;
        uint above[5] = {corner, carry.x, carry.y, carry.z, carry.w};
        uint4 right_column;
#pragma unroll 4
        for (uint row = 0; row != 4; ++row) {
            uint current[5];
            current[0] = left_column[row];
#pragma unroll 4
            for (uint column = 0; column != 4; ++column) {
                uint const cell = min(above[column] + uint(query[micro_row * 4 + row] != target[column]),
                                      min(above[column + 1], current[column]) + 1);
                current[column + 1] = cell;
                finished = micro_row * 4 + row == last_row && lane * 4 + column == last_column ? cell : finished;
            }
            right_column[row] = current[4];
#pragma unroll 5
            for (uint column = 0; column != 5; ++column) above[column] = current[column];
        }
        carry = uint4(above[1], above[2], above[3], above[4]);
        previous_right = right_column;
        previous_topright = topright;
        if (lane == 31)
#pragma unroll 4
            for (uint element = 0; element != 4; ++element)
                outgoing[micro_row * 4 + element + 1] = right_column[element];
    }
    if (last_row < 128 && last_column / 4 == lane) *distance = sz_levenshtein_bounded_metal_(finished, bound);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint const shuffled_bottom = simd_shuffle_up(carry.w, 1);
    uint const previous_bottom = lane ? shuffled_bottom : left[128];
    device char *const right_deltas = (device char *)right + 4;
    device char *const bottom_deltas = (device char *)bottom + 4;
#pragma unroll 4
    for (uint element = 0; element != 4; ++element) {
        uint const index = lane * 4 + element;
        right_deltas[index] = char(outgoing[index + 1] - outgoing[index]);
        bottom_deltas[index] = char(carry[element] - (element ? carry[element - 1] : previous_bottom));
    }
    if (lane == 0) {
        *(device uint *)right = outgoing[0];
        *(device uint *)bottom = left[128];
    }
    // The simdgroup's next tile restages what its lanes still read here.
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

/** One threadgroup per pair of the slice, its simdgroups taking each diagonal's tiles in turn and
 *  meeting at a barrier before the next, as Apple GPUs promise no forward progress between
 *  threadgroups; the pairs the wavefront does not take are left to the one-thread pass. */
kernel void sz_levenshtein_tiled_metal_kernel_(
    device uchar *engine [[buffer(0)]], device uchar const *candidates [[buffer(1)]],
    device uchar const *candidates_offsets [[buffer(2)]], device ulong *distances [[buffer(3)]],
    device uchar *workspace [[buffer(4)]], device ulong const *candidate_order [[buffer(5)]],
    constant sz_levenshtein_long_arguments_metal_t &batch [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]], uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar queries[sz_levenshtein_tiled_simdgroups_metal_k][128];
    threadgroup uint lefts[sz_levenshtein_tiled_simdgroups_metal_k][129];
    threadgroup uint outgoings[sz_levenshtein_tiled_simdgroups_metal_k][129];
    ulong const pair = group.y;
    device uint const *const order = sz_reach_metal_<uint>(engine, batch.common.engine_host, batch.common.order);
    ulong const query_index = order[pair / batch.candidate_count];
    ulong const candidate = candidate_order[batch.candidate_first + pair % batch.candidate_count];
    device uint const *lengths = sz_reach_metal_<uint>(engine, batch.common.engine_host, batch.common.lengths);
    uint const query_length = lengths[query_index];
    sz_strings_tape_metal_t const tape = {candidates, candidates_offsets, batch.common.candidates_layout};
    ulong const text_length = sz_strings_length_metal_(tape, candidate);
    if (!sz_levenshtein_tiled_pair_metal_(query_length, text_length)) return;
    device ulong const *offsets = (device ulong const *)sz_advance_bytes_const_metal_(engine, batch.query_offsets);
    device uchar const *query_text = engine + batch.query_text + offsets[query_index];
    device uchar const *text = sz_strings_start_metal_(tape, candidate);
    bool const query_shorter = query_length <= text_length;
    sz_levenshtein_tiled_arguments_metal_t arguments = {
        uint(min(ulong(query_length), text_length)), uint(max(ulong(query_length), text_length)),
        uint(sz_size_divide_round_up_metal_(min(ulong(query_length), text_length), 128ul)), 0};
    uint const tile_columns = sz_size_divide_round_up_metal_(arguments.longer_length, 128u);
    device uchar *scratch = workspace + pair * batch.scratch_stride;
    device ulong *distance = distances + query_index * batch.common.distances_stride + candidate;
    for (; arguments.diagonal + 1 < arguments.tile_rows + tile_columns; ++arguments.diagonal) {
        uint const first = arguments.diagonal >= tile_columns ? arguments.diagonal - tile_columns + 1 : 0;
        uint const end = min(arguments.tile_rows, arguments.diagonal + 1);
        for (uint tile_row = first + simdgroup; tile_row < end; tile_row += simdgroups)
            sz_levenshtein_tile_metal_(query_shorter ? query_text : text, query_shorter ? text : query_text, arguments,
                                       tile_row, scratch, distance, batch.common.bound, lane, queries[simdgroup],
                                       lefts[simdgroup], outgoings[simdgroup]);
        threadgroup_barrier(mem_flags::mem_device);
    }
}

/** Length keys a round sorts its candidates into, as @c sz_levenshtein_length_keys_simt_k , which
 *  is also every order kernel's threadgroup width. */
constant uint sz_levenshtein_length_keys_metal_k = 256;

/** The key of a candidate of @p length, counted down from the longest, as
 *  @c sz_levenshtein_length_key_simt_ keys it. */
inline uint sz_levenshtein_length_key_metal_(ulong length) {
    ulong ascending = length;
    if (length >= 4) {
        uint const high = uint(length >> 32);
        uint const octave = high ? 63 - clz(high) : 31 - clz(uint(length));
        ascending = octave * 4 + ((length >> (octave - 2)) & 3);
    }
    return sz_levenshtein_length_keys_metal_k - 1 - uint(ascending);
}

/** Zeroes the cursors of every length key ahead of the tally, as the CUDA tier's fill does. */
kernel void sz_levenshtein_length_clear_metal_kernel_(device atomic_uint *cursors [[buffer(2)]],
                                                      uint lane [[thread_index_in_threadgroup]]) {
    atomic_store_explicit(cursors + lane, 0u, memory_order_relaxed);
}

/** Adds the round's candidates per length key into @p counts , tallying in threadgroup memory and
 *  adding once per key and threadgroup, as @c sz_levenshtein_length_counts_simt_ does. */
kernel void sz_levenshtein_length_counts_metal_kernel_(
    device uchar const *candidates [[buffer(0)]], device uchar const *candidates_offsets [[buffer(1)]],
    device atomic_uint *counts [[buffer(2)]], constant sz_levenshtein_arguments_metal_t &arguments [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tally[sz_levenshtein_length_keys_metal_k];
    atomic_store_explicit(tally + lane, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sz_strings_tape_metal_t const tape = {candidates, candidates_offsets, arguments.candidates_layout};
    for (ulong index = ulong(group) * sz_levenshtein_length_keys_metal_k + lane; index < arguments.candidates_count;
         index += ulong(groups) * sz_levenshtein_length_keys_metal_k)
        atomic_fetch_add_explicit(tally + sz_levenshtein_length_key_metal_(sz_strings_length_metal_(tape, index)), 1u,
                                  memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint const tallied = atomic_load_explicit(tally + lane, memory_order_relaxed);
    if (tallied) atomic_fetch_add_explicit(counts + lane, tallied, memory_order_relaxed);
}

/** Turns @p counts into the first position of every key in one threadgroup, as
 *  @c sz_levenshtein_length_offsets_simt_ scans them, a round being kept below 2^31 candidates. */
kernel void sz_levenshtein_length_offsets_metal_kernel_(device uint *counts [[buffer(2)]],
                                                        uint lane [[thread_index_in_threadgroup]],
                                                        uint simdgroup [[simdgroup_index_in_threadgroup]],
                                                        uint simd_lane [[thread_index_in_simdgroup]]) {
    threadgroup uint totals[sz_levenshtein_length_keys_metal_k / 32];
    uint const count = counts[lane];
    uint const before = simd_prefix_exclusive_sum(count);
    if (simd_lane == 31) totals[simdgroup] = before + count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint offset = before;
    for (uint previous = 0; previous != simdgroup; ++previous) offset += totals[previous];
    counts[lane] = offset;
}

/** Writes every candidate's index at the next free position of its key, from the cursors the scan
 *  left heading @p storage : a threadgroup reserves its run of each key with one atomic and ranks
 *  inside it in threadgroup memory, as @c sz_levenshtein_length_scatter_simt_ does. */
kernel void sz_levenshtein_length_scatter_metal_kernel_(
    device uchar const *candidates [[buffer(0)]], device uchar const *candidates_offsets [[buffer(1)]],
    device uchar *storage [[buffer(2)]], constant sz_levenshtein_arguments_metal_t &arguments [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tally[sz_levenshtein_length_keys_metal_k];
    threadgroup uint first[sz_levenshtein_length_keys_metal_k];
    device atomic_uint *const cursors = (device atomic_uint *)storage;
    device ulong *const candidate_order = (device ulong *)storage + sz_levenshtein_length_keys_metal_k;
    sz_strings_tape_metal_t const tape = {candidates, candidates_offsets, arguments.candidates_layout};
    for (ulong base = ulong(group) * sz_levenshtein_length_keys_metal_k; base < arguments.candidates_count;
         base += ulong(groups) * sz_levenshtein_length_keys_metal_k) {
        ulong const index = base + lane;
        uint key = 0, rank = 0;
        atomic_store_explicit(tally + lane, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (index < arguments.candidates_count) {
            key = sz_levenshtein_length_key_metal_(sz_strings_length_metal_(tape, index));
            rank = atomic_fetch_add_explicit(tally + key, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint const tallied = atomic_load_explicit(tally + lane, memory_order_relaxed);
        if (tallied) first[lane] = atomic_fetch_add_explicit(cursors + lane, tallied, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (index < arguments.candidates_count) candidate_order[first[key] + rank] = index;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
