/**
 *  @file include/stringzilla/levenshtein/simt.cuh
 *  @author Ash Vardanian
 *  @date September 6, 2023
 *  @brief CUDA backend for Levenshtein distances: a candidate per thread or per warp at a time,
 *      streaming Myers' bit-parallel recurrence against a batch of queries prepared once into match
 *      masks the whole grid shares.
 *
 *  The step is the serial tier's, reached from the device through @c --expt-relaxed-constexpr, so
 *  the distances are the same integers rather than merely close ones. Myers is add-with-carry and
 *  bitwise operations over @c u64 words, all of which the device runs at its integer rate; there is
 *  nothing here for the DPX three-way maxima to accelerate, since those serve the score-based
 *  recurrences of Needleman-Wunsch and Smith-Waterman rather than this one. That is why this family
 *  has one GPU tier and not a ladder of them.
 *
 *  A candidate's recurrence is a dependency chain, so it stays on one thread and the parallelism
 *  comes from the candidates on @c blockIdx.x and from the queries on @c blockIdx.y. The verticals
 *  live in the thread's own registers or local memory, @c words of them, while the match masks are
 *  read-only and shared: every thread indexes the same @c classes × stride plane by the class of
 *  the byte it is stepping, so the rows stay hot in cache instead of being rebuilt per candidate.
 *
 *  A block owns a tile of candidates rather than one each per thread, and a thread or warp done
 *  with one takes the next one of the tile, so lengths that differ by orders of magnitude cost a
 *  warp about their sum over its lanes rather than thirty-two times the longest. A threaded tile
 *  holds several rounds and a warped one a single round, its grid as wide as the batch; on
 *  Blackwell a warped block done with its tile takes over a block not yet started. Neither keeps
 *  state on the device.
 *
 *  A batch is bucketed by rung key when each vendor's engine init runs, so one launch carries only
 *  queries that share an entry point, and the occupancy walk each of those entry points needs is
 *  paid there rather than once per round. Kernels read the engine's device copy: the byte planes
 *  are built there by a kernel from the queries staged into device memory; the rune planes are
 *  built on the host before the copy, an init being allowed to join where a round is not.
 *
 *  @sa c/stringzilla/levenshtein.h
 */
#ifndef STRINGZILLA_LEVENSHTEIN_SIMT_CUH_
#define STRINGZILLA_LEVENSHTEIN_SIMT_CUH_

#include "stringzilla/types.cuh" // `sz_tile_queue_t`

#include "stringzilla/levenshtein/serial.h" // `sz_size_t`, `sz_levenshtein_query_t`

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

#pragma region Myers Threaded

/** Query words one thread keeps verticals for, on the byte rung and the rune rung alike. */
enum { sz_levenshtein_thread_words_max_simt_k = 16 };

/** Widest block either vendor's launcher considers for a rung: past this a block schedules too
 *  coarsely for what residency returns. */
enum { sz_levenshtein_candidates_per_block_max_simt_k = 256 };

#ifdef __cplusplus
extern "C" {
#endif

/**
 *  @brief One block's tile of candidates, walked with a compile-time @p words, which is what
 *      keeps the verticals in registers.
 *
 *  A word count the compiler cannot see makes @c verticals a dynamically indexed array, and the
 *  only place it can live is local memory - a 256-byte stack frame and four local accesses per
 *  word-step, which caps the kernel far below the device's integer issue rate. Reached from entry
 *  points that each pass a literal, the same body keeps the verticals in registers.
 *
 *  A thread draws candidates from its block's queue one after another, and the walk is one flat
 *  loop of eight steps per turn, which is where a thread past its text draws the next one. Nested
 *  loops would hold every lane at the inner loop's end until the warp's longest candidate is done.
 *
 *  Every octet also tests whether the running score less the bytes left already exceeds @p bound,
 *  which no remaining step can undo, so a candidate past it reports @p bound + 1 that early.
 *
 *  @param[in] order The launch's own slice of the batch's bucketing, one query index per
 *      @c blockIdx.y row.
 *  @param[in] bound The largest distance stored exactly; @c STRINGZILLA_SIZE_MAX keeps all exact.
 *  @param[in] candidate_order The round's candidates longest first, which the queue's draws index,
 *      so a block's last candidates are its shortest; or null for the batch's own order.
 *  @param[in] open The tile queue's opening step, which differs per generation.
 *  @param[in] draw The tile queue's drawing step, which differs per generation.
 */
STRINGZILLA_DEVICE void sz_levenshtein_walk_simt_(
    sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
    sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order, sz_size_t words,
    void (*open)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_size_t),
    int (*draw)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_u32_t *, sz_size_t *)) {
    __shared__ sz_tile_queue_t queue;
    sz_size_t const tile_size = sz_size_divide_round_up(candidates.count, gridDim.x);
    sz_ssize_t const radius = sz_levenshtein_radius_(bound);
    sz_size_t drawn, candidate;
    sz_u32_t row_index, drawn_row;
    open(&queue, tile_size, candidates.count, blockDim.x);
    if (!sz_tile_queue_first_simt_(&queue, tile_size, candidates.count, threadIdx.x, &row_index, &drawn, draw)) return;
    candidate = candidate_order ? candidate_order[drawn] : drawn;

    sz_size_t query_index = order[row_index];
    sz_levenshtein_query_t query = sz_levenshtein_engine_row_(&engine, query_index);
    sz_size_t *row = distances + query_index * distances_stride;
    sz_levenshtein_state_u64x1_serial_t state;
    sz_levenshtein_vertical_u64x1_serial_t verticals[sz_levenshtein_thread_words_max_simt_k];
    sz_levenshtein_init_u64x1_serial(&state, verticals, words, &query);

    // One byte per step is one uncoalesced sector per step, and at a one-word query that load is most of the
    // round. A text's eight bytes span two aligned words, and the second is read only once it holds
    // a byte of the text: an aligned word that holds one lies in a page the device may read all
    // eight bytes of.
    sz_cptr_t text = sz_strings_start_simt_(candidates, candidate);
    sz_size_t left = sz_strings_length_simt_(candidates, candidate);
    sz_size_t *slot_out = row + candidate;
    sz_u32_t shift = (sz_u32_t)((sz_size_t)text & 7) * 8;
    sz_u64_t const *cursor = (sz_u64_t const *)(text - shift / 8);
    sz_u64_t word = left ? cursor[0] : 0;
    for (;;) {
        if (!left || (sz_ssize_t)state.score - (sz_ssize_t)left > radius) {
            *slot_out = sz_levenshtein_bounded_(sz_levenshtein_score_u64x1_serial(&state, candidate), bound);
            if (!draw(&queue, tile_size, candidates.count, &drawn_row, &drawn)) break;
            candidate = candidate_order ? candidate_order[drawn] : drawn;
            if (drawn_row != row_index) {
                row_index = drawn_row, query_index = order[row_index];
                query = sz_levenshtein_engine_row_(&engine, query_index);
                row = distances + query_index * distances_stride;
            }
            text = sz_strings_start_simt_(candidates, candidate);
            left = sz_strings_length_simt_(candidates, candidate);
            slot_out = row + candidate;
            shift = (sz_u32_t)((sz_size_t)text & 7) * 8;
            cursor = (sz_u64_t const *)(text - shift / 8);
            word = left ? cursor[0] : 0;
            sz_levenshtein_init_u64x1_serial(&state, verticals, words, &query);
            continue;
        }
        sz_u64_t const following = left + shift / 8 > 8 ? cursor[1] : 0;
        sz_u64_t const octet = shift ? (word >> shift) | (following << (64 - shift)) : word;
        word = following, ++cursor;
        // A whole octet steps unguarded; only the last one of a text tests its slots.
        if (left >= 8) {
            // Each slot steps the state the last one left, so copies only crowd the registers.
#pragma unroll 1
            for (sz_size_t slot = 0; slot != 8; ++slot)
                sz_levenshtein_step_masks_u64x1_serial_(
                    &state, verticals, words, &query,
                    query.masks + query.byte_to_class[(sz_u8_t)(octet >> (slot * 8))] * query.stride, 1);
            left -= 8;
            continue;
        }
        for (sz_size_t slot = 0; slot != left; ++slot)
            sz_levenshtein_step_masks_u64x1_serial_(
                &state, verticals, words, &query,
                query.masks + query.byte_to_class[(sz_u8_t)(octet >> (slot * 8))] * query.stride, 1);
        left = 0;
    }
}

#pragma endregion Myers Threaded

#pragma region Myers Groups

/** Lanes one candidate is spread across: a thread alone, an aligned quad of a warp, or the warp. */
typedef enum sz_levenshtein_group_lanes_t {

    /** One lane holds every query word, the threaded layout. */
    sz_levenshtein_group_thread_k = 1,

    /** Four aligned lanes split the words, so a warp scores eight candidates at once. */
    sz_levenshtein_group_quad_k = 4,

    /** The whole warp splits the words, for the longest queries. */
    sz_levenshtein_group_warp_k = sz_levenshtein_gpu_warp_lanes_k,
} sz_levenshtein_group_lanes_t;

/** Whether a group step moves the running score, which only a radius test reads. */
typedef enum sz_levenshtein_tracking_simt_t {
    sz_levenshtein_untracked_simt_k = 0,
    sz_levenshtein_tracked_simt_k = 1,
} sz_levenshtein_tracking_simt_t;

/** Steps between a group's radius tests: a test costs a broadcast across the group, and a candidate
 *  past the radius still stops within a few symbols. */
enum { sz_levenshtein_group_test_steps_simt_k = 8 };

sz_static_assert_((sz_size_t)sz_levenshtein_thread_words_max_simt_k >=
                      (sz_size_t)sz_levenshtein_gpu_warp_words_per_lane_max_k,
                  sz_levenshtein_group_verticals_hold_a_warp_lane);

/**
 *  @brief Advances one lane's @p words_per_lane words of a candidate by one symbol, the Myers body
 *      every grouped scorer steps, chaining the horizontal deltas from each word into the next.
 *
 *  @param[in] masks The symbol's class row, from the lane's first word.
 *  @param[in] score_word The lane's word holding the query's last symbol, out of range on every
 *      other lane, so the score moves only on the lane that owns it.
 *  @param[in] tracking Whether to move @p score at all; a literal untracked costs nothing per step.
 *  @param[in,out] positive_carry The positive delta entering the lane's first word, and on return
 *      the one leaving its last.
 *  @param[in,out] negative_carry The negative delta, entering and leaving the same way.
 */
STRINGZILLA_DEVICE void sz_levenshtein_group_step_simt_(sz_u64_t *positive, sz_u64_t *negative, sz_u64_t const *masks,
                                                        sz_size_t words_per_lane, sz_size_t score_word,
                                                        sz_u64_t last_symbol_bit,
                                                        sz_levenshtein_tracking_simt_t tracking,
                                                        sz_u64_t *positive_carry, sz_u64_t *negative_carry,
                                                        sz_size_t *score) {
    sz_u64_t rose = 0, fell = 0;
#pragma unroll sz_levenshtein_thread_words_max_simt_k
    for (sz_size_t word = 0; word != sz_levenshtein_thread_words_max_simt_k; ++word) {
        if (word >= words_per_lane) continue;
        sz_u64_t const equality = masks[word];
        sz_u64_t const vertical_carry = equality | negative[word];
        sz_u64_t const matched = equality | *negative_carry;
        sz_u64_t const diagonal = (((matched & positive[word]) + positive[word]) ^ positive[word]) | matched;
        sz_u64_t horizontal_positive = negative[word] | ~(diagonal | positive[word]);
        sz_u64_t horizontal_negative = positive[word] & diagonal;
        if (tracking == sz_levenshtein_tracked_simt_k && word == score_word)
            rose = horizontal_positive, fell = horizontal_negative;
        sz_u64_t const next_positive_carry = horizontal_positive >> 63;
        sz_u64_t const next_negative_carry = horizontal_negative >> 63;
        horizontal_positive = (horizontal_positive << 1) | *positive_carry;
        horizontal_negative = (horizontal_negative << 1) | *negative_carry;
        *positive_carry = next_positive_carry, *negative_carry = next_negative_carry;
        positive[word] = horizontal_negative | ~(vertical_carry | horizontal_positive);
        negative[word] = horizontal_positive & vertical_carry;
    }
    if (tracking == sz_levenshtein_untracked_simt_k) return;
    *score += (rose & last_symbol_bit) != 0;
    *score -= (fell & last_symbol_bit) != 0;
}

/**
 *  @brief The distance once a group's walk ends, which every lane of the group then holds.
 *
 *  Under a radius it is the score lane's running score. Without one no lane tracks a score: the
 *  verticals are the query column's deltas and the row above the query costs one edit per candidate
 *  symbol, so their sum over the query's bits plus the candidate's @p symbols is the distance. A
 *  dead word contributes nothing, and the last word drops the bits past the last symbol.
 *
 *  @param[in] symbols The candidate's symbols as lane zero counted them.
 *  @param[in] u32_lanes_sum The tier's sum over a whole warp, which a warp-wide group takes in
 *      place of the scan, or null.
 */
STRINGZILLA_DEVICE sz_ssize_t sz_levenshtein_group_distance_simt_(
    sz_u64_t const *positive, sz_u64_t const *negative, sz_size_t words_per_lane, sz_size_t words,
    sz_u64_t last_symbol_bit, sz_size_t symbols, sz_size_t score, sz_ssize_t radius, sz_levenshtein_group_lanes_t lanes,
    unsigned lane, sz_u32_t (*shuffle_up)(sz_u32_t, unsigned, unsigned),
    sz_u32_t (*shuffle_index)(sz_u32_t, unsigned, unsigned), sz_u32_t (*u32_lanes_sum)(sz_u32_t)) {
    sz_size_t const first_word = (sz_size_t)lane * words_per_lane;
    sz_size_t const score_lane = (words - 1) / words_per_lane;
    if (radius != STRINGZILLA_SSIZE_MAX) {
        if (lanes == sz_levenshtein_group_thread_k) return (sz_ssize_t)score;
        sz_u32_t const low = shuffle_index((sz_u32_t)score, (unsigned)score_lane, (unsigned)lanes);
        sz_u32_t const high = shuffle_index((sz_u32_t)(score >> 32), (unsigned)score_lane, (unsigned)lanes);
        return (sz_ssize_t)(((sz_size_t)high << 32) | low);
    }
    sz_u64_t const last_word_live = last_symbol_bit | (last_symbol_bit - 1);
    int deltas = 0;
#pragma unroll sz_levenshtein_thread_words_max_simt_k
    for (sz_size_t word = 0; word != sz_levenshtein_thread_words_max_simt_k; ++word) {
        if (word >= words_per_lane) continue;
        sz_size_t const index = first_word + word;
        sz_u64_t const live = index + 1 < words ? ~(sz_u64_t)0 : index + 1 == words ? last_word_live : 0;
        deltas += sz_u64_popcount_simt_(positive[word] & live) - sz_u64_popcount_simt_(negative[word] & live);
    }
    if (lanes == sz_levenshtein_group_thread_k) return (sz_ssize_t)symbols + deltas;
    // Two's complement makes the unsigned sum of the deltas their signed sum, bit for bit.
    if (u32_lanes_sum && lanes == sz_levenshtein_group_warp_k) deltas = (int)u32_lanes_sum((sz_u32_t)deltas);
    else {
        // An inclusive scan up the group leaves the sum on its last lane.
        for (unsigned offset = 1; offset < (unsigned)lanes; offset <<= 1) {
            int const below = (int)shuffle_up((sz_u32_t)deltas, offset, (unsigned)lanes);
            if (lane >= offset) deltas += below;
        }
        deltas = (int)shuffle_index((sz_u32_t)deltas, (unsigned)lanes - 1, (unsigned)lanes);
    }
    sz_size_t const lane_zero_symbols = (sz_size_t)shuffle_index((sz_u32_t)symbols, 0, (unsigned)lanes) |
                                        ((sz_size_t)shuffle_index((sz_u32_t)(symbols >> 32), 0, (unsigned)lanes) << 32);
    return (sz_ssize_t)lane_zero_symbols + deltas;
}

/**
 *  @brief The edit distance from one byte candidate to a prepared byte @p query, scored by a group
 *      of @p lanes lanes, exact within @p radius and the running score past it.
 *
 *  A lane owns @p words_per_lane consecutive query words and advances the candidate one byte behind
 *  the lane below it, so the carry out of the lane below's top word was finalized one step earlier
 *  and arrives through a single shuffle up. Unskewed, that same carry is a group-wide prefix, and
 *  the lookahead resolving it costs a dozen shuffles per byte against roughly twenty useful word
 *  operations. The skew costs a lane of fill and a lane of drain, so a group runs
 *  @c length+score_lane steps, where the score lane is the one owning the query's last word. A
 *  group's lanes read consecutive bytes each step, while a lone thread reads by aligned words, so
 *  a load serves eight steps and never leaves the page the text lies in.
 *
 *  Under a radius the score lane tracks a running score, and every
 *  @c sz_levenshtein_group_test_steps_simt_k steps tests whether it less the bytes left exceeds
 *  @p radius, which no remaining step can undo, and the group stops there. @c STRINGZILLA_SSIZE_MAX
 *  tracks and tests nothing, which a literal folds out of the step.
 *
 *  @param[in] query_pointer A non-empty query, its masks readable by every lane of the group.
 *  @param[in] words_per_lane For a lone thread, exactly the query's words; for a group, at least
 *      @c ceil(words/lanes) and at most @c sz_levenshtein_thread_words_max_simt_k. A literal, which
 *      folds the guards on the verticals' capacity.
 *  @param[in] lanes The group's width, a literal; a group is aligned within its warp, and all of
 *      its lanes call together with the same candidate.
 *  @param[in] lane This lane's index within its group.
 *  @param[in] shuffle_up The vendor's shuffle up across an aligned group of that width.
 *  @param[in] shuffle_index The vendor's indexed shuffle across that group.
 *  @param[in] u32_lanes_sum The tier's sum over a whole warp, or null to scan through the shuffles.
 *  @return The same on every lane of the group.
 */
STRINGZILLA_DEVICE sz_ssize_t sz_levenshtein_group_score_simt_(
    sz_levenshtein_query_t const *query_pointer, sz_cptr_t text, sz_size_t length, sz_size_t words_per_lane,
    sz_levenshtein_group_lanes_t lanes, sz_ssize_t radius, unsigned lane,
    sz_u32_t (*shuffle_up)(sz_u32_t, unsigned, unsigned), sz_u32_t (*shuffle_index)(sz_u32_t, unsigned, unsigned),
    sz_u32_t (*u32_lanes_sum)(sz_u32_t)) {
    sz_levenshtein_query_t const query = *query_pointer;
    sz_size_t const words = sz_levenshtein_query_words(query.length);
    sz_size_t const first_word = (sz_size_t)lane * words_per_lane;
    sz_size_t const score_lane = (words - 1) / words_per_lane;
    sz_levenshtein_tracking_simt_t const tracking = radius != STRINGZILLA_SSIZE_MAX ? sz_levenshtein_tracked_simt_k
                                                                                    : sz_levenshtein_untracked_simt_k;
    // A lone thread's word count is exact, so its score word is a literal too.
    sz_size_t const score_word = lanes == sz_levenshtein_group_thread_k ? words_per_lane - 1 : words - 1 - first_word;
    sz_u64_t const last_symbol_bit = sz_levenshtein_last_symbol_bit_(query.length);
    sz_u64_t const *const lane_masks = query.masks + first_word;

    sz_u64_t positive[sz_levenshtein_thread_words_max_simt_k];
    sz_u64_t negative[sz_levenshtein_thread_words_max_simt_k];
#pragma unroll sz_levenshtein_thread_words_max_simt_k
    for (sz_size_t word = 0; word != sz_levenshtein_thread_words_max_simt_k; ++word)
        if (word < words_per_lane) positive[word] = ~(sz_u64_t)0, negative[word] = 0;

    // What a lane hands the lane above: Myers' horizontal positive in bit zero, horizontal negative in bit one.
    // The addition's sixty-fifth bit needs no room of its own, being the horizontal negative wherever the
    // vertical positive's top bit is set and zero wherever it is not.
    unsigned carry = 0;
    sz_size_t score = query.length;
    sz_size_t const address = (sz_size_t)text;
    sz_u64_t octet = 0;
    sz_size_t const steps = length + score_lane;
    for (sz_size_t step = 0; step != steps; ++step) {
        unsigned received = 0;
        if (lanes != sz_levenshtein_group_thread_k) received = shuffle_up(carry, 1, (unsigned)lanes);
        if (radius != STRINGZILLA_SSIZE_MAX && step % sz_levenshtein_group_test_steps_simt_k == 0) {
            sz_size_t const stepped = step > score_lane ? step - score_lane : 0;
            unsigned stop = (sz_ssize_t)score - (sz_ssize_t)(length - stepped) > radius;
            if (lanes != sz_levenshtein_group_thread_k)
                stop = shuffle_index(stop, (unsigned)score_lane, (unsigned)lanes);
            if (stop) break;
        }
        sz_ssize_t const position = (sz_ssize_t)step - (sz_ssize_t)lane;
        if (lane > score_lane || position < 0 || position >= (sz_ssize_t)length) continue;

        sz_u8_t byte;
        if (lanes == sz_levenshtein_group_thread_k) {
            sz_size_t const byte_address = address + (sz_size_t)position;
            if (position == 0 || (byte_address & 7) == 0) octet = *(sz_u64_t const *)(byte_address & ~(sz_size_t)7);
            byte = (sz_u8_t)(octet >> ((byte_address & 7) * 8));
        }
        else byte = (sz_u8_t)text[position];
        sz_u64_t const *const masks = lane_masks + (sz_size_t)query.byte_to_class[byte] * query.stride;
        // The row above the query's first word is one edit higher than the cell left of it, which
        // is lane zero's carry at every byte rather than anything a shuffle brings.
        sz_u64_t positive_carry = lane == 0 ? 1 : (sz_u64_t)(received & 1u);
        sz_u64_t negative_carry = lane == 0 ? 0 : (sz_u64_t)((received >> 1) & 1u);
        sz_levenshtein_group_step_simt_(positive, negative, masks, words_per_lane, score_word, last_symbol_bit,
                                        tracking, &positive_carry, &negative_carry, &score);
        carry = (unsigned)positive_carry | ((unsigned)negative_carry << 1);
    }
    return sz_levenshtein_group_distance_simt_(positive, negative, words_per_lane, words, last_symbol_bit, length,
                                               score, radius, lanes, lane, shuffle_up, shuffle_index, u32_lanes_sum);
}

/**
 *  @brief The edit distance in runes from one UTF-8 candidate to a prepared UTF-8 @p query, the
 *      byte scorer with the rune's class riding the chain the carry already rides.
 *
 *  Runes are variable-width, so no lane can address the rune at @c step-lane without decoding
 *  everything below it, and nothing here wants the rune, only its class. Lane zero decodes one rune
 *  per step and hands its class up through a second shuffle up, so the class walks one lane per
 *  step, which is the lag the skew already imposes; every rune is decoded once per candidate. The
 *  chain carries the class plus one, leaving zero to mark a step past the candidate's end, and the
 *  group stops on the first such step to reach the score lane, which a broadcast tells the rest.
 *
 *  The radius test bounds the runes left by the bytes lane zero has not decoded plus the runes it
 *  decoded ahead of the score lane, since no rune is shorter than a byte.
 *
 *  @p words_per_lane , @p lanes , @p lane , @p radius , both shuffles and the warp's sum are as
 *  the byte scorer's.
 *
 *  @return The same on every lane of the group.
 */
STRINGZILLA_DEVICE sz_ssize_t sz_levenshtein_group_score_utf8_simt_(
    sz_levenshtein_query_t const *query_pointer, sz_cptr_t text, sz_size_t length, sz_size_t words_per_lane,
    sz_levenshtein_group_lanes_t lanes, sz_ssize_t radius, unsigned lane,
    sz_u32_t (*shuffle_up)(sz_u32_t, unsigned, unsigned), sz_u32_t (*shuffle_index)(sz_u32_t, unsigned, unsigned),
    sz_u32_t (*u32_lanes_sum)(sz_u32_t)) {
    sz_levenshtein_query_t const query = *query_pointer;
    sz_size_t const words = sz_levenshtein_query_words(query.length);
    sz_size_t const first_word = (sz_size_t)lane * words_per_lane;
    sz_size_t const score_lane = (words - 1) / words_per_lane;
    sz_levenshtein_tracking_simt_t const tracking = radius != STRINGZILLA_SSIZE_MAX ? sz_levenshtein_tracked_simt_k
                                                                                    : sz_levenshtein_untracked_simt_k;
    sz_size_t const score_word = lanes == sz_levenshtein_group_thread_k ? words_per_lane - 1 : words - 1 - first_word;
    sz_u64_t const last_symbol_bit = sz_levenshtein_last_symbol_bit_(query.length);
    sz_u64_t const *const lane_masks = query.masks + first_word;

    sz_u64_t positive[sz_levenshtein_thread_words_max_simt_k];
    sz_u64_t negative[sz_levenshtein_thread_words_max_simt_k];
#pragma unroll sz_levenshtein_thread_words_max_simt_k
    for (sz_size_t word = 0; word != sz_levenshtein_thread_words_max_simt_k; ++word)
        if (word < words_per_lane) positive[word] = ~(sz_u64_t)0, negative[word] = 0;

    // Two values walk one lane per step: the carry the byte scorer packs, and the class of the rune
    // being stepped. Only lane zero's cursor and rune count are read, it being the decoding lane.
    unsigned carry = 0;
    sz_u32_t held = 0;
    sz_size_t cursor = 0, runes = 0, score = query.length;
    for (sz_size_t step = 0;; ++step) {
        sz_u32_t decoded = 0;
        if (lane == 0 && cursor < length)
            decoded = sz_levenshtein_utf8_class(&query, sz_levenshtein_next_rune_(text, length, &cursor)) + 1, ++runes;
        unsigned received = 0;
        sz_u32_t inherited = 0;
        if (lanes != sz_levenshtein_group_thread_k)
            inherited = shuffle_up(held, 1, (unsigned)lanes), received = shuffle_up(carry, 1, (unsigned)lanes);
        held = lane == 0 ? decoded : inherited;

        unsigned stop = step >= score_lane && held == 0;
        if (radius != STRINGZILLA_SSIZE_MAX && step % sz_levenshtein_group_test_steps_simt_k == 0) {
            sz_size_t bytes_left = length - cursor;
            if (lanes != sz_levenshtein_group_thread_k)
                bytes_left = (sz_size_t)shuffle_index((sz_u32_t)bytes_left, 0, (unsigned)lanes) |
                             ((sz_size_t)shuffle_index((sz_u32_t)(bytes_left >> 32), 0, (unsigned)lanes) << 32);
            stop |= (sz_ssize_t)score - (sz_ssize_t)(bytes_left + score_lane + 1) > radius;
        }
        if (lanes != sz_levenshtein_group_thread_k) stop = shuffle_index(stop, (unsigned)score_lane, (unsigned)lanes);
        if (stop) break;
        if (lane > score_lane || held == 0) continue;

        sz_u64_t const *const masks = lane_masks + (sz_size_t)(held - 1) * query.stride;
        // The row above the query's first word is one edit higher than the cell left of it, which
        // is lane zero's carry at every rune rather than anything a shuffle brings.
        sz_u64_t positive_carry = lane == 0 ? 1 : (sz_u64_t)(received & 1u);
        sz_u64_t negative_carry = lane == 0 ? 0 : (sz_u64_t)((received >> 1) & 1u);
        sz_levenshtein_group_step_simt_(positive, negative, masks, words_per_lane, score_word, last_symbol_bit,
                                        tracking, &positive_carry, &negative_carry, &score);
        carry = (unsigned)positive_carry | ((unsigned)negative_carry << 1);
    }
    return sz_levenshtein_group_distance_simt_(positive, negative, words_per_lane, words, last_symbol_bit, runes, score,
                                               radius, lanes, lane, shuffle_up, shuffle_index, u32_lanes_sum);
}

#pragma endregion Myers Groups

#pragma region Myers Warped

/** Lane zero's draw from the block's queue, which every lane of the warp then holds. */
STRINGZILLA_DEVICE int sz_levenshtein_warp_draw_simt_(
    sz_tile_queue_t *queue, sz_size_t tile_size, sz_size_t count, sz_u32_t *row_index, sz_size_t *candidate,
    sz_u32_t (*broadcast)(sz_u32_t), int (*draw)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_u32_t *, sz_size_t *)) {
    int drawn = 0;
    sz_u32_t drawn_row = 0;
    sz_size_t drawn_candidate = 0;
    if (threadIdx.x % sz_levenshtein_group_warp_k == 0)
        drawn = draw(queue, tile_size, count, &drawn_row, &drawn_candidate);
    *row_index = broadcast(drawn_row);
    *candidate = (sz_size_t)broadcast((sz_u32_t)drawn_candidate) |
                 ((sz_size_t)broadcast((sz_u32_t)(drawn_candidate >> 32)) << 32);
    return (int)broadcast((sz_u32_t)drawn);
}

/** Opens the block's queue, a warp to a seat, and takes each warp's first candidate. */
STRINGZILLA_DEVICE int sz_levenshtein_warp_first_simt_(
    sz_tile_queue_t *queue, sz_size_t tile_size, sz_size_t count, sz_u32_t *row_index, sz_size_t *candidate,
    sz_u32_t (*broadcast)(sz_u32_t), void (*open)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_size_t),
    int (*draw)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_u32_t *, sz_size_t *)) {
    int drawn = 0;
    sz_u32_t drawn_row = 0;
    sz_size_t drawn_candidate = 0;
    open(queue, tile_size, count, blockDim.x / sz_levenshtein_group_warp_k);
    if (threadIdx.x % sz_levenshtein_group_warp_k == 0)
        drawn = sz_tile_queue_first_simt_(queue, tile_size, count, threadIdx.x / sz_levenshtein_group_warp_k,
                                          &drawn_row, &drawn_candidate, draw);
    *row_index = broadcast(drawn_row);
    *candidate = (sz_size_t)broadcast((sz_u32_t)drawn_candidate) |
                 ((sz_size_t)broadcast((sz_u32_t)(drawn_candidate >> 32)) << 32);
    return (int)broadcast((sz_u32_t)drawn);
}

/**
 *  @brief One block's tile of candidates, a warp to each, a warp done with one taking the next.
 *
 *  Each vendor's kernels pass @p words_per_lane as a literal, one entry point per count, so the
 *  guards on the verticals' capacity fold: a count the compiler cannot see tests every word up to
 *  @c sz_levenshtein_thread_words_max_simt_k. @c K rounds up by one word rather than to the next
 *  power of two, since the remainder costs only idle lanes - linear leaves worst-case lane
 *  utilization at seven eighths where doubling drops it to just over half above each boundary.
 *
 *  @param[in] bound The largest distance stored exactly and the group's radius, at which a
 *      candidate past it stops.
 *  @param[in] shuffle_up The vendor's shuffle up across an aligned group of lanes.
 *  @param[in] shuffle_index The vendor's indexed shuffle across that group.
 *  @param[in] u32_lanes_sum The tier's sum over the warp, or null to scan through the shuffles.
 *  @param[in] broadcast The vendor's step from lane zero across the warp.
 *  @param[in] open The tile queue's opening step, which differs per generation.
 *  @param[in] draw The tile queue's drawing step, which differs per generation.
 */
STRINGZILLA_DEVICE void sz_levenshtein_walk_warp_simt_(
    sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
    sz_size_t distances_stride, sz_size_t bound, sz_size_t words_per_lane,
    sz_u32_t (*shuffle_up)(sz_u32_t, unsigned, unsigned), sz_u32_t (*shuffle_index)(sz_u32_t, unsigned, unsigned),
    sz_u32_t (*u32_lanes_sum)(sz_u32_t), sz_u32_t (*broadcast)(sz_u32_t),
    void (*open)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_size_t),
    int (*draw)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_u32_t *, sz_size_t *)) {
    __shared__ sz_tile_queue_t queue;
    sz_size_t const tile_size = sz_size_divide_round_up(candidates.count, gridDim.x);
    sz_ssize_t const radius = sz_levenshtein_radius_(bound);
    sz_size_t candidate;
    sz_u32_t row_index;
    int drawn = sz_levenshtein_warp_first_simt_(&queue, tile_size, candidates.count, &row_index, &candidate, broadcast,
                                                open, draw);
    // Warp uniform, so the shuffles inside still see a whole warp.
    for (; drawn; drawn = sz_levenshtein_warp_draw_simt_(&queue, tile_size, candidates.count, &row_index, &candidate,
                                                         broadcast, draw)) {
        sz_size_t const query_index = order[row_index];
        sz_levenshtein_query_t const query = sz_levenshtein_engine_row_(&engine, query_index);
        sz_ssize_t const distance = sz_levenshtein_group_score_simt_(
            &query, sz_strings_start_simt_(candidates, candidate), sz_strings_length_simt_(candidates, candidate),
            words_per_lane, sz_levenshtein_group_warp_k, radius, threadIdx.x % sz_levenshtein_group_warp_k, shuffle_up,
            shuffle_index, u32_lanes_sum);
        if (threadIdx.x % sz_levenshtein_group_warp_k == 0)
            distances[query_index * distances_stride + candidate] = sz_levenshtein_bounded_((sz_size_t)distance, bound);
    }
}

#pragma endregion Myers Warped

#pragma region Myers Byte Lanes

/** Candidates one thread advances together at its widest: four byte lanes to a thirty-two-bit
 *  register. A sixty-four-bit register holds eight, and it costs two instructions per operation to
 *  do it, so the wider packing buys no arithmetic and spends the thread-level parallelism that
 *  hides this rung's loads. */
enum { sz_levenshtein_lanes_per_thread_max_simt_k = 4 };

/** Text bytes one refill hands a lane, which is the aligned word its cursor sits in. */
enum { sz_levenshtein_bytes_per_refill_simt_k = 8 };

/**
 *  @brief Advances every lane one symbol through its own Myers word, all of them packed
 *      in one register.
 *
 *  The device has no per-lane add, so the one carry that would cross a lane boundary is blocked the
 *  standard way: the low bits of every lane sum on their own, where a carry cannot leave the lane,
 *  and each lane's top bit is folded back in by exclusive or.
 */
STRINGZILLA_DEVICE void sz_levenshtein_lanes_step_simt_(sz_u32_t *positive, sz_u32_t *negative, sz_u32_t equality,
                                                        sz_u32_t lane_low_bits, sz_u32_t lane_high_bits) {
    sz_u32_t const vertical_positive = *positive, vertical_negative = *negative;
    sz_u32_t const vertical_carry = equality | vertical_negative;
    sz_u32_t const low_sum = (equality & vertical_positive & ~lane_high_bits) + (vertical_positive & ~lane_high_bits);
    sz_u32_t const high_carry = vertical_positive & ~equality & lane_high_bits;
    sz_u32_t const diagonal = (low_sum ^ high_carry ^ vertical_positive) | equality;
    sz_u32_t const horizontal_positive = vertical_negative | ~(diagonal | vertical_positive);
    sz_u32_t const horizontal_negative = vertical_positive & diagonal;
    // Doubling inside a lane is the word's own shift, and the row above the query enters as a one at every
    // lane's lowest bit, which is exactly where the shift's cross-lane bit would otherwise land.
    sz_u32_t const shifted_positive = (horizontal_positive << 1) | lane_low_bits;
    sz_u32_t const shifted_negative = (horizontal_negative << 1) & ~lane_low_bits;
    *positive = shifted_negative | ~(vertical_carry | shifted_positive);
    *negative = shifted_positive & vertical_carry;
}

/** The class bits of every lane's byte in @p slot, each shifted to its lane's place. */
STRINGZILLA_DEVICE sz_u32_t sz_levenshtein_lanes_equality_simt_(sz_u64_t const *octets, sz_u32_t const *byte_to_mask,
                                                                sz_size_t slot, sz_size_t lanes, sz_size_t lane_bits) {
    sz_u32_t equality = 0;
#pragma unroll sz_levenshtein_lanes_per_thread_max_simt_k
    for (sz_size_t lane = 0; lane != sz_levenshtein_lanes_per_thread_max_simt_k; ++lane) {
        if (lane >= lanes) continue;
        sz_u32_t const byte = (sz_u32_t)(octets[lane] >> (slot * 8)) & 0xFF;
        equality |= byte_to_mask[byte] << (lane * lane_bits);
    }
    return equality;
}

/** One lane's distance, read off the verticals at the position that lane's text ends: the row
 *  above the query costs one edit per candidate symbol and the query column's own deltas
 *  carry the rest. */
STRINGZILLA_DEVICE sz_size_t sz_levenshtein_lane_distance_simt_(sz_u32_t positive, sz_u32_t negative,
                                                                sz_size_t lane_shift, sz_u32_t live, sz_size_t length) {
    sz_u32_t const lane_positive = (positive >> lane_shift) & live;
    sz_u32_t const lane_negative = (negative >> lane_shift) & live;
    return (sz_size_t)((sz_ssize_t)length + sz_u32_popcount_simt_(lane_positive) -
                       sz_u32_popcount_simt_(lane_negative));
}

/**
 *  @brief Walks as many candidates as one register holds lanes, a whole Myers word to each lane.
 *
 *  A query of at most @p lane_bits symbols needs only that many bits of a Myers word, so four
 *  candidates ride where the threaded rung advances one and the recurrence's fifteen operations
 *  serve all of them. The lanes share nothing but the arithmetic: each keeps its own cursor and
 *  takes its own text eight bytes at a time from the aligned word the cursor sits in, so the loads
 *  stay as scattered as the threaded rung's.
 *
 *  A lane's distance is read off the verticals at the position its text ends, the way the warped
 *  rung reads its own, so no lane carries a running score and a lane past its text keeps stepping
 *  whatever it holds.
 *
 *  @param[in] bound The largest distance stored exactly.
 *  @param[in] lane_bits Bits one lane spans: 8 or 16, and a literal, which is what folds
 *      the lane masks.
 *  @param[in] lanes Lanes the register carries - a literal too, which is what folds the guards on
 *      the lane arrays' capacity.
 */
STRINGZILLA_DEVICE void sz_levenshtein_walk_lanes_simt_(sz_levenshtein_engine_t engine, sz_u32_t const *order,
                                                        sz_strings_view_t candidates, sz_size_t *distances,
                                                        sz_size_t distances_stride, sz_size_t bound,
                                                        sz_size_t lane_bits, sz_size_t lanes) {
    sz_size_t const query_index = order[blockIdx.y];
    sz_levenshtein_query_t const query = sz_levenshtein_engine_row_(&engine, query_index);
    sz_size_t *const row = distances + query_index * distances_stride;
    sz_size_t const tile_size = sz_size_divide_round_up(candidates.count, gridDim.x);
    sz_size_t const tile_first = (sz_size_t)blockIdx.x * tile_size;
    sz_size_t const tile_end = sz_min_of_two(tile_first + tile_size, candidates.count);

    // At these query lengths a class's whole mask fits one lane, so the class map and the mask rows
    // collapse into one table the block builds once and every lane of every thread in it reads,
    // which takes a dependent load off every step.
    __shared__ sz_u32_t byte_to_mask[sz_levenshtein_byte_classes_k];
    __shared__ sz_u32_t taken;
    for (sz_size_t entry = threadIdx.x; entry < sz_levenshtein_byte_classes_k; entry += blockDim.x)
        byte_to_mask[entry] = (sz_u32_t)query.masks[(sz_size_t)query.byte_to_class[entry] * query.stride];
    if (threadIdx.x == 0) taken = 0;
    __syncthreads();

    // A lane done with its text takes the next candidate of the block's tile at the following
    // refill, its bits reset to a fresh column, so a thread's lanes stay busy however their lengths
    // differ. A lane's cursor is the aligned word its next eight bytes start in, and its count is
    // the bytes it has left.
    sz_u64_t const *cursors[sz_levenshtein_lanes_per_thread_max_simt_k];
    sz_size_t lefts[sz_levenshtein_lanes_per_thread_max_simt_k];
    sz_u64_t words[sz_levenshtein_lanes_per_thread_max_simt_k], octets[sz_levenshtein_lanes_per_thread_max_simt_k];
    sz_u32_t shifts[sz_levenshtein_lanes_per_thread_max_simt_k], held[sz_levenshtein_lanes_per_thread_max_simt_k];
    sz_u32_t const lane_mask = lane_bits == 8 ? 0xFFu : 0xFFFFu;
    sz_u32_t const live = ((sz_u32_t)1 << query.length) - 1;
    sz_u32_t const lane_low_bits = lane_bits == 8 ? 0x01010101u : 0x00010001u;
    sz_u32_t const lane_high_bits = lane_bits == 8 ? 0x80808080u : 0x80008000u;
    sz_u32_t positive = ~(sz_u32_t)0, negative = 0, unread = 0, refill = ((sz_u32_t)1 << lanes) - 1;
#pragma unroll sz_levenshtein_lanes_per_thread_max_simt_k
    for (sz_size_t lane = 0; lane != sz_levenshtein_lanes_per_thread_max_simt_k; ++lane)
        if (lane < lanes) lefts[lane] = 0, shifts[lane] = 0, words[lane] = 0, octets[lane] = 0;

    for (;;) {
        if (refill) {
#pragma unroll sz_levenshtein_lanes_per_thread_max_simt_k
            for (sz_size_t lane = 0; lane != sz_levenshtein_lanes_per_thread_max_simt_k; ++lane) {
                if (lane >= lanes || (refill & ((sz_u32_t)1 << lane)) == 0) continue;
                // An empty candidate's distance is the query's length, and it takes no lane at all.
                for (;;) {
                    sz_size_t const candidate = tile_first + atomicAdd(&taken, 1u);
                    if (candidate >= tile_end) break;
                    sz_size_t const length = sz_strings_length_simt_(candidates, candidate);
                    if (!length) {
                        row[candidate] = sz_levenshtein_bounded_(query.length, bound);
                        continue;
                    }
                    sz_cptr_t const text = sz_strings_start_simt_(candidates, candidate);
                    sz_size_t const head = (sz_size_t)text & 7;
                    cursors[lane] = (sz_u64_t const *)(text - head), shifts[lane] = (sz_u32_t)(head * 8);
                    words[lane] = cursors[lane][0], lefts[lane] = length;
                    held[lane] = (sz_u32_t)(candidate - tile_first), unread |= (sz_u32_t)1 << lane;
                    positive |= lane_mask << (lane * lane_bits), negative &= ~(lane_mask << (lane * lane_bits));
                    break;
                }
            }
            refill = 0;
            if (!unread) break;
        }

        // A lane's next eight bytes span two aligned words, and the second is read only once it holds a byte
        // of the text: an aligned word that holds one lies in a page the device may read all eight bytes of.
        // A lane holding no text steps whatever its last octet was, which no distance reads.
        sz_u32_t ending = 0;
#pragma unroll sz_levenshtein_lanes_per_thread_max_simt_k
        for (sz_size_t lane = 0; lane != sz_levenshtein_lanes_per_thread_max_simt_k; ++lane) {
            if ((unread & ((sz_u32_t)1 << lane)) == 0) continue;
            sz_u64_t const following = lefts[lane] + shifts[lane] / 8 > sz_levenshtein_bytes_per_refill_simt_k
                                           ? cursors[lane][1]
                                           : 0;
            octets[lane] = shifts[lane] ? (words[lane] >> shifts[lane]) | (following << (64 - shifts[lane]))
                                        : words[lane];
            words[lane] = following, ++cursors[lane];
            if (lefts[lane] <= sz_levenshtein_bytes_per_refill_simt_k) ending |= (sz_u32_t)1 << (lefts[lane] - 1);
        }
#pragma unroll sz_levenshtein_bytes_per_refill_simt_k
        for (sz_size_t slot = 0; slot != sz_levenshtein_bytes_per_refill_simt_k; ++slot) {
            sz_u32_t const equality = sz_levenshtein_lanes_equality_simt_(octets, byte_to_mask, slot, lanes, lane_bits);
            sz_levenshtein_lanes_step_simt_(&positive, &negative, equality, lane_low_bits, lane_high_bits);
            if ((ending & ((sz_u32_t)1 << slot)) == 0) continue;
#pragma unroll sz_levenshtein_lanes_per_thread_max_simt_k
            for (sz_size_t lane = 0; lane != sz_levenshtein_lanes_per_thread_max_simt_k; ++lane) {
                if ((unread & ((sz_u32_t)1 << lane)) == 0 || lefts[lane] != slot + 1) continue;
                sz_size_t const candidate = tile_first + held[lane];
                row[candidate] = sz_levenshtein_bounded_(
                    sz_levenshtein_lane_distance_simt_(positive, negative, lane * lane_bits, live,
                                                       sz_strings_length_simt_(candidates, candidate)),
                    bound);
                unread &= ~((sz_u32_t)1 << lane), refill |= (sz_u32_t)1 << lane;
            }
        }
#pragma unroll sz_levenshtein_lanes_per_thread_max_simt_k
        for (sz_size_t lane = 0; lane != sz_levenshtein_lanes_per_thread_max_simt_k; ++lane)
            if (lane < lanes) lefts[lane] -= sz_min_of_two(lefts[lane], (sz_size_t)8);
    }
}

#pragma endregion Myers Byte Lanes

#pragma region Myers UTF 8

/**
 *  @brief One block's tile of candidates, walked over runes with a compile-time @p words, the
 *      byte walk with a rune cursor.
 *
 *  The byte walk's octet load has no counterpart here: a rune spans one to four bytes, so its width
 *  is known only once the lead byte is read, and the loop takes one rune per step. The class comes
 *  from the query's page table - two dependent loads, and no scratch of its own per candidate
 *  - rather than a byte map.
 *
 *  A thread past its text draws the next candidate inside one flat loop, as the byte walk does,
 *  and so does one whose score less the bytes left exceeds @p bound, since no rune is shorter
 *  than a byte.
 *
 *  @p bound and @p candidate_order are as in the byte walk.
 *
 *  @param[in] open The tile queue's opening step, which differs per generation.
 *  @param[in] draw The tile queue's drawing step, which differs per generation.
 */
STRINGZILLA_DEVICE void sz_levenshtein_walk_utf8_simt_(
    sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
    sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order, sz_size_t words,
    void (*open)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_size_t),
    int (*draw)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_u32_t *, sz_size_t *)) {
    __shared__ sz_tile_queue_t queue;
    sz_size_t const tile_size = sz_size_divide_round_up(candidates.count, gridDim.x);
    sz_ssize_t const radius = sz_levenshtein_radius_(bound);
    sz_size_t drawn, candidate;
    sz_u32_t row_index, drawn_row;
    open(&queue, tile_size, candidates.count, blockDim.x);
    if (!sz_tile_queue_first_simt_(&queue, tile_size, candidates.count, threadIdx.x, &row_index, &drawn, draw)) return;
    candidate = candidate_order ? candidate_order[drawn] : drawn;

    sz_size_t query_index = order[row_index];
    sz_levenshtein_query_t query = sz_levenshtein_engine_row_(&engine, query_index);
    sz_size_t *row = distances + query_index * distances_stride;
    sz_levenshtein_state_u64x1_serial_t state;
    sz_levenshtein_vertical_u64x1_serial_t verticals[sz_levenshtein_thread_words_max_simt_k];
    sz_levenshtein_init_u64x1_serial(&state, verticals, words, &query);
    sz_cptr_t text = sz_strings_start_simt_(candidates, candidate);
    sz_size_t length = sz_strings_length_simt_(candidates, candidate);
    sz_size_t position = 0;
    for (;;) {
        if (position < length && (sz_ssize_t)state.score - (sz_ssize_t)(length - position) <= radius) {
            sz_rune_t const rune = sz_levenshtein_next_rune_(text, length, &position);
            sz_levenshtein_step_masks_u64x1_serial_(
                &state, verticals, words, &query, query.masks + sz_levenshtein_utf8_class(&query, rune) * query.stride,
                1);
            continue;
        }
        row[candidate] = sz_levenshtein_bounded_(sz_levenshtein_score_u64x1_serial(&state, candidate), bound);
        if (!draw(&queue, tile_size, candidates.count, &drawn_row, &drawn)) break;
        candidate = candidate_order ? candidate_order[drawn] : drawn;
        if (drawn_row != row_index) {
            row_index = drawn_row, query_index = order[row_index];
            query = sz_levenshtein_engine_row_(&engine, query_index);
            row = distances + query_index * distances_stride;
        }
        text = sz_strings_start_simt_(candidates, candidate);
        length = sz_strings_length_simt_(candidates, candidate);
        position = 0;
        sz_levenshtein_init_u64x1_serial(&state, verticals, words, &query);
    }
}

#pragma endregion Myers UTF 8

#pragma region Myers UTF 8 Warped

/** One block's tile of rune candidates, a warp to each, a warp done with one taking the next; each
 *  vendor's kernels pass @p bound, @p words_per_lane and their steps as the byte rung's do. */
STRINGZILLA_DEVICE void sz_levenshtein_walk_utf8_warp_simt_(
    sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
    sz_size_t distances_stride, sz_size_t bound, sz_size_t words_per_lane,
    sz_u32_t (*shuffle_up)(sz_u32_t, unsigned, unsigned), sz_u32_t (*shuffle_index)(sz_u32_t, unsigned, unsigned),
    sz_u32_t (*u32_lanes_sum)(sz_u32_t), sz_u32_t (*broadcast)(sz_u32_t),
    void (*open)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_size_t),
    int (*draw)(sz_tile_queue_t *, sz_size_t, sz_size_t, sz_u32_t *, sz_size_t *)) {
    __shared__ sz_tile_queue_t queue;
    sz_size_t const tile_size = sz_size_divide_round_up(candidates.count, gridDim.x);
    sz_ssize_t const radius = sz_levenshtein_radius_(bound);
    sz_size_t candidate;
    sz_u32_t row_index;
    int drawn = sz_levenshtein_warp_first_simt_(&queue, tile_size, candidates.count, &row_index, &candidate, broadcast,
                                                open, draw);
    // Warp uniform, so the shuffles inside still see a whole warp.
    for (; drawn; drawn = sz_levenshtein_warp_draw_simt_(&queue, tile_size, candidates.count, &row_index, &candidate,
                                                         broadcast, draw)) {
        sz_size_t const query_index = order[row_index];
        sz_levenshtein_query_t const query = sz_levenshtein_engine_row_(&engine, query_index);
        sz_ssize_t const distance = sz_levenshtein_group_score_utf8_simt_(
            &query, sz_strings_start_simt_(candidates, candidate), sz_strings_length_simt_(candidates, candidate),
            words_per_lane, sz_levenshtein_group_warp_k, radius, threadIdx.x % sz_levenshtein_group_warp_k, shuffle_up,
            shuffle_index, u32_lanes_sum);
        if (threadIdx.x % sz_levenshtein_group_warp_k == 0)
            distances[query_index * distances_stride + candidate] = sz_levenshtein_bounded_((sz_size_t)distance, bound);
    }
}

#pragma endregion Myers UTF 8 Warped

#pragma region Myers Engine

/**
 *  @brief Builds one byte query's class map and match masks into a warp's @p span, every lane of
 *      the warp taking part, so a device walk prepares each query where it scores it.
 *
 *  The passes are @ref sz_levenshtein_query_prepare 's, but each class row is @p stride words long
 *  rather than padded to a warp, so a short query takes a short span. Each lane gathers the bytes
 *  it strides over into a 256-bit set and the warp unions them in the class map's first 32 bytes,
 *  which the ranks overwrite once every lane holds the union. A lane owns one word of every class
 *  row, so the masks fill without atomics. The warp is synchronized on return.
 *
 *  @param[in] stride Words from one class row to the next, at least the query's own words, as
 *      @ref sz_levenshtein_walk_stride pads them.
 *  @param[out] span Eight-byte aligned: @c sz_levenshtein_byte_classes_k class bytes, then one row
 *      of @p stride words per class, a class per distinct byte plus the absent bytes' one.
 *  @param[in] lane The calling lane, below 32.
 */
STRINGZILLA_DEVICE void sz_levenshtein_query_prepare_simt_(sz_cptr_t text, sz_size_t length, sz_size_t stride,
                                                           sz_ptr_t span, sz_levenshtein_query_t *query,
                                                           unsigned lane) {
    sz_u8_t *const byte_to_class = (sz_u8_t *)span;
    sz_u32_t *const present = (sz_u32_t *)span;
    sz_u64_t *const masks = (sz_u64_t *)sz_advance_bytes_(span, sz_levenshtein_byte_classes_k);
    sz_size_t const words = sz_levenshtein_query_words(length);
    sz_u32_t lane_present[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    sz_size_t position, entry, word;
    for (position = lane; position < length; position += sz_levenshtein_group_warp_k) {
        sz_u8_t const byte = (sz_u8_t)text[position];
        lane_present[byte >> 5] |= 1u << (byte & 31u);
    }
    // The span may still serve the previous query's readers until every lane gets here.
    __syncwarp();
    if (lane < 8) present[lane] = 0;
    __syncwarp();
    for (word = 0; word != 8; ++word)
        if (lane_present[word]) atomicOr(present + word, lane_present[word]);
    __syncwarp();
    sz_size_t distinct = 0;
    for (word = 0; word != 8; ++word)
        lane_present[word] = present[word], distinct += sz_u32_popcount_simt_(lane_present[word]);
    __syncwarp();
    sz_size_t const classes = sz_min_of_two(distinct + 1, (sz_size_t)sz_levenshtein_byte_classes_k);
    // Byte `word * 32 + lane` ranks among the present bytes below it.
    sz_size_t below = 0;
    for (word = 0; word != 8; ++word) {
        sz_u32_t const rank = (sz_u32_t)below + sz_u32_popcount_simt_(lane_present[word] & ((1u << lane) - 1u));
        byte_to_class[word * 32 + lane] = (lane_present[word] >> lane) & 1u ? (sz_u8_t)rank : (sz_u8_t)(classes - 1);
        below += sz_u32_popcount_simt_(lane_present[word]);
    }
    for (entry = lane; entry < classes * stride; entry += sz_levenshtein_group_warp_k) masks[entry] = 0;
    __syncwarp();
    for (word = lane; word < words; word += sz_levenshtein_group_warp_k)
        for (position = word * 64; position != sz_min_of_two(word * 64 + 64, length); ++position)
            masks[byte_to_class[(sz_u8_t)text[position]] * stride + word] |= (sz_u64_t)1 << (position & 63);
    __syncwarp();
    query->masks = masks;
    query->byte_to_class = byte_to_class;
    query->page_rows = STRINGZILLA_NULL;
    query->class_rows = STRINGZILLA_NULL;
    query->classes = classes;
    query->stride = stride;
    query->length = length;
}

/**
 *  @brief Builds one UTF-8 query's page table, class rows and match masks into a warp's @p span,
 *      every lane of the warp taking part, so a device walk prepares each query where it scores it.
 *
 *  The passes are @ref sz_levenshtein_query_prepare_utf8 's, but each class row is the query's own
 *  words long, as @ref sz_levenshtein_walk_stride pads them. Classes follow first appearance, which
 *  only a serial pass hands out, so the first lane decodes the runes and sets the bits while the
 *  warp zeroes the table and the masks.
 *
 *  @param[out] span Eight-byte aligned: @c sz_levenshtein_utf8_span_header_k bytes, the
 *      @c sz_levenshtein_utf8_pages_k page rows, a class row of 256 entries per page the query
 *      touches plus the absent pages' one, then one mask row per class of its walk stride.
 *  @param[in] lane The calling lane, below 32.
 */
STRINGZILLA_DEVICE void sz_levenshtein_query_prepare_utf8_simt_(sz_cptr_t text, sz_size_t length, sz_ptr_t span,
                                                                sz_levenshtein_query_t *query, unsigned lane) {
    sz_u32_t *const header = (sz_u32_t *)span;
    sz_u16_t *const page_rows = (sz_u16_t *)sz_advance_bytes_(span, sz_levenshtein_utf8_span_header_k);
    sz_u32_t *const class_rows = (sz_u32_t *)(page_rows + sz_levenshtein_utf8_pages_k);
    sz_size_t position, entry;
    // The span may still serve the previous query's readers until every lane gets here.
    __syncwarp();
    for (entry = lane; entry < sz_levenshtein_utf8_pages_k; entry += sz_levenshtein_group_warp_k) page_rows[entry] = 0;
    for (entry = lane; entry < 256; entry += sz_levenshtein_group_warp_k) class_rows[entry] = 0;
    __syncwarp();
    if (lane == 0) {
        sz_u32_t rows = 1, classes = 1, runes = 0;
        for (position = 0; position < length; ++runes) {
            sz_rune_t const rune = sz_levenshtein_next_rune_(text, length, &position);
            if (page_rows[rune >> 8] == 0) {
                page_rows[rune >> 8] = (sz_u16_t)rows;
                for (entry = 0; entry != 256; ++entry) class_rows[rows * 256 + entry] = 0;
                ++rows;
            }
            sz_u32_t *const class_slot = class_rows + (sz_size_t)page_rows[rune >> 8] * 256 + (rune & 255);
            if (*class_slot == 0) *class_slot = classes++;
        }
        header[0] = classes, header[1] = rows, header[2] = runes;
    }
    __syncwarp();
    sz_size_t const classes = header[0], runes = header[2];
    sz_size_t const stride = sz_levenshtein_walk_stride(sz_levenshtein_query_words(runes));
    sz_u64_t *const masks = (sz_u64_t *)(class_rows + (sz_size_t)header[1] * 256);
    for (entry = lane; entry < classes * stride; entry += sz_levenshtein_group_warp_k) masks[entry] = 0;
    __syncwarp();
    if (lane == 0)
        for (sz_size_t rune_index = position = 0; position < length; ++rune_index) {
            sz_rune_t const rune = sz_levenshtein_next_rune_(text, length, &position);
            sz_u32_t const class_id = class_rows[(sz_size_t)page_rows[rune >> 8] * 256 + (rune & 255)];
            masks[class_id * stride + (rune_index >> 6)] |= (sz_u64_t)1 << (rune_index & 63);
        }
    __syncwarp();
    query->masks = masks;
    query->byte_to_class = STRINGZILLA_NULL;
    query->page_rows = page_rows;
    query->class_rows = class_rows;
    query->classes = classes;
    query->stride = stride;
    query->length = runes;
}

/** Threads the mask builder runs: one per byte value, so a thread owns one class flag for
 *  the whole build. */
enum { sz_levenshtein_masks_threads_simt_k = sz_levenshtein_byte_classes_k };

#pragma endregion Myers Engine

/*  A block holds its threads until its slowest candidate is done, so a round draws its candidates
 *  longest first: the long ones start while the device is full, and the short ones fill the gaps
 *  they leave. The order is a counting sort over length keys, one launch per pass: a histogram, a
 *  one-block scan and a scatter, each block as wide as the keys. */
#pragma region Longest First

/** Length keys a round sorts its candidates into, four to an octave, so two candidates sharing a
 *  key differ in length by under a quarter. */
enum { sz_levenshtein_length_keys_simt_k = 256 };

/** The key of a candidate of @p length, counted down from the longest, so ascending keys draw
 *  the longest first. */
STRINGZILLA_DEVICE sz_size_t sz_levenshtein_length_key_simt_(sz_size_t length) {
    sz_size_t ascending = length;
    if (length >= 4) {
        sz_size_t const octave = sz_size_log2i_nonzero_simt_(length);
        ascending = octave * 4 + ((length >> (octave - 2)) & 3);
    }
    return sz_levenshtein_length_keys_simt_k - 1 - ascending;
}

/** Writes every candidate's index at the next free position of its key, from the @p cursors the
 *  scan left: a block reserves its run of each key with one atomic and ranks inside it in shared
 *  memory through @p increment , so similar lengths contend on no single global counter. */
STRINGZILLA_DEVICE void sz_levenshtein_length_scatter_simt_(sz_strings_view_t candidates, sz_size_t *cursors,
                                                            sz_size_t *candidate_order,
                                                            sz_u32_t (*increment)(sz_u32_t *)) {
    __shared__ sz_u32_t tally[sz_levenshtein_length_keys_simt_k];
    __shared__ sz_size_t first[sz_levenshtein_length_keys_simt_k];
    for (sz_size_t base = (sz_size_t)blockIdx.x * blockDim.x; base < candidates.count;
         base += (sz_size_t)gridDim.x * blockDim.x) {
        sz_size_t const index = base + threadIdx.x;
        sz_size_t key = 0;
        sz_u32_t rank = 0;
        tally[threadIdx.x] = 0;
        __syncthreads();
        if (index < candidates.count) {
            key = sz_levenshtein_length_key_simt_(sz_strings_length_simt_(candidates, index));
            rank = increment(&tally[key]);
        }
        __syncthreads();
        if (tally[threadIdx.x])
            first[threadIdx.x] = (sz_size_t)atomicAdd((unsigned long long *)(cursors + threadIdx.x),
                                                      (unsigned long long)tally[threadIdx.x]);
        __syncthreads();
        if (index < candidates.count) candidate_order[first[key] + rank] = index;
        __syncthreads();
    }
}

#pragma endregion Longest First

#pragma region Tiled

/** Tile geometry of the device-spanning wavefront: one warp owns a 128-wide tile-column,
 *  one lane owns a 4x4 register micro-tile, so a tile is a 63-step anti-diagonal sweep
 *  across 32 micro-rows. */
enum {
    sz_levenshtein_tile_side_simt_k = sz_levenshtein_tile_side_k,
    sz_levenshtein_micro_side_simt_k = 4,
    sz_levenshtein_lanes_simt_k = sz_levenshtein_gpu_warp_lanes_k,
    sz_levenshtein_micro_rows_simt_k = sz_levenshtein_tile_side_simt_k / sz_levenshtein_micro_side_simt_k,
    sz_levenshtein_tiled_warps_per_block_simt_k = 8,
};

/** Bytes below 2³² the wavefront leaves unindexed. Lengths and cells are @c sz_u32_t inside the
 *  kernel, and the last tile of each axis is padded up to 128 columns, so a text is at most 2³²
 *  less this padding room rather than a length near the word's top wrapping a column index. */
enum { sz_levenshtein_tiled_padding_simt_k = 256 };

/** Bytes standing in for a character past the end of a text. The two differ, so a padded row never
 *  matches a padded column, and a padded cell never reaches an in-bounds one. */
enum {
    sz_levenshtein_past_query_simt_k = 0xFE,
    sz_levenshtein_past_target_simt_k = 0xFF,
};

/** Selects what a micro-tile march does with a finished cell: nothing, or the corner test that
 *  publishes the pair's distance. */
typedef enum {
    sz_levenshtein_march_fast_simt_k = 0,
    sz_levenshtein_march_checked_simt_k = 1,
} sz_levenshtein_march_simt_t;

/** Three-way unsigned minimum as a pair of comparisons, which ptxas fuses into one instruction on
 *  Hopper and Blackwell. */
STRINGZILLA_DEVICE sz_u32_t sz_levenshtein_min3_simt_(sz_u32_t first, sz_u32_t second, sz_u32_t third) {
    sz_u32_t const smaller = first < second ? first : second;
    return smaller < third ? smaller : third;
}

/**
 *  @brief Marches one 128x128 tile as an anti-diagonal wavefront of 4x4 register micro-tiles.
 *
 *  Lane @e l owns micro-column @e l and enters at wavefront step @e l, so 32 micro-rows across
 *  32 lanes take @c micro_rows_k+lanes_k-1 steps. Lane 0 reads its left column and diagonal
 *  corner from the staged @p shared_left; every other lane receives the left neighbour's right
 *  column and top-right corner from a shuffle up, which is itself the warp-wide rendezvous
 *  ordering the two. @p carry_top enters holding the row above the tile and leaves holding the
 *  tile's bottom row.
 *
 *  @param[in] march Whether finished cells need the corner test, which only a partial or
 *      corner tile does.
 *  @param[in] lane_index This thread's lane, which is also its micro-column.
 *  @param[in] tile_first_row Zero-based DP row the tile's first micro-row cell sits under.
 *  @param[in] tile_first_column Zero-based DP column the tile's first micro-column
 *      cell sits beside.
 *  @param[in] shorter_length Length of the text along the row axis, for the corner test.
 *  @param[in] longer_length Length of the text along the column axis, for the corner test.
 *  @param[in] shared_query The tile's 128 query characters, staged once per tile-row.
 *  @param[in] shared_left The tile's 128 incoming left-boundary cells, staged once per tile-row.
 *  @param[in] tile_corner The cell diagonally above the tile's top-left cell.
 *  @param[in] target_chars This lane's four target characters, constant down the whole tile-column.
 *  @param[in,out] carry_top The four cells directly above this lane's micro-tile.
 *  @param[out] row_frontier One cell per DP row; the rightmost lane publishes the tile's right
 *      column into it.
 *  @param[out] distance Written once, by the thread that computes the matrix corner.
 *  @param[in] bound The largest distance written exactly; a farther corner writes @p bound + 1.
 */
STRINGZILLA_DEVICE void sz_levenshtein_march_tile_simt_(                         //
    sz_levenshtein_march_simt_t march, unsigned lane_index,                      //
    sz_u32_t tile_first_row, sz_u32_t tile_first_column,                         //
    sz_u32_t shorter_length, sz_u32_t longer_length,                             //
    char const *shared_query, sz_u32_t const *shared_left, sz_u32_t tile_corner, //
    char const *target_chars, sz_u32_t *carry_top, sz_u32_t *row_frontier, sz_size_t *distance, sz_size_t bound,
    sz_u32_t (*shuffle_up)(sz_u32_t, unsigned)) {

    sz_u32_t previous_right_edge[sz_levenshtein_micro_side_simt_k];
    sz_u32_t previous_topright = 0;
    unsigned const wavefront_steps = sz_levenshtein_micro_rows_simt_k + sz_levenshtein_lanes_simt_k - 1;
    unsigned element, wavefront_step, micro_row_index, micro_column_index;
#pragma unroll sz_levenshtein_micro_side_simt_k
    for (element = 0; element != sz_levenshtein_micro_side_simt_k; ++element) previous_right_edge[element] = 0;

    for (wavefront_step = 0; wavefront_step != wavefront_steps; ++wavefront_step) {
        // Underflows for a lane the wavefront has not reached yet, which the unsigned bound below rejects.
        unsigned const micro_row = wavefront_step - lane_index;
        sz_u32_t shuffled_right_edge[sz_levenshtein_micro_side_simt_k];
        sz_u32_t shuffled_topright;
#pragma unroll sz_levenshtein_micro_side_simt_k
        for (element = 0; element != sz_levenshtein_micro_side_simt_k; ++element)
            shuffled_right_edge[element] = shuffle_up(previous_right_edge[element], 1);
        shuffled_topright = shuffle_up(previous_topright, 1);
        if (micro_row >= sz_levenshtein_micro_rows_simt_k) continue;

        sz_u32_t const micro_first_row = tile_first_row + micro_row * sz_levenshtein_micro_side_simt_k;
        sz_u32_t left_column[sz_levenshtein_micro_side_simt_k], diagonal_corner;
        if (lane_index == 0) {
#pragma unroll sz_levenshtein_micro_side_simt_k
            for (element = 0; element != sz_levenshtein_micro_side_simt_k; ++element)
                left_column[element] = shared_left[micro_row * sz_levenshtein_micro_side_simt_k + element];
            diagonal_corner = micro_row == 0 ? tile_corner
                                             : shared_left[micro_row * sz_levenshtein_micro_side_simt_k - 1];
        }
        else {
#pragma unroll sz_levenshtein_micro_side_simt_k
            for (element = 0; element != sz_levenshtein_micro_side_simt_k; ++element)
                left_column[element] = shuffled_right_edge[element];
            diagonal_corner = shuffled_topright;
        }

        // The top-right corner the lane to the right needs is the last cell of this micro-tile's incoming top
        // row, which the march below overwrites, so it is captured first.
        sz_u32_t const topright_for_next_lane = carry_top[sz_levenshtein_micro_side_simt_k - 1];
        sz_u32_t above_row[sz_levenshtein_micro_side_simt_k + 1];
        sz_u32_t right_edge[sz_levenshtein_micro_side_simt_k];
        above_row[0] = diagonal_corner;
#pragma unroll sz_levenshtein_micro_side_simt_k
        for (element = 0; element != sz_levenshtein_micro_side_simt_k; ++element)
            above_row[element + 1] = carry_top[element];

#pragma unroll sz_levenshtein_micro_side_simt_k
        for (micro_row_index = 0; micro_row_index != sz_levenshtein_micro_side_simt_k; ++micro_row_index) {
            unsigned const micro_row_cell = micro_row_index + 1;
            sz_u32_t current_row[sz_levenshtein_micro_side_simt_k + 1];
            char const query_char = shared_query[micro_row * sz_levenshtein_micro_side_simt_k + micro_row_cell - 1];
            current_row[0] = left_column[micro_row_cell - 1];
#pragma unroll sz_levenshtein_micro_side_simt_k
            for (micro_column_index = 0; micro_column_index != sz_levenshtein_micro_side_simt_k; ++micro_column_index) {
                unsigned const micro_column_cell = micro_column_index + 1;
                sz_u32_t const substitution = query_char == target_chars[micro_column_cell - 1] ? 0u : 1u;
                sz_u32_t const cell = sz_levenshtein_min3_simt_(above_row[micro_column_cell - 1] + substitution,
                                                                above_row[micro_column_cell] + 1u,
                                                                current_row[micro_column_cell - 1] + 1u);
                current_row[micro_column_cell] = cell;
                if (march == sz_levenshtein_march_checked_simt_k) {
                    sz_u32_t const matrix_row = micro_first_row + micro_row_cell;
                    sz_u32_t const matrix_column = tile_first_column + lane_index * sz_levenshtein_micro_side_simt_k +
                                                   micro_column_cell;
                    if (matrix_row == shorter_length && matrix_column == longer_length)
                        *distance = sz_levenshtein_bounded_(cell, bound);
                }
            }
            right_edge[micro_row_cell - 1] = current_row[sz_levenshtein_micro_side_simt_k];
#pragma unroll sz_levenshtein_micro_side_simt_k + 1
            for (element = 0; element != sz_levenshtein_micro_side_simt_k + 1; ++element)
                above_row[element] = current_row[element];
        }

#pragma unroll sz_levenshtein_micro_side_simt_k
        for (element = 0; element != sz_levenshtein_micro_side_simt_k; ++element)
            carry_top[element] = above_row[element + 1], previous_right_edge[element] = right_edge[element];
        previous_topright = topright_for_next_lane;
        // The rightmost micro-column is the tile's right column, which is the next tile-column's left one.
        if (lane_index == sz_levenshtein_lanes_simt_k - 1)
#pragma unroll sz_levenshtein_micro_side_simt_k
            for (element = 0; element != sz_levenshtein_micro_side_simt_k; ++element)
                row_frontier[micro_first_row + element + 1] = right_edge[element];
    }
}

/**
 *  @brief One pair's Levenshtein distance as an anti-diagonal wavefront spanning the whole device.
 *
 *  A warp owns a 128-wide tile-column and marches it top to bottom, taking the tile-column a
 *  whole grid further on when it runs out, so the launched grid can be capped at what stays
 *  co-resident. Every tile's top edge is free - it stays in the marching warp's registers - and
 *  only the left edge crosses warps, through @p row_frontier under the @p progress counters.
 *  Tile-column @e c reads the band tile-column @e c-1 released and overwrites it with its own
 *  right column; the counters serialize that into one read and one write per band per column,
 *  which is also what lets a warp reuse the band for a later tile-column. A counter per tile-row
 *  holds how many tile-columns finished it, which only grows, as a column finishes a row only
 *  after the one to its left did, so the scratch follows the shorter text alone. Multiple blocks
 *  per pair require a cooperative launch so waiting blocks cannot exclude their producers.
 *
 *  @param[in] shorter_text Text along the row axis, device-reachable, @p shorter_length bytes.
 *  @param[in] shorter_length Its length, at most 2³² less @ref sz_levenshtein_tiled_padding_simt_k.
 *  @param[in] longer_text Text along the column axis, device-reachable, @p longer_length bytes.
 *  @param[in] longer_length Its length, at most 2³² less @ref sz_levenshtein_tiled_padding_simt_k.
 *  @param[out] row_frontier Scratch of <tt>round_up(shorter_length, 128) + 1</tt> unseeded cells.
 *  @param[out] progress One counter per tile-row, zeroed before the launch.
 *  @param[out] distance The pair's distance, written once by the thread owning the matrix corner.
 *  @param[in] bound The largest distance written exactly; a farther pair writes @p bound + 1.
 *  @param[in] warp_stride Threads from one tile-column's first lane to the next one's, 32 or a
 *      whole 64-wide wavefront, whose halves would march two tile-columns in lockstep, one
 *      spinning on the other forever.
 *  @param[in] publish Releases that a tile-column finished a tile-row, from the frontier's writer.
 *  @param[in] await Spins until the tile-column to the left finished a tile-row.
 */
STRINGZILLA_DEVICE void sz_levenshtein_tiled_simt_(sz_cptr_t shorter_text, sz_u32_t shorter_length,
                                                   sz_cptr_t longer_text, sz_u32_t longer_length,
                                                   sz_u32_t *row_frontier, sz_u32_t *progress, sz_size_t *distance,
                                                   sz_size_t bound, unsigned warp_stride,
                                                   sz_u32_t (*shuffle_up)(sz_u32_t, unsigned),
                                                   void (*publish)(sz_u32_t *, sz_u32_t),
                                                   void (*await)(sz_u32_t const *, sz_u32_t)) {

    // Each warp stages its tile's query window and its incoming left boundary once per tile-row, so the
    // wavefront's scattered lane-0 boundary reads come off-chip once instead of once per micro-tile.
    __shared__ char shared_query[sz_levenshtein_tiled_warps_per_block_simt_k][sz_levenshtein_tile_side_simt_k];
    __shared__ sz_u32_t shared_left[sz_levenshtein_tiled_warps_per_block_simt_k][sz_levenshtein_tile_side_simt_k];

    unsigned const warp_in_block = threadIdx.x / warp_stride;
    unsigned const lane_index = threadIdx.x % warp_stride;
    sz_u32_t const tile_grid_rows = sz_u32_divide_round_up(shorter_length, sz_levenshtein_tile_side_simt_k);
    sz_u32_t const tile_grid_columns = sz_u32_divide_round_up(longer_length, sz_levenshtein_tile_side_simt_k);
    sz_u32_t const warps_in_grid = gridDim.x * sz_levenshtein_tiled_warps_per_block_simt_k;
    sz_u32_t const corner_tile_row = (shorter_length - 1u) / sz_levenshtein_tile_side_simt_k;
    sz_u32_t const corner_tile_column = (longer_length - 1u) / sz_levenshtein_tile_side_simt_k;
    sz_u32_t const first_tile_column = blockIdx.x * sz_levenshtein_tiled_warps_per_block_simt_k + warp_in_block;
    sz_u32_t tile_column, tile_row;
    unsigned element, stage_row;
    if (lane_index >= sz_levenshtein_lanes_simt_k) return;

    for (tile_column = first_tile_column; tile_column < tile_grid_columns; tile_column += warps_in_grid) {
        sz_u32_t const tile_first_column = tile_column * sz_levenshtein_tile_side_simt_k;
        char target_chars[sz_levenshtein_micro_side_simt_k];
        sz_u32_t carry_top[sz_levenshtein_micro_side_simt_k];
        // The row above the whole matrix costs one deletion per column, and this lane's target characters
        // never change down the column.
#pragma unroll sz_levenshtein_micro_side_simt_k
        for (element = 0; element != sz_levenshtein_micro_side_simt_k; ++element) {
            sz_u32_t const target_index = tile_first_column + lane_index * sz_levenshtein_micro_side_simt_k + element;
            target_chars[element] = target_index < longer_length ? longer_text[target_index]
                                                                 : (char)sz_levenshtein_past_target_simt_k;
            carry_top[element] = target_index + 1u;
        }
        // The leftmost column of the whole matrix costs one insertion per row, so the first tile-column
        // synthesizes its left boundary instead of reading a seeded one, and nothing has to seed it.
        sz_u32_t tile_corner = tile_first_column;

        for (tile_row = 0; tile_row != tile_grid_rows; ++tile_row) {
            sz_u32_t const tile_first_row = tile_row * sz_levenshtein_tile_side_simt_k;
            sz_u32_t tile_bottom_left;
            sz_levenshtein_march_simt_t march;

            if (tile_column != 0) await(progress + tile_row, tile_column - 1u);
            // Holds this tile-row's staging behind the previous one's reads of the same shared window.
            __syncwarp();
            if (tile_column == 0)
                for (stage_row = lane_index; stage_row < sz_levenshtein_tile_side_simt_k;
                     stage_row += sz_levenshtein_lanes_simt_k)
                    shared_left[warp_in_block][stage_row] = tile_first_row + 1u + stage_row;
            else
                for (stage_row = lane_index; stage_row < sz_levenshtein_tile_side_simt_k;
                     stage_row += sz_levenshtein_lanes_simt_k)
                    shared_left[warp_in_block][stage_row] = row_frontier[tile_first_row + 1u + stage_row];
            for (stage_row = lane_index; stage_row < sz_levenshtein_tile_side_simt_k;
                 stage_row += sz_levenshtein_lanes_simt_k)
                shared_query[warp_in_block][stage_row] = tile_first_row + stage_row < shorter_length
                                                             ? shorter_text[tile_first_row + stage_row]
                                                             : (char)sz_levenshtein_past_query_simt_k;
            __syncwarp();

            // The tile's bottom-left cell is the diagonal corner of the tile below, and the march is about to
            // overwrite the frontier band it sits in.
            tile_bottom_left = shared_left[warp_in_block][sz_levenshtein_tile_side_simt_k - 1];
            // Exactly one tile of the whole matrix holds the corner cell, and only that tile pays the
            // per-cell test; keeping the guarded store out of every other tile's hot loop is what lets the
            // march stay in registers.
            march = tile_row == corner_tile_row && tile_column == corner_tile_column
                        ? sz_levenshtein_march_checked_simt_k
                        : sz_levenshtein_march_fast_simt_k;
            if (march == sz_levenshtein_march_fast_simt_k)
                sz_levenshtein_march_tile_simt_(sz_levenshtein_march_fast_simt_k, lane_index, tile_first_row,
                                                tile_first_column, shorter_length, longer_length,
                                                shared_query[warp_in_block], shared_left[warp_in_block], tile_corner,
                                                target_chars, carry_top, row_frontier, distance, bound, shuffle_up);
            else
                sz_levenshtein_march_tile_simt_(sz_levenshtein_march_checked_simt_k, lane_index, tile_first_row,
                                                tile_first_column, shorter_length, longer_length,
                                                shared_query[warp_in_block], shared_left[warp_in_block], tile_corner,
                                                target_chars, carry_top, row_frontier, distance, bound, shuffle_up);
            tile_corner = tile_bottom_left;
            if (lane_index == sz_levenshtein_lanes_simt_k - 1) publish(progress + tile_row, tile_column);
        }
    }
}

/** Scratch budget per scoring call; an oversized pair runs alone. */
enum { sz_levenshtein_workspace_bytes_simt_k = 64 * 1024 * 1024 };

/** Bytes past which a byte query beyond the register rungs marches the tiled wavefront against a
 *  candidate, rather than walking it on one thread through verticals in global memory; a shorter
 *  candidate is walked in fewer steps than a tile takes to set up, and an empty one has no tile. */
enum { sz_levenshtein_tiled_candidate_bytes_min_simt_k = 32 };

/** Threads of a block of the untiled long-query pass, a pair each, walking verticals in global
 *  memory. */
enum { sz_levenshtein_long_threads_simt_k = 128 };

/** Whether byte queries of up to @p query_max bytes march the tiled wavefront, against every
 *  candidate the wavefront takes. */
STRINGZILLA_CONSTEXPR sz_bool_t sz_levenshtein_long_tiled_simt_(sz_levenshtein_symbol_t symbol, sz_size_t query_max) {
    return symbol == sz_levenshtein_bytes_k && query_max > sz_levenshtein_gpu_words_max_k * 64 ? sz_true_k : sz_false_k;
}

/** Whether the tiled wavefront takes a candidate of @p length bytes, rather than one thread. */
STRINGZILLA_CONSTEXPR sz_bool_t sz_levenshtein_tiled_candidate_simt_(sz_size_t length) {
    return length > sz_levenshtein_tiled_candidate_bytes_min_simt_k && length <= 0xFFFFFF00u ? sz_true_k : sz_false_k;
}

/** Workspace and pair capacity of one pass of a bucket of long queries over a round's candidates:
 *  @c pairs strides of scratch, then on the tiled pass @c progress_cells counters per pair. */
typedef struct sz_levenshtein_long_layout_simt_t {
    sz_size_t scratch_stride, progress_cells, pairs, bytes;
    sz_bool_t tiled;
} sz_levenshtein_long_layout_simt_t;

/** One slice of the bucketed cross-product, retaining original output indices. */
typedef struct sz_levenshtein_long_arguments_simt_t {
    sz_size_t query_first, candidate_first, candidate_count, pair_count, distances_stride, bound;
    sz_size_t scratch_stride, progress_offset, progress_cells;

    /** Whether the tiled pass scores the candidates it takes, which the one-thread pass skips. */
    sz_bool_t tiled;
    sz_u32_t const *query_order;
    sz_size_t const *candidate_order;
    sz_size_t const *query_offsets;
    sz_cptr_t query_text;
} sz_levenshtein_long_arguments_simt_t;

/** One thread per long pair, stepping the serial Myers verticals kept in @p workspace , but for the
 *  candidates the tiled pass takes. */
STRINGZILLA_DEVICE void sz_levenshtein_long_simt_(sz_levenshtein_engine_t engine, sz_strings_view_t candidates,
                                                  sz_size_t *distances, sz_ptr_t workspace,
                                                  sz_levenshtein_long_arguments_simt_t batch) {
    sz_size_t const pair = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= batch.pair_count) return;
    sz_size_t const query_index = batch.query_order[batch.query_first + pair / batch.candidate_count];
    sz_size_t const position = batch.candidate_first + pair % batch.candidate_count;
    sz_size_t const candidate = batch.candidate_order ? batch.candidate_order[position] : position;
    sz_size_t const length = sz_strings_length_simt_(candidates, candidate);
    if (batch.tiled && sz_levenshtein_tiled_candidate_simt_(length)) return;
    sz_levenshtein_query_t const query = sz_levenshtein_engine_row_(&engine, query_index);
    sz_size_t const words = sz_levenshtein_query_words(query.length);
    sz_cptr_t const text = sz_strings_start_simt_(candidates, candidate);
    sz_size_t score = query.length;
    if (!words) {
        if (engine.symbol == sz_levenshtein_bytes_k) score = length;
        else
            for (sz_size_t cursor = 0; cursor < length; ++score) sz_levenshtein_next_rune_(text, length, &cursor);
    }
    else {
        sz_levenshtein_vertical_u64x1_serial_t *const verticals =
            (sz_levenshtein_vertical_u64x1_serial_t *)sz_advance_bytes_(workspace, pair * batch.scratch_stride);
        sz_levenshtein_state_u64x1_serial_t state;
        sz_levenshtein_init_u64x1_serial(&state, verticals, words, &query);
        for (sz_size_t cursor = 0; cursor < length;) {
            sz_u32_t const class_id = engine.symbol == sz_levenshtein_bytes_k
                                          ? query.byte_to_class[(sz_u8_t)text[cursor++]]
                                          : sz_levenshtein_utf8_class(&query,
                                                                      sz_levenshtein_next_rune_(text, length, &cursor));
            sz_levenshtein_step_masks_u64x1_serial_(&state, verticals, words, &query,
                                                    query.masks + class_id * query.stride, 1);
        }
        score = sz_levenshtein_score_u64x1_serial(&state, 0);
    }
    distances[query_index * batch.distances_stride + candidate] = sz_levenshtein_bounded_(score, batch.bound);
}

/** One pair of the slice per grid row, the shorter text of the two along the wavefront's rows,
 *  with the vendor's steps @ref sz_levenshtein_tiled_simt_ takes, leaving the candidates the
 *  wavefront does not take to the one-thread pass. */
STRINGZILLA_DEVICE void sz_levenshtein_tiled_batch_simt_(
    sz_levenshtein_engine_t engine, sz_strings_view_t candidates, sz_size_t *distances, sz_ptr_t workspace,
    sz_levenshtein_long_arguments_simt_t batch, unsigned warp_stride, sz_u32_t (*shuffle_up)(sz_u32_t, unsigned),
    void (*publish)(sz_u32_t *, sz_u32_t), void (*await)(sz_u32_t const *, sz_u32_t)) {
    sz_size_t const pair = blockIdx.y;
    sz_size_t const query_index = batch.query_order[batch.query_first + pair / batch.candidate_count];
    sz_size_t const position = batch.candidate_first + pair % batch.candidate_count;
    sz_size_t const candidate = batch.candidate_order ? batch.candidate_order[position] : position;
    sz_size_t const query_length = engine.lengths[query_index];
    sz_size_t const length = sz_strings_length_simt_(candidates, candidate);
    if (!sz_levenshtein_tiled_candidate_simt_(length)) return;
    sz_cptr_t const query = batch.query_text + batch.query_offsets[query_index];
    sz_cptr_t const text = sz_strings_start_simt_(candidates, candidate);
    sz_bool_t const query_shorter = query_length <= length ? sz_true_k : sz_false_k;
    sz_u32_t *const frontier = (sz_u32_t *)sz_advance_bytes_(workspace, pair * batch.scratch_stride);
    sz_u32_t *const progress = (sz_u32_t *)sz_advance_bytes_(workspace, batch.progress_offset) +
                               pair * batch.progress_cells;
    sz_levenshtein_tiled_simt_(query_shorter ? query : text, (sz_u32_t)(query_shorter ? query_length : length),
                               query_shorter ? text : query, (sz_u32_t)(query_shorter ? length : query_length),
                               frontier, progress, distances + query_index * batch.distances_stride + candidate,
                               batch.bound, warp_stride, shuffle_up, publish, await);
}

#pragma endregion Tiled

/** One pass of the bucket of long @p queries over @p candidates_count candidates, from the query
 *  side alone: the @p tiled wavefront runs along the shorter text of a pair, never longer than the
 *  query, and the one-thread pass walks verticals of the query's words. */
STRINGZILLA_INLINE sz_levenshtein_long_layout_simt_t sz_levenshtein_long_layout_simt_(
    sz_levenshtein_length_bucket_t queries, sz_size_t candidates_count, sz_size_t resident, sz_bool_t tiled) {
    sz_levenshtein_long_layout_simt_t layout = {0, 0, 0, 0, tiled};
    sz_size_t pair_bytes;
    if (tiled) {
        layout.progress_cells = sz_size_divide_round_up(queries.length_max, sz_levenshtein_tile_side_simt_k);
        layout.scratch_stride = (layout.progress_cells * sz_levenshtein_tile_side_simt_k + 1) * sizeof(sz_u32_t);
        layout.scratch_stride = (layout.scratch_stride + 7) & ~(sz_size_t)7;
        pair_bytes = layout.scratch_stride + layout.progress_cells * sizeof(sz_u32_t);
    }
    else
        pair_bytes = layout.scratch_stride = sz_levenshtein_query_words(queries.length_max) *
                                             sizeof(sz_levenshtein_vertical_u64x1_serial_t);
    sz_size_t capacity = sz_min_of_two(tiled ? resident * 4 : resident * sz_levenshtein_long_threads_simt_k * 4,
                                       (sz_size_t)sz_levenshtein_gpu_grid_rows_max_k);
    if (pair_bytes)
        capacity = sz_min_of_two(capacity,
                                 sz_max_of_two((sz_size_t)1, sz_levenshtein_workspace_bytes_simt_k / pair_bytes));
    layout.pairs = candidates_count > capacity / queries.count ? capacity : queries.count * candidates_count;
    layout.bytes = layout.pairs * pair_bytes;
    return layout;
}

/**
 *  @brief Builds one byte query's match masks and class map per grid row, on the device itself.
 *
 *  The passes are @ref sz_levenshtein_query_prepare 's: flag the byte values the query holds, hand
 *  them dense classes in byte order, give the row past them to every byte the query lacks, then
 *  set one bit per position in its class's row. One block per query, so the ranks walk shared
 *  memory rather than the grid, and the planes arrive zeroed from the memset the stream runs ahead
 *  of this launch.
 *
 *  @param[in] first The batch index of grid row zero, since the query axis is cut at the
 *      grid's own ceiling.
 */
STRINGZILLA_DEVICE void sz_levenshtein_masks_simt_(sz_levenshtein_engine_t engine, sz_string_view_t const *texts,
                                                   sz_size_t first) {
    __shared__ sz_u32_t ranks[sz_levenshtein_byte_classes_k];
    __shared__ sz_u32_t classes;
    sz_size_t const query = first + (sz_size_t)blockIdx.y;
    sz_cptr_t const text = texts[query].start;
    sz_size_t const length = texts[query].length;
    sz_size_t const stride = sz_levenshtein_query_stride(length);
    sz_u64_t *const masks = (sz_u64_t *)engine.masks + engine.masks_offsets[query];
    sz_u8_t *const byte_to_class = (sz_u8_t *)engine.symbol_to_class + query * sz_levenshtein_byte_classes_k;

    // The block is exactly as wide as the byte values, so a thread owns one of them throughout.
    ranks[threadIdx.x] = 0;
    __syncthreads();
    for (sz_size_t position = threadIdx.x; position < length; position += blockDim.x)
        ranks[(sz_u8_t)text[position]] = 1;
    __syncthreads();
    // One thread ranks the flags: the walk is 256 shared-memory steps, and every pass
    // below needs all of them.
    if (threadIdx.x == 0) {
        sz_u32_t distinct = 0;
        for (sz_size_t byte = 0; byte != sz_levenshtein_byte_classes_k; ++byte)
            if (ranks[byte]) ranks[byte] = ++distinct;
        classes = distinct < sz_levenshtein_byte_classes_k ? distinct + 1 : sz_levenshtein_byte_classes_k;
    }
    __syncthreads();
    byte_to_class[threadIdx.x] = ranks[threadIdx.x] ? (sz_u8_t)(ranks[threadIdx.x] - 1) : (sz_u8_t)(classes - 1);
    // A thread owns one word of every class's row, so no two of them ever fold into the same entry.
    for (sz_size_t word = threadIdx.x; word * 64 < length; word += blockDim.x) {
        sz_size_t const start = word * 64, end = sz_min_of_two(start + 64, length);
        for (sz_size_t position = start; position != end; ++position)
            masks[(sz_size_t)(ranks[(sz_u8_t)text[position]] - 1) * stride + word] |= (sz_u64_t)1 << (position & 63);
    }
}

/** Adds the round's candidates per length key into @p counts, which the stream zeroed, tallying
 *  in shared memory and adding once per key and block. */
STRINGZILLA_DEVICE void sz_levenshtein_length_counts_simt_(sz_strings_view_t candidates, sz_size_t *counts) {
    __shared__ sz_u32_t tally[sz_levenshtein_length_keys_simt_k];
    tally[threadIdx.x] = 0;
    __syncthreads();
    for (sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; index < candidates.count;
         index += (sz_size_t)gridDim.x * blockDim.x)
        atomicAdd(&tally[sz_levenshtein_length_key_simt_(sz_strings_length_simt_(candidates, index))], 1u);
    __syncthreads();
    if (tally[threadIdx.x])
        atomicAdd((unsigned long long *)(counts + threadIdx.x), (unsigned long long)tally[threadIdx.x]);
}

/*  What each vendor's host side shares: the rung buckets, the launch geometry and the rounds, which
 *  take the vendor's own runtime steps and the figures of its device as arguments. */
#pragma region Launches

/** Threads a block runs when the device cannot be asked; the register budget differs per word
 *  count, so the launcher takes what the occupancy calculator answers for the entry point it is
 *  about to launch instead. */
enum { sz_levenshtein_candidates_per_block_simt_k = 128 };

/** Rounds of candidates one block's tile holds on the rungs where every thread walks its own, so a
 *  thread done early draws more instead of idling. */
enum { sz_levenshtein_tile_rounds_simt_k = 4 };

/** Query symbols one byte lane of a Myers word holds, which is the longest query the byte rung
 *  takes, and one sixteen-bit lane holds, which is the longest query either narrow rung takes. */
enum {
    sz_levenshtein_byte_lanes_symbols_max_simt_k = 8,
    sz_levenshtein_short_lanes_symbols_max_simt_k = 16,
};

/** Words one lane of a warped candidate owns, which is what selects the rung's entry point. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_warp_words_per_lane_simt_(sz_size_t words) {
    return sz_size_divide_round_up(words, sz_levenshtein_gpu_warp_lanes_k);
}

/**
 *  @brief One tier's entry points into the walks, which its exports hand the host side.
 *
 *  A vendor's launch takes the host-side symbol of a @c __global__, so each table is what a chevron
 *  launch would have selected, spelled as data, and addressed by word count or words per lane.
 */
typedef struct sz_levenshtein_entry_points_simt_t {

    /** The threaded byte rung, one entry point per word count. */
    void const *threaded[sz_levenshtein_thread_words_max_simt_k];

    /** The threaded rune rung, one entry point per word count. */
    void const *threaded_utf8[sz_levenshtein_thread_words_max_simt_k];

    /** The warped byte rung, one entry point per words-per-lane. */
    void const *warped[sz_levenshtein_gpu_warp_words_per_lane_max_k];

    /** The warped rune rung, one entry point per words-per-lane. */
    void const *warped_utf8[sz_levenshtein_gpu_warp_words_per_lane_max_k];

    /** The device-spanning wavefront over long byte pairs. */
    void const *tiled;

    /** The narrow byte rungs: four candidates to a word in bytes, then two in sixteen bits. */
    void const *narrow[2];

    /** One thread per long pair, for the pairs the tiled wavefront does not take. */
    void const *long_pairs;

    /** The byte planes of a batch of queries, one block per query. */
    void const *masks;

    /** The tally of a round's candidates per length key. */
    void const *length_counts;

    /** The first position of every length key, from its tally. */
    void const *length_offsets;

    /** The longest-first order of a round's candidates, from the length keys' positions. */
    void const *length_scatter;

    /** The capability the tier's engines record. */
    sz_capability_t capability;
} sz_levenshtein_entry_points_simt_t;

/** Query buckets and launch geometry at the start of the engine's allocation. */
typedef struct sz_levenshtein_head_simt_t {

    /** Number of word-count buckets plus the two narrow-kernel buckets. */
    sz_size_t buckets;

    /** Minimum candidate count for the narrow kernels. */
    sz_size_t candidates_min;

    /** Threads per block for the byte-lane and short-lane kernels. */
    sz_size_t narrow_per_block[2];

    /** Threads per block for the tiled walk, a tile-column per warp or wavefront of the device. */
    sz_size_t tiled_per_block;

    /** Blocks of the one-thread long pass the device holds at once, zero without long queries. */
    sz_size_t long_resident;

    /** Blocks of the tiled walk the device holds at once, zero without long byte queries. */
    sz_size_t tiled_resident;

    /** Whether a tiled pair may spread over blocks, which only a cooperative launch admits. */
    sz_bool_t tiled_cooperative;

    /** @b [buckets+1] bucket boundaries in @c order. */
    sz_size_t *bucket_offsets;

    /** @b [buckets] thread counts per block for the wide kernels. */
    sz_size_t *per_block;

    /** @b [count] query indices grouped by bucket. */
    sz_u32_t *order;

    /** @b [count+1] query byte offsets into @c query_text. */
    sz_size_t *query_offsets;

    /** Empty and long query indices, grouped by length after the short-query buckets. */
    sz_levenshtein_length_bucket_t long_buckets[sz_levenshtein_length_buckets_k];

    /** Packed long byte queries used by the tiled kernel. */
    sz_ptr_t query_text;
} sz_levenshtein_head_simt_t;

/** Candidates one thread takes, which is the lanes a query of @p length symbols leaves
 *  in one register. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_lanes_per_thread_simt_(sz_size_t length) {
    return length <= sz_levenshtein_byte_lanes_symbols_max_simt_k ? 4 : 2;
}

/** The rung key a query of @p length symbols launches from: the two narrow lanes, then one
 *  key per word. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_bucket_simt_(sz_size_t length) {
    if (length <= sz_levenshtein_byte_lanes_symbols_max_simt_k) return 0;
    if (length <= sz_levenshtein_short_lanes_symbols_max_simt_k) return 1;
    return 1 + sz_levenshtein_query_words(length);
}

/** Rung keys a batch whose widest query spans @p words words can reach. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_buckets_simt_(sz_size_t words) { return words + 2; }

/** Query words the wide rung of @p bucket steps, the two narrow keys sharing the
 *  one-word entry points. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_bucket_words_simt_(sz_size_t bucket) {
    return bucket <= 1 ? 1 : bucket - 1;
}

/** Bytes the tier-private head takes ahead of a batch of @p count queries spanning
 *  @p buckets rung keys. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_head_bytes_simt_(sz_size_t count, sz_size_t buckets) {
    return sizeof(sz_levenshtein_head_simt_t) + (2 * buckets + 1) * sizeof(sz_size_t) + count * sizeof(sz_u32_t);
}

/**
 *  @brief The entry point @p bucket 's wide rung reaches: one candidate per thread, or one per warp
 *      past the crossing.
 *
 *  A narrow query's verticals fit one thread's registers, and nothing beats keeping the recurrence
 *  there. A wider one spreads them across a warp, where the skew turns the carry between words
 *  into one shuffle.
 */
STRINGZILLA_INLINE void const *sz_levenshtein_entry_point_simt_(sz_levenshtein_entry_points_simt_t const *entry_points,
                                                                sz_levenshtein_symbol_t symbol, sz_size_t bucket) {
    sz_size_t const words = sz_levenshtein_bucket_words_simt_(bucket);
    if (words < sz_levenshtein_gpu_warp_words_min_k)
        return symbol == sz_levenshtein_bytes_k ? entry_points->threaded[words - 1]
                                                : entry_points->threaded_utf8[words - 1];
    sz_size_t const per_lane = sz_levenshtein_warp_words_per_lane_simt_(words);
    return symbol == sz_levenshtein_bytes_k ? entry_points->warped[per_lane - 1]
                                            : entry_points->warped_utf8[per_lane - 1];
}

/**
 *  @brief Threads a walk gives a block on this device, for the entry point it is about to launch.
 *
 *  Register pressure moves the residency ceiling from one word count to the next, so the block
 *  landing the most warps per multiprocessor is the device's answer and not a constant's. The
 *  occupancy walk stops at @c sz_levenshtein_candidates_per_block_max_simt_k rather than at what
 *  the entry point allows, since past it a block schedules too coarsely for what its residency
 *  returns; ties below it go to the wider block.
 */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_per_block_simt_(void const *entry_point, sz_block_size_simt_t block_size) {
    return block_size(entry_point, 0, sz_levenshtein_candidates_per_block_max_simt_k,
                      sz_levenshtein_candidates_per_block_simt_k);
}

/**
 *  @brief Points the head's tables into the block, buckets the batch by rung key, and resolves the
 *      launch geometry once, for the tier whose @p entry_points the rounds will launch.
 *
 *  A narrow rung is launched at all only for batches the device's own residency scales, which no
 *  batch reaches where @p multiprocessors or @p threads_per_multiprocessor is unknown.
 *
 *  @param[in] tiled_per_block Threads of a tiled block, a tile-column per warp of the device.
 *  @note Leaves @c tiled_cooperative set wherever a pair is tiled, for the vendor to clear on a
 *      device without cooperative launches.
 */
STRINGZILLA_INLINE void sz_levenshtein_bind_head_simt_(sz_levenshtein_engine_t *engine, sz_size_t buckets_bound,
                                                       sz_levenshtein_entry_points_simt_t const *entry_points,
                                                       sz_size_t multiprocessors, sz_size_t threads_per_multiprocessor,
                                                       sz_size_t tiled_per_block, sz_block_size_simt_t block_size,
                                                       sz_resident_blocks_simt_t resident_blocks) {
    sz_levenshtein_head_simt_t *const head = (sz_levenshtein_head_simt_t *)engine->tables.host;
    sz_size_t *const tables = (sz_size_t *)sz_advance_bytes_(engine->tables.host, sizeof(sz_levenshtein_head_simt_t));
    sz_size_t cursors[sz_levenshtein_gpu_words_max_k + 2];
    sz_size_t const resident_threads = multiprocessors * threads_per_multiprocessor;
    head->buckets = sz_levenshtein_buckets_simt_(
        sz_min_of_two(sz_levenshtein_engine_words_max_(engine), (sz_size_t)sz_levenshtein_gpu_words_max_k));
    head->bucket_offsets = tables;
    head->per_block = tables + buckets_bound + 1;
    head->order = (sz_u32_t *)(tables + 2 * buckets_bound + 1);

    // A counting sort by rung key, so one launch only carries queries that share an entry point.
    for (sz_size_t bucket = 0; bucket != head->buckets + 1; ++bucket) head->bucket_offsets[bucket] = 0;
    for (sz_size_t index = 0; index != engine->count; ++index)
        if (engine->lengths[index] &&
            sz_levenshtein_query_words(engine->lengths[index]) <= sz_levenshtein_gpu_words_max_k)
            ++head->bucket_offsets[sz_levenshtein_bucket_simt_(engine->lengths[index]) + 1];
    for (sz_size_t bucket = 1; bucket != head->buckets + 1; ++bucket)
        head->bucket_offsets[bucket] += head->bucket_offsets[bucket - 1];
    for (sz_size_t bucket = 0; bucket != head->buckets; ++bucket) cursors[bucket] = head->bucket_offsets[bucket];
    for (sz_size_t index = 0; index != engine->count; ++index)
        if (engine->lengths[index] &&
            sz_levenshtein_query_words(engine->lengths[index]) <= sz_levenshtein_gpu_words_max_k)
            head->order[cursors[sz_levenshtein_bucket_simt_(engine->lengths[index])]++] = (sz_u32_t)index;

    for (sz_size_t bucket = 0; bucket != sz_levenshtein_length_buckets_k; ++bucket)
        head->long_buckets[bucket] = (sz_levenshtein_length_bucket_t) {0, 0, 0};
    for (sz_size_t index = 0; index != engine->count; ++index) {
        sz_size_t const length = engine->lengths[index];
        if (length && sz_levenshtein_query_words(length) <= sz_levenshtein_gpu_words_max_k) continue;
        sz_levenshtein_length_bucket_t *const bucket = head->long_buckets + sz_levenshtein_length_bucket_(length);
        ++bucket->count;
        bucket->length_max = sz_max_of_two(bucket->length_max, length);
    }
    for (sz_size_t bucket = 0, offset = head->bucket_offsets[head->buckets]; bucket != sz_levenshtein_length_buckets_k;
         ++bucket) {
        head->long_buckets[bucket].offset = offset;
        cursors[bucket] = offset;
        offset += head->long_buckets[bucket].count;
    }
    for (sz_size_t index = 0; index != engine->count; ++index) {
        sz_size_t const length = engine->lengths[index];
        if (length && sz_levenshtein_query_words(length) <= sz_levenshtein_gpu_words_max_k) continue;
        head->order[cursors[sz_levenshtein_length_bucket_(length)]++] = (sz_u32_t)index;
    }

    // Every driver round trip a round would otherwise pay: the residency floor once, and one
    // occupancy walk per entry point the batch can reach, which the buckets fixed here and no later
    // call can widen.
    head->candidates_min = resident_threads ? resident_threads * sz_levenshtein_gpu_lanes_waves_min_k
                                            : STRINGZILLA_SIZE_MAX;
    head->narrow_per_block[0] = sz_levenshtein_per_block_simt_(entry_points->narrow[0], block_size);
    head->narrow_per_block[1] = sz_levenshtein_per_block_simt_(entry_points->narrow[1], block_size);
    head->tiled_per_block = tiled_per_block;
    for (sz_size_t bucket = 0; bucket != head->buckets; ++bucket)
        head->per_block[bucket] = head->bucket_offsets[bucket] == head->bucket_offsets[bucket + 1]
                                      ? 0
                                      : sz_levenshtein_per_block_simt_(
                                            sz_levenshtein_entry_point_simt_(entry_points, engine->symbol, bucket),
                                            block_size);

    sz_bool_t long_queries = sz_false_k, tiled = sz_false_k;
    for (sz_size_t bucket = 0; bucket != sz_levenshtein_length_buckets_k; ++bucket) {
        if (!head->long_buckets[bucket].count) continue;
        long_queries = sz_true_k;
        if (sz_levenshtein_long_tiled_simt_(engine->symbol, head->long_buckets[bucket].length_max)) tiled = sz_true_k;
    }
    head->long_resident = long_queries ? multiprocessors * resident_blocks(entry_points->long_pairs,
                                                                           sz_levenshtein_long_threads_simt_k, 0)
                                       : 0;
    head->tiled_resident = tiled ? multiprocessors * resident_blocks(entry_points->tiled, head->tiled_per_block, 0) : 0;
    head->tiled_cooperative = tiled;
}

/** Bytes every text of @p queries takes together. */
STRINGZILLA_INLINE sz_size_t sz_levenshtein_texts_bytes_simt_(sz_strings_view_t const *queries) {
    sz_size_t texts_bytes = 0;
    sz_string_view_t query_views[sz_strings_block_views_k];
    for (sz_size_t index = 0; index != queries->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, query_views);
        texts_bytes += query_views[index % sz_strings_block_views_k].length;
    }
    return texts_bytes;
}

/** Fills the host block @p staged with one view per query, then the texts back to back, the views
 *  addressing its copy at @p staged_device . */
STRINGZILLA_INLINE void sz_levenshtein_stage_texts_simt_(sz_strings_view_t const *queries, sz_ptr_t staged,
                                                         sz_ptr_t staged_device) {
    sz_size_t const views_bytes = queries->count * sizeof(sz_string_view_t);
    sz_string_view_t *const views = (sz_string_view_t *)staged;
    sz_ptr_t const arena = staged + views_bytes;
    sz_string_view_t query_views[sz_strings_block_views_k];
    for (sz_size_t index = 0, written = 0; index != queries->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, query_views);
        sz_string_view_t const query = query_views[index % sz_strings_block_views_k];
        for (sz_size_t byte = 0; byte != query.length; ++byte) arena[written + byte] = query.start[byte];
        views[index].start = staged_device + views_bytes + written, views[index].length = query.length;
        written += query.length;
    }
}

/** Launches @p kernel over the views at @p staged_device , a block per query, to build the byte
 *  planes of @p device_engine , which the stream zeroed. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_launch_masks_simt_(sz_levenshtein_engine_t device_engine,
                                                                 sz_string_view_t const *staged_device,
                                                                 void const *kernel, sz_launch_simt_t launch,
                                                                 sz_stream_t stream) {
    sz_status_t status = sz_success_k;
    for (sz_size_t first = 0; first < device_engine.count && status == sz_success_k;
         first += sz_levenshtein_gpu_grid_rows_max_k) {
        sz_size_t launch_first = first;
        void *arguments[3];
        arguments[0] = &device_engine, arguments[1] = &staged_device, arguments[2] = &launch_first;
        dim3 grid, block;
        grid.x = 1, grid.z = 1;
        grid.y = (unsigned)sz_min_of_two(device_engine.count - first, (sz_size_t)sz_levenshtein_gpu_grid_rows_max_k);
        block.x = sz_levenshtein_masks_threads_simt_k, block.y = 1, block.z = 1;
        status = launch(kernel, grid, block, arguments, 0, stream);
    }
    return status;
}

/** Compiles @p queries into the host block of @p engine for the tier whose @p entry_points the
 *  rounds will launch, all but the byte planes, with the figures and steps of the current device
 *  @ref sz_levenshtein_bind_head_simt_ takes. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_prepare_simt_(
    sz_levenshtein_engine_t *engine, sz_strings_view_t const *queries, sz_levenshtein_symbol_t symbol,
    sz_levenshtein_entry_points_simt_t const *entry_points, sz_allocator_t *allocator, sz_size_t multiprocessors,
    sz_size_t threads_per_multiprocessor, sz_size_t tiled_per_block, sz_block_size_simt_t block_size,
    sz_resident_blocks_simt_t resident_blocks, sz_stream_t stream) {
    sz_allocator_t host;
    if (allocator) host = *allocator;
    else if (sz_allocator_init_heap(&host) != sz_success_k) return sz_bad_alloc_k;
    if (queries->count > 0xFFFFFFFFu) return sz_unexpected_dimensions_k;

    sz_size_t longest = 0, text_bytes = 0, all_text_bytes = 0;
    sz_string_view_t views[sz_strings_block_views_k];
    if (queries->count > (STRINGZILLA_SIZE_MAX / sizeof(sz_string_view_t)) - 1) return sz_unexpected_dimensions_k;
    for (sz_size_t index = 0; index != queries->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, views);
        sz_size_t const bytes = views[index % sz_strings_block_views_k].length;
        if (bytes > 0xFFFFFF00u) return sz_unexpected_dimensions_k;
        if (bytes > STRINGZILLA_SIZE_MAX - all_text_bytes) return sz_unexpected_dimensions_k;
        all_text_bytes += bytes;
        longest = sz_max_of_two(longest, bytes);
        if (symbol == sz_levenshtein_bytes_k && bytes > sz_levenshtein_gpu_words_max_k * 64) text_bytes += bytes;
    }
    if (all_text_bytes > STRINGZILLA_SIZE_MAX - queries->count * sizeof(sz_string_view_t))
        return sz_unexpected_dimensions_k;
    sz_size_t const buckets_bound = sz_levenshtein_buckets_simt_(
        sz_min_of_two(longest / 64 + (longest % 64 != 0), (sz_size_t)sz_levenshtein_gpu_words_max_k));
    sz_size_t const head_bytes = (sz_levenshtein_head_bytes_simt_(queries->count, buckets_bound) + 7) & ~(sz_size_t)7;
    sz_size_t const offsets_bytes = (queries->count + 1) * sizeof(sz_size_t);
    if (head_bytes > STRINGZILLA_SIZE_MAX - offsets_bytes ||
        text_bytes > STRINGZILLA_SIZE_MAX - head_bytes - offsets_bytes)
        return sz_unexpected_dimensions_k;
    sz_status_t status = sz_levenshtein_engine_init_(queries, symbol, entry_points->capability,
                                                     head_bytes + offsets_bytes + text_bytes, &host, stream, engine);
    if (status != sz_success_k) return status;
    sz_levenshtein_bind_head_simt_(engine, buckets_bound, entry_points, multiprocessors, threads_per_multiprocessor,
                                   tiled_per_block, block_size, resident_blocks);
    sz_levenshtein_head_simt_t *const head = (sz_levenshtein_head_simt_t *)engine->tables.host;
    head->query_offsets = (sz_size_t *)sz_advance_bytes_(engine->tables.host, head_bytes);
    head->query_text = (sz_ptr_t)head->query_offsets + offsets_bytes;
    head->query_offsets[0] = 0;
    for (sz_size_t index = 0, written = 0; index != queries->count; ++index) {
        head->query_offsets[index] = written;
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, views);
        sz_string_view_t const query = views[index % sz_strings_block_views_k];
        if (symbol == sz_levenshtein_bytes_k && query.length > sz_levenshtein_gpu_words_max_k * 64) {
            memcpy(head->query_text + written, query.start, query.length);
            written += query.length;
        }
        head->query_offsets[index + 1] = written;
    }

    // The rune planes are the host's, a page table being a scan with no counterpart on the device,
    // so they travel with the mirror; a kernel builds the byte planes in the device copy.
    if (symbol == sz_levenshtein_runes_k) sz_levenshtein_engine_fill_(engine, queries);
    return status;
}

/** Launches whichever rung's entry point the caller chose, over a grid of candidate tiles
 *  by prepared queries. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_launch_simt_(void const *entry_point, sz_size_t blocks, sz_size_t queries,
                                                           sz_size_t per_block, sz_levenshtein_engine_t engine,
                                                           sz_u32_t const *order, sz_strings_view_t candidates,
                                                           sz_size_t *distances, sz_size_t distances_stride,
                                                           sz_size_t bound, sz_size_t const *candidate_order,
                                                           sz_launch_simt_t launch, sz_stream_t stream) {
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = (unsigned)queries, grid.z = 1;
    block.x = (unsigned)per_block, block.y = 1, block.z = 1;
    // Only the threaded rungs declare the last argument; a launch reads what its kernel declares.
    void *arguments[7];
    arguments[0] = &engine, arguments[1] = &order, arguments[2] = &candidates, arguments[3] = &distances;
    arguments[4] = &distances_stride, arguments[5] = &bound, arguments[6] = &candidate_order;
    return launch(entry_point, grid, block, arguments, 0, stream);
}

/** Whether @p bucket launches a narrow rung, which packs short queries' candidates into lanes and
 *  so never draws through a candidate order. */
STRINGZILLA_INLINE sz_bool_t sz_levenshtein_narrow_simt_(sz_levenshtein_engine_t const *engine, sz_size_t bucket,
                                                         sz_size_t candidates_count) {
    sz_levenshtein_head_simt_t const *const head = (sz_levenshtein_head_simt_t const *)engine->tables.host;
    // A query short enough to leave a word's bits unused shares that word between candidates, which
    // pays once the batch is wide enough to keep the narrower grid resident; the lanes read a byte
    // map, so a rune batch keeps the threaded rung whatever its queries are worth.
    return bucket <= 1 && engine->symbol == sz_levenshtein_bytes_k && candidates_count >= head->candidates_min
               ? sz_true_k
               : sz_false_k;
}

/** Turns @p counts into the first position of every key, in one block, through a @p block_scan in
 *  32 bits, as the host keeps a round's candidates below 2^31. */
STRINGZILLA_DEVICE void sz_levenshtein_length_offsets_simt_(sz_size_t *counts,
                                                            sz_size_t (*block_scan)(sz_size_t, sz_size_t *, sz_size_t *,
                                                                                    unsigned)) {
    __shared__ sz_size_t scanned[sz_levenshtein_length_keys_simt_k];
    sz_size_t total;
    counts[threadIdx.x] = block_scan(counts[threadIdx.x], scanned, &total, sz_levenshtein_length_keys_simt_k);
}

/** Enqueues the longest-first order of @p candidates into @p storage: the cursors of every length
 *  key, then the order itself. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_order_longest_simt_(
    sz_strings_view_t candidates, sz_size_t *storage, sz_levenshtein_entry_points_simt_t const *entry_points,
    sz_size_t resident_threads, sz_fill_simt_t fill, sz_launch_simt_t launch, sz_stream_t stream) {
    sz_size_t *candidate_order = storage + sz_levenshtein_length_keys_simt_k;
    // The length keys' offsets scan in 32 bits.
    sz_assert_(candidates.count <= 0x7FFFFFFFull);
    // One resident wave of blocks walks the batch, as wider grids would only add tallies to merge.
    sz_size_t const wave = resident_threads / sz_levenshtein_length_keys_simt_k;
    dim3 const grid((unsigned)sz_max_of_two(
        (sz_size_t)1,
        sz_min_of_two(sz_size_divide_round_up(candidates.count, sz_levenshtein_length_keys_simt_k), wave))),
        block(sz_levenshtein_length_keys_simt_k);
    void *counts_arguments[] = {&candidates, &storage};
    void *offsets_arguments[] = {&storage};
    void *scatter_arguments[] = {&candidates, &storage, &candidate_order};
    sz_status_t status = fill(storage, sz_levenshtein_length_keys_simt_k * sizeof(sz_size_t), 0, stream);
    if (status == sz_success_k) status = launch(entry_points->length_counts, grid, block, counts_arguments, 0, stream);
    if (status == sz_success_k)
        status = launch(entry_points->length_offsets, dim3(1), block, offsets_arguments, 0, stream);
    if (status == sz_success_k)
        status = launch(entry_points->length_scatter, grid, block, scatter_arguments, 0, stream);
    return status;
}

/** Enqueues one pass of the bucket of long @p queries over all of @p candidates in slices of
 *  @p layout , the tiled one handing its longest candidates, which @p batch draws first, the most
 *  blocks each, and doubling its slices from there. A pair spread over several blocks goes through
 *  @p launch_cooperative , so every producer stays resident. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_long_pass_simt_(
    sz_levenshtein_engine_t const *engine, sz_strings_view_t const *candidates, sz_levenshtein_length_bucket_t queries,
    sz_levenshtein_long_layout_simt_t layout, sz_levenshtein_long_arguments_simt_t batch, sz_size_t *distances,
    sz_ptr_t workspace, sz_levenshtein_entry_points_simt_t const *entry_points, sz_fill_simt_t fill,
    sz_launch_simt_t launch, sz_launch_simt_t launch_cooperative, sz_stream_t stream) {
    sz_levenshtein_head_simt_t const *const head = (sz_levenshtein_head_simt_t const *)engine->tables.host;
    sz_levenshtein_engine_t launched = sz_levenshtein_engine_on_device_(engine);
    sz_strings_view_t launched_candidates = *candidates;
    // A pair's wavefront is as wide as its tile-columns, so this many pairs fill the device alone.
    sz_size_t const spread = sz_size_divide_round_up(layout.progress_cells,
                                                     sz_levenshtein_tiled_warps_per_block_simt_k);
    sz_size_t const filling = layout.tiled && head->tiled_cooperative
                                  ? sz_max_of_two((sz_size_t)1, head->tiled_resident / spread)
                                  : layout.pairs;
    batch.scratch_stride = layout.scratch_stride, batch.progress_cells = layout.progress_cells;
    batch.progress_offset = layout.scratch_stride * layout.pairs;
    sz_size_t const query_chunk = sz_min_of_two(queries.count, layout.pairs);
    for (sz_size_t query = 0; query < queries.count;) {
        sz_size_t const query_count = sz_min_of_two(queries.count - query, query_chunk);
        sz_size_t const candidates_max = layout.pairs / query_count;
        sz_size_t candidates_chunk = layout.tiled ? sz_min_of_two(candidates_max,
                                                                  sz_max_of_two((sz_size_t)1, filling / query_count))
                                                  : candidates_max;
        batch.query_first = queries.offset + query;
        for (sz_size_t candidate = 0; candidate < candidates->count;) {
            batch.candidate_first = candidate;
            batch.candidate_count = sz_min_of_two(candidates->count - candidate, candidates_chunk);
            batch.pair_count = query_count * batch.candidate_count;
            void *arguments[] = {&launched, &launched_candidates, &distances, &workspace, &batch};
            sz_status_t status;
            if (layout.tiled) {
                status = fill(workspace + batch.progress_offset,
                              batch.pair_count * layout.progress_cells * sizeof(sz_u32_t), 0, stream);
                if (status != sz_success_k) return status;
                sz_size_t const blocks = head->tiled_cooperative && batch.pair_count < head->tiled_resident
                                             ? sz_min_of_two(spread, head->tiled_resident / batch.pair_count)
                                             : 1;
                status = (blocks == 1 ? launch : launch_cooperative)(
                    entry_points->tiled, dim3((unsigned)blocks, (unsigned)batch.pair_count, 1),
                    dim3((unsigned)head->tiled_per_block, 1, 1), arguments, 0, stream);
                candidates_chunk = sz_min_of_two(candidates_max, candidates_chunk * 2);
            }
            else {
                sz_size_t const blocks = sz_size_divide_round_up(batch.pair_count, sz_levenshtein_long_threads_simt_k);
                status = launch(entry_points->long_pairs, dim3((unsigned)blocks, 1, 1),
                                dim3(sz_levenshtein_long_threads_simt_k, 1, 1), arguments, 0, stream);
            }
            if (status != sz_success_k) return status;
            candidate += batch.candidate_count;
        }
        query += query_count;
    }
    return sz_success_k;
}

/** Enqueues every bucket of long queries against all of @p candidates, drawn in @p candidate_order
 *  where it is set: the tiled pass over a byte bucket, then the one-thread pass over the rest. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_launch_long_simt_(
    sz_levenshtein_engine_t const *engine, sz_strings_view_t const *candidates, sz_size_t const *candidate_order,
    sz_size_t *distances, sz_size_t distances_stride, sz_size_t bound, sz_ptr_t workspace,
    sz_levenshtein_entry_points_simt_t const *entry_points, sz_fill_simt_t fill, sz_launch_simt_t launch,
    sz_launch_simt_t launch_cooperative, sz_stream_t stream) {
    sz_levenshtein_head_simt_t const *const head = (sz_levenshtein_head_simt_t const *)engine->tables.host;
    sz_levenshtein_long_arguments_simt_t batch = {};
    batch.distances_stride = distances_stride, batch.bound = bound;
    sz_cptr_t const host = (sz_cptr_t)engine->tables.host, device = (sz_cptr_t)engine->tables.device;
    batch.query_order = (sz_u32_t const *)sz_advance_bytes_const_(device, (sz_cptr_t)head->order - host);
    batch.candidate_order = candidate_order;
    batch.query_offsets = (sz_size_t const *)sz_advance_bytes_const_(device, (sz_cptr_t)head->query_offsets - host);
    batch.query_text = device + (head->query_text - host);
    for (sz_size_t query_bucket = 0; query_bucket != sz_levenshtein_length_buckets_k; ++query_bucket) {
        sz_levenshtein_length_bucket_t const queries = head->long_buckets[query_bucket];
        if (!queries.count) continue;
        batch.tiled = sz_levenshtein_long_tiled_simt_(engine->symbol, queries.length_max);
        sz_status_t status = sz_success_k;
        if (batch.tiled)
            status = sz_levenshtein_long_pass_simt_(
                engine, candidates, queries,
                sz_levenshtein_long_layout_simt_(queries, candidates->count, head->tiled_resident, sz_true_k), batch,
                distances, workspace, entry_points, fill, launch, launch_cooperative, stream);
        if (status == sz_success_k)
            status = sz_levenshtein_long_pass_simt_(
                engine, candidates, queries,
                sz_levenshtein_long_layout_simt_(queries, candidates->count, head->long_resident, sz_false_k), batch,
                distances, workspace, entry_points, fill, launch, launch_cooperative, stream);
        if (status != sz_success_k) return status;
    }
    return sz_success_k;
}

/** Launches every short-query bucket's rung over @p candidates, one grid for the consecutive
 *  buckets sharing an entry point, the threaded rungs drawing them in @p candidate_order, or in the
 *  batch's own order where it is null. A warped rung's tile holds @p warp_tile_rounds candidates
 *  per warp of its block. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_rounds_simt_(sz_levenshtein_engine_t const *engine,
                                                           sz_strings_view_t const *candidates, sz_size_t *distances,
                                                           sz_size_t distances_stride, sz_size_t bound,
                                                           sz_size_t const *candidate_order,
                                                           sz_levenshtein_entry_points_simt_t const *entry_points,
                                                           sz_size_t warp_tile_rounds, sz_launch_simt_t launch,
                                                           sz_stream_t stream) {
    sz_levenshtein_head_simt_t const *const head = (sz_levenshtein_head_simt_t const *)engine->tables.host;
    sz_levenshtein_engine_t const device = sz_levenshtein_engine_on_device_(engine);
    sz_u32_t const *const order = (sz_u32_t const *)sz_advance_bytes_const_(
        device.tables.host, (sz_cptr_t)head->order - (sz_cptr_t)engine->tables.host);
    for (sz_size_t bucket = 0, next = 0; bucket != head->buckets; bucket = next) {
        sz_bool_t const narrow = sz_levenshtein_narrow_simt_(engine, bucket, candidates->count);
        void const *entry_point = sz_levenshtein_entry_point_simt_(entry_points, engine->symbol, bucket);
        // Each row reads its own query's word count, so an entry point's buckets share one grid.
        sz_size_t per_block = head->per_block[bucket];
        for (next = bucket + 1; !narrow && next != head->buckets &&
                                sz_levenshtein_entry_point_simt_(entry_points, engine->symbol, next) == entry_point;
             ++next)
            per_block = sz_max_of_two(per_block, head->per_block[next]);
        sz_size_t const first = head->bucket_offsets[bucket], last = head->bucket_offsets[next];
        if (first == last) continue;

        sz_size_t candidates_per_block = per_block * sz_levenshtein_tile_rounds_simt_k;
        if (narrow) {
            entry_point = entry_points->narrow[bucket];
            per_block = head->narrow_per_block[bucket];
            candidates_per_block = per_block * sz_levenshtein_tile_rounds_simt_k *
                                   sz_levenshtein_lanes_per_thread_simt_(
                                       bucket == 0 ? sz_levenshtein_byte_lanes_symbols_max_simt_k
                                                   : sz_levenshtein_short_lanes_symbols_max_simt_k);
        }
        else if (sz_levenshtein_bucket_words_simt_(bucket) >= sz_levenshtein_gpu_warp_words_min_k)
            candidates_per_block = per_block / sz_levenshtein_gpu_warp_lanes_k * warp_tile_rounds;
        sz_size_t const blocks = sz_size_divide_round_up(candidates->count, candidates_per_block);

        for (sz_size_t row = first; row < last; row += sz_levenshtein_gpu_grid_rows_max_k) {
            sz_size_t const rows = sz_min_of_two(last - row, (sz_size_t)sz_levenshtein_gpu_grid_rows_max_k);
            sz_status_t const launched = sz_levenshtein_launch_simt_(
                entry_point, blocks, rows, per_block, device, order + row, *candidates, distances, distances_stride,
                bound, candidate_order, launch, stream);
            if (launched != sz_success_k) return launched;
        }
    }
    return sz_success_k;
}

/** Whether a round over @p candidates_count candidates launches a threaded rung, which draws
 *  them in the longest-first order. */
STRINGZILLA_INLINE sz_bool_t sz_levenshtein_threaded_simt_(sz_levenshtein_engine_t const *engine,
                                                           sz_size_t candidates_count) {
    sz_levenshtein_head_simt_t const *const head = (sz_levenshtein_head_simt_t const *)engine->tables.host;
    for (sz_size_t bucket = 0; bucket != head->buckets; ++bucket)
        if (head->bucket_offsets[bucket] != head->bucket_offsets[bucket + 1] &&
            sz_levenshtein_bucket_words_simt_(bucket) < sz_levenshtein_gpu_warp_words_min_k &&
            !sz_levenshtein_narrow_simt_(engine, bucket, candidates_count))
            return sz_true_k;
    return sz_false_k;
}

/** Bytes a round over @p candidates_count candidates takes from the caller's workspace: the
 *  longest-first order, which @p order_bytes reports alone, then the long queries' scratch. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_workspace_simt_(sz_levenshtein_engine_t const *engine,
                                                              sz_size_t candidates_count, sz_size_t *order_bytes,
                                                              sz_size_t *workspace_bytes) {
    sz_levenshtein_head_simt_t const *const head = (sz_levenshtein_head_simt_t const *)engine->tables.host;
    *order_bytes = 0, *workspace_bytes = 0;
    if (!candidates_count || !engine->count) return sz_success_k;
    sz_bool_t const long_queries = head->bucket_offsets[head->buckets] != engine->count ? sz_true_k : sz_false_k;
    if (long_queries && !head->long_resident) return sz_device_code_mismatch_k;
    if (candidates_count > 1 && (long_queries || sz_levenshtein_threaded_simt_(engine, candidates_count))) {
        // The length keys' offsets scan in 32 bits.
        if (candidates_count > 0x7FFFFFFFu) return sz_unexpected_dimensions_k;
        *order_bytes = sz_levenshtein_align64_((sz_levenshtein_length_keys_simt_k + candidates_count) *
                                               sizeof(sz_size_t));
    }
    sz_size_t scratch_bytes = 0;
    for (sz_size_t bucket = 0; long_queries && bucket != sz_levenshtein_length_buckets_k; ++bucket) {
        if (!head->long_buckets[bucket].count) continue;
        sz_levenshtein_length_bucket_t const queries = head->long_buckets[bucket];
        if (sz_levenshtein_long_tiled_simt_(engine->symbol, queries.length_max)) {
            if (!head->tiled_resident) return sz_device_code_mismatch_k;
            scratch_bytes = sz_max_of_two(
                scratch_bytes,
                sz_levenshtein_long_layout_simt_(queries, candidates_count, head->tiled_resident, sz_true_k).bytes);
        }
        scratch_bytes = sz_max_of_two(
            scratch_bytes,
            sz_levenshtein_long_layout_simt_(queries, candidates_count, head->long_resident, sz_false_k).bytes);
    }
    if (scratch_bytes > STRINGZILLA_SIZE_MAX - *order_bytes) return sz_unexpected_dimensions_k;
    *workspace_bytes = *order_bytes + scratch_bytes;
    return sz_success_k;
}

/** Checks a round's arguments against @p engine and the current device, reporting the entries from
 *  one query's distances to the next one's, and the bytes the longest-first order takes of
 *  @p workspace . */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_distances_check_simt_(
    sz_levenshtein_engine_t const *engine, sz_strings_view_t const *candidates, sz_size_t const *distances,
    sz_size_t distances_stride, void const *workspace, sz_size_t workspace_bytes,
    sz_memory_accessible_simt_t memory_accessible, sz_strings_accessible_simt_t strings_accessible,
    sz_size_t *distances_stride_entries, sz_size_t *order_bytes) {
    sz_status_t status = sz_stride_entries_(distances_stride, sizeof(sz_size_t), candidates->count,
                                            distances_stride_entries);
    *order_bytes = 0;
    if (status != sz_success_k) return status;
    if (candidates->count == 0 || engine->count == 0) return sz_success_k;
    if (engine->count > 1 &&
        *distances_stride_entries > (STRINGZILLA_SIZE_MAX - candidates->count) / (engine->count - 1))
        return sz_unexpected_dimensions_k;
    if ((engine->count - 1) * *distances_stride_entries + candidates->count > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t))
        return sz_unexpected_dimensions_k;

    if (!memory_accessible(engine->tables.device, engine->tables.bytes)) return sz_device_memory_mismatch_k;
    sz_size_t const distances_bytes = ((engine->count - 1) * *distances_stride_entries + candidates->count) *
                                      sizeof(sz_size_t);
    if (!memory_accessible(distances, distances_bytes)) return sz_device_memory_mismatch_k;
    if (!strings_accessible(candidates)) return sz_device_memory_mismatch_k;

    sz_size_t required_bytes;
    status = sz_levenshtein_workspace_simt_(engine, candidates->count, order_bytes, &required_bytes);
    if (status != sz_success_k) return status;
    if (required_bytes && (!workspace || workspace_bytes < required_bytes)) return sz_unexpected_dimensions_k;
    if (required_bytes && !memory_accessible(workspace, workspace_bytes)) return sz_device_memory_mismatch_k;
    if (required_bytes && (sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_success_k;
}

/** Enqueues one checked round over the tier's @p entry_points on the current device: the
 *  longest-first order where a rung will draw through it, the short-query rungs, then the long
 *  queries, all in the caller's @p workspace . */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_distances_launch_simt_(
    sz_levenshtein_engine_t const *engine, sz_strings_view_t const *candidates, sz_size_t *distances,
    sz_size_t distances_stride_entries, sz_size_t bound, void *workspace, sz_size_t order_bytes,
    sz_levenshtein_entry_points_simt_t const *entry_points, sz_size_t resident_threads, sz_size_t warp_tile_rounds,
    sz_fill_simt_t fill, sz_launch_simt_t launch, sz_launch_simt_t launch_cooperative, sz_stream_t stream) {
    sz_size_t *candidate_order = STRINGZILLA_NULL;
    sz_status_t status = sz_success_k;
    if (candidates->count == 0 || engine->count == 0) return sz_success_k;
    if (order_bytes) {
        status = sz_levenshtein_order_longest_simt_(*candidates, (sz_size_t *)workspace, entry_points, resident_threads,
                                                    fill, launch, stream);
        candidate_order = (sz_size_t *)workspace + sz_levenshtein_length_keys_simt_k;
    }
    if (status == sz_success_k)
        status = sz_levenshtein_rounds_simt_(engine, candidates, distances, distances_stride_entries, bound,
                                             candidate_order, entry_points, warp_tile_rounds, launch, stream);
    if (status != sz_success_k) return status;
    sz_levenshtein_head_simt_t const *const head = (sz_levenshtein_head_simt_t const *)engine->tables.host;
    if (head->bucket_offsets[head->buckets] == engine->count) return sz_success_k;
    return sz_levenshtein_launch_long_simt_(engine, candidates, candidate_order, distances, distances_stride_entries,
                                            bound, (sz_ptr_t)workspace + order_bytes, entry_points, fill, launch,
                                            launch_cooperative, stream);
}

#pragma endregion Launches

#ifdef __cplusplus
}
#endif
#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_LEVENSHTEIN_SIMT_CUH_
