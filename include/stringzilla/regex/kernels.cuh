/**
 *  @file include/stringzilla/regex/kernels.cuh
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief StringZilla's own launch bodies over the walks of <tt>regex/simt.cuh</tt>, and the host
 *      side of their launches, which products never include, as only the <tt>cuda.cuh</tt> and
 *      <tt>rocm.cuh</tt> beside this file launch them, handing over their own runtime steps.
 *
 *  No verb allocates, joins, reads back or writes the engine: a call runs out of the caller's
 *  workspace, whose size sets the segments it holds, each a power of two of chunks. The host fills
 *  every size from that capacity and the device writes the input position count to the plan.
 *  The overflow word reports any positions beyond that capacity. A PikeVM pass with no pending
 *  candidates skips its walks. Lookarounds sweep the segments before matching begins.
 */
#ifndef STRINGZILLA_REGEX_KERNELS_CUH_
#define STRINGZILLA_REGEX_KERNELS_CUH_

#include "stringzilla/regex/simt.cuh" // `sz_regex_round_simt_t`

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

#ifdef __cplusplus
extern "C" {
#endif

/*  The bodies each generation's own kernels wrap, which read @c blockIdx, declare @c __shared__
 *  and drive the multi-launch rounds each vendor's host side sizes; the walks of
 *  <tt>regex/simt.cuh</tt> do the walking. */
#pragma region Kernels

/** Scans the tile @p ticket hands the block in place, as @c sz_substrings_scan_tile_simt_ does,
 *  seeded by the totals the tiles before it publish in @p states and @p look_back reads, so one
 *  launch makes a whole scan, unless a non-null @p gate reads zero;
 *  either way it clears @p stale, the states the next scan takes. */
STRINGZILLA_DEVICE void sz_regex_scan_tile_simt_(sz_size_t *values, sz_size_t count, sz_size_t elements_per_tile,
                                                 sz_size_t *chain, sz_u64_t *states, sz_u64_t *stale,
                                                 sz_u32_t const *gate,
                                                 sz_size_t (*block_scan)(sz_size_t, sz_size_t *, sz_size_t *, unsigned),
                                                 sz_size_t (*block_sum)(sz_size_t, sz_size_t *, unsigned),
                                                 sz_size_t (*ticket)(sz_size_t *, sz_size_t),
                                                 sz_size_t (*look_back)(sz_u64_t *, sz_size_t, sz_size_t)) {
    __shared__ sz_size_t shared[sz_regex_threads_per_block_simt_k];
    sz_size_t const tiles = sz_size_divide_round_up(count, elements_per_tile);
    sz_size_t tile, begin, end, running = 0, first;
    tile = ticket(chain, tiles);
    if (tile == STRINGZILLA_SIZE_MAX) return;
    begin = tile * elements_per_tile;
    end = sz_min_of_two(begin + elements_per_tile, count);
    for (first = tile * blockDim.x + threadIdx.x; first < sz_chain_tiles_max_k; first += tiles * blockDim.x)
        stale[first] = 0;
    // A closed gate leaves the values alone; the last tile still frees the chain for the next scan.
    if (gate && !*gate && tile + 1 == tiles && threadIdx.x == 0) *chain = 0;
    if (gate && !*gate) return;
    for (first = begin + threadIdx.x; first < end; first += blockDim.x) running += values[first];
    running = block_sum(running, shared, sz_regex_threads_per_block_simt_k);
    // The look-back ends in the barrier that frees `shared` for the scans after it.
    running = look_back(states, tile, running);
    if (tile + 1 == tiles && threadIdx.x == 0) *chain = 0;
    for (first = begin; first < end; first += blockDim.x) {
        sz_size_t const index = first + threadIdx.x;
        sz_size_t const value = index < end ? values[index] : 0;
        sz_size_t total = 0;
        sz_size_t const exclusive = block_scan(value, shared, &total, sz_regex_threads_per_block_simt_k);
        if (index < end) values[index] = running + exclusive;
        running += total;
    }
}

/** Writes the call's plan: how many slots of the tape pass the @p segments segments of
 *  @p segment_slots slots the workspace spans into @p overflow, and each segment's @p extents, none
 *  of them spanning a chunk where the corpus passes the workspace. */
STRINGZILLA_DEVICE void sz_regex_plan_simt_(sz_strings_view_t haystacks, sz_regex_extent_simt_t *extents,
                                            sz_size_t segment_slots, sz_size_t segments, sz_size_t *overflow) {
    sz_size_t const capacity = segments * segment_slots;
    sz_size_t const slots_count = sz_regex_first_slot_simt_(haystacks, haystacks.count);
    sz_size_t segment = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (segment == 0) *overflow = slots_count > capacity ? slots_count - capacity : 0;
    for (; segment < segments; segment += (sz_size_t)gridDim.x * blockDim.x) {
        sz_size_t const begin = segment * segment_slots;
        sz_size_t const end = slots_count > capacity
                                  ? begin
                                  : sz_max_of_two(sz_min_of_two(begin + segment_slots, slots_count), begin);
        extents[segment].slots_count = slots_count, extents[segment].segment_end = end;
        extents[segment].chunks_count = sz_size_divide_round_up(end - begin, sz_regex_positions_per_chunk_k);
        extents[segment].rounds = sz_regex_rounds_count_simt_(extents[segment].chunks_count);
    }
}

/** Whether a kernel of @p round runs: its segment spans a chunk of the corpus and its gate, when
 *  set, is open. */
STRINGZILLA_DEVICE sz_bool_t sz_regex_round_live_simt_(sz_regex_round_simt_t const *round) {
    return (sz_bool_t)(round->extent->chunks_count != 0 && (!round->gate || *round->gate));
}

/** The window the captures of @p round split into chunks: the smallest power of two of slots that
 *  holds the corpus from the segment's start on and a slot per chunk. */
STRINGZILLA_DEVICE sz_size_t sz_regex_window_simt_(sz_regex_round_simt_t const *round) {
    sz_size_t const remaining = round->extent->slots_count - round->segment_begin;
    sz_size_t window = sz_max_of_two(round->captures_chunks, (sz_size_t)1);
    while (window < remaining) window *= 2;
    return window;
}

/** The first window the PikeVM end walks of @p round split into chunks, from the segment's start:
 *  the captures' one, at most the span the host sets, so no walk runs a chunk far alone. */
STRINGZILLA_DEVICE sz_size_t sz_regex_ends_pike_window_simt_(sz_regex_round_simt_t const *round) {
    return sz_min_of_two(sz_regex_window_simt_(round), round->ends_pike_span);
}

/** Slots each captures chunk of @p round spans: twice the window over one chunk fewer, so the
 *  pieces of every long match fit the chunks; none with fewer than two chunks. */
STRINGZILLA_DEVICE sz_size_t sz_regex_captures_width_simt_(sz_regex_round_simt_t const *round) {
    if (round->captures_chunks < 2) return 0;
    return sz_size_divide_round_up(2 * sz_regex_window_simt_(round), round->captures_chunks - 1);
}

/** Adds the candidates the segment of @p round marked past its @p candidates arrays to the overflow
 *  word, and then leaves this segment and every later one of the @p segments @p extents no chunks,
 *  so their kernels retire. */
STRINGZILLA_DEVICE void sz_regex_budget_simt_(sz_regex_round_simt_t round, sz_regex_extent_simt_t *extents,
                                              sz_size_t segments, sz_size_t candidates) {
    sz_size_t const marked = round.extent->chunks_count ? round.chunk_offsets[round.extent->chunks_count] : 0;
    sz_size_t segment;
    if (marked <= candidates) return;
    *round.overflow += marked - candidates;
    for (segment = round.segment; segment != segments; ++segment) extents[segment].chunks_count = 0;
}

/** Copies the PikeVM end walks the last pass left waiting into the plan, gating the next pass, or
 *  past the first window the leaders the last one left walking, gating the next, counted anew. */
STRINGZILLA_DEVICE void sz_regex_gate_simt_(sz_regex_round_simt_t round) {
    if (!round.captures_window) {
        round.plan[sz_regex_plan_waiting_simt_k] = round.counters[sz_regex_ends_pike_parked_counter_simt_k];
        return;
    }
    round.plan[sz_regex_plan_sliding_simt_k] = round.counters[sz_regex_captures_paused_counter_simt_k];
    round.counters[sz_regex_captures_paused_counter_simt_k] = 0;
}

/**
 *  @brief Bounds the set each chunk's walk of the round's flow hands downstream, one thread per
 *      chunk in each thread's share of the walks.
 *
 *  The bound is exact where the walk starts at its haystack's edge or at the segment's, from the
 *  set the segment edge keeps, else the set handed on from the least input, kept in @c handoffs,
 *  and the undecided elements the set handed on from every input adds.
 *
 *  Downstream is left for positions and lookahead passes, right for lookbehind passes. While more
 *  elements stay undecided than a composition holds, the walk starts further upstream, never past
 *  the segment's edge; past @ref sz_regex_widening_bytes_simt_k it marks the chunk wide, one past a
 *  composition, for the pieces kernel.
 */
STRINGZILLA_DEVICE void sz_regex_bound_simt_(sz_regex_engine_t const *engine, sz_strings_view_t haystacks,
                                             sz_regex_round_simt_t const *round, sz_bool_t dfa) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const width = (sz_size_t)1 << round->chunk_shift, stride = round->set_words;
    sz_bool_t const backward = (sz_bool_t)(round->flow != sz_regex_flow_behind_simt_k);
    sz_size_t const words = sz_regex_flow_words_simt_(engine, round);
    sz_regex_pike_simt_t pike;
    sz_regex_table_simt_t table;
    sz_u64_t *sets;
    sz_size_t chunk;
    // Every thread stages the body's rows before any leaves.
    if (dfa)
        table = sz_regex_stage_simt_(engine, round, engine->bodies[round->body].rows,
                                     round->body_states * (engine->classes_count + 1));
    if (thread >= round->walks_count) return;
    pike = sz_regex_pike_carve_simt_(round, thread, engine), pike.slots_count = 0;
    sets = (sz_u64_t *)sz_advance_bytes_(round->walks, thread * round->walk_bytes + round->walk_sets);
    for (chunk = thread; chunk < round->extent->chunks_count; chunk += round->walks_count) {
        sz_size_t const low = round->segment_begin + chunk * width;
        sz_size_t const high = sz_min_of_two(low + width, round->extent->segment_end);
        sz_regex_undecided_simt_t *const undecided = round->undecided + chunk;
        sz_u64_t *const handoff = round->handoffs + chunk * stride;
        sz_u64_t const *kept;
        sz_regex_haystack_simt_t haystack;
        sz_size_t begin, end, from, to, edge, span, word, count;
        sz_u64_t *result, bits;
        undecided->count = 0;
        if (!sz_regex_flow_handing_simt_(haystacks, round, low, high, &haystack)) continue;
        sz_regex_flow_piece_simt_(engine, round, &haystack, low, high, &begin, &end);
        from = backward ? end : begin, to = backward ? begin : end;
        kept = sz_regex_flow_edge_simt_(engine, round, &haystack, &edge);
        for (span = width;; span *= 2) {
            sz_bool_t const exact = (sz_bool_t)(from == edge);
            if (exact && kept)
                for (word = 0; word != words; ++word) sets[word] = kept[word];
            else if (exact) sz_regex_flow_start_simt_(engine, round, sets);
            else sz_regex_flow_least_simt_(engine, round, sets);
            result = sz_regex_flow_walk_simt_(engine, round, &pike, &table, &haystack, from, to, sets, sets + stride,
                                              sz_false_k, dfa);
            for (word = 0; word != words; ++word) handoff[word] = result[word];
            if (exact) break;
            sz_regex_flow_every_simt_(engine, round, sets);
            result = sz_regex_flow_walk_simt_(engine, round, &pike, &table, &haystack, from, to, sets, sets + stride,
                                              sz_false_k, dfa);
            for (word = 0, count = 0; word != words; ++word)
                count += (sz_size_t)sz_u64_popcount_simt_(result[word] & ~handoff[word]);
            // A body's DFA holds one state, so one it reaches from every state is the answer.
            if (round->body != sz_regex_none_simt_k && count == 1) {
                for (word = 0; word != words; ++word) handoff[word] = result[word];
                break;
            }
            if (count <= sz_regex_undecided_simt_k) {
                for (word = 0, count = 0; word != words; ++word)
                    for (bits = result[word] & ~handoff[word]; bits; bits &= bits - 1)
                        undecided->indices[count++] = (sz_u32_t)(word * 64 + sz_u64_ctz_simt_(bits));
                undecided->count = (sz_u32_t)count;
                break;
            }
            if (span >= sz_regex_widening_bytes_simt_k) {
                undecided->count = sz_regex_undecided_simt_k + 1;
                break;
            }
            // More elements stay undecided than a composition holds, so the walk starts further up.
            if (backward)
                from = edge - from > span ? sz_regex_flow_align_simt_(engine, round, &haystack, from + span) : edge;
            else from = from - edge > span ? sz_regex_flow_align_simt_(engine, round, &haystack, from - span) : edge;
        }
    }
}

/**
 *  @brief Settles every wide chunk of the round's flow as @ref sz_regex_prime_pieces_simt_
 *      settles priming, one thread per run of unsettled chunks holding one in each thread's share
 *      of the walks.
 *
 *  The run's most upstream wide chunk walks its haystack downstream from the nearest exact set
 *  upstream of it: a settled chunk's handoff, or the set the segment edge keeps, so no walk leaves
 *  its segment. It writes the exact handoff of every chunk it passes down to the run's most
 *  downstream wide one, which then holds nothing undecided, and the chunks past them compose onto
 *  those handoffs as onto any settled chunk's.
 */
STRINGZILLA_DEVICE void sz_regex_bound_pieces_simt_(sz_regex_engine_t const *engine, sz_strings_view_t haystacks,
                                                    sz_regex_round_simt_t const *round, sz_bool_t dfa) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const width = (sz_size_t)1 << round->chunk_shift, stride = round->set_words;
    sz_bool_t const backward = (sz_bool_t)(round->flow != sz_regex_flow_behind_simt_k);
    sz_size_t const words = sz_regex_flow_words_simt_(engine, round);
    sz_regex_pike_simt_t pike;
    sz_regex_table_simt_t table;
    sz_u64_t *sets;
    sz_size_t chunk;
    // Every thread stages the body's rows before any leaves.
    if (dfa)
        table = sz_regex_stage_simt_(engine, round, engine->bodies[round->body].rows,
                                     round->body_states * (engine->classes_count + 1));
    if (thread >= round->walks_count) return;
    pike = sz_regex_pike_carve_simt_(round, thread, engine), pike.slots_count = 0;
    sets = (sz_u64_t *)sz_advance_bytes_(round->walks, thread * round->walk_bytes + round->walk_sets);
    for (chunk = thread; chunk < round->extent->chunks_count; chunk += round->walks_count) {
        sz_size_t const low = round->segment_begin + chunk * width;
        sz_size_t const high = sz_min_of_two(low + width, round->extent->segment_end);
        sz_u64_t const *anchor = STRINGZILLA_NULL;
        sz_u64_t *state = sets, *other = sets + stride, *result;
        sz_regex_haystack_simt_t haystack;
        sz_size_t next, last, previous, walked, begin, end, word;
        sz_bool_t owner = sz_true_k;
        if (round->undecided[chunk].count <= sz_regex_undecided_simt_k) continue;
        sz_regex_flow_handing_simt_(haystacks, round, low, high, &haystack);

        // The upstream anchor, past undecided chunks only, as a wide chunk further up owns the run.
        for (next = backward ? chunk + 1 : chunk - 1;; next = backward ? next + 1 : next - 1) {
            sz_u32_t count;
            if (next == (backward ? round->extent->chunks_count : STRINGZILLA_SIZE_MAX)) {
                anchor = round->handoff_edges + (backward ? round->segment + 1 : round->segment) * stride;
                break;
            }
            count = round->undecided[next].count;
            if (count > sz_regex_undecided_simt_k) {
                owner = sz_false_k;
                break;
            }
            if (count) continue;
            anchor = round->handoffs + next * stride;
            break;
        }
        if (!owner) continue;

        // The run's most downstream wide chunk, where a settled chunk or a haystack edge ends it.
        for (last = chunk, previous = chunk; backward ? previous != 0 : previous + 1 != round->extent->chunks_count;) {
            sz_size_t previous_low, previous_high;
            sz_u32_t count;
            previous = backward ? previous - 1 : previous + 1;
            previous_low = round->segment_begin + previous * width;
            previous_high = sz_min_of_two(previous_low + width, round->extent->segment_end);
            count = round->undecided[previous].count;
            if (!count ||
                (backward ? haystack.first >= previous_low : haystack.first + haystack.length < previous_high))
                break;
            if (count > sz_regex_undecided_simt_k) last = previous;
        }
        for (word = 0; word != words; ++word) state[word] = anchor[word];
        for (walked = next; walked != last;) {
            sz_size_t walked_low, walked_high;
            walked = backward ? walked - 1 : walked + 1;
            walked_low = round->segment_begin + walked * width;
            walked_high = sz_min_of_two(walked_low + width, round->extent->segment_end);
            sz_regex_flow_piece_simt_(engine, round, &haystack, walked_low, walked_high, &begin, &end);
            result = sz_regex_flow_walk_simt_(engine, round, &pike, &table, &haystack, backward ? end : begin,
                                              backward ? begin : end, state, other, sz_false_k, dfa);
            other = result == state ? other : state, state = result;
            for (word = 0; word != words; ++word) round->handoffs[walked * stride + word] = state[word];
            round->undecided[walked].count = 0;
        }
    }
}

/**
 *  @brief Maps the undecided elements each chunk hands on from those its upstream neighbour hands
 *      it, one thread per chunk in each thread's share of the walks.
 *
 *  The map is affine while the neighbour's stay undecided, else the answer, the neighbour past the
 *  segment's edge handing on the set the segment there kept.
 */
STRINGZILLA_DEVICE void sz_regex_affine_simt_(sz_regex_engine_t const *engine, sz_strings_view_t haystacks,
                                              sz_regex_round_simt_t const *round, sz_bool_t dfa) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const width = (sz_size_t)1 << round->chunk_shift, stride = round->set_words;
    sz_bool_t const backward = (sz_bool_t)(round->flow != sz_regex_flow_behind_simt_k);
    sz_size_t const words = sz_regex_flow_words_simt_(engine, round);
    sz_regex_pike_simt_t pike;
    sz_regex_table_simt_t table;
    sz_u64_t *sets;
    sz_size_t chunk;
    // Every thread stages the body's rows before any leaves.
    if (dfa)
        table = sz_regex_stage_simt_(engine, round, engine->bodies[round->body].rows,
                                     round->body_states * (engine->classes_count + 1));
    if (thread >= round->walks_count) return;
    pike = sz_regex_pike_carve_simt_(round, thread, engine), pike.slots_count = 0;
    sets = (sz_u64_t *)sz_advance_bytes_(round->walks, thread * round->walk_bytes + round->walk_sets);
    for (chunk = thread; chunk < round->extent->chunks_count; chunk += round->walks_count) {
        sz_size_t const low = round->segment_begin + chunk * width;
        sz_size_t const high = sz_min_of_two(low + width, round->extent->segment_end);
        sz_regex_undecided_simt_t const *const undecided = round->undecided + chunk;
        sz_regex_affine_simt_t *const affine = round->affines + chunk;
        sz_bool_t const edge = (sz_bool_t)(backward ? chunk + 1 == round->extent->chunks_count : chunk == 0);
        sz_size_t const upstream = backward ? chunk + 1 : chunk - 1;
        sz_u64_t const *known = STRINGZILLA_NULL;
        sz_regex_haystack_simt_t haystack;
        sz_size_t begin, end, from, to, word;
        sz_u32_t row, index;
        sz_u64_t *result;
        if (!undecided->count) continue;
        sz_regex_flow_handing_simt_(haystacks, round, low, high, &haystack);
        sz_regex_flow_piece_simt_(engine, round, &haystack, low, high, &begin, &end);
        from = backward ? end : begin, to = backward ? begin : end;
        if (edge) known = round->handoff_edges + (backward ? round->segment + 1 : round->segment) * stride;
        else if (!round->undecided[upstream].count) known = round->handoffs + upstream * stride;
        for (word = 0; word != words; ++word)
            sets[word] = known ? known[word] : round->handoffs[upstream * stride + word];
        result = sz_regex_flow_walk_simt_(engine, round, &pike, &table, &haystack, from, to, sets, sets + stride,
                                          sz_false_k, dfa);
        affine->fixed = sz_regex_decided_simt_(undecided, result);
        affine->target = known ? sz_regex_none_simt_k : (sz_u32_t)upstream;
        affine->rows_count = known ? 0 : round->undecided[upstream].count;
        for (row = 0; row != affine->rows_count; ++row) {
            index = round->undecided[upstream].indices[row];
            sz_regex_flow_least_simt_(engine, round, sets);
            sets[index / 64] |= (sz_u64_t)1 << (index % 64);
            result = sz_regex_flow_walk_simt_(engine, round, &pike, &table, &haystack, from, to, sets, sets + stride,
                                              sz_false_k, dfa);
            affine->rows[row] = sz_regex_decided_simt_(undecided, result);
        }
    }
}

/** Walks each chunk's pieces from the sets handed to them, one thread per chunk in each thread's
 *  share of the walks, recording where the lookarounds of the round's pass hold. */
STRINGZILLA_DEVICE void sz_regex_looks_simt_(sz_regex_engine_t const *engine, sz_strings_view_t haystacks,
                                             sz_regex_round_simt_t const *round, sz_bool_t dfa) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const width = (sz_size_t)1 << round->chunk_shift, stride = round->set_words;
    sz_bool_t const backward = (sz_bool_t)(round->flow != sz_regex_flow_behind_simt_k);
    sz_size_t const words = sz_regex_flow_words_simt_(engine, round);
    sz_regex_pike_simt_t pike;
    sz_regex_table_simt_t table;
    sz_u64_t *sets;
    sz_size_t chunk;
    // Every thread stages the body's rows before any leaves.
    if (dfa)
        table = sz_regex_stage_simt_(engine, round, engine->bodies[round->body].rows,
                                     round->body_states * (engine->classes_count + 1));
    if (thread >= round->walks_count) return;
    pike = sz_regex_pike_carve_simt_(round, thread, engine), pike.slots_count = 0;
    sets = (sz_u64_t *)sz_advance_bytes_(round->walks, thread * round->walk_bytes + round->walk_sets);
    for (chunk = thread; chunk < round->extent->chunks_count; chunk += round->walks_count) {
        sz_size_t const low = round->segment_begin + chunk * width;
        sz_size_t const high = sz_min_of_two(low + width, round->extent->segment_end);
        sz_size_t index = sz_regex_haystack_at_simt_(haystacks, low, 0), begin, end, word;
        for (; index < haystacks.count; ++index) {
            sz_regex_haystack_simt_t const haystack = sz_regex_haystack_simt_(haystacks, index);
            sz_u64_t const *handed = STRINGZILLA_NULL;
            if (haystack.first >= high) break;
            sz_regex_flow_piece_simt_(engine, round, &haystack, low, high, &begin, &end);
            if (backward && end <= haystack.length)
                handed = chunk + 1 == round->extent->chunks_count ? round->handoff_edges + (round->segment + 1) * stride
                                                                  : round->handoffs + (chunk + 1) * stride;
            else if (!backward && begin)
                handed = chunk == 0 ? round->handoff_edges + round->segment * stride
                                    : round->handoffs + (chunk - 1) * stride;
            if (handed)
                for (word = 0; word != words; ++word) sets[word] = handed[word];
            else sz_regex_flow_start_simt_(engine, round, sets);
            sz_regex_flow_walk_simt_(engine, round, &pike, &table, &haystack, backward ? end : begin,
                                     backward ? begin : end, sets, sets + stride, sz_true_k, dfa);
        }
    }
}

/**
 *  @brief Marks every unit boundary of one chunk where a match starts, stepping position sets right
 *      to left from the set handed to each piece, as @c sz_regex_mark_positions_serial_ does, or
 *      over folded runes when @p folded, as @c sz_regex_mark_positions_folded_ does.
 *
 *  Each thread keeps two sets in its share of the walks, so a launch takes as many threads as
 *  shares fit and each walks every chunk that many apart.
 */
STRINGZILLA_DEVICE void sz_regex_mark_positions_simt_(sz_regex_engine_t const *engine, sz_strings_view_t haystacks,
                                                      sz_regex_round_simt_t const *round, sz_bool_t folded) {
    sz_size_t const width = (sz_size_t)1 << round->chunk_shift, words = engine->positions_words;
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = round->set_words;
    sz_u64_t *const sets = (sz_u64_t *)sz_advance_bytes_(round->walks, thread * round->walk_bytes);
    sz_size_t chunk;
    if (thread == 0) round->chunk_offsets[round->extent->chunks_count] = 0;
    if (thread >= round->walks_count) return;
    for (chunk = thread; chunk < round->extent->chunks_count; chunk += round->walks_count) {
        sz_size_t const low = round->segment_begin + chunk * width;
        sz_size_t const high = sz_min_of_two(low + width, round->extent->segment_end);
        sz_size_t index = sz_regex_haystack_at_simt_(haystacks, low, 0), word;
        sz_u64_t *const bits = round->starts + (low - round->segment_begin) / 64;
        sz_u32_t marked = 0;
        round->chunk_haystacks[chunk] = index;
        for (word = 0; word != width / 64; ++word) bits[word] = 0;
        for (; index < haystacks.count; ++index) {
            sz_regex_haystack_simt_t const haystack = sz_regex_haystack_simt_(haystacks, index);
            sz_u8_t const *const text = haystack.text;
            sz_size_t const length = haystack.length;
            sz_u64_t const *handed = STRINGZILLA_NULL;
            sz_size_t begin, end;
            sz_u64_t *state, *other;
            sz_utf8_folded_image_t image;
            if (haystack.first >= high) break;
            begin = low > haystack.first ? low - haystack.first : 0;
            end = sz_min_of_two(high - haystack.first, length + 1);
            // A piece running past the chunk takes the set the chunk right of it hands on,
            // past its unit boundary.
            if (end <= length)
                handed = chunk + 1 == round->extent->chunks_count ? round->handoff_edges + (round->segment + 1) * stride
                                                                  : round->handoffs + (chunk + 1) * stride;
            for (word = 0; word != words; ++word) sets[word] = handed ? handed[word] : word == 0;
            state = sz_regex_positions_walk_simt_(engine, round, &haystack, folded,
                                                  end > length ? length : sz_regex_boundary_simt_(text, length, end),
                                                  begin ? begin - 1 : 0, sets, sets + words, bits, low, high);
            if (begin) continue;
            // The start of the haystack takes one more step, over the edge class.
            other = state == sets ? sets + words : sets;
            if (length) sz_regex_unit_after_simt_(folded, text, length, 0, &image);
            sz_regex_positions_step_simt_(engine, state, other, 1,
                                          length ? sz_regex_byte_kind_(sz_regex_image_byte_simt_(&image, 0)) : 0,
                                          sz_regex_looks_at_simt_(&round->looks, haystack.first));
            if (other[0] >> 1 & 1) bits[(haystack.first - low) / 64] |= (sz_u64_t)1 << ((haystack.first - low) % 64);
        }
        for (word = 0; word != width / 64; ++word) marked += (sz_u32_t)sz_u64_popcount_simt_(bits[word]);
        round->chunk_offsets[chunk] = marked;
    }
}

/** Walks every state of a piece's domain over the rest of the piece from the unit its first byte
 *  starts, which ends at @p unit_end, as @c sz_regex_piece_domain_metal_ does, each remembering its
 *  last accepting step as twice the offset its match ends at, plus one inside a letter's folds. */
STRINGZILLA_DEVICE void sz_regex_piece_domain_simt_(sz_regex_table_simt_t const *table, sz_bool_t folded,
                                                    sz_regex_haystack_simt_t const *haystack, sz_size_t piece,
                                                    sz_size_t piece_end, sz_size_t unit_end,
                                                    sz_utf8_folded_image_t *image, sz_u32_t accepts, sz_u32_t count,
                                                    sz_u32_t *set, sz_u32_t *lasts, sz_u32_t *lasts_offsets) {
    sz_size_t position = piece;
    sz_u32_t byte = 1, index;
    for (;; ++byte) {
        sz_u32_t byte_column;
        sz_bool_t alive = sz_false_k;
        if (byte == image->length) {
            position = unit_end, byte = 0;
            if (position == piece_end) return;
            unit_end = sz_regex_unit_after_simt_(folded, haystack->text, haystack->length, position, image);
        }
        byte_column = (byte ? 0 : sz_regex_block_at_simt_(table, haystack->first + position)) +
                      table->classes[sz_regex_image_byte_simt_(image, byte)];
#pragma unroll sz_regex_priming_states_simt_k
        for (index = 0; index != sz_regex_priming_states_simt_k; ++index) {
            if (index >= count || !set[index]) continue;
            set[index] = sz_regex_move_simt_(table, set[index], byte_column);
            if (set[index] >= accepts)
                lasts[index] = set[index],
                lasts_offsets[index] = (sz_u32_t)((byte ? unit_end : position) - piece) * 2 + (byte != 0);
            alive = (sz_bool_t)(alive || set[index]);
        }
        if (!alive) return;
    }
}

/** The state the piece of a lane leaves when the walk enters it in @p state over its first
 *  @p column, with the last accept on the way and its doubled offset into the piece, all zero when
 *  the entered state is none of the domain's, as @c sz_regex_piece_exit_metal_ finds them. */
STRINGZILLA_DEVICE void sz_regex_piece_exit_simt_(sz_regex_table_simt_t const *table, sz_u32_t state, sz_u32_t column,
                                                  sz_u32_t count, sz_u32_t const *domain, sz_u32_t const *set,
                                                  sz_u32_t const *lasts, sz_u32_t const *lasts_offsets, sz_u32_t *exit,
                                                  sz_u32_t *turn_last, sz_u32_t *turn_offset) {
    sz_u32_t const entered = sz_regex_move_simt_(table, state, column);
    sz_u32_t index;
#pragma unroll sz_regex_priming_states_simt_k
    for (index = 0; index != sz_regex_priming_states_simt_k; ++index)
        if (index < count && entered && domain[index] == entered)
            *exit = set[index], *turn_last = lasts[index], *turn_offset = lasts_offsets[index];
}

/**
 *  @brief Walks a walk in @p state on from unit boundary @p at of @p haystack as one warp, each
 *      lane taking the next piece of the haystack in turn, the pieces of whole units when
 *      @p folded, until it dies, ends its haystack, or would read the lookaround table past its
 *      window, as @c sz_regex_piece_walk_metal_ does.
 *
 *  Lane @c turn 's answers reach every lane by a shuffle down to lane zero and a broadcast, the two
 *  cross-lane steps each vendor binds.
 *
 *  @return Whether it paused at the window's end, @p at holding the boundary; @p last takes its
 *      last accepting state, if any, @p last_end where that match ends, and @p inside whether that
 *      is inside the folds of the letter before.
 */
STRINGZILLA_DEVICE sz_bool_t sz_regex_piece_walk_simt_(
    sz_regex_engine_t const *engine, sz_regex_round_simt_t const *round, sz_regex_table_simt_t const *table,
    sz_regex_haystack_simt_t const *haystack, sz_bool_t folded, sz_u32_t *state, sz_size_t *at, sz_u32_t *last,
    sz_size_t *last_end, sz_bool_t *inside, int (*shuffle_down)(int, unsigned), sz_u32_t (*broadcast)(sz_u32_t),
    int (*any)(int)) {
    sz_size_t const columns = sz_regex_stride_(engine->classes_count, engine->lookarounds_count);
    sz_u32_t const accepts = engine->forward_accepts_begin, lane = threadIdx.x % 32;
    sz_u8_t const *const text = haystack->text;
    sz_size_t const length = haystack->length;
    // The pieces end where the window does, at the first unit boundary at or past it.
    sz_size_t const stop = !sz_regex_past_simt_(table->looks, haystack->first + length) ? length
                           : folded ? sz_regex_boundary_simt_(text, length, table->looks->end - haystack->first)
                                    : table->looks->end - haystack->first;
    sz_size_t last_at, stepped;
    while (*state != 0) {
        sz_u32_t domain[sz_regex_priming_states_simt_k], set[sz_regex_priming_states_simt_k];
        sz_u32_t lasts[sz_regex_priming_states_simt_k], lasts_offsets[sz_regex_priming_states_simt_k];
        sz_u32_t column = 0, domain_count = 0, index, turn;
        sz_size_t piece, piece_end, unit_end, round_at;
        sz_utf8_folded_image_t image;
        int wide = 0;
        if (sz_regex_past_simt_(table->looks, haystack->first + *at)) return sz_true_k;
        if (*at == length) {
            *state = sz_regex_step_edge_simt_(table, *state, haystack->first + *at);
            if (*state >= accepts) *last = *state, *last_end = length, *inside = sz_false_k;
            break;
        }
        piece = sz_regex_piece_simt_(folded, haystack, *at, lane, stop);
        piece_end = sz_regex_piece_simt_(folded, haystack, *at, lane + 1, stop), unit_end = piece;
        if (piece < piece_end) {
            unit_end = sz_regex_unit_after_simt_(folded, text, length, piece, &image);
            column = sz_regex_block_at_simt_(table, haystack->first + piece) +
                     table->classes[sz_regex_image_byte_simt_(&image, 0)];
        }
        if (piece < piece_end && lane == 0) {
            domain[0] = sz_regex_move_simt_(table, *state, column);
            domain_count = domain[0] != 0;
        }
        else if (piece < piece_end) {
            domain_count = round->forward_images[column];
            wide = domain_count > sz_regex_priming_states_simt_k;
            for (index = 0; !wide && index != domain_count; ++index)
                domain[index] = round->forward_images[columns + column * sz_regex_priming_states_simt_k + index];
        }
        if (any(wide)) {
            sz_size_t const reach = sz_regex_piece_simt_(folded, haystack, *at, 32, stop);
            last_at = *last_end + *inside;
            while (lane == 0 && *state != 0 && *at != reach)
                *at = sz_regex_advance_simt_(table, folded, haystack, *at, reach, accepts, state, last, last_end,
                                             &last_at, &stepped);
            *state = broadcast(*state), *last = broadcast(*last);
            *inside = (sz_bool_t)broadcast((sz_u32_t)(*last_end != last_at));
            *last_end = (sz_size_t)broadcast((sz_u32_t)*last_end) |
                        ((sz_size_t)broadcast((sz_u32_t)(*last_end >> 32)) << 32);
            *at = *state ? reach : *at;
            continue;
        }

        // Every state of the domain walks the piece on its own, remembering its last accepting
        // step, the first folded byte already stepped into the domain.
#pragma unroll sz_regex_priming_states_simt_k
        for (index = 0; index != sz_regex_priming_states_simt_k; ++index) {
            set[index] = index < domain_count ? domain[index] : 0, lasts_offsets[index] = 0;
            lasts[index] = set[index] >= accepts ? set[index] : 0;
        }
        if (piece < piece_end)
            sz_regex_piece_domain_simt_(table, folded, haystack, piece, piece_end, unit_end, &image, accepts,
                                        domain_count, set, lasts, lasts_offsets);

        // The lanes settle in turn, each from the state the one before it left.
        round_at = *at;
        for (turn = 0; turn != 32 && *state != 0; ++turn) {
            sz_size_t const turn_piece = sz_regex_piece_simt_(folded, haystack, round_at, turn, stop);
            sz_size_t const turn_end = sz_regex_piece_simt_(folded, haystack, round_at, turn + 1, stop);
            sz_u32_t exit = 0, turn_last = 0, turn_offset = 0;
            if (turn_piece >= turn_end) break;
            if (lane == turn)
                sz_regex_piece_exit_simt_(table, *state, column, domain_count, domain, set, lasts, lasts_offsets, &exit,
                                          &turn_last, &turn_offset);
            *state = broadcast((sz_u32_t)shuffle_down((int)exit, turn));
            turn_last = broadcast((sz_u32_t)shuffle_down((int)turn_last, turn));
            turn_offset = broadcast((sz_u32_t)shuffle_down((int)turn_offset, turn));
            if (turn_last)
                *last = turn_last, *last_end = turn_piece + turn_offset / 2, *inside = (sz_bool_t)(turn_offset % 2);
            *at = turn_end;
        }
    }
    return sz_false_k;
}

/**
 *  @brief Walks every link or group handed to a warp on to its end, one warp each, as
 *      @ref sz_regex_piece_walk_simt_ walks it and @c sz_regex_continue_metal_kernel_ does.
 *
 *  A walk whose next step would read the lookaround table past its window pauses there, which its
 *  continuation keeps, counted; any other ends with a zero state.
 */
STRINGZILLA_DEVICE void sz_regex_continue_simt_(sz_regex_engine_t const *engine, sz_strings_view_t haystacks,
                                                sz_regex_round_simt_t const *round, sz_bool_t folded,
                                                int (*shuffle_down)(int, unsigned), sz_u32_t (*broadcast)(sz_u32_t),
                                                int (*any)(int)) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(engine, round, engine->forward_rows, round->forward_cells);
    sz_regex_continuation_simt_t *const continuations = (sz_regex_continuation_simt_t *)round->links_next;
    sz_u32_t const count = round->counters[sz_regex_handed_counter_simt_k];
    sz_u32_t const lane = threadIdx.x % 32, warps = gridDim.x * (blockDim.x / 32);
    sz_u32_t item = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; item < count; item += warps) {
        sz_regex_continuation_simt_t const continuation = continuations[item];
        sz_regex_haystack_simt_t const haystack = sz_regex_haystack_simt_(
            haystacks, sz_regex_haystack_at_simt_(haystacks, continuation.slot, 0));
        sz_u32_t state = continuation.state, last = 0;
        sz_size_t at = continuation.slot - haystack.first, last_end = 0;
        sz_bool_t inside = sz_false_k;
        sz_bool_t const paused = sz_regex_piece_walk_simt_(engine, round, &table, &haystack, folded, &state, &at, &last,
                                                           &last_end, &inside, shuffle_down, broadcast, any);
        if (lane != 0) continue;
        if (last) {
            sz_regex_result_simt_t *const walked = sz_regex_walked_simt_(round, continuation.link);
            walked->pattern = sz_regex_pattern_simt_(engine, last, inside), walked->end = haystack.first + last_end;
        }
        continuations[item].state = paused ? state : 0;
        if (paused)
            continuations[item].slot = haystack.first + at,
            atomicAdd(round->counters + sz_regex_paused_counter_simt_k, 1u);
    }
}

/**
 *  @brief One round of pointer doubling over the chunks' affine maps: each composes its own with
 *      the maps a round's hops upstream until one is answered.
 *
 *  The last round adds the answer to the chunk's handoff and keeps the handoff of the segment's
 *  last chunk downstream for the segment beyond.
 */
STRINGZILLA_DEVICE void sz_regex_affine_double_simt_(sz_regex_round_simt_t round) {
    sz_bool_t const even = (sz_bool_t)(round.step % 2 == 0), last = (sz_bool_t)(round.step + 1 == round.extent->rounds);
    sz_bool_t const backward = (sz_bool_t)(round.flow != sz_regex_flow_behind_simt_k);
    sz_regex_affine_simt_t const *source = even ? round.affines : round.affines_next;
    sz_regex_affine_simt_t *target = even ? round.affines_next : round.affines;
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_regex_undecided_simt_t const *const undecided = round.undecided + chunk;
        sz_u64_t *const handoff = round.handoffs + chunk * round.set_words;
        sz_regex_affine_simt_t affine;
        sz_u64_t rows[sz_regex_undecided_simt_k];
        sz_u32_t hop, row, index;
        sz_size_t word;
        if (undecided->count) {
            affine = source[chunk];
            for (hop = 1; hop != sz_regex_round_hops_simt_k && affine.target != sz_regex_none_simt_k; ++hop) {
                sz_regex_affine_simt_t const *const next = source + affine.target;
                affine.fixed |= sz_regex_apply_simt_(affine.rows, next->fixed);
                for (row = 0; next->target != sz_regex_none_simt_k && row != next->rows_count; ++row)
                    rows[row] = sz_regex_apply_simt_(affine.rows, next->rows[row]);
                for (row = 0; next->target != sz_regex_none_simt_k && row != next->rows_count; ++row)
                    affine.rows[row] = rows[row];
                affine.target = next->target, affine.rows_count = next->rows_count;
            }
            target[chunk] = affine;
            if (last)
                for (index = 0; index != undecided->count; ++index)
                    if (affine.fixed >> index & 1)
                        handoff[undecided->indices[index] / 64] |= (sz_u64_t)1 << (undecided->indices[index] % 64);
        }
        if (last && chunk == (backward ? 0 : round.extent->chunks_count - 1))
            for (word = 0; word != round.set_words; ++word)
                round.handoff_edges[(backward ? round.segment : round.segment + 1) * round.set_words + word] =
                    handoff[word];
    }
}

/**
 *  @brief Writes the one-byte lookarounds holding at every slot of the round's segment into its
 *      half of the table, negated ones flipped, as @c sz_regex_fill_looks_serial_ does, which the
 *      passes then add their own bits to.
 *
 *  Each block takes a run of slots a tile at a time, its first thread galloping to the haystack of
 *  the tile's first slot from the last tile's, and the threads past that haystack on from it.
 */
STRINGZILLA_DEVICE void sz_regex_fill_singles_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                    sz_regex_round_simt_t round) {
    __shared__ sz_u32_t tables[512];
    __shared__ sz_size_t tile_index;
    __shared__ sz_regex_haystack_simt_t tile_haystack;
    sz_size_t const share = sz_size_divide_round_up(
                                sz_size_divide_round_up(round.extent->segment_end - round.segment_begin, gridDim.x),
                                blockDim.x) *
                            blockDim.x;
    sz_size_t const low = round.segment_begin + blockIdx.x * share;
    sz_size_t const high = sz_min_of_two(low + share, round.extent->segment_end);
    sz_u32_t flipped = 0, index;
    sz_size_t tile;
    for (index = threadIdx.x; index < 512; index += blockDim.x) tables[index] = engine.looks_bytes[1 + index];
    for (index = 0; index != engine.lookarounds_count; ++index)
        if (engine.lookarounds[index].kind & 1) flipped |= (sz_u32_t)sz_regex_look_lookaround_k << index;
    flipped &= engine.looks_bytes[0];
    if (threadIdx.x == 0) tile_index = 0;
    for (tile = low; tile < high; tile += blockDim.x) {
        sz_size_t const slot = tile + threadIdx.x;
        sz_regex_haystack_simt_t haystack;
        sz_size_t position;
        __syncthreads();
        if (threadIdx.x == 0)
            tile_index = sz_regex_haystack_at_simt_(haystacks, tile, tile_index),
            tile_haystack = sz_regex_haystack_simt_(haystacks, tile_index);
        __syncthreads();
        if (slot >= high) continue;
        haystack = tile_haystack;
        if (slot > haystack.first + haystack.length)
            haystack = sz_regex_haystack_simt_(haystacks, sz_regex_haystack_at_simt_(haystacks, slot, tile_index + 1));
        position = slot - haystack.first;
        round.looks.table[slot & round.looks.mask] =
            ((position ? tables[haystack.text[position - 1]] : 0) |
             (position != haystack.length ? tables[256 + haystack.text[position]] : 0)) ^
            flipped;
    }
}

/**
 *  @brief Primes every chunk whose last haystack runs past its right edge, one thread per chunk, as
 *      the Metal kernel does.
 *
 *  It leaves the state in @c entries, or, when priming does not collapse within its reach, the
 *  uncollapsed set and where each of its states would leave the chunk, or, when no column narrows
 *  within its reach, a frontier one wider than a priming set holds for the pieces kernel. The first
 *  chunk's entry also lands in the segment's edge, which priming the segment before reads.
 *
 *  A folded walk's chunk edges move to the next unit boundary, where it steps the
 *  folds of whole units.
 */
STRINGZILLA_DEVICE void sz_regex_prime_chunks_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                    sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(&engine, &round, engine.reverse_rows, round.reverse_cells);
    sz_size_t const width = (sz_size_t)1 << round.chunk_shift, stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_bool_t const folded = (sz_bool_t)(engine.case_sensitivity != sz_cased_k);
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_size_t const low = round.segment_begin + chunk * width;
        sz_size_t const high = sz_min_of_two(low + width, round.extent->segment_end);
        sz_regex_frontier_simt_t *const frontier = round.frontiers + chunk;
        sz_regex_haystack_simt_t haystack;
        sz_u32_t set[sz_regex_priming_states_simt_k], count, state, index, byte, block;
        sz_size_t edge, stop, at;
        frontier->count = 0;
        if (high == round.extent->slots_count) continue;
        haystack = sz_regex_haystack_simt_(haystacks, sz_regex_haystack_at_simt_(haystacks, high - 1, 0));
        if (haystack.first + haystack.length < high) continue;
        edge = folded ? sz_regex_boundary_simt_(haystack.text, haystack.length, high - haystack.first)
                      : high - haystack.first - 1;
        state = folded ? sz_regex_prime_folded_simt_(&engine, &table, round.reverse_images, &haystack, edge,
                                                     sz_regex_priming_bytes_simt_k, set, &count)
                       : sz_regex_prime_simt_(&engine, &table, round.reverse_images, &haystack, edge,
                                              sz_regex_priming_bytes_simt_k, set, &count);
        round.entries[chunk] = state;
        if (chunk == 0) round.edges[round.segment] = state;
        if (state) continue;
        frontier->count = count ? count : sz_regex_priming_states_simt_k + 1;
        if (!count) continue;

        // Each state walks the chunk alone, as the chunk left of it depends on where each leaves.
        for (index = 0; index != count; ++index) frontier->states[index] = set[index];
        if (haystack.first < low && folded)
            for (at = edge, stop = sz_regex_boundary_simt_(haystack.text, haystack.length, low - haystack.first);
                 at > stop;) {
                sz_utf8_folded_image_t image;
                block = sz_regex_block_at_simt_(&table, haystack.first + at);
                at = sz_regex_unit_before_simt_(sz_true_k, haystack.text, at, &image);
                for (byte = image.length; byte--; block = 0) {
                    sz_u32_t const column = block + table.classes[sz_regex_image_byte_simt_(&image, byte)];
                    for (index = 0; index != count; ++index)
                        if (set[index]) set[index] = sz_regex_move_simt_(&table, set[index], column);
                }
            }
        else if (haystack.first < low)
            for (at = edge; at != low - haystack.first - 1; --at) {
                sz_u32_t const column = sz_regex_block_at_simt_(&table, haystack.first + at) +
                                        table.classes[haystack.text[at - 1]];
#pragma unroll sz_regex_priming_states_simt_k
                for (index = 0; index != sz_regex_priming_states_simt_k; ++index)
                    if (index < count && set[index]) set[index] = sz_regex_move_simt_(&table, set[index], column);
            }
        for (index = 0; index != count; ++index) frontier->exits[index] = set[index];
    }
}

/**
 *  @brief Settles every wide chunk, one thread per run of unsettled chunks holding one, as
 *      @c sz_regex_prime_pieces_metal_kernel_ does.
 *
 *  The run's rightmost wide chunk walks its haystack right to left from the nearest exact state
 *  right of it: a settled chunk's entry, the reverse start where the haystack ends, or the next
 *  segment's edge, so no walk leaves its segment. It writes the entry of every chunk it passes down
 *  to the run's leftmost wide one, and the frontiers between them compose onto those entries as
 *  onto any settled chunk's.
 */
STRINGZILLA_DEVICE void sz_regex_prime_pieces_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                    sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(&engine, &round, engine.reverse_rows, round.reverse_cells);
    sz_size_t const begin = round.segment_begin, width = (sz_size_t)1 << round.chunk_shift;
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_bool_t const folded = (sz_bool_t)(engine.case_sensitivity != sz_cased_k);
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_size_t high, last, next, at = 0, leftmost, previous, walked;
        sz_regex_haystack_simt_t haystack;
        sz_u32_t state = 0;
        sz_bool_t owner = sz_true_k;
        if (round.frontiers[chunk].count <= sz_regex_priming_states_simt_k) continue;
        high = sz_min_of_two(begin + (chunk + 1) * width, round.extent->segment_end);
        haystack = sz_regex_haystack_simt_(haystacks, sz_regex_haystack_at_simt_(haystacks, high - 1, 0));
        last = haystack.first + haystack.length;

        // The anchor right of the chunk, past frontiers only, as a wide chunk past it owns the run.
        for (next = chunk + 1;; ++next) {
            sz_size_t const next_high = sz_min_of_two(begin + (next + 1) * width, round.extent->slots_count);
            sz_u32_t const count = next == round.extent->chunks_count ? 0 : round.frontiers[next].count;
            if (last < next_high) {
                state = engine.reverse_starts[0], at = haystack.length;
                break;
            }
            if (count > sz_regex_priming_states_simt_k) {
                owner = sz_false_k;
                break;
            }
            if (count) continue;
            state = next == round.extent->chunks_count ? round.edges[round.segment + 1] : round.entries[next];
            at = sz_regex_prime_edge_simt_(folded, &haystack, next_high);
            break;
        }
        if (!owner) continue;

        // The run's leftmost wide chunk, where a settled chunk or the haystack's start ends it.
        for (leftmost = chunk, previous = chunk; previous-- != 0;) {
            sz_u32_t const count = round.frontiers[previous].count;
            if (!count || begin + (previous + 1) * width <= haystack.first) break;
            if (count > sz_regex_priming_states_simt_k) leftmost = previous;
        }
        for (walked = next; walked-- != leftmost;) {
            sz_size_t const edge = sz_regex_prime_edge_simt_(folded, &haystack, begin + (walked + 1) * width);
            state = folded ? sz_regex_walk_folded_back_simt_(&table, state, &haystack, at, edge)
                           : sz_regex_walk_back_simt_(&table, state, &haystack, at, edge);
            round.entries[walked] = state, at = edge;
            if (walked == 0) round.edges[round.segment] = state;
        }
    }
}

/** Points every unsettled chunk at what settles it, as @c sz_regex_compose_metal_kernel_ does; the
 *  last chunk's right neighbour is the next segment's first, whose entry its edge holds. */
STRINGZILLA_DEVICE void sz_regex_compose_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                               sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(&engine, &round, engine.reverse_rows, round.reverse_cells);
    sz_size_t const width = (sz_size_t)1 << round.chunk_shift, stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_bool_t const folded = (sz_bool_t)(engine.case_sensitivity != sz_cased_k);
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_u32_t const count = round.frontiers[chunk].count;
        sz_u32_t states[sz_regex_priming_states_simt_k], index;
        sz_regex_composition_simt_t composition;
        sz_size_t next, low, high;
        sz_regex_haystack_simt_t haystack;
        sz_bool_t ends;
        if (!sz_regex_composing_simt_(count)) continue;
        for (index = 0; index != count; ++index) states[index] = round.frontiers[chunk].states[index];
        composition.target = sz_regex_none_simt_k, composition.known = sz_regex_none_simt_k;
        next = chunk + 1, low = round.segment_begin + next * width;
        high = sz_min_of_two(low + width, round.extent->slots_count);
        haystack = sz_regex_haystack_simt_(haystacks, sz_regex_haystack_at_simt_(haystacks, low, 0));
        // The haystack either ends inside the next chunk or spans it, which then is settled or not.
        ends = (sz_bool_t)(haystack.first + haystack.length < high);
        if (!ends && next != round.extent->chunks_count && sz_regex_composing_simt_(round.frontiers[next].count)) {
            composition.target = (sz_u32_t)next;
            for (index = 0; index != round.frontiers[next].count; ++index)
                composition.indices[index] = sz_regex_index_of_simt_(states, count, round.frontiers[next].exits[index]);
        }
        else {
            sz_u32_t const entry = ends                                 ? engine.reverse_starts[0]
                                   : next == round.extent->chunks_count ? round.edges[round.segment + 1]
                                                                        : round.entries[next];
            sz_size_t const at = ends ? haystack.length : sz_regex_prime_edge_simt_(folded, &haystack, high);
            sz_size_t const edge = sz_regex_prime_edge_simt_(folded, &haystack, low);
            sz_u32_t const state = folded ? sz_regex_walk_folded_back_simt_(&table, entry, &haystack, at, edge)
                                          : sz_regex_walk_back_simt_(&table, entry, &haystack, at, edge);
            composition.known = sz_regex_index_of_simt_(states, count, state);
        }
        round.compositions[chunk] = composition;
    }
}

/** One round of pointer doubling over the unsettled chunks; the last round writes the entry. */
STRINGZILLA_DEVICE void sz_regex_compose_double_simt_(sz_regex_round_simt_t round) {
    sz_bool_t const even = (sz_bool_t)(round.step % 2 == 0);
    sz_regex_composition_simt_t const *source = even ? round.compositions : round.compositions_next;
    sz_regex_composition_simt_t *target = even ? round.compositions_next : round.compositions;
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_regex_composition_simt_t composition;
        sz_u32_t hop, index;
        if (!sz_regex_composing_simt_(round.frontiers[chunk].count)) continue;
        composition = source[chunk];
        for (hop = 1; hop != sz_regex_round_hops_simt_k && composition.target != sz_regex_none_simt_k; ++hop) {
            sz_regex_composition_simt_t const next = source[composition.target];
            sz_u8_t indices[sz_regex_priming_states_simt_k];
            sz_u32_t const next_count = round.frontiers[next.target == sz_regex_none_simt_k ? 0 : next.target].count;
            if (next.known != sz_regex_none_simt_k) {
                composition.known = composition.indices[next.known];
                composition.target = sz_regex_none_simt_k;
                break;
            }
            for (index = 0; index != next_count; ++index)
                indices[index] = next.indices[index] == 0xFF ? 0xFF : composition.indices[next.indices[index]];
            for (index = 0; index != next_count; ++index) composition.indices[index] = indices[index];
            composition.target = next.target;
        }
        target[chunk] = composition;
        if (round.step + 1 != round.extent->rounds) continue;
        round.entries[chunk] = round.frontiers[chunk].states[composition.known];
        if (chunk == 0) round.edges[round.segment] = round.entries[chunk];
    }
}

/**
 *  @brief Marks every slot whose bytes keep some bucket of the engine's prefixes at every offset
 *      inside its haystack, a slot per thread at a time, as @c sz_regex_find_prefixes_serial_ finds
 *      them, in place of the start-finding walk and its priming; the end walks settle each one.
 *
 *  Each block takes a run of whole chunks a tile at a time, where a thread per chunk gallops to the
 *  haystack of its first slot from the last tile's last, and the slots past that haystack on from
 *  it. A haystack's last slot, past its bytes, is never marked, as no match is empty.
 */
STRINGZILLA_DEVICE void sz_regex_mark_prefixes_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                     sz_regex_round_simt_t round) {
    __shared__ sz_u8_t buckets[sz_regex_prefixes_depth_k][256];
    __shared__ sz_u64_t words[sz_regex_prefix_chunks_simt_k];
    __shared__ sz_size_t indices[sz_regex_prefix_chunks_simt_k];
    __shared__ sz_regex_haystack_simt_t heads[sz_regex_prefix_chunks_simt_k];
    sz_size_t const tile_slots = (sz_size_t)sz_regex_prefix_chunks_simt_k * sz_regex_positions_per_chunk_k;
    sz_size_t const chunks = sz_size_divide_round_up(round.extent->chunks_count, gridDim.x);
    sz_size_t const share = sz_size_divide_round_up(chunks * sz_regex_positions_per_chunk_k, tile_slots) * tile_slots;
    sz_size_t const low = round.segment_begin + blockIdx.x * share;
    sz_size_t const high = sz_min_of_two(low + share, round.extent->segment_end);
    sz_u32_t const depth = engine.prefixes->depth;
    sz_size_t tile, index, last = 0;
    for (index = threadIdx.x; index < sz_regex_prefixes_depth_k * 256; index += blockDim.x)
        buckets[index / 256][index % 256] = engine.prefixes->buckets[index / 256][index % 256];
    if (blockIdx.x == 0 && threadIdx.x == 0) round.chunk_offsets[round.extent->chunks_count] = 0;
    for (tile = low; tile < high; tile += tile_slots) {
        __syncthreads();
        if (threadIdx.x < sz_regex_prefix_chunks_simt_k) {
            sz_size_t const first = tile + threadIdx.x * sz_regex_positions_per_chunk_k;
            words[threadIdx.x] = 0;
            if (first < high) {
                indices[threadIdx.x] = sz_regex_haystack_at_simt_(haystacks, first, last);
                heads[threadIdx.x] = sz_regex_haystack_simt_(haystacks, indices[threadIdx.x]);
                round.chunk_haystacks[(first - round.segment_begin) / sz_regex_positions_per_chunk_k] =
                    indices[threadIdx.x];
            }
        }
        __syncthreads();
        last = indices[sz_min_of_two((high - tile - 1) / sz_regex_positions_per_chunk_k,
                                     (sz_size_t)sz_regex_prefix_chunks_simt_k - 1)];
        // Each thread tests a run of consecutive slots, so the haystack it holds serves them all.
        {
            sz_size_t const run = tile + threadIdx.x * sz_regex_prefix_slots_simt_k;
            sz_size_t const chunk = threadIdx.x * sz_regex_prefix_slots_simt_k / sz_regex_positions_per_chunk_k;
            sz_regex_haystack_simt_t haystack = heads[chunk];
            sz_size_t haystack_index = indices[chunk], slot, position, offset;
            sz_u64_t marks = 0;
            for (slot = run; slot != run + sz_regex_prefix_slots_simt_k && slot < high; ++slot) {
                sz_u8_t held = 0;
                if (slot > haystack.first + haystack.length)
                    haystack_index = sz_regex_haystack_at_simt_(haystacks, slot, haystack_index + 1),
                    haystack = sz_regex_haystack_simt_(haystacks, haystack_index);
                position = slot - haystack.first;
                if (position != haystack.length) held = buckets[0][haystack.text[position]];
                for (offset = 1; held && offset != depth && position + offset != haystack.length; ++offset)
                    held &= buckets[offset][haystack.text[position + offset]];
                marks |= (sz_u64_t)(held != 0) << (slot - run);
            }
            if (marks)
                atomicOr((unsigned long long *)words + chunk,
                         (unsigned long long)(marks << (run - tile) % sz_regex_positions_per_chunk_k));
        }
        __syncthreads();
        for (index = threadIdx.x; index < sz_regex_prefix_chunks_simt_k && tile + index * 64 < high;
             index += blockDim.x) {
            sz_size_t const chunk = (tile - round.segment_begin) / sz_regex_positions_per_chunk_k + index;
            round.starts[chunk] = words[index];
            round.chunk_offsets[chunk] = (sz_size_t)sz_u64_popcount_simt_(words[index]);
        }
    }
}

/**
 *  @brief Marks every slot of one chunk where a match of a folded walk starts, one thread per
 *      chunk, as the Metal kernel does.
 *
 *  A start inside the folds of one codepoint snaps outward to the codepoint's own start, as
 *  @c sz_regex_mark_folded_ snaps it, so the walk begins past the unit holding the chunk's last
 *  slot, where priming left its entry.
 */
STRINGZILLA_DEVICE void sz_regex_mark_folded_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                   sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(&engine, &round, engine.reverse_rows, round.reverse_cells);
    sz_size_t const width = (sz_size_t)1 << round.chunk_shift, stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_u32_t const accepts = engine.reverse_accepts_begin;
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (chunk == 0) round.chunk_offsets[round.extent->chunks_count] = 0;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_size_t const low = round.segment_begin + chunk * width;
        sz_size_t const high = sz_min_of_two(low + width, round.extent->segment_end);
        sz_size_t index = sz_regex_haystack_at_simt_(haystacks, low, 0), word;
        sz_u64_t *const words = round.starts + (low - round.segment_begin) / 64;
        sz_u32_t marked = 0;
        round.chunk_haystacks[chunk] = index;
        for (word = 0; word != width / 64; ++word) words[word] = 0;
        for (; index < haystacks.count; ++index) {
            sz_regex_haystack_simt_t const haystack = sz_regex_haystack_simt_(haystacks, index);
            sz_size_t first, last, at, stop;
            sz_u32_t state;
            if (haystack.first >= high) break;
            first = low > haystack.first ? low - haystack.first : 0;
            last = sz_min_of_two(haystack.length, high - haystack.first - 1);
            at = last == haystack.length ? last : sz_regex_boundary_simt_(haystack.text, haystack.length, last + 1);
            state = at == haystack.length ? engine.reverse_starts[0] : round.entries[chunk];
            stop = first ? first - 1 : 0;
            while (at > stop) {
                sz_utf8_folded_image_t image;
                sz_u32_t block = sz_regex_block_at_simt_(&table, haystack.first + at), byte;
                sz_size_t const begin = sz_regex_unit_before_simt_(sz_true_k, haystack.text, at, &image);
                for (byte = image.length; byte--; block = 0) {
                    sz_size_t const start = byte + 1u == image.length ? at : begin;
                    state = sz_regex_move_simt_(&table, state,
                                                block + table.classes[sz_regex_image_byte_simt_(&image, byte)]);
                    if (state >= accepts && start >= first && start <= last)
                        words[(haystack.first + start - low) / 64] |= (sz_u64_t)1
                                                                      << ((haystack.first + start - low) % 64);
                }
                at = begin;
            }
            if (first == 0 && sz_regex_step_edge_simt_(&table, state, haystack.first) >= accepts)
                words[(haystack.first - low) / 64] |= (sz_u64_t)1 << ((haystack.first - low) % 64);
        }
        for (word = 0; word != width / 64; ++word) marked += (sz_u32_t)sz_u64_popcount_simt_(words[word]);
        round.chunk_offsets[chunk] = marked;
    }
}

/** Lists the candidates of one chunk in slot order, one thread per chunk, for the end walks taking
 *  one candidate per thread. */
STRINGZILLA_DEVICE void sz_regex_list_simt_(sz_regex_round_simt_t round) {
    sz_size_t const width = (sz_size_t)1 << round.chunk_shift, stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_size_t const offset = chunk * width;
        sz_u32_t index = (sz_u32_t)round.chunk_offsets[chunk];
        sz_size_t word;
        for (word = 0; word != width / 64; ++word) {
            sz_u64_t bits = round.starts[offset / 64 + word];
            for (; bits; bits &= bits - 1)
                round.slots[index++] = (sz_u32_t)(offset + word * 64 + sz_u64_ctz_simt_(bits));
        }
    }
}

/** Where the PikeVM end walks park, in the links' second buffer, dead until the chain: the
 *  records taken and the walks left without one, both counted, the bitset of NFA states their
 *  leaders reach, the records, each leader's owner and the leaders, as
 *  @c sz_regex_ends_pike_metal_t lays them out. */
typedef struct sz_regex_ends_pike_simt_t {
    sz_size_t *header, *records, *leaders;
    sz_u32_t *reach, *owners;
    sz_size_t record_words, leader_words;
} sz_regex_ends_pike_simt_t;

STRINGZILLA_DEVICE sz_regex_ends_pike_simt_t sz_regex_ends_pike_view_simt_(sz_regex_engine_t const *engine,
                                                                           sz_regex_round_simt_t const *round) {
    sz_regex_ends_pike_simt_t parked;
    parked.record_words = 7 + round->captures_entries, parked.leader_words = 6 + 2 * round->captures_entries;
    parked.header = (sz_size_t *)round->links_next, parked.reach = (sz_u32_t *)(parked.header + 2);
    parked.records = parked.header + 2 + sz_size_divide_round_up(engine->nfa_states_count, 64);
    parked.owners = (sz_u32_t *)(parked.records + round->ends_pike_records * parked.record_words);
    parked.leaders = (sz_size_t *)parked.owners + sz_size_divide_round_up(round->ends_pike_leaders, 2);
    return parked;
}

/** Records the walk of candidate @p item from fold byte @p offset parked at chunk edge @p edge, its
 *  accept @p saved so far and the threads entering the edge deduplicated in order, as
 *  @c sz_regex_ends_pike_park_metal_ does. @return Whether the records had room for it. */
STRINGZILLA_DEVICE sz_bool_t sz_regex_ends_pike_park_simt_(sz_regex_round_simt_t const *round,
                                                           sz_regex_ends_pike_simt_t const *parked,
                                                           sz_regex_pike_simt_t const *pike, sz_size_t item,
                                                           sz_size_t offset, sz_size_t saved, sz_size_t edge,
                                                           sz_size_t start) {
    sz_size_t const index = atomicAdd(round->counters + sz_regex_ends_pike_parked_counter_simt_k, 1u);
    sz_size_t *record, states = 0, thread_index, other;
    sz_bool_t known;
    if (index >= round->ends_pike_records) return sz_false_k;
    record = parked->records + index * parked->record_words;
    for (thread_index = 0; thread_index != pike->entered_count; ++thread_index) {
        for (other = 0, known = sz_false_k; other != states && !known; ++other)
            known = (sz_bool_t)(record[7 + other] == pike->entered[thread_index]);
        if (!known) record[7 + states++] = pike->entered[thread_index];
    }
    record[0] = item | offset << 32;
    record[1] = saved | states << 32;
    record[2] = pike->end, record[3] = edge, record[4] = pike->first, record[5] = sz_regex_none_simt_k;
    record[6] = start;
    return sz_true_k;
}

/**
 *  @brief Walks every candidate to its end with a PikeVM, linking nothing, in each thread's share
 *      of the walks, as @c sz_regex_ends_pike_metal_kernel_ does.
 *
 *  Each rune its unit folds to walks in turn, as @ref sz_regex_match_at_simt_ tries them. A walk
 *  outliving a chunk's width parks at the first chunk edge past it, at the window's end at the
 *  latest, recording its accept so far and the threads entering the edge, for the leaders to walk
 *  on; one past the records' room waits for the next pass. A rewrite takes only the first rune, as
 *  @ref sz_regex_whole_simt_ keeps no match starting past it.
 */
STRINGZILLA_DEVICE void sz_regex_ends_pike_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                 sz_regex_round_simt_t round) {
    sz_regex_ends_pike_simt_t const parked = sz_regex_ends_pike_view_simt_(&engine, &round);
    sz_bool_t const folded = (sz_bool_t)(engine.case_sensitivity != sz_cased_k);
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const window = sz_regex_ends_pike_window_simt_(&round), width = window / round.captures_chunks;
    sz_size_t const count = round.chunk_offsets[round.extent->chunks_count], window_end = round.segment_begin + window;
    sz_regex_pike_simt_t pike;
    sz_size_t item;
    if (thread >= round.walks_count) return;
    pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    pike.slots_count = 0;
    for (item = thread; item < count; item += round.walks_count) {
        sz_size_t const mark = round.segment_begin + round.slots[item];
        sz_regex_haystack_simt_t const haystack = sz_regex_haystack_simt_(
            haystacks,
            sz_regex_haystack_at_simt_(haystacks, mark, round.chunk_haystacks[round.slots[item] >> round.chunk_shift]));
        sz_u8_t const *const text = haystack.text;
        sz_size_t const length = haystack.length, start = mark - haystack.first;
        sz_size_t const edge = sz_min_of_two(
            round.segment_begin + sz_size_divide_round_up(mark - round.segment_begin + width, width) * width,
            window_end);
        sz_size_t stop = edge > haystack.first + length ? STRINGZILLA_SIZE_MAX : edge - haystack.first, offset;
        sz_regex_result_simt_t result;
        sz_utf8_folded_image_t image;
        if (round.ends_pike_pass && round.results[item].link != sz_regex_ends_pike_waiting_simt_k) continue;
        if (folded && stop < length) stop = sz_regex_boundary_simt_(text, length, stop);
        result.link = sz_regex_none_simt_k, result.pattern = sz_regex_none_simt_k, result.end = 0;
        image.length = 1, image.rune_ends = 1;
        if (folded && !round.offsets && start != length)
            sz_regex_unit_after_simt_(sz_true_k, text, length, start, &image);
        for (offset = round.ends_pike_pass ? round.results[item].end : 0;;) {
            sz_u32_t const before = sz_regex_captures_before_simt_(folded, text, length, start, offset);
            sz_size_t last_step = 0, saved;
            sz_bool_t matched;
            pike.first = haystack.first, pike.entered[0] = engine.nfa_start, pike.entered_count = 1;
            matched = (sz_bool_t)(sz_regex_captures_walk_simt_(&engine, &pike, text, length, start, offset, before,
                                                               stop, length, &last_step) &&
                                  !(offset && last_step == 0) &&
                                  !(pike.end == start && start < length && sz_utf8_is_continuation_(text[start])));
            saved = matched ? pike.pattern : sz_regex_none_simt_k;
            if (pike.entered_count &&
                !sz_regex_ends_pike_park_simt_(&round, &parked, &pike, item, offset, saved, edge, start))
                result.link = sz_regex_ends_pike_waiting_simt_k, result.end = offset;
            if (pike.entered_count) break;
            if (matched) {
                result.pattern = pike.pattern | (sz_u32_t)offset << sz_regex_offset_shift_simt_k;
                result.end = haystack.first + pike.end;
                break;
            }
            while (offset < image.length && !(image.rune_ends >> offset & 1)) ++offset;
            if (++offset >= image.length) break;
        }
        round.results[item] = result;
    }
}

/**
 *  @brief Walks every candidate of one chunk to its end, right to left, one thread per chunk, which
 *      lists the candidates in slot order as it goes, as @c sz_regex_ends_metal_kernel_ does.
 *
 *  A walk leaves its state at the checkpoint of every 16-slot mark it passes, the first unit
 *  boundary at or past the mark, and a later walk, starting further left, that holds the same state
 *  at the same checkpoint stops there and takes that walk's outcome. A walk reaching the chunk's
 *  edge leaves a link there instead: the state it would walk on in, which the links kernel follows.
 *  A folded walk starts at the first rune its unit folds to, and once the links settle
 *  @ref sz_regex_retry_folded_simt_ tries the others.
 */
STRINGZILLA_DEVICE void sz_regex_ends_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                            sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(&engine, &round, engine.forward_rows, round.forward_cells);
    sz_size_t const width = (sz_size_t)1 << round.chunk_shift, stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t const begin = round.segment_begin;
    sz_bool_t const folded = (sz_bool_t)(engine.case_sensitivity != sz_cased_k);
    sz_u32_t const accepts = engine.forward_accepts_begin;
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_u32_t index = (sz_u32_t)round.chunk_offsets[chunk + 1];
        sz_size_t low, high, checkpoint, haystack_index, word;
        sz_regex_haystack_simt_t haystack;
        if (index == round.chunk_offsets[chunk]) continue;
        low = begin + chunk * width, high = sz_min_of_two(low + width, round.extent->segment_end);
        // Only a chunk with candidates has its checkpoints read, so only such a chunk clears them.
        for (checkpoint = (low - begin) / sz_regex_checkpoint_slots_simt_k + 1;
             checkpoint <= (high - begin) / sz_regex_checkpoint_slots_simt_k; ++checkpoint)
            round.checkpoints[checkpoint].state = 0;
        haystack_index = sz_regex_haystack_at_simt_(haystacks, high - 1, round.chunk_haystacks[chunk]);
        haystack = sz_regex_haystack_simt_(haystacks, haystack_index);

        for (word = sz_size_divide_round_up(high - low, 64); word-- != 0;) {
            sz_u64_t bits = round.starts[(low - begin) / 64 + word];
            while (bits) {
                sz_u32_t const bit = (sz_u32_t)sz_size_log2i_nonzero_simt_(bits);
                sz_size_t const mark = low + word * 64 + bit;
                sz_size_t start, at, stepped = 1, kind = 0, last_end = 0, last_at = 0, inherited_end = 0;
                sz_size_t recorded_low = 0, recorded_high = 0;
                sz_u32_t state, last = 0, link = sz_regex_none_simt_k, inherited = sz_regex_none_simt_k;
                sz_regex_result_simt_t result;
                bits ^= (sz_u64_t)1 << bit;
                while (mark < haystack.first) haystack = sz_regex_haystack_simt_(haystacks, --haystack_index);
                round.slots[--index] = (sz_u32_t)(mark - begin);

                start = mark - haystack.first;
                if (start && folded) {
                    sz_utf8_folded_image_t previous;
                    stepped = start - sz_regex_unit_before_simt_(sz_true_k, haystack.text, start, &previous);
                    kind = sz_regex_byte_kind_(sz_regex_image_byte_simt_(&previous, previous.length - 1u));
                }
                else if (start) kind = sz_regex_byte_kind_simt_(haystack.text[start - 1]);
                state = engine.forward_starts[kind];
                for (at = start; state != 0;) {
                    sz_size_t due;
                    if (at == haystack.length) {
                        state = sz_regex_step_edge_simt_(&table, state, haystack.first + at);
                        if (state >= accepts) last = state, last_end = last_at = at;
                        break;
                    }
                    // The mark at the chunk's own start is the edge of the chunk before,
                    // which owns its checkpoint.
                    due = sz_regex_mark_at_simt_(haystack.first + 1 + at, stepped);
                    if (due > low) {
                        sz_size_t const visited = (due - begin) / sz_regex_checkpoint_slots_simt_k;
                        sz_regex_checkpoint_simt_t *const entry = round.checkpoints + visited;
                        if (entry->state == state) {
                            link = entry->link;
                            if (entry->pattern != sz_regex_none_simt_k)
                                inherited = entry->pattern, inherited_end = begin + entry->end, last_at = at;
                            break;
                        }
                        entry->state = state;
                        if (due == high) {
                            link = index;
                            entry->link = index, entry->pattern = sz_regex_none_simt_k;
                            round.links[index].link = state;
                            round.links_list[atomicAdd(round.counters + sz_regex_links_counter_simt_k, 1u)] = index;
                            break;
                        }
                        if (recorded_high == 0) recorded_low = visited;
                        recorded_high = visited + 1;
                    }
                    at = sz_regex_advance_simt_(&table, folded, &haystack, at, haystack.length, accepts, &state, &last,
                                                &last_end, &last_at, &stepped);
                }
                result.link = link;
                result.end = inherited != sz_regex_none_simt_k ? inherited_end : haystack.first + last_end;
                result.pattern = inherited != sz_regex_none_simt_k ? inherited
                                 : last ? sz_regex_pattern_simt_(&engine, last, (sz_bool_t)(last_end != last_at))
                                        : sz_regex_none_simt_k;
                // The checkpoints passed learn the outcome, keeping the match only when the step
                // reaching it was past them, which a match ending inside the folds of the unit
                // before a checkpoint was not.
                for (checkpoint = recorded_low; checkpoint < recorded_high; ++checkpoint) {
                    sz_bool_t const past = (sz_bool_t)(result.pattern != sz_regex_none_simt_k &&
                                                       haystack.first + 1 + last_at >=
                                                           begin + checkpoint * sz_regex_checkpoint_slots_simt_k);
                    round.checkpoints[checkpoint].link = result.link;
                    round.checkpoints[checkpoint].pattern = past ? result.pattern : sz_regex_none_simt_k;
                    round.checkpoints[checkpoint].end = (sz_u32_t)(result.end - begin);
                }
                round.results[index] = result;
            }
        }
    }
}

/** Walks every link on from its chunk's edge, at the first unit boundary past it for a folded walk,
 *  as @ref sz_regex_link_walk_simt_ walks it. */
STRINGZILLA_DEVICE void sz_regex_links_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                             sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(&engine, &round, engine.forward_rows, round.forward_cells);
    sz_size_t const begin = round.segment_begin, end = round.extent->segment_end;
    sz_bool_t const folded = (sz_bool_t)(engine.case_sensitivity != sz_cased_k);
    sz_u32_t const links_count = round.counters[sz_regex_links_counter_simt_k];
    sz_u32_t item = blockIdx.x * blockDim.x + threadIdx.x;
    for (; item < links_count; item += gridDim.x * blockDim.x) {
        sz_u32_t const link = round.links_list[item];
        sz_size_t const chunk = round.slots[link] >> round.chunk_shift;
        sz_size_t const edge = sz_min_of_two(begin + ((chunk + 1) << round.chunk_shift), end);
        sz_regex_haystack_simt_t const haystack = sz_regex_haystack_simt_(
            haystacks, sz_regex_haystack_at_simt_(haystacks, begin + round.slots[link], round.chunk_haystacks[chunk]));
        sz_size_t const at = edge - haystack.first - 1;
        sz_regex_link_walk_simt_(&engine, &round, &table, folded, link, round.links[link].link, &haystack,
                                 folded ? sz_regex_boundary_simt_(haystack.text, haystack.length, at) : at);
    }
}

/** One round of pointer doubling over the links, each taking the deepest match its hops reach. */
STRINGZILLA_DEVICE void sz_regex_links_double_simt_(sz_regex_round_simt_t round) {
    sz_bool_t const even = (sz_bool_t)(round.step % 2 == 0);
    sz_regex_result_simt_t const *source = even ? round.links : round.links_next;
    sz_regex_result_simt_t *target = even ? round.links_next : round.links;
    sz_u32_t const links_count = round.counters[sz_regex_links_counter_simt_k];
    sz_u32_t item = blockIdx.x * blockDim.x + threadIdx.x;
    for (; item < links_count; item += gridDim.x * blockDim.x) {
        sz_u32_t const link = round.links_list[item];
        target[link] = sz_regex_hops_simt_(source, source[link]);
    }
}

/** Points @p walk at the rune of the candidate at slot @p mark after its own, the unit's folds in
 *  @p image, in the state the byte before it leaves. @return Whether the unit folds to one. */
STRINGZILLA_DEVICE sz_bool_t sz_regex_retry_next_simt_(sz_regex_engine_t const *engine,
                                                       sz_utf8_folded_image_t const *image, sz_size_t mark,
                                                       sz_regex_retry_simt_t *walk) {
    sz_u32_t cursor = walk->cursor;
    while (cursor < image->length && !(image->rune_ends >> cursor & 1)) ++cursor;
    if (++cursor >= image->length) return sz_false_k;
    walk->state = engine->forward_starts[sz_regex_byte_kind_(sz_regex_image_byte_simt_(image, cursor - 1))];
    walk->pattern = sz_regex_none_simt_k, walk->cursor = cursor, walk->last_end = 0, walk->slot = mark;
    return sz_true_k;
}

/**
 *  @brief Parks @p walk, paused a link's share of bytes past unit boundary @p start, in the links'
 *      second buffer beside a record per later rune of the candidate's unit, @p image, each walked
 *      for its own share, so warps walk them on side by side.
 *  @return Whether the buffer had room for all of them; where it had not, the records it claimed
 *      take no candidate.
 */
STRINGZILLA_DEVICE sz_bool_t sz_regex_retry_park_simt_(sz_regex_engine_t const *engine,
                                                       sz_regex_round_simt_t const *round,
                                                       sz_regex_table_simt_t const *table,
                                                       sz_regex_haystack_simt_t const *haystack,
                                                       sz_utf8_folded_image_t const *image, sz_size_t start,
                                                       sz_size_t mark, sz_regex_retry_simt_t const *walk) {
    sz_regex_retry_simt_t *const retries = (sz_regex_retry_simt_t *)round->links_next;
    sz_regex_retry_simt_t later = *walk;
    sz_u32_t runes = 1, base, index;
    while (sz_regex_retry_next_simt_(engine, image, mark, &later)) ++runes;
    base = atomicAdd(round->counters + sz_regex_retry_paused_counter_simt_k, runes);
    if (base + runes > round->retries_capacity) {
        for (index = base; index < round->retries_capacity; ++index)
            retries[index].item = sz_regex_none_simt_k, retries[index].state = 0;
        return sz_false_k;
    }
    retries[base] = *walk, later = *walk;
    for (index = 1; index != runes; ++index) {
        sz_size_t taken;
        sz_regex_retry_next_simt_(engine, image, mark, &later);
        sz_regex_walk_folded_simt_(engine, table, haystack, later.cursor, start + sz_regex_link_bytes_simt_k, &later,
                                   &taken);
        retries[base + index] = later;
    }
    return sz_true_k;
}

/** Settles candidate @p walk tried with the match it found. */
STRINGZILLA_DEVICE void sz_regex_retry_won_simt_(sz_regex_round_simt_t const *round,
                                                 sz_regex_retry_simt_t const *walk) {
    round->results[walk->item].link = sz_regex_none_simt_k;
    round->results[walk->item].pattern = walk->pattern | walk->cursor << sz_regex_offset_shift_simt_k;
    round->results[walk->item].end = walk->last_end;
}

/**
 *  @brief Tries the later runes of every folded candidate of the segment whose unit folds to
 *      several and whose first rune found no match once the links settled, as
 *      @c sz_regex_retry_folded_metal_kernel_ does.
 *
 *  It takes one thread per candidate, each rune walked to its end without links, and the first
 *  that matches settles it. A walk outliving a link's share of bytes parks with the candidate's
 *  later runes, for @ref sz_regex_retry_resume_simt_ to walk on and for
 *  @ref sz_regex_retry_settle_simt_ to settle, or walks on alone where the buffer has no room.
 */
STRINGZILLA_DEVICE void sz_regex_retry_folded_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                    sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(&engine, &round, engine.forward_rows, round.forward_cells);
    sz_size_t const count = round.chunk_offsets[round.extent->chunks_count], stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t item = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; item < count; item += stride) {
        sz_size_t const offset = round.slots[item], mark = round.segment_begin + offset;
        sz_regex_haystack_simt_t haystack;
        sz_utf8_folded_image_t image;
        sz_regex_retry_simt_t walk;
        sz_size_t start, taken;
        haystack = sz_regex_haystack_simt_(
            haystacks, sz_regex_haystack_at_simt_(haystacks, mark, round.chunk_haystacks[offset >> round.chunk_shift]));
        start = mark - haystack.first;
        if (start == haystack.length ||
            sz_regex_settle_simt_(&round, (sz_u32_t)item, mark, &haystack).pattern != sz_regex_none_simt_k)
            continue;
        sz_regex_unit_after_simt_(sz_true_k, haystack.text, haystack.length, start, &image);
        walk.item = (sz_u32_t)item, walk.cursor = 0;
        while (sz_regex_retry_next_simt_(&engine, &image, mark, &walk)) {
            sz_bool_t const paused = sz_regex_walk_folded_simt_(&engine, &table, &haystack, walk.cursor,
                                                                start + sz_regex_link_bytes_simt_k, &walk, &taken);
            if (paused && sz_regex_retry_park_simt_(&engine, &round, &table, &haystack, &image, start, mark, &walk))
                break;
            if (paused) sz_regex_walk_folded_simt_(&engine, &table, &haystack, 0, STRINGZILLA_SIZE_MAX, &walk, &taken);
            if (walk.pattern == sz_regex_none_simt_k) continue;
            sz_regex_retry_won_simt_(&round, &walk);
            break;
        }
    }
}

/** Walks every folded retry parked in the links' second buffer on to its end, one warp per record,
 *  as @ref sz_regex_piece_walk_simt_ walks it and @c sz_regex_retry_resume_metal_kernel_ does. */
STRINGZILLA_DEVICE void sz_regex_retry_resume_simt_(sz_regex_engine_t const *engine, sz_strings_view_t haystacks,
                                                    sz_regex_round_simt_t const *round,
                                                    int (*shuffle_down)(int, unsigned), sz_u32_t (*broadcast)(sz_u32_t),
                                                    int (*any)(int)) {
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(engine, round, engine->forward_rows, round->forward_cells);
    sz_regex_retry_simt_t *const retries = (sz_regex_retry_simt_t *)round->links_next;
    sz_size_t const records = sz_min_of_two((sz_size_t)round->counters[sz_regex_retry_paused_counter_simt_k],
                                            round->retries_capacity);
    sz_size_t const lane = threadIdx.x % 32, warps = (sz_size_t)gridDim.x * (blockDim.x / 32);
    sz_size_t record = (sz_size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; record < records; record += warps) {
        sz_regex_retry_simt_t walk = retries[record];
        sz_regex_haystack_simt_t haystack;
        sz_u32_t last = 0;
        sz_size_t at, last_end = 0;
        sz_bool_t inside = sz_false_k;
        if (!walk.state) continue;
        haystack = sz_regex_haystack_simt_(haystacks, sz_regex_haystack_at_simt_(haystacks, walk.slot, 0));
        at = walk.slot - haystack.first;
        sz_regex_piece_walk_simt_(engine, round, &table, &haystack, sz_true_k, &walk.state, &at, &last, &last_end,
                                  &inside, shuffle_down, broadcast, any);
        if (lane != 0) continue;
        if (last)
            walk.pattern = sz_regex_pattern_simt_(engine, last, inside), walk.last_end = haystack.first + last_end;
        walk.state = 0, retries[record] = walk;
    }
}

/** Settles every candidate whose retries parked, one thread per candidate at its first record, as
 *  @c sz_regex_retry_settle_metal_kernel_ does: to the lowest of its runes that matched. */
STRINGZILLA_DEVICE void sz_regex_retry_settle_simt_(sz_regex_round_simt_t round) {
    sz_regex_retry_simt_t const *const retries = (sz_regex_retry_simt_t const *)round.links_next;
    sz_size_t const records = sz_min_of_two((sz_size_t)round.counters[sz_regex_retry_paused_counter_simt_k],
                                            round.retries_capacity);
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x, record;
    for (; index < records; index += stride) {
        sz_u32_t const item = retries[index].item;
        if (item == sz_regex_none_simt_k || (index && retries[index - 1].item == item)) continue;
        for (record = index; record != records && retries[record].item == item; ++record)
            if (retries[record].pattern != sz_regex_none_simt_k) break;
        if (record != records && retries[record].item == item) sz_regex_retry_won_simt_(&round, retries + record);
    }
}

/** Drops every match of a folded rewrite that covers a part of a letter, one thread per candidate
 *  in each thread's share of the walks, before the chain follows them, unless
 *  @ref sz_regex_covers_letter_simt_ holds. */
STRINGZILLA_DEVICE void sz_regex_whole_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                             sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_direct_simt_(&engine, &round);
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const count = round.chunk_offsets[round.extent->chunks_count];
    sz_regex_pike_simt_t pike;
    sz_size_t item;
    if (thread >= round.walks_count) return;
    pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    pike.slots_count = 0;
    for (item = thread; item < count; item += round.walks_count) {
        sz_size_t const mark = round.segment_begin + round.slots[item];
        sz_regex_result_simt_t const result = sz_regex_linked_simt_(&round, (sz_u32_t)item);
        sz_regex_haystack_simt_t haystack;
        if (result.pattern == sz_regex_none_simt_k || !(result.pattern & sz_regex_inside_simt_k)) continue;
        haystack = sz_regex_haystack_simt_(
            haystacks,
            sz_regex_haystack_at_simt_(haystacks, mark, round.chunk_haystacks[round.slots[item] >> round.chunk_shift]));
        pike.first = haystack.first;
        if (sz_regex_covers_letter_simt_(&engine, &table, &pike, &haystack, mark - haystack.first,
                                         result.end - haystack.first,
                                         result.pattern & ((1u << sz_regex_pattern_bits_k) - 1u)))
            continue;
        round.results[item].link = sz_regex_none_simt_k, round.results[item].pattern = sz_regex_none_simt_k;
    }
}

/**
 *  @brief Moves the start of every kept match of a folded walk ending inside a letter to the latest
 *      place where the same pattern matches the same folded text ending in the same letter, one
 *      thread per candidate in each thread's share of the walks, as @c sz_regex_tighten_ does.
 *
 *  That place is the next letter, where a match needs the next candidate of the segment, which also
 *  tells where that match ends if the same pattern won it.
 */
STRINGZILLA_DEVICE void sz_regex_tighten_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                               sz_regex_round_simt_t round) {
    sz_regex_table_simt_t const table = sz_regex_direct_simt_(&engine, &round);
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const count = round.chunk_offsets[round.extent->chunks_count];
    sz_regex_pike_simt_t pike;
    sz_size_t item;
    if (thread >= round.walks_count) return;
    pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    pike.slots_count = 0;
    for (item = thread; item < count; item += round.walks_count) {
        sz_size_t const mark = round.segment_begin + round.slots[item];
        sz_regex_result_simt_t result, later;
        sz_regex_haystack_simt_t haystack;
        sz_size_t start, end, offset, moved, slot, bound, taken, match_end;
        sz_u32_t pattern;
        sz_bool_t listed;
        if (!round.kept[item]) continue;
        result = sz_regex_linked_simt_(&round, (sz_u32_t)item);
        if (!(result.pattern & sz_regex_inside_simt_k)) continue;
        haystack = sz_regex_haystack_simt_(
            haystacks,
            sz_regex_haystack_at_simt_(haystacks, mark, round.chunk_haystacks[round.slots[item] >> round.chunk_shift]));
        pike.first = haystack.first, start = mark - haystack.first, end = result.end - haystack.first;
        pattern = result.pattern & ((1u << sz_regex_pattern_bits_k) - 1u);
        offset = result.pattern >> sz_regex_offset_shift_simt_k;
        moved = sz_regex_later_start_simt_(&haystack, start, offset, end, &taken);
        if (moved == STRINGZILLA_SIZE_MAX) continue;
        slot = haystack.first + moved, bound = haystack.length;
        listed = (sz_bool_t)(slot < round.extent->segment_end);
        if (listed && (item + 1 == count || round.segment_begin + round.slots[item + 1] != slot)) continue;
        if (listed) later = sz_regex_linked_simt_(&round, (sz_u32_t)item + 1);
        if (listed && (later.pattern & ((1u << sz_regex_pattern_bits_k) - 1u)) == pattern)
            bound = later.end - haystack.first;
        if (sz_regex_match_alone_simt_(&engine, &table, &pike, &haystack, start, offset, pattern, end, &match_end) !=
                taken ||
            sz_regex_match_alone_simt_(&engine, &table, &pike, &haystack, moved, 0, pattern, bound, &match_end) !=
                taken ||
            match_end != end)
            continue;
        result.link = sz_regex_none_simt_k, result.pattern = pattern;
        round.results[item] = result, round.slots[item] = (sz_u32_t)(slot - round.segment_begin);
    }
}

/** The top bit of a slot a captures chunk leaves symbolic: the chunk's entry thread's own slot of
 *  the index below it, which the merge resolves. */
static sz_size_t const sz_regex_captures_symbol_simt_k = (sz_size_t)1 << 63;

/**
 *  @brief The piece of kept candidate @p index 's match that the captures of window
 *      @c captures_window walk, as @c sz_regex_captures_piece_metal_ cuts it.
 *  @return The piece's chunks, none for a match that walks alone or has no piece in the window;
 *      @p start and @p stop take the match's bounds and @p begin and @p end the piece's, all
 *      relative to @p haystack, @p pattern the kept pattern field, and @p last whether the piece
 *      ends the match.
 */
STRINGZILLA_DEVICE sz_size_t sz_regex_captures_piece_simt_(sz_regex_engine_t const *engine, sz_strings_view_t haystacks,
                                                           sz_regex_round_simt_t const *round, sz_size_t index,
                                                           sz_regex_haystack_simt_t *haystack, sz_size_t *start,
                                                           sz_size_t *stop, sz_size_t *begin, sz_size_t *end,
                                                           sz_u32_t *pattern, sz_bool_t *last) {
    sz_size_t const span = sz_regex_window_simt_(round), width = sz_regex_captures_width_simt_(round);
    sz_size_t chunk, mark, window_begin;
    sz_regex_result_simt_t result;
    sz_u32_t pattern_index;
    if (!round->captures_chunks || !round->kept[index]) return 0;
    result = sz_regex_linked_simt_(round, (sz_u32_t)index);
    pattern_index = result.pattern & ((1u << sz_regex_pattern_bits_k) - 1u);
    if (engine->patterns_groups[pattern_index + 1] == engine->patterns_groups[pattern_index] ||
        (round->rows_offsets && pattern_index != round->pattern_index))
        return 0;
    // A tightened match may start in the first chunk of the next segment.
    chunk = sz_min_of_two((sz_size_t)round->slots[index] >> round->chunk_shift, round->extent->chunks_count - 1);
    mark = round->segment_begin + round->slots[index];
    *haystack = sz_regex_haystack_simt_(haystacks,
                                        sz_regex_haystack_at_simt_(haystacks, mark, round->chunk_haystacks[chunk]));
    *start = mark - haystack->first, *stop = result.end - haystack->first, *pattern = result.pattern;
    if (*stop - *start <= width && result.end < round->segment_begin + span) return 0;
    window_begin = round->segment_begin + round->captures_window * span;
    if (round->captures_window && result.end < window_begin) return 0;
    *begin = round->captures_window ? window_begin - haystack->first : *start;
    if (engine->case_sensitivity != sz_cased_k && round->captures_window)
        *begin = sz_regex_boundary_simt_(haystack->text, haystack->length, *begin);
    *end = window_begin + span - haystack->first, *last = (sz_bool_t)(*stop < *end);
    if (engine->case_sensitivity != sz_cased_k && *end < *stop)
        *end = sz_regex_boundary_simt_(haystack->text, haystack->length, *end);
    *end = sz_min_of_two(*end, *stop);
    return sz_max_of_two((sz_size_t)1, sz_size_divide_round_up(*end - *begin, width));
}

/** Writes how many captures chunks each candidate's piece takes in the current window, plus one
 *  above them per long match, one thread per slot of the segment, as
 *  @c sz_regex_captures_plan_metal_kernel_ does, so a scan gives each piece its first chunk and
 *  each long match its index among them. */
STRINGZILLA_DEVICE void sz_regex_captures_plan_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                     sz_regex_round_simt_t round) {
    sz_size_t const count = round.chunk_offsets[round.extent->chunks_count], stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_u32_t *const dispatches = (sz_u32_t *)round.checkpoints;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; index < count; index += stride) {
        sz_regex_haystack_simt_t haystack;
        sz_size_t start, stop, begin, end, chunks;
        sz_u32_t pattern, dispatch;
        sz_bool_t last;
        chunks = sz_regex_captures_piece_simt_(&engine, haystacks, &round, index, &haystack, &start, &stop, &begin,
                                               &end, &pattern, &last);
        round.drifts[index] = chunks ? chunks | (sz_size_t)1 << 32 : 0;
        if (!chunks) continue;
        // Every long match opens the chunks and the merge, in the words Metal dispatches them by.
        for (dispatch = 0; dispatch != 15; ++dispatch) dispatches[dispatch] = 1;
    }
}

/** The target of range link @p entry_index among every state's links that take the byte
 *  @p before and lead into the bitset @p reach, all of them for a null one, in state order, none
 *  past the last, as @c sz_regex_captures_entry_metal_ finds it. */
STRINGZILLA_DEVICE sz_u32_t sz_regex_captures_entry_simt_(sz_regex_engine_t const *engine, sz_u32_t const *reach,
                                                          sz_u32_t before, sz_size_t entry_index) {
    sz_size_t seen = 0;
    sz_u32_t state, link, target;
    for (state = 0; state != engine->nfa_states_count; ++state) {
        if (engine->nfa_states[state].kind != sz_regex_nfa_ranges_k) continue;
        for (link = engine->nfa_states[state].first_link; link != sz_regex_none_simt_k;
             link = engine->nfa_links[link].next) {
            target = engine->nfa_links[link].target;
            if (before < engine->nfa_links[link].low || before > engine->nfa_links[link].high) continue;
            if (reach && !(reach[target / 32] >> target % 32 & 1)) continue;
            if (seen++ == entry_index) return target;
        }
    }
    return sz_regex_none_simt_k;
}

/**
 *  @brief Walks @p haystack from unit boundary @p begin, @p offset bytes into the folds of its unit
 *      after @p before, in the NFA state @p entry with its slots symbolic, short of @p stop and
 *      past @p bound as @ref sz_regex_captures_walk_simt_ steps, as
 *      @c sz_regex_captures_record_metal_ does.
 *
 *  The @p record takes the entry and its exits, deduplicated in order, with their slots, and the
 *  last match the walk found, if any.
 */
STRINGZILLA_DEVICE void sz_regex_captures_record_simt_(sz_regex_engine_t const *engine, sz_regex_pike_simt_t *pike,
                                                       sz_regex_haystack_simt_t const *haystack, sz_size_t begin,
                                                       sz_size_t offset, sz_u32_t before, sz_u32_t entry,
                                                       sz_size_t stop, sz_size_t bound, sz_size_t slots,
                                                       sz_size_t *record) {
    sz_size_t last_step = 0, exits = 0, thread_index, other, slot;
    sz_bool_t matched, known;
    pike->first = haystack->first, pike->slots_count = slots;
    pike->entered[0] = entry, pike->entered_count = 1;
    for (slot = 0; slot != slots; ++slot)
        pike->entered_slots[slot] = sz_regex_captures_symbol_simt_k | slot, pike->matched[slot] = STRINGZILLA_SIZE_MAX;
    matched = sz_regex_captures_walk_simt_(engine, pike, haystack->text, haystack->length, begin, offset, before, stop,
                                           bound, &last_step);
    for (thread_index = 0; thread_index != pike->entered_count; ++thread_index) {
        sz_size_t *exit;
        for (other = 0, known = sz_false_k; other != exits && !known; ++other)
            known = (sz_bool_t)((sz_u32_t)record[4 + slots + other * (1 + slots)] == pike->entered[thread_index]);
        if (known) continue;
        exit = record + 4 + slots + exits++ * (1 + slots);
        exit[0] = pike->entered[thread_index];
        for (slot = 0; slot != slots; ++slot) exit[1 + slot] = pike->entered_slots[thread_index * slots + slot];
    }
    for (slot = 0; slot != slots; ++slot) record[4 + slot] = pike->matched[slot];
    record[1] = (sz_size_t)matched | (sz_size_t)pike->pattern << 32, record[2] = pike->end;
    record[0] = entry | exits << 32;
}

/**
 *  @brief Walks every captures chunk from each NFA state it may enter in, one thread per chunk and
 *      entry, as @c sz_regex_captures_chunks_metal_kernel_ does.
 *
 *  An entry is the target of a range link the byte before the chunk's edge takes, or the pattern's
 *  start in a match's first chunk. Its PikeVM starts with the entry's slots symbolic and records
 *  its exits at the chunk's end, deduplicated in order, and the last match it found, if any.
 */
STRINGZILLA_DEVICE void sz_regex_captures_chunks_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                       sz_regex_round_simt_t round) {
    sz_bool_t const folded = (sz_bool_t)(engine.case_sensitivity != sz_cased_k);
    sz_size_t const entries = round.captures_entries, slots = round.pike_slots;
    sz_size_t const words = 4 + slots + entries * (1 + slots), items = round.captures_chunks * entries;
    sz_size_t const count = round.chunk_offsets[round.extent->chunks_count], stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const width = sz_regex_captures_width_simt_(&round);
    sz_u32_t const *const dispatches = (sz_u32_t const *)round.checkpoints;
    sz_size_t *const records = (sz_size_t *)sz_advance_bytes_(round.walks, items * round.walk_bytes);
    sz_regex_pike_simt_t pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    sz_size_t item = thread;
    // Only a long match opens the window's chunks, so each block returns at once without one.
    if (!dispatches[9]) return;
    for (; item < items; item += stride) {
        sz_size_t const chunk = item / entries, entry_index = item % entries;
        sz_size_t *const record = records + item * words;
        sz_size_t low = 0, high = count, start, stop, begin, end, chunks, local, chunk_begin, chunk_end, offset;
        sz_regex_haystack_simt_t haystack;
        sz_u32_t pattern, before, entry;
        sz_bool_t final, first, last;
        record[0] = sz_regex_none_simt_k;
        // The owner is the last candidate whose first chunk is at or before this one.
        while (high - low > 1) {
            sz_size_t const middle = (low + high) / 2;
            if ((sz_u32_t)round.drifts[middle] <= chunk) low = middle;
            else high = middle;
        }
        chunks = sz_regex_captures_piece_simt_(&engine, haystacks, &round, low, &haystack, &start, &stop, &begin, &end,
                                               &pattern, &final);
        local = chunk - (sz_u32_t)round.drifts[low];
        if (local >= chunks) continue;
        chunk_begin = local ? sz_min_of_two(begin + local * width, end) : begin;
        chunk_end = local + 1 == chunks ? end : sz_min_of_two(begin + (local + 1) * width, end);
        if (folded && local) chunk_begin = sz_regex_boundary_simt_(haystack.text, haystack.length, chunk_begin);
        if (folded && local + 1 != chunks)
            chunk_end = sz_regex_boundary_simt_(haystack.text, haystack.length, chunk_end);
        first = (sz_bool_t)(!local && begin == start), last = (sz_bool_t)(final && local + 1 == chunks);
        offset = first ? pattern >> sz_regex_offset_shift_simt_k : 0;
        before = sz_regex_captures_before_simt_(folded, haystack.text, haystack.length, chunk_begin, offset);
        entry = !first        ? sz_regex_captures_entry_simt_(&engine, STRINGZILLA_NULL, before, entry_index)
                : entry_index ? sz_regex_none_simt_k
                              : engine.patterns_starts[pattern & ((1u << sz_regex_pattern_bits_k) - 1u)];
        if (entry == sz_regex_none_simt_k) continue;
        sz_regex_captures_record_simt_(&engine, &pike, &haystack, chunk_begin, offset, before, entry,
                                       last ? STRINGZILLA_SIZE_MAX : chunk_end, last ? stop : STRINGZILLA_SIZE_MAX,
                                       slots, record);
    }
}

/** Resolves a chunk's @p value against the slots of the entry thread it started from. */
STRINGZILLA_DEVICE sz_size_t sz_regex_captures_resolve_simt_(sz_size_t value, sz_size_t const *entry_slots) {
    return value & sz_regex_captures_symbol_simt_k ? entry_slots[value & ~sz_regex_captures_symbol_simt_k] : value;
}

/**
 *  @brief Composes one chunk's @p records into the parked captures @p state, as
 *      @c sz_regex_captures_compose_metal_ does.
 *
 *  Each parked thread, in priority order, takes the record of its entry. The exits enter the next
 *  chunk, the first occurrence of each state kept, until the first record that matched, which
 *  gives the match and cuts every thread after it.
 */
STRINGZILLA_DEVICE void sz_regex_captures_compose_simt_(sz_size_t const *records, sz_size_t entries, sz_size_t slots,
                                                        sz_size_t *state) {
    sz_size_t const words = 4 + slots + entries * (1 + slots);
    sz_size_t *const current = state + 6 + slots, *const next = current + entries * (1 + slots);
    sz_size_t next_count = 0, thread_index, entry, exit, other, slot, word;
    for (thread_index = 0; thread_index != state[3]; ++thread_index) {
        sz_size_t const *const thread_state = current + thread_index * (1 + slots);
        sz_size_t const *record = STRINGZILLA_NULL;
        for (entry = 0; entry != entries && !record; ++entry)
            if ((sz_u32_t)records[entry * words] == (sz_u32_t)thread_state[0]) record = records + entry * words;
        if (!record) continue;
        for (exit = 0; exit != record[0] >> 32; ++exit) {
            sz_size_t const *const source = record + 4 + slots + exit * (1 + slots);
            sz_size_t *target;
            sz_bool_t known = sz_false_k;
            for (other = 0; other != next_count && !known; ++other)
                known = (sz_bool_t)(next[other * (1 + slots)] == (sz_u32_t)source[0]);
            if (known) continue;
            target = next + next_count++ * (1 + slots);
            target[0] = (sz_u32_t)source[0];
            for (slot = 0; slot != slots; ++slot)
                target[1 + slot] = sz_regex_captures_resolve_simt_(source[1 + slot], thread_state + 1);
        }
        if (!(record[1] & 1)) continue;
        state[2] = 1, state[4] = record[1] >> 32, state[5] = record[2];
        for (slot = 0; slot != slots; ++slot)
            state[6 + slot] = sz_regex_captures_resolve_simt_(record[4 + slot], thread_state + 1);
        break;
    }
    for (word = 0; word != next_count * (1 + slots); ++word) current[word] = next[word];
    state[3] = next_count;
}

/**
 *  @brief Composes the chunks of every long match's piece in order, one thread per long match, as
 *  @c sz_regex_captures_merge_metal_kernel_ does, parking its state and slots in the checkpoints.
 *
 *  The real threads entering a chunk map to its entries in priority order. The first entry that
 *  matched gives the match its last match, and cuts every entry after it, and the exits of the
 *  entries up to it, first occurrence kept, enter the next chunk. A match running past the window
 *  is counted, so its next piece composes on from the parked threads.
 */
STRINGZILLA_DEVICE void sz_regex_captures_merge_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                      sz_regex_round_simt_t round) {
    sz_size_t const entries = round.captures_entries, slots = round.pike_slots;
    sz_size_t const words = 4 + slots + entries * (1 + slots), parked_stride = 6 + slots + 2 * entries * (1 + slots);
    sz_size_t const count = round.chunk_offsets[round.extent->chunks_count];
    sz_size_t const *const records = (sz_size_t const *)sz_advance_bytes_const_(
        round.walks, round.captures_chunks * entries * round.walk_bytes);
    sz_u32_t const *const dispatches = (sz_u32_t const *)round.checkpoints;
    sz_size_t *const parked = (sz_size_t *)round.checkpoints + sz_regex_captures_dispatches_simt_k;
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    // Only a long match opens the window's merge, so each block returns at once without one.
    if (!dispatches[12]) return;
    for (; index < count; index += stride) {
        sz_regex_haystack_simt_t haystack;
        sz_size_t start, stop, begin, end, chunks, ordinal, chunk, slot;
        sz_size_t *state, *current;
        sz_u32_t pattern;
        sz_bool_t last;
        chunks = sz_regex_captures_piece_simt_(&engine, haystacks, &round, index, &haystack, &start, &stop, &begin,
                                               &end, &pattern, &last);
        if (!round.captures_window && index + 1 == count)
            parked[0] = (round.drifts[index] >> 32) + (chunks != 0), parked[1] = parked_stride;
        if (!chunks) continue;
        ordinal = round.captures_window ? sz_regex_captures_parked_simt_(parked, haystack.first + start)
                                        : round.drifts[index] >> 32;
        state = parked + 2 + ordinal * parked_stride, current = state + 6 + slots;
        if (!round.captures_window) {
            state[0] = haystack.first + start, state[1] = 0, state[2] = 0, state[3] = 1;
            state[4] = sz_regex_none_simt_k, state[5] = 0;
            current[0] = engine.patterns_starts[pattern & ((1u << sz_regex_pattern_bits_k) - 1u)];
            for (slot = 0; slot != slots; ++slot)
                state[6 + slot] = STRINGZILLA_SIZE_MAX, current[1 + slot] = STRINGZILLA_SIZE_MAX;
        }
        for (chunk = (sz_u32_t)round.drifts[index]; chunk != (sz_u32_t)round.drifts[index] + chunks; ++chunk)
            sz_regex_captures_compose_simt_(records + chunk * entries * words, entries, slots, state);
        if (last) state[1] = 1;
        else atomicAdd(round.counters + sz_regex_captures_paused_counter_simt_k, 1u);
    }
}

/** Gives the threads parked at each chunk edge one leader per distinct ordered list, one
 *  thread per record, as @c sz_regex_ends_pike_intern_metal_kernel_ does: the first to take a
 *  slot of the table owns it, and a record joins the leader whose owner's edge and list equal
 *  its own, exactly. */
STRINGZILLA_DEVICE void sz_regex_ends_pike_intern_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                        sz_regex_round_simt_t round) {
    sz_regex_ends_pike_simt_t const parked = sz_regex_ends_pike_view_simt_(&engine, &round);
    sz_size_t const tried = round.counters[sz_regex_ends_pike_parked_counter_simt_k];
    sz_size_t const count = sz_min_of_two(tried, round.ends_pike_records);
    sz_size_t const leaders = round.ends_pike_leaders, stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_unused_(haystacks);
    if (index == 0) parked.header[0] = count, parked.header[1] = tried - count;
    for (; index < count; index += stride) {
        sz_size_t *const record = parked.records + index * parked.record_words;
        sz_size_t const states = record[1] >> 32;
        sz_size_t hash = record[3] * 0x9E3779B97F4A7C15ull, state, probe, slot, *leader;
        for (state = 0; state != states; ++state) hash = (hash ^ record[7 + state]) * 0x100000001B3ull;
        for (probe = 0, slot = hash % leaders; probe != leaders; ++probe, slot = (slot + 1) % leaders) {
            sz_u32_t const owner = atomicCAS(parked.owners + slot, 0u, (sz_u32_t)(index + 1));
            sz_size_t const *other;
            sz_bool_t same;
            other = owner ? parked.records + (owner - 1) * parked.record_words : record;
            same = (sz_bool_t)(other[3] == record[3] && other[1] >> 32 == states);
            for (state = 0; same && state != states; ++state) same = (sz_bool_t)(other[7 + state] == record[7 + state]);
            if (!same) continue;
            record[5] = slot;
            break;
        }
        // The record that took its slot starts the leader with its own threads.
        if (record[5] == sz_regex_none_simt_k || parked.owners[record[5]] != index + 1) continue;
        leader = parked.leaders + record[5] * parked.leader_words;
        leader[0] = record[3], leader[1] = 0, leader[2] = 0, leader[3] = states;
        leader[4] = sz_regex_none_simt_k, leader[5] = 0;
        for (state = 0; state != states; ++state) leader[6 + state] = record[7 + state];
    }
}

/** Marks NFA state @p state in the bitset @p reach. @return Whether it was not marked yet. */
STRINGZILLA_DEVICE sz_bool_t sz_regex_ends_pike_mark_simt_(sz_u32_t *reach, sz_u32_t state) {
    if (state == sz_regex_none_simt_k || reach[state / 32] >> state % 32 & 1) return sz_false_k;
    reach[state / 32] |= 1u << state % 32;
    return sz_true_k;
}

/** Marks every NFA state the leaders' threads can reach, on one thread, as
 *  @c sz_regex_ends_pike_reach_metal_kernel_ does, so their chunks enter in those alone. */
STRINGZILLA_DEVICE void sz_regex_ends_pike_reach_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                       sz_regex_round_simt_t round) {
    sz_regex_ends_pike_simt_t const parked = sz_regex_ends_pike_view_simt_(&engine, &round);
    sz_u32_t const states_count = engine.nfa_states_count;
    sz_size_t index, state;
    sz_u32_t word, node_index, link;
    sz_bool_t grown = sz_true_k;
    sz_unused_(haystacks);
    if (blockIdx.x || threadIdx.x) return;
    for (word = 0; word != sz_size_divide_round_up(states_count, 32); ++word) parked.reach[word] = 0;
    // Every record lists the threads of its leader, if it has one.
    for (index = 0; index != parked.header[0]; ++index) {
        sz_size_t const *const record = parked.records + index * parked.record_words;
        for (state = 0; state != record[1] >> 32; ++state)
            sz_regex_ends_pike_mark_simt_(parked.reach, (sz_u32_t)record[7 + state]);
    }
    // A look or an empty state steps on to its target, and any other follows its links.
    while (grown) {
        grown = sz_false_k;
        for (node_index = 0; node_index != states_count; ++node_index) {
            sz_regex_nfa_state_t const node = engine.nfa_states[node_index];
            if (!(parked.reach[node_index / 32] >> node_index % 32 & 1)) continue;
            if (node.kind == sz_regex_nfa_look_k || node.kind == sz_regex_nfa_empty_k) {
                grown = (sz_bool_t)(sz_regex_ends_pike_mark_simt_(parked.reach, node.target) || grown);
                continue;
            }
            for (link = node.first_link; link != sz_regex_none_simt_k; link = engine.nfa_links[link].next)
                grown = (sz_bool_t)(sz_regex_ends_pike_mark_simt_(parked.reach, engine.nfa_links[link].target) ||
                                    grown);
        }
    }
}

/** The first slot of the current window of the PikeVM end walks of @p round, @p span taking its
 *  slots: the first window, then the rest of the one haystack every leader walking past it is in,
 *  as @c sz_regex_ends_pike_origin_metal_ finds them. */
STRINGZILLA_DEVICE sz_size_t sz_regex_ends_pike_origin_simt_(sz_strings_view_t haystacks,
                                                             sz_regex_round_simt_t const *round, sz_size_t *span) {
    sz_regex_haystack_simt_t haystack;
    sz_size_t origin, end;
    *span = sz_regex_ends_pike_window_simt_(round);
    if (!round->captures_window) return round->segment_begin;
    origin = round->segment_begin + *span;
    haystack = sz_regex_haystack_simt_(haystacks, sz_regex_haystack_at_simt_(haystacks, origin, 0));
    end = haystack.first + haystack.length + 1;
    *span = end > origin ? end - origin : 0;
    return origin;
}

/**
 *  @brief Walks every chunk of the current window's grid from each NFA state the leaders reach that
 *      it may enter in, one thread per chunk and entry, as
 *      @c sz_regex_ends_pike_chunks_metal_kernel_ does.
 *
 *  A chunk belongs to the haystack holding its first slot, and takes the step at that haystack's
 *  end when the end falls inside it.
 */
STRINGZILLA_DEVICE void sz_regex_ends_pike_chunks_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                        sz_regex_round_simt_t round) {
    sz_regex_ends_pike_simt_t const parked = sz_regex_ends_pike_view_simt_(&engine, &round);
    sz_bool_t const folded = (sz_bool_t)(engine.case_sensitivity != sz_cased_k);
    sz_size_t const entries = round.captures_entries, words = 4 + entries, items = round.captures_chunks * entries;
    sz_size_t span;
    sz_size_t const origin = sz_regex_ends_pike_origin_simt_(haystacks, &round, &span);
    sz_size_t const width = sz_size_divide_round_up(span, round.captures_chunks);
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x,
                    stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t *const records = (sz_size_t *)sz_advance_bytes_(round.walks, items * round.walk_bytes);
    sz_regex_pike_simt_t pike;
    sz_size_t item;
    if (!parked.header[0]) return;
    pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    for (item = thread; item < items; item += stride) {
        sz_size_t const chunk = item / entries, begin_slot = origin + chunk * width;
        sz_size_t const end_slot = sz_min_of_two(begin_slot + width, origin + span);
        sz_size_t *const record = records + item * words;
        sz_regex_haystack_simt_t haystack;
        sz_size_t begin, stop, length;
        sz_u32_t before, entry;
        sz_bool_t last;
        record[0] = sz_regex_none_simt_k;
        if (begin_slot >= sz_min_of_two(end_slot, round.extent->slots_count)) continue;
        haystack = sz_regex_haystack_simt_(haystacks, sz_regex_haystack_at_simt_(haystacks, begin_slot, 0));
        length = haystack.length, begin = begin_slot - haystack.first, stop = end_slot - haystack.first;
        last = (sz_bool_t)(haystack.first + length < end_slot);
        if (folded && begin < length) begin = sz_regex_boundary_simt_(haystack.text, length, begin);
        if (folded && !last && stop < length) stop = sz_regex_boundary_simt_(haystack.text, length, stop);
        before = sz_regex_captures_before_simt_(folded, haystack.text, length, begin, 0);
        entry = sz_regex_captures_entry_simt_(&engine, parked.reach, before, item % entries);
        if (entry == sz_regex_none_simt_k) continue;
        sz_regex_captures_record_simt_(&engine, &pike, &haystack, begin, 0, before, entry,
                                       last ? STRINGZILLA_SIZE_MAX : stop, last ? length : STRINGZILLA_SIZE_MAX, 0,
                                       record);
    }
}

/** Composes each leader's threads over the current window's chunks from its edge on, one thread per
 *  leader, as @c sz_regex_ends_pike_compose_metal_kernel_ does: a leader ends with its haystack or
 *  its threads, and one still walking at the window's end is counted. */
STRINGZILLA_DEVICE void sz_regex_ends_pike_compose_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                         sz_regex_round_simt_t round) {
    sz_regex_ends_pike_simt_t const parked = sz_regex_ends_pike_view_simt_(&engine, &round);
    sz_size_t const entries = round.captures_entries, words = 4 + entries, items = round.captures_chunks * entries;
    sz_size_t span;
    sz_size_t const origin = sz_regex_ends_pike_origin_simt_(haystacks, &round, &span);
    sz_size_t const width = sz_size_divide_round_up(span, round.captures_chunks);
    sz_size_t const *const records = (sz_size_t const *)sz_advance_bytes_const_(round.walks, items * round.walk_bytes);
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t slot = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; slot < round.ends_pike_leaders; slot += stride) {
        sz_size_t *const leader = parked.leaders + slot * parked.leader_words;
        sz_regex_haystack_simt_t haystack;
        sz_size_t chunk;
        if (!parked.owners[slot] || leader[1]) continue;
        haystack = sz_regex_haystack_simt_(haystacks, sz_regex_haystack_at_simt_(haystacks, leader[0], 0));
        for (chunk = round.captures_window ? 0 : (leader[0] - origin) / width;
             chunk < round.captures_chunks && !leader[1]; ++chunk) {
            sz_size_t const end_slot = sz_min_of_two(origin + (chunk + 1) * width, origin + span);
            sz_regex_captures_compose_simt_(records + chunk * entries * words, entries, 0, leader);
            if (!leader[3] || haystack.first + haystack.length < end_slot) leader[1] = 1;
        }
        if (!leader[1]) atomicAdd(round.counters + sz_regex_captures_paused_counter_simt_k, 1u);
    }
}

/** Settles every parked candidate, one thread per record, as
 *  @c sz_regex_ends_pike_settle_metal_kernel_ does: to its leader's match when it found one, which
 *  outranks every accept before the edge, else to its accept so far, else to the next rune its unit
 *  folds to, which waits for another pass. */
STRINGZILLA_DEVICE void sz_regex_ends_pike_settle_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                        sz_regex_round_simt_t round) {
    sz_regex_ends_pike_simt_t const parked = sz_regex_ends_pike_view_simt_(&engine, &round);
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    // The walks past the records' room wait too, and the host cleared their count.
    if (index == 0) atomicAdd(round.counters + sz_regex_ends_pike_parked_counter_simt_k, (sz_u32_t)parked.header[1]);
    for (; index < parked.header[0]; index += stride) {
        sz_size_t const *const record = parked.records + index * parked.record_words;
        sz_size_t const item = (sz_u32_t)record[0], offset = record[0] >> 32;
        sz_size_t const *const leader = record[5] != sz_regex_none_simt_k
                                            ? parked.leaders + record[5] * parked.leader_words
                                            : STRINGZILLA_NULL;
        sz_regex_result_simt_t result;
        result.link = sz_regex_none_simt_k, result.pattern = sz_regex_none_simt_k, result.end = 0;
        if (leader && leader[2])
            result.pattern = (sz_u32_t)leader[4] | (sz_u32_t)offset << sz_regex_offset_shift_simt_k,
            result.end = record[4] + leader[5];
        else if (leader && (sz_u32_t)record[1] != sz_regex_none_simt_k)
            result.pattern = (sz_u32_t)record[1] | (sz_u32_t)offset << sz_regex_offset_shift_simt_k,
            result.end = record[4] + record[2];
        else {
            sz_regex_haystack_simt_t const haystack = sz_regex_haystack_simt_(
                haystacks, sz_regex_haystack_at_simt_(haystacks, record[4], 0));
            sz_utf8_folded_image_t image;
            sz_size_t next = offset;
            image.length = 1, image.rune_ends = 1;
            if (engine.case_sensitivity != sz_cased_k && !round.offsets && record[6] != haystack.length)
                sz_regex_unit_after_simt_(sz_true_k, haystack.text, haystack.length, record[6], &image);
            // A record no leader took walks its rune again,
            // else the next rune its unit folds to walks.
            while (leader && next < image.length && !(image.rune_ends >> next & 1)) ++next;
            next += leader != STRINGZILLA_NULL;
            if (next < image.length) {
                result.link = sz_regex_ends_pike_waiting_simt_k, result.end = next;
                atomicAdd(round.counters + sz_regex_ends_pike_parked_counter_simt_k, 1u);
            }
        }
        round.results[item] = result;
    }
}

/** Follows the search through one chunk from every candidate as an entry, right to left, one thread
 *  per chunk, and seeds each haystack's chain, as @c sz_regex_chain_metal_kernel_ does. */
STRINGZILLA_DEVICE void sz_regex_chain_simt_(sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    sz_size_t const begin = round.segment_begin, cursor = round.carry->cursor;
    sz_bool_t const refusing = (sz_bool_t)(round.carry->refusing != 0);
    sz_u32_t const count = (sz_u32_t)round.chunk_offsets[round.extent->chunks_count];
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_u32_t const first = (sz_u32_t)round.chunk_offsets[chunk], end = (sz_u32_t)round.chunk_offsets[chunk + 1];
        sz_size_t haystack_index;
        sz_regex_haystack_simt_t haystack;
        sz_bool_t leaves = sz_false_k;
        sz_u32_t index;
        if (first == end) continue;
        haystack_index = sz_regex_haystack_at_simt_(haystacks, begin + round.slots[end - 1],
                                                    round.chunk_haystacks[chunk]);
        haystack = sz_regex_haystack_simt_(haystacks, haystack_index);
        for (index = end; index-- != first;) {
            sz_size_t const mark = begin + round.slots[index];
            sz_size_t last;
            sz_regex_result_simt_t result;
            sz_u32_t next = index + 1, jump;
            sz_bool_t seed;
            while (mark < haystack.first) haystack = sz_regex_haystack_simt_(haystacks, --haystack_index);
            last = haystack.first + haystack.length;
            result = sz_regex_settle_simt_(&round, index, mark, &haystack);
            if (result.pattern != sz_regex_none_simt_k) {
                next = result.end >= round.extent->segment_end
                           ? count
                           : sz_regex_lower_bound_simt_(round.slots, index, count, result.end - begin);
                if (next < count && begin + round.slots[next] == result.end) {
                    sz_regex_result_simt_t const after = sz_regex_settle_simt_(&round, next, result.end, &haystack);
                    if (after.pattern != sz_regex_none_simt_k && after.end == result.end) ++next;
                }
            }
            jump = next < count && begin + round.slots[next] <= last ? next : sz_regex_none_simt_k;
            round.nexts[index] = jump;
            round.exits[index] = jump == sz_regex_none_simt_k || jump >= end ? jump : round.exits[jump];
            leaves = (sz_bool_t)(leaves || round.exits[index] != sz_regex_none_simt_k);

            // A haystack started in this segment is seeded at its first candidate; the one
            // straddling from the last segment at its first candidate past the cursor, unless that
            // is a refused empty match.
            if (haystack.first >= begin)
                seed = (sz_bool_t)(index == 0 || begin + round.slots[index - 1] < haystack.first);
            else {
                sz_bool_t const first_past = (sz_bool_t)(mark >= cursor &&
                                                         (index == 0 || begin + round.slots[index - 1] < cursor));
                sz_bool_t const refused = (sz_bool_t)(first_past && refusing && mark == cursor &&
                                                      result.pattern != sz_regex_none_simt_k && result.end == mark);
                seed = (sz_bool_t)(first_past && !refused);
                if (index != 0 && !first_past && mark > cursor) {
                    sz_size_t const previous = begin + round.slots[index - 1];
                    sz_bool_t const previous_first =
                        (sz_bool_t)(previous >= cursor && (index == 1 || begin + round.slots[index - 2] < cursor));
                    if (previous_first && refusing && previous == cursor) {
                        sz_regex_result_simt_t const before = sz_regex_settle_simt_(&round, index - 1, previous,
                                                                                    &haystack);
                        seed = (sz_bool_t)(before.pattern != sz_regex_none_simt_k && before.end == previous);
                    }
                }
            }
            round.keep[index] = seed;
        }
        if (leaves) round.flags[0] = 1;
    }
}

/** One round of pointer doubling over the chunk exits: every kept candidate keeps those its next
 *  hops reach, and jumps that far again; a round after one that left nothing to follow retires. */
STRINGZILLA_DEVICE void sz_regex_double_simt_(sz_regex_round_simt_t round) {
    sz_bool_t const even = (sz_bool_t)(round.step % 2 == 0);
    sz_u32_t const *source = even ? round.exits : round.exits_next;
    sz_u32_t *target = even ? round.exits_next : round.exits;
    sz_u32_t const count = (sz_u32_t)round.chunk_offsets[round.extent->chunks_count];
    sz_u32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (!round.flags[round.step]) return;
    for (; index < count; index += gridDim.x * blockDim.x) {
        // A mark set in this round only reaches candidates on the chain anyway.
        sz_bool_t const kept = (sz_bool_t)(round.keep[index] != 0);
        sz_u32_t jump = source[index], hop;
        for (hop = 1; hop != sz_regex_round_hops_simt_k && jump != sz_regex_none_simt_k; ++hop) {
            if (kept) round.keep[jump] = 1;
            jump = source[jump];
        }
        if (kept && jump != sz_regex_none_simt_k) round.keep[jump] = 1;
        target[index] = jump == sz_regex_none_simt_k ? jump : source[jump];
        if (target[index] != sz_regex_none_simt_k) round.flags[round.step + 1] = 1;
    }
}

/**
 *  @brief Follows the chain through one chunk from the candidates the doubling kept, left to right,
 *      one thread per chunk, as the Metal kernel does.
 *
 *  It counts what it keeps, flagging each kept candidate and counting those of the extracted
 *  pattern, or, once the counts are scanned, stores what the call asks.
 */
STRINGZILLA_DEVICE void sz_regex_sweep_simt_(sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    sz_size_t const begin = round.segment_begin, width = (sz_size_t)1 << round.chunk_shift;
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (chunk == 0 && !round.storing)
        round.chunk_kept[round.extent->chunks_count] = 0, round.chunk_sums[round.extent->chunks_count] = 0;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_size_t const low = begin + chunk * width, high = sz_min_of_two(low + width, round.extent->segment_end);
        sz_u32_t const first = (sz_u32_t)round.chunk_offsets[chunk], end = (sz_u32_t)round.chunk_offsets[chunk + 1];
        sz_size_t const base = round.storing ? round.carry->running + round.chunk_kept[chunk] : 0;
        sz_size_t haystack_index = round.chunk_haystacks[chunk], pending = haystack_index;
        sz_size_t last_start = 0, last_end = 0, kept_pattern = 0, marked = STRINGZILLA_SIZE_MAX;
        sz_regex_haystack_simt_t haystack = sz_regex_haystack_simt_(haystacks, haystack_index);
        sz_u32_t expected = sz_regex_none_simt_k, kept = 0, index;
        if (haystack.first < low) ++pending;
        for (index = first; index != end; ++index) {
            sz_size_t const mark = begin + round.slots[index];
            sz_regex_result_simt_t result;
            sz_u32_t pattern;
            if (round.storing)
                for (; pending < haystacks.count && sz_regex_first_slot_simt_(haystacks, pending) <= mark; ++pending)
                    sz_regex_boundary_store_simt_(&round, pending, base + kept);
            while (haystack_index + 1 < haystacks.count &&
                   sz_regex_first_slot_simt_(haystacks, haystack_index + 1) <= mark)
                haystack = sz_regex_haystack_simt_(haystacks, ++haystack_index);
            if (!round.storing) round.kept[index] = 0;
            if (!round.keep[index] && index != expected) continue;
            expected = round.nexts[index];
            result = sz_regex_settle_simt_(&round, index, mark, &haystack);
            if (result.pattern == sz_regex_none_simt_k) continue;
            pattern = result.pattern & ((1u << sz_regex_pattern_bits_k) - 1u);
            if (round.storing && round.contained && haystack_index != marked)
                sz_regex_contained_set_simt_(&round, haystacks.count, marked = haystack_index);
            if (round.storing && base + kept < round.matches_capacity) {
                sz_match_t match;
                match.haystack_index = haystack_index, match.needle_index = pattern;
                match.byte_offset = mark - haystack.first, match.byte_length = result.end - mark;
                round.matches[base + kept] = match;
            }
            if (!round.storing) round.kept[index] = 1, kept_pattern += pattern == round.pattern_index;
            last_start = mark, last_end = result.end, ++kept;
        }
        if (!round.storing) {
            round.chunk_kept[chunk] = kept, round.chunk_sums[chunk] = kept_pattern;
            continue;
        }
        for (; pending < haystacks.count && sz_regex_first_slot_simt_(haystacks, pending) < high; ++pending)
            sz_regex_boundary_store_simt_(&round, pending, base + kept);
        // The chunk with the segment's last kept match tells the carry where its haystack resumes.
        if (kept && round.chunk_kept[chunk] + kept == round.chunk_kept[round.extent->chunks_count])
            round.carry->last_start = last_start, round.carry->last_end = last_end;
    }
}

/** Hands the next segment its carry, launched on one thread, as the Metal kernel does, the last
 *  boundary of whatever the call writes, and the edges of a contains call's bitmap. */
STRINGZILLA_DEVICE void sz_regex_carry_simt_(sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    sz_regex_carry_simt_t *const carry = round.carry;
    sz_size_t const kept = round.chunk_kept[round.extent->chunks_count];
    if (round.extent->segment_end < round.extent->slots_count) {
        sz_size_t const first = sz_regex_first_slot_simt_(
            haystacks, sz_regex_haystack_at_simt_(haystacks, round.extent->segment_end, 0));
        if (kept && carry->last_start >= first) carry->cursor = carry->last_end, carry->refusing = 1;
        else if (first >= round.segment_begin) carry->cursor = first, carry->refusing = 0;
        if (round.rows_offsets && first >= round.segment_begin && first < round.extent->segment_end)
            carry->straddle = carry->counted + sz_regex_counted_before_simt_(&round, first);
    }
    carry->running += kept;
    sz_regex_boundary_store_simt_(&round, haystacks.count, carry->running);
    if (round.offsets) {
        carry->summed += round.chunk_sums[round.extent->chunks_count];
        round.offsets[haystacks.count] = round.extent->slots_count - haystacks.count + carry->summed;
    }
    if (round.rows_offsets) {
        carry->counted += round.chunk_sums[round.extent->chunks_count];
        carry->summed += round.chunk_covers[round.extent->chunks_count];
        round.rows_offsets[haystacks.count] = carry->summed;
    }
    if (round.contained) sz_regex_contained_edges_simt_(&round, haystacks.count);
    *round.overflow += round.counters[sz_regex_refused_counter_simt_k];
}

/** Saves the total each thread's range of counts follows, before the differences overwrite it. */
STRINGZILLA_DEVICE void sz_regex_counts_edges_simt_(sz_size_t const *counts, sz_size_t counts_stride, sz_size_t count,
                                                    sz_size_t *edges) {
    sz_size_t const threads = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const begin = sz_min_of_two(thread * sz_size_divide_round_up(count, threads), count);
    edges[thread] = begin ? counts[(begin - 1) * counts_stride] : 0;
}

/** Turns the running totals the sweep left in @p counts into each haystack's own count, every
 *  thread over its own range right to left, so it reads each total before overwriting it. */
STRINGZILLA_DEVICE void sz_regex_counts_simt_(sz_size_t *counts, sz_size_t counts_stride, sz_size_t count,
                                              sz_size_t const *edges) {
    sz_size_t const threads = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const per_thread = sz_size_divide_round_up(count, threads);
    sz_size_t const begin = sz_min_of_two(thread * per_thread, count), end = sz_min_of_two(begin + per_thread, count);
    sz_size_t index;
    for (index = end; index-- != begin;)
        counts[index * counts_stride] -= index == begin ? edges[thread] : counts[(index - 1) * counts_stride];
}

/** Measures every kept match's replacement, one thread per candidate in each thread's share of the
 *  walks, leaving how far it moves what follows. */
STRINGZILLA_DEVICE void sz_regex_expand_kept_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                   sz_regex_round_simt_t round) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const count = round.chunk_offsets[round.extent->chunks_count];
    sz_regex_pike_simt_t pike;
    sz_size_t item;
    if (thread >= round.walks_count) return;
    pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    for (item = thread; item < count; item += round.walks_count) {
        sz_size_t const mark = round.segment_begin + round.slots[item];
        sz_regex_haystack_simt_t haystack;
        sz_regex_result_simt_t result;
        sz_size_t expanded;
        sz_u32_t pattern;
        round.drifts[item] = 0;
        if (!round.kept[item]) continue;
        haystack = sz_regex_haystack_simt_(
            haystacks,
            sz_regex_haystack_at_simt_(haystacks, mark, round.chunk_haystacks[round.slots[item] >> round.chunk_shift]));
        result = sz_regex_linked_simt_(&round, (sz_u32_t)item);
        pattern = result.pattern & ((1u << sz_regex_pattern_bits_k) - 1u);
        expanded = sz_regex_expand_simt_(&engine, &pike, &haystack,
                                         (sz_u8_t const *)sz_strings_start_simt_(round.replacements, pattern),
                                         sz_strings_length_simt_(round.replacements, pattern), mark - haystack.first,
                                         result.pattern >> sz_regex_offset_shift_simt_k, result.end - haystack.first,
                                         pattern, round.pike_slots, STRINGZILLA_NULL, 0, 0);
        round.drifts[item] = expanded - (result.end - mark);
    }
}

/** Sums the drift of every chunk's kept matches, one thread per chunk, and tells the chunks the
 *  last of them reaches into that they start covered. */
STRINGZILLA_DEVICE void sz_regex_drift_simt_(sz_regex_round_simt_t round) {
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t chunk = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (chunk == 0) round.chunk_sums[round.extent->chunks_count] = 0;
    for (; chunk < round.extent->chunks_count; chunk += stride) {
        sz_size_t drift = 0, covered = 0, next;
        sz_u32_t index;
        for (index = (sz_u32_t)round.chunk_offsets[chunk]; index != (sz_u32_t)round.chunk_offsets[chunk + 1]; ++index)
            if (round.kept[index]) drift += round.drifts[index], covered = sz_regex_linked_simt_(&round, index).end;
        round.chunk_sums[chunk] = drift;
        for (next = chunk + 1;
             next < round.extent->chunks_count && round.segment_begin + (next << round.chunk_shift) <= covered; ++next)
            round.chunk_covers[next] = covered;
    }
}

/**
 *  @brief Writes one chunk's share of the rewritten haystacks, one thread per chunk in each
 *      thread's share of the walks: every byte no kept match covers, every kept match's
 *      replacement, and where each haystack starting in the chunk begins.
 *
 *  Byte @c b of haystack @c h, in slot @c s, lands at <tt>s - h - 1</tt> plus the drift of the kept
 *  matches before it, and a match starting in slot @c s at <tt>s - h</tt> plus the same.
 */
STRINGZILLA_DEVICE void sz_regex_rewrite_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                               sz_regex_round_simt_t round) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const begin = round.segment_begin, width = (sz_size_t)1 << round.chunk_shift;
    sz_regex_pike_simt_t pike;
    sz_size_t chunk;
    if (thread >= round.walks_count) return;
    pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    for (chunk = thread; chunk < round.extent->chunks_count; chunk += round.walks_count) {
        sz_size_t const low = begin + chunk * width, high = sz_min_of_two(low + width, round.extent->segment_end);
        sz_u32_t index = (sz_u32_t)round.chunk_offsets[chunk], end = (sz_u32_t)round.chunk_offsets[chunk + 1];
        sz_size_t drift = round.carry->summed + round.chunk_sums[chunk];
        sz_size_t covered = sz_max_of_two(round.carry->last_end, round.chunk_covers[chunk]);
        sz_size_t haystack_index = round.chunk_haystacks[chunk], slot;
        sz_regex_haystack_simt_t haystack = sz_regex_haystack_simt_(haystacks, haystack_index);
        for (slot = low; slot != high; ++slot) {
            if (haystack_index + 1 < haystacks.count &&
                sz_regex_first_slot_simt_(haystacks, haystack_index + 1) == slot)
                haystack = sz_regex_haystack_simt_(haystacks, ++haystack_index);
            if (slot == haystack.first) round.offsets[haystack_index] = slot - haystack_index + drift;
            else if (slot > covered && slot - haystack_index - 1 + drift < round.target_capacity)
                round.target[slot - haystack_index - 1 + drift] = (char)haystack.text[slot - haystack.first - 1];
            if (index == end || begin + round.slots[index] != slot) continue;
            if (round.kept[index]) {
                sz_regex_result_simt_t const result = sz_regex_linked_simt_(&round, index);
                sz_u32_t const pattern = result.pattern & ((1u << sz_regex_pattern_bits_k) - 1u);
                sz_regex_expand_simt_(
                    &engine, &pike, &haystack, (sz_u8_t const *)sz_strings_start_simt_(round.replacements, pattern),
                    sz_strings_length_simt_(round.replacements, pattern), slot - haystack.first,
                    result.pattern >> sz_regex_offset_shift_simt_k, result.end - haystack.first, pattern,
                    round.pike_slots, round.target, round.target_capacity, slot - haystack_index + drift);
                drift += round.drifts[index], covered = result.end;
            }
            ++index;
        }
    }
}

/** Finds every haystack's first kept match of the extracted pattern and counts its rows, one thread
 *  per chunk in each thread's share of the walks: a match is the first when as many kept matches of
 *  the pattern precede it as precede its haystack. */
STRINGZILLA_DEVICE void sz_regex_firsts_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                              sz_regex_round_simt_t round) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const begin = round.segment_begin;
    sz_regex_pike_simt_t pike;
    sz_size_t chunk;
    if (thread == 0) round.chunk_covers[round.extent->chunks_count] = 0;
    if (thread >= round.walks_count) return;
    pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    for (chunk = thread; chunk < round.extent->chunks_count; chunk += round.walks_count) {
        sz_size_t ranked = round.carry->counted + round.chunk_sums[chunk], preceding = 0, rows = 0;
        sz_size_t haystack_index = round.chunk_haystacks[chunk], ranked_haystack = STRINGZILLA_SIZE_MAX;
        sz_regex_haystack_simt_t haystack = sz_regex_haystack_simt_(haystacks, haystack_index);
        sz_u32_t index;
        for (index = (sz_u32_t)round.chunk_offsets[chunk]; index != (sz_u32_t)round.chunk_offsets[chunk + 1]; ++index) {
            sz_size_t const mark = begin + round.slots[index];
            sz_regex_result_simt_t result;
            sz_u32_t pattern;
            round.exits[index] = 0;
            while (haystack_index + 1 < haystacks.count &&
                   sz_regex_first_slot_simt_(haystacks, haystack_index + 1) <= mark)
                haystack = sz_regex_haystack_simt_(haystacks, ++haystack_index);
            if (!round.kept[index]) continue;
            result = sz_regex_linked_simt_(&round, index);
            pattern = result.pattern & ((1u << sz_regex_pattern_bits_k) - 1u);
            if (pattern != round.pattern_index) continue;
            if (ranked_haystack != haystack_index)
                ranked_haystack = haystack_index,
                preceding = haystack.first >= begin
                                ? round.carry->counted + sz_regex_counted_before_simt_(&round, haystack.first)
                                : round.carry->straddle;
            if (ranked++ != preceding) continue;
            round.exits[index] = (sz_u32_t)sz_regex_rows_write_simt_(
                &engine, &pike, &haystack, haystack_index, mark - haystack.first,
                result.pattern >> sz_regex_offset_shift_simt_k, result.end - haystack.first, pattern, STRINGZILLA_NULL,
                0, 0);
            rows += round.exits[index];
        }
        round.chunk_covers[chunk] = rows;
    }
}

/** Writes the rows the firsts kernel counted and where each haystack starting in a chunk begins
 *  among them, one thread per chunk in each thread's share of the walks. */
STRINGZILLA_DEVICE void sz_regex_rows_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                            sz_regex_round_simt_t round) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t const begin = round.segment_begin, width = (sz_size_t)1 << round.chunk_shift;
    sz_regex_pike_simt_t pike;
    sz_size_t chunk;
    if (thread >= round.walks_count) return;
    pike = sz_regex_pike_carve_simt_(&round, thread, &engine);
    for (chunk = thread; chunk < round.extent->chunks_count; chunk += round.walks_count) {
        sz_size_t const low = begin + chunk * width, high = sz_min_of_two(low + width, round.extent->segment_end);
        sz_size_t const base = round.carry->summed + round.chunk_covers[chunk];
        sz_size_t haystack_index = round.chunk_haystacks[chunk], pending = haystack_index, written = 0;
        sz_regex_haystack_simt_t haystack = sz_regex_haystack_simt_(haystacks, haystack_index);
        sz_u32_t index;
        if (haystack.first < low) ++pending;
        for (index = (sz_u32_t)round.chunk_offsets[chunk]; index != (sz_u32_t)round.chunk_offsets[chunk + 1]; ++index) {
            sz_size_t const mark = begin + round.slots[index];
            sz_regex_result_simt_t result;
            for (; pending < haystacks.count && sz_regex_first_slot_simt_(haystacks, pending) <= mark; ++pending)
                round.rows_offsets[pending] = base + written;
            while (haystack_index + 1 < haystacks.count &&
                   sz_regex_first_slot_simt_(haystacks, haystack_index + 1) <= mark)
                haystack = sz_regex_haystack_simt_(haystacks, ++haystack_index);
            if (!round.exits[index]) continue;
            result = sz_regex_linked_simt_(&round, index);
            sz_regex_rows_write_simt_(&engine, &pike, &haystack, haystack_index, mark - haystack.first,
                                      result.pattern >> sz_regex_offset_shift_simt_k, result.end - haystack.first,
                                      result.pattern & ((1u << sz_regex_pattern_bits_k) - 1u), round.rows,
                                      round.rows_capacity, base + written);
            written += round.exits[index];
        }
        for (; pending < haystacks.count && sz_regex_first_slot_simt_(haystacks, pending) < high; ++pending)
            round.rows_offsets[pending] = base + written;
    }
}

/** Marks every slot of one chunk where a match starts, one thread per chunk, as the Metal kernel
 *  does, each block first staging its tile's text, which its threads read a chunk apart. */
STRINGZILLA_DEVICE void sz_regex_mark_simt_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                            sz_regex_round_simt_t round) {
    extern __shared__ sz_u8_t sz_regex_staged_simt_[];
    __shared__ sz_size_t tile_haystack;
    sz_regex_table_simt_t const table = sz_regex_stage_simt_(&engine, &round, engine.reverse_rows, round.reverse_cells);
    sz_u8_t *const staged = sz_regex_staged_simt_ + sz_regex_staged_bytes_simt_k +
                            round.staged_cells * sizeof(sz_u32_t);
    sz_u8_t const *const tape = (sz_u8_t const *)sz_strings_start_simt_(haystacks, 0);
    sz_u8_t const *const tape_end = (sz_u8_t const *)sz_strings_start_simt_(haystacks, haystacks.count);
    sz_size_t const width = (sz_size_t)1 << round.chunk_shift, tile_slots = width * blockDim.x;
    sz_u32_t const accepts = engine.reverse_accepts_begin;
    sz_size_t tile;
    // The scan reads one entry past the chunks, which ends up holding the candidates' total.
    if (blockIdx.x == 0 && threadIdx.x == 0) round.chunk_offsets[round.extent->chunks_count] = 0;
    for (tile = blockIdx.x; tile * blockDim.x < round.extent->chunks_count; tile += gridDim.x) {
        sz_size_t const chunk = tile * blockDim.x + threadIdx.x, tile_low = round.segment_begin + tile * tile_slots;
        sz_size_t const low = round.segment_begin + chunk * width;
        sz_size_t const high = sz_min_of_two(low + width, round.extent->segment_end);
        sz_size_t index, word, first_byte;
        sz_u64_t *const words = round.starts + (low - round.segment_begin) / 64;
        sz_u8_t const *origin;
        sz_u32_t marked = 0;
        // The last tile's walks are done with its text and its haystack before either is replaced.
        __syncthreads();
        if (threadIdx.x == 0) tile_haystack = sz_regex_haystack_at_simt_(haystacks, tile_low, 0);
        __syncthreads();
        // A tile's bytes run from the byte before its first slot, as each slot past the first of a
        // haystack stands for the byte before it, and span at most its slots.
        first_byte = tile_low > tile_haystack ? tile_low - tile_haystack - 1 : 0;
        origin = sz_regex_stage_text_simt_(
            staged, tape + first_byte, tape + sz_min_of_two(first_byte + tile_slots + 1, (sz_size_t)(tape_end - tape)),
            tape, tape_end);
        __syncthreads();
        if (chunk >= round.extent->chunks_count) continue;
        index = sz_regex_haystack_at_simt_(haystacks, low, tile_haystack);
        round.chunk_haystacks[chunk] = index;
        for (word = 0; word != width / 64; ++word) words[word] = 0;
        for (; index < haystacks.count; ++index) {
            sz_regex_haystack_simt_t const haystack = sz_regex_haystack_simt_(haystacks, index);
            sz_size_t begin_byte, end_byte, at;
            sz_u32_t state, bit;
            if (haystack.first >= high) break;
            begin_byte = low > haystack.first ? low - haystack.first - 1 : 0;
            end_byte = sz_min_of_two(haystack.length, high - haystack.first - 1);
            state = end_byte == haystack.length ? engine.reverse_starts[0] : round.entries[chunk];
            for (at = end_byte; at != begin_byte;) {
                sz_u32_t const count = (sz_u32_t)sz_min_of_two(at - begin_byte, (sz_size_t)sz_regex_run_bytes_simt_k);
                sz_u32_t const mask = sz_regex_run_back_staged_simt_(&table, &state, staged,
                                                                     (sz_size_t)(haystack.text + at - origin),
                                                                     haystack.first + at, count, accepts);
                at -= count;
                if (!mask) continue;
                // A byte's own slot marks the match starting right after it.
                bit = (sz_u32_t)(haystack.first + 1 + at - low);
                words[bit / 64] |= (sz_u64_t)mask << (bit % 64);
                if (bit % 64 + count > 64) words[bit / 64 + 1] |= (sz_u64_t)mask >> (64 - bit % 64);
                marked += (sz_u32_t)sz_u32_popcount_simt_(mask);
            }
            if (haystack.first < low || sz_regex_step_edge_simt_(&table, state, haystack.first) < accepts) continue;
            bit = (sz_u32_t)(haystack.first - low);
            words[bit / 64] |= (sz_u64_t)1 << (bit % 64), ++marked;
        }
        round.chunk_offsets[chunk] = marked;
    }
}

#pragma endregion Kernels

/*  What each vendor's host side shares: the launches of a call and the checks before them, which
 *  take the vendor's own runtime steps and the figures of its device as arguments. */
#pragma region Launches

/** Blocks per multiprocessor a grid-strided launch covers the device with. */
enum { sz_regex_blocks_per_multiprocessor_simt_k = 8 };

/** The kernels a tier's rounds launch, the blocks each cluster of its scans spans, and the
 *  capability its engines record. */
typedef struct sz_regex_entry_points_simt_t {

    /** Marks every slot where a match starts, staging each tile's text, as
     *  @ref sz_regex_mark_simt_ does. */
    void const *mark;

    /** Scans values in place. */
    void const *scan;

    /** Scans the starts per chunk in 32 bits. */
    void const *scan_bounded;

    /** Writes the call's plan, as @ref sz_regex_plan_simt_ does. */
    void const *plan;

    /** Opens the next PikeVM end pass where the last left walks waiting, or the next window where a
     *  leader walks on, as @ref sz_regex_gate_simt_ does. */
    void const *gate;

    /** Retires the call where a segment marks more candidates than its arrays hold, as
     *  @ref sz_regex_budget_simt_ does. */
    void const *budget;

    /** Bounds what each chunk hands on over the pass's NFA or positions, as
     *  @ref sz_regex_bound_simt_ does. */
    void const *bound;

    /** Bounds what each chunk hands on over a body's DFA. */
    void const *bound_dfa;

    /** Settles the wide chunks over the pass's NFA or positions, as
     *  @ref sz_regex_bound_pieces_simt_ does. */
    void const *bound_pieces;

    /** Settles the wide chunks over a body's DFA. */
    void const *bound_pieces_dfa;

    /** Maps the undecided elements each chunk hands on over the pass's NFA or positions, as
     *  @ref sz_regex_affine_simt_ does. */
    void const *affine;

    /** Maps the undecided elements each chunk hands on over a body's DFA. */
    void const *affine_dfa;

    /** Doubles the chunks' affine maps for one round, as @ref sz_regex_affine_double_simt_
     *  does. */
    void const *affine_double;

    /** Records where the pass's lookarounds hold, walking its NFA or positions, as
     *  @ref sz_regex_looks_simt_ does. */
    void const *looks;

    /** Records where the pass's lookarounds hold, walking a body's DFA. */
    void const *looks_dfa;

    /** Writes the one-byte lookarounds into the segment's half of the table, as
     *  @ref sz_regex_singles_simt_ does. */
    void const *singles;

    /** Primes every chunk whose last haystack runs past its right edge, as
     *  @ref sz_regex_prime_simt_ does. */
    void const *prime;

    /** Settles every wide chunk priming left, as @ref sz_regex_prime_pieces_simt_ does. */
    void const *prime_pieces;

    /** Points every unsettled chunk at what settles it, as @ref sz_regex_compose_simt_
     *  does. */
    void const *compose;

    /** Doubles over the unsettled chunks for one round, as
     *  @ref sz_regex_compose_double_simt_ does. */
    void const *compose_double;

    /** Marks every slot the engine's prefixes keep, as @ref sz_regex_mark_prefixes_simt_
     *  does. */
    void const *mark_prefixes;

    /** Marks every slot where a match of a folded walk starts, as
     *  @ref sz_regex_mark_folded_simt_ does. */
    void const *mark_folded;

    /** Marks every start by stepping position sets over bytes, as
     *  @ref sz_regex_mark_positions_simt_ does. */
    void const *mark_positions;

    /** Marks every start by stepping position sets over folded runes. */
    void const *mark_positions_folded;

    /** Lists each chunk's candidates in slot order, as @ref sz_regex_list_simt_ does. */
    void const *list;

    /** Walks every candidate to its end with a PikeVM, linking nothing, as
     *  @ref sz_regex_ends_pike_simt_ does. */
    void const *ends_pike;

    /** Walks every candidate of a chunk to its end, right to left, as
     *  @ref sz_regex_ends_simt_ does. */
    void const *ends;

    /** Walks every link on from its chunk's edge, as @ref sz_regex_links_simt_ does. */
    void const *links;

    /** Walks on the links that outlived their first thread, as @ref sz_regex_continue_simt_
     *  does. */
    void const *continue_cased;

    /** Walks on the folded links that outlived their first thread. */
    void const *continue_folded;

    /** Doubles over the links for one round, as @ref sz_regex_links_double_simt_ does. */
    void const *links_double;

    /** Tries the later runes of every folded candidate that found no match, as
     *  @ref sz_regex_retry_folded_simt_ does. */
    void const *retry_folded;

    /** Walks on with a warp each the folded retries that outlived their thread, as
     *  @ref sz_regex_retry_resume_simt_ does. */
    void const *retry_resume;

    /** Settles each candidate whose retries parked to the lowest rune that matched, as
     *  @ref sz_regex_retry_settle_simt_ does. */
    void const *retry_settle;

    /** Drops a folded rewrite's matches covering a part of a letter, as @ref sz_regex_whole_simt_
     *  does. */
    void const *whole;

    /** Moves the starts of kept matches on to the tightest span, as @ref sz_regex_tighten_simt_
     *  does. */
    void const *tighten;

    /** Counts each long match's captures chunks, as @ref sz_regex_captures_plan_simt_
     *  does. */
    void const *captures_plan;

    /** Walks every captures chunk from each entry, as
     *  @ref sz_regex_captures_chunks_simt_ does. */
    void const *captures_chunks;

    /** Composes each long match's chunks, as @ref sz_regex_captures_merge_simt_ does. */
    void const *captures_merge;

    /** Gives the parked end walks their leaders, as @ref sz_regex_ends_pike_intern_simt_
     *  does. */
    void const *ends_pike_intern;

    /** Marks the states the leaders reach, as @ref sz_regex_ends_pike_reach_simt_ does. */
    void const *ends_pike_reach;

    /** Walks the window's chunk grid from each entry, as
     *  @ref sz_regex_ends_pike_chunks_simt_ does. */
    void const *ends_pike_chunks;

    /** Composes each leader over the window's chunks, as
     *  @ref sz_regex_ends_pike_compose_simt_ does. */
    void const *ends_pike_compose;

    /** Settles every parked end walk, as @ref sz_regex_ends_pike_settle_simt_ does. */
    void const *ends_pike_settle;

    /** Follows the search through each chunk from every candidate, as
     *  @ref sz_regex_chain_simt_ does. */
    void const *chain;

    /** Doubles over the chunk exits for one round, as @ref sz_regex_double_simt_ does. */
    void const *chain_double;

    /** Follows the chain through each chunk, counting or storing what it keeps, as
     *  @ref sz_regex_sweep_simt_ does. */
    void const *sweep;

    /** Hands the next segment its carry, on one thread, as @ref sz_regex_carry_simt_
     *  does. */
    void const *carry;

    /** Saves the total each thread's range of counts follows, as
     *  @ref sz_regex_counts_edges_simt_ does. */
    void const *counts_edges;

    /** Turns the sweep's running totals into each haystack's own count, as
     *  @ref sz_regex_counts_simt_ does. */
    void const *counts;

    /** Measures every kept match's replacement, as @ref sz_regex_expand_simt_ does. */
    void const *expand;

    /** Sums the drift of every chunk's kept matches, as @ref sz_regex_drift_simt_ does. */
    void const *drift;

    /** Writes each chunk's share of the rewritten haystacks, as @ref sz_regex_rewrite_simt_
     *  does. */
    void const *rewrite;

    /** Finds every haystack's first kept match of the extracted pattern, as
     *  @ref sz_regex_firsts_simt_ does. */
    void const *firsts;

    /** Writes the rows the firsts kernel counted, as @ref sz_regex_rows_simt_ does. */
    void const *rows;

    /** Blocks each cluster of the two scans spans, one where they launch without clusters. */
    sz_size_t cluster_blocks;

    /** The capability the tier's engines record. */
    sz_capability_t capability;
} sz_regex_entry_points_simt_t;

/** Workspace for @p positions input positions, including one end per haystack. */
STRINGZILLA_INLINE sz_regex_arena_simt_t sz_regex_arena_sized_simt_(sz_regex_engine_t const *engine,
                                                                    sz_size_t positions, sz_size_t resident_chunks) {
    sz_size_t const chunks = sz_regex_device_chunks_(positions, sz_regex_threads_per_block_simt_k, resident_chunks);
    return sz_regex_arena_simt_(engine, chunks, sz_regex_device_segments_(positions, chunks));
}

/** Fit the widest segment first, then as many segments as the workspace holds. */
STRINGZILLA_INLINE sz_regex_arena_simt_t sz_regex_arena_fit_simt_(sz_regex_engine_t const *engine,
                                                                  sz_size_t workspace_bytes,
                                                                  sz_size_t resident_chunks) {
    sz_regex_arena_simt_t arena = sz_regex_arena_simt_(engine, sz_regex_threads_per_block_simt_k, 1);
    if (arena.total == STRINGZILLA_SIZE_MAX || arena.total > workspace_bytes) {
        arena.chunks = 0;
        return arena;
    }
    while (arena.chunks < resident_chunks) {
        sz_regex_arena_simt_t const candidate = sz_regex_arena_simt_(engine, arena.chunks * 2, 1);
        if (candidate.total == STRINGZILLA_SIZE_MAX || candidate.total > workspace_bytes) return arena;
        arena = candidate;
    }
    // Each extra segment takes at least its own block, even where the shared walks also grow.
    sz_size_t maximum_segments = sz_min_of_two(1 + (workspace_bytes - arena.total) / arena.segment_bytes, arena.chunks);
    while (arena.segments < maximum_segments) {
        sz_size_t const segments = maximum_segments - (maximum_segments - arena.segments) / 2;
        sz_regex_arena_simt_t const candidate = sz_regex_arena_simt_(engine, arena.chunks, segments);
        if (candidate.total != STRINGZILLA_SIZE_MAX && candidate.total <= workspace_bytes) arena = candidate;
        else maximum_segments = segments - 1;
    }
    return arena;
}

/** The column images of @p engine 's start-finding automaton, then its end-finding one's, at the
 *  end of its block. */
STRINGZILLA_INLINE sz_u32_t *sz_regex_images_simt_(sz_regex_engine_t const *engine) {
    sz_size_t const stride = sz_regex_stride_(engine->classes_count, engine->lookarounds_count);
    sz_size_t const images_bytes = sz_regex_images_bytes_(stride, 1 + sz_regex_priming_states_simt_k);
    return (sz_u32_t *)sz_advance_bytes_(engine->tables.host, engine->tables.bytes - 2 * images_bytes);
}

/** Writes each column's image of both automata into the end of @p engine 's block, which the host
 *  builder left room for, so no call writes them. */
STRINGZILLA_INLINE void sz_regex_images_write_simt_(sz_regex_engine_t const *engine) {
    sz_size_t const stride = sz_regex_stride_(engine->classes_count, engine->lookarounds_count);
    sz_size_t const images_words = sz_regex_images_bytes_(stride, 1 + sz_regex_priming_states_simt_k) /
                                   sizeof(sz_u32_t);
    sz_u32_t *const images = sz_regex_images_simt_(engine);
    sz_size_t column;
    for (column = 0; engine->reverse_rows && column != stride; ++column)
        sz_regex_column_image_simt_(engine, engine->reverse_rows, engine->reverse_states_count, column, images);
    for (column = 0; engine->forward_rows && column != stride; ++column)
        sz_regex_column_image_simt_(engine, engine->forward_rows, engine->forward_states_count, column,
                                    images + images_words);
}

/** Grid for a grid-strided kernel over @p items, covering the device without exceeding the work. */
STRINGZILLA_INLINE unsigned sz_regex_grid_simt_(sz_size_t items, sz_size_t multiprocessors) {
    sz_size_t blocks = sz_size_divide_round_up(items, sz_regex_threads_per_block_simt_k);
    sz_size_t const covering = sz_max_of_two(multiprocessors, (sz_size_t)1) * sz_regex_blocks_per_multiprocessor_simt_k;
    if (blocks == 0) blocks = 1;
    return (unsigned)sz_min_of_two(blocks, covering);
}

/** Launches @p kernel over @p blocks blocks of the tier's fixed block size, on @p stream. */
STRINGZILLA_INLINE sz_status_t sz_regex_launch_simt_(void const *kernel, unsigned blocks, void **arguments,
                                                     sz_size_t shared_bytes, sz_launch_simt_t launch,
                                                     sz_stream_t stream) {
    dim3 grid, block;
    grid.x = blocks, grid.y = 1, grid.z = 1;
    block.x = sz_regex_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return launch(kernel, grid, block, arguments, shared_bytes, stream);
}

/** Turns @p count values at @p values into their exclusive prefix sum in one launch of @p kernel,
 *  each scan of @p round reading the tile states the last one cleared and clearing the others.
 *  The grid is rounded up to whole clusters of @p cluster_blocks blocks, which @p launch_scan
 *  launches it in. */
STRINGZILLA_INLINE sz_status_t sz_regex_scan_simt_(sz_regex_round_simt_t *round, sz_size_t *values, sz_size_t count,
                                                   sz_u32_t const *gate, void const *kernel, sz_size_t cluster_blocks,
                                                   sz_launch_simt_t launch_scan, sz_stream_t stream) {
    sz_size_t const tiles = sz_min_of_two(sz_size_divide_round_up(count, sz_regex_threads_per_block_simt_k),
                                          (sz_size_t)sz_chain_tiles_max_k);
    sz_size_t elements_per_tile = sz_size_divide_round_up(count, tiles);
    sz_u64_t *states = round->scan_states + (round->scans % 2) * sz_chain_tiles_max_k;
    sz_u64_t *stale = round->scan_states + (++round->scans % 2) * sz_chain_tiles_max_k;
    void *arguments[7];
    arguments[0] = &values, arguments[1] = &count, arguments[2] = &elements_per_tile, arguments[3] = &round->scan_chain;
    arguments[4] = &states, arguments[5] = &stale, arguments[6] = &gate;
    sz_size_t const blocks = sz_size_divide_round_up(tiles, cluster_blocks) * cluster_blocks;
    return sz_regex_launch_simt_(kernel, (unsigned)blocks, arguments, 0, launch_scan, stream);
}

/**
 *  @brief Launches one flow of sets over the segment @p round points at.
 *
 *  It launches the bounds of what each chunk hands on, the walks that settle the wide ones, their
 *  affine maps and the doubling that answers them, then, when @p recording, the walk that records
 *  where the lookarounds of the pass hold.
 *
 *  @param[in] level The pass's level, for a lookaround pass.
 *  @param[in] body The lookaround whose body's DFA the flow steps, or none for the pass's NFA over
 *      the members no table fills and no DFA steps.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_flow_simt_(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_regex_round_simt_t *round, sz_regex_arena_simt_t const *arena,
                                                   sz_regex_flow_simt_t flow, sz_u32_t level, sz_u32_t body,
                                                   sz_bool_t recording,
                                                   sz_regex_entry_points_simt_t const *entry_points,
                                                   sz_size_t multiprocessors, sz_launch_simt_t launch,
                                                   sz_stream_t stream) {
    sz_bool_t const positions = (sz_bool_t)(flow == sz_regex_flow_positions_simt_k);
    sz_bool_t const dfa = (sz_bool_t)(body != sz_regex_none_simt_k);
    sz_u32_t const dfas = sz_regex_body_dfas_simt_(engine);
    // A body's DFA steps rows staged as the automata's are.
    sz_size_t const shared_bytes = dfa ? sz_regex_staged_bytes_simt_(engine, round->staged_cells) : 0;
    sz_size_t set = positions ? 0 : 2 * level - (flow == sz_regex_flow_behind_simt_k);
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    void *walk_arguments[3], *round_arguments[1];
    sz_status_t status;
    sz_size_t step;
    unsigned walks_grid;
    round->flow = flow, round->negated = 0, round->body = body, round->body_states = 0;
    round->members = positions ? 0
                               : sz_regex_members_simt_(engine, level, (sz_bool_t)(flow == sz_regex_flow_behind_simt_k),
                                                        &round->negated);
    if (dfa) {
        round->members = (sz_u32_t)sz_regex_look_lookaround_k << body;
        round->body_states = sz_regex_body_reach_simt_(engine, body, round->body_reach);
        set = 1 + 2 * (sz_size_t)sz_regex_levels_simt_(engine) +
              (sz_size_t)sz_u32_popcount(dfas & (round->members - 1));
    }
    else round->members &= ~dfas & ~sz_regex_singles_simt_(engine);
    round->negated &= round->members;
    round->handoff_edges = (sz_u64_t *)sz_advance_bytes_(arena->block, arena->handoff_edges) +
                           set * (arena->segments + 1) * arena->set_words;
    // A body's DFA holds its sets in registers and steps no PikeVM, so its shares hold two sets.
    round->walk_bytes = positions ? arena->positions_bytes
                        : dfa     ? 2 * arena->set_words * sizeof(sz_u64_t)
                                  : arena->passes_bytes;
    round->walk_sets = positions || dfa ? 0 : arena->pike_bytes;
    round->walks_count = sz_min_of_two((arena->segment_blocks - arena->walks) / round->walk_bytes, arena->chunks);
    walks_grid = (unsigned)sz_size_divide_round_up(round->walks_count, sz_regex_threads_per_block_simt_k);
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round_arguments[0] = round;
    status = sz_regex_launch_simt_(dfa ? entry_points->bound_dfa : entry_points->bound, walks_grid, walk_arguments,
                                   shared_bytes, launch, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(dfa ? entry_points->bound_pieces_dfa : entry_points->bound_pieces, walks_grid,
                                       walk_arguments, shared_bytes, launch, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(dfa ? entry_points->affine_dfa : entry_points->affine, walks_grid,
                                       walk_arguments, shared_bytes, launch, stream);
    for (step = 0; status == sz_success_k && step != round->rounds; ++step) {
        round->step = step;
        status = sz_regex_launch_simt_(entry_points->affine_double, sz_regex_grid_simt_(arena->chunks, multiprocessors),
                                       round_arguments, 0, launch, stream);
    }
    if (status == sz_success_k && recording)
        status = sz_regex_launch_simt_(dfa ? entry_points->looks_dfa : entry_points->looks, walks_grid, walk_arguments,
                                       shared_bytes, launch, stream);
    return status;
}

/** Launches one level's lookbehind or lookahead pass over the segment @p round points at: the NFA
 *  flow over the members no table fills and no DFA steps, then a flow per body DFA. */
STRINGZILLA_INLINE sz_status_t sz_regex_passes_simt_(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                     sz_regex_arena_simt_t const *arena, sz_u32_t level,
                                                     sz_bool_t behind, sz_bool_t recording,
                                                     sz_regex_entry_points_simt_t const *entry_points,
                                                     sz_size_t multiprocessors, sz_launch_simt_t launch,
                                                     sz_stream_t stream) {
    sz_regex_flow_simt_t const flow = behind ? sz_regex_flow_behind_simt_k : sz_regex_flow_ahead_simt_k;
    sz_u32_t negated, members = sz_regex_members_simt_(engine, level, behind, &negated), index;
    sz_u32_t const dfas = members & sz_regex_body_dfas_simt_(engine);
    sz_status_t status = sz_success_k;
    if (members & ~dfas & ~sz_regex_singles_simt_(engine))
        status = sz_regex_flow_simt_(engine, haystacks, round, arena, flow, level, sz_regex_none_simt_k, recording,
                                     entry_points, multiprocessors, launch, stream);
    for (index = 0; status == sz_success_k && index != engine->lookarounds_count; ++index)
        if (dfas & (sz_u32_t)sz_regex_look_lookaround_k << index)
            status = sz_regex_flow_simt_(engine, haystacks, round, arena, flow, level, index, recording, entry_points,
                                         multiprocessors, launch, stream);
    return status;
}

/** Fills the segment @p round points at of the lookaround table with every level's passes up to
 *  @p levels, each level over the ones below it and handed the sets kept at the segment's edges. */
STRINGZILLA_INLINE sz_status_t sz_regex_launch_looks_simt_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
    sz_regex_arena_simt_t const *arena, sz_u32_t levels, sz_regex_entry_points_simt_t const *entry_points,
    sz_size_t multiprocessors, sz_fill_simt_t fill, sz_launch_simt_t launch, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    void *arguments[3];
    sz_u32_t level;
    sz_status_t status;
    arguments[0] = &launched_engine, arguments[1] = &launched_haystacks, arguments[2] = round;
    // The one-byte lookarounds fill the table outright, which the passes then add to.
    if (sz_regex_singles_simt_(engine))
        status = sz_regex_launch_simt_(entry_points->singles,
                                       sz_regex_grid_simt_(arena->positions_per_segment, multiprocessors), arguments, 0,
                                       launch, stream);
    else
        status = fill(round->looks.table + round->segment_begin, arena->positions_per_segment * sizeof(sz_u32_t), 0,
                      stream);
    for (level = 1; status == sz_success_k && level <= levels; ++level) {
        status = sz_regex_passes_simt_(engine, haystacks, round, arena, level, sz_true_k, sz_true_k, entry_points,
                                       multiprocessors, launch, stream);
        if (status == sz_success_k)
            status = sz_regex_passes_simt_(engine, haystacks, round, arena, level, sz_false_k, sz_true_k, entry_points,
                                           multiprocessors, launch, stream);
    }
    return status;
}

/** Primes the start-finding walk over the segment @p round points at: a DFA by its frontiers,
 *  positions by their flow; either keeps what the segment's first chunk is handed for the
 *  segment before it. */
STRINGZILLA_INLINE sz_status_t sz_regex_prime_segment_simt_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
    sz_regex_arena_simt_t const *arena, sz_regex_entry_points_simt_t const *entry_points, sz_size_t multiprocessors,
    sz_launch_simt_t launch, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_size_t const shared_bytes = sz_regex_staged_bytes_simt_(engine, round->staged_cells);
    unsigned const grid = sz_regex_grid_simt_(arena->chunks, multiprocessors);
    void *walk_arguments[3], *round_arguments[1];
    sz_status_t status;
    sz_size_t step;
    if (!engine->reverse_rows)
        return sz_regex_flow_simt_(engine, haystacks, round, arena, sz_regex_flow_positions_simt_k, 0,
                                   sz_regex_none_simt_k, sz_false_k, entry_points, multiprocessors, launch, stream);
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round_arguments[0] = round;
    status = sz_regex_launch_simt_(entry_points->prime, grid, walk_arguments, shared_bytes, launch, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(entry_points->prime_pieces, grid, walk_arguments, shared_bytes, launch, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(entry_points->compose, grid, walk_arguments, shared_bytes, launch, stream);
    for (step = 0; status == sz_success_k && step != round->rounds; ++step) {
        round->step = step;
        status = sz_regex_launch_simt_(entry_points->compose_double, grid, round_arguments, 0, launch, stream);
    }
    return status;
}

/** Launches the folded retries over the segment @p round points at, settling every candidate whose
 *  first rune found no match, the warps that walk on the ones outliving their thread, and their
 *  settling, as @c sz_regex_retries_metal_ does. */
STRINGZILLA_INLINE sz_status_t sz_regex_retries_simt_(sz_regex_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                      sz_regex_arena_simt_t const *arena,
                                                      sz_regex_entry_points_simt_t const *entry_points,
                                                      sz_size_t multiprocessors, sz_launch_simt_t launch,
                                                      sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    void *walk_arguments[3], *round_arguments[1];
    sz_size_t const shared_bytes = sz_regex_staged_bytes_simt_(engine, round->staged_cells);
    sz_status_t status;
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round_arguments[0] = round;
    round->retries_capacity = (arena->links_list - arena->links_next) / sizeof(sz_regex_retry_simt_t);
    status = sz_regex_launch_simt_(entry_points->retry_folded,
                                   sz_regex_grid_simt_(arena->positions_per_segment, multiprocessors), walk_arguments,
                                   shared_bytes, launch, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(entry_points->retry_resume, sz_regex_grid_simt_(arena->chunks, multiprocessors),
                                       walk_arguments, shared_bytes, launch, stream);
    if (status != sz_success_k) return status;
    return sz_regex_launch_simt_(entry_points->retry_settle, sz_regex_grid_simt_(arena->chunks, multiprocessors),
                                 round_arguments, 0, launch, stream);
}

/** Launches @p kernel, which judges the spans of a folded round's matches, on as many threads as
 *  the walks hold PikeVMs, as each may walk one pattern alone. */
STRINGZILLA_INLINE sz_status_t sz_regex_spans_simt_(void const *kernel, sz_regex_engine_t const *engine,
                                                    sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                    sz_regex_arena_simt_t const *arena, sz_size_t pike_walks,
                                                    sz_launch_simt_t launch, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    void *walk_arguments[3];
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round->walks_count = pike_walks, round->walk_bytes = arena->pike_bytes;
    return sz_regex_launch_simt_(kernel,
                                 (unsigned)sz_size_divide_round_up(pike_walks, sz_regex_threads_per_block_simt_k),
                                 walk_arguments, sz_regex_staged_bytes_simt_k, launch, stream);
}

/**
 *  @brief Launches the captures of the corpus, as @c sz_regex_captures_metal_ encodes them: every
 *      long kept match's groups, walked in chunks from each NFA state a chunk may enter in, then
 *      composed in order and parked in the checkpoints.
 *
 *  Each chunk and entry takes a PikeVM and a record of the walk region, and each long match a
 *  parked state of the segment's checkpoints, so the chunk count follows from the smaller of the
 *  two. Chunks span twice the window over the chunk count, the window holding the corpus from the
 *  segment's start on, as the kernels find it.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_captures_simt_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
    sz_regex_arena_simt_t const *arena, sz_regex_entry_points_simt_t const *entry_points, sz_size_t multiprocessors,
    sz_fill_simt_t fill, sz_launch_simt_t launch, sz_launch_simt_t launch_scan, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_size_t const pike_slots = arena->pike_slots;
    sz_size_t const entries = round->captures_entries;
    sz_size_t const record_bytes = (4 + pike_slots + entries * (1 + pike_slots)) * sizeof(sz_size_t);
    sz_size_t const parked_bytes = (6 + pike_slots + 2 * entries * (1 + pike_slots)) * sizeof(sz_size_t);
    sz_size_t const chunks = sz_min_of_two(
        (arena->segment_blocks - arena->walks) / (entries * (arena->pike_bytes + record_bytes)),
        (arena->checkpoints_bytes - (sz_regex_captures_dispatches_simt_k + 2) * sizeof(sz_size_t)) / parked_bytes);
    void *walk_arguments[3];
    sz_status_t status;
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round->captures_chunks = chunks > 1 ? chunks : 0;
    round->captures_window = 0, round->walk_bytes = arena->pike_bytes;
    // The chunks, the merge and the parked states start closed.
    status = fill(round->checkpoints, (sz_regex_captures_dispatches_simt_k + 2) * sizeof(sz_size_t), 0, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(entry_points->captures_plan, sz_regex_grid_simt_(arena->chunks, multiprocessors),
                                       walk_arguments, 0, launch, stream);
    if (status == sz_success_k)
        status = sz_regex_scan_simt_(round, round->drifts, arena->candidates, (sz_u32_t const *)round->checkpoints,
                                     entry_points->scan, entry_points->cluster_blocks, launch_scan, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(entry_points->captures_chunks,
                                       sz_regex_grid_simt_(round->captures_chunks * entries, multiprocessors),
                                       walk_arguments, 0, launch, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(entry_points->captures_merge,
                                       sz_regex_grid_simt_(arena->candidates, multiprocessors), walk_arguments, 0,
                                       launch, stream);
    return status;
}

/**
 *  @brief Launches the PikeVM end walks of the corpus for an engine without forward rows, walking
 *      on as leaders the ones that outlive a chunk's width, which the Metal tier encodes alike.
 *
 *  Each pass walks the candidates not yet settled, the first pass all of them. A walk past a
 *  chunk's width parks at the next edge of the window's chunk grid, and the parked ones sharing an
 *  edge and an ordered list of threads share one leader. The window's chunks then walk from each
 *  state the leaders reach and the leaders compose over them, over two segments' span first, then
 *  over the rest of the one haystack every leader still walking past it is in, and each parked
 *  candidate settles; one left out waits for the next pass. Every pass takes at least as many
 *  records as fit both the records and the leaders a step of a rune further, so the passes a corpus
 *  can need are bounded, and a pass the last left nothing waiting for retires on the device.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_ends_pike_slides_simt_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
    sz_regex_arena_simt_t const *arena, sz_size_t pike_walks, sz_regex_entry_points_simt_t const *entry_points,
    sz_size_t multiprocessors, sz_fill_simt_t fill, sz_launch_simt_t launch, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_size_t const entries = round->captures_entries;
    sz_size_t const records = arena->pike_ends.records, leaders = arena->pike_ends.leaders;
    sz_size_t const fitting = (arena->segment_blocks - arena->walks) / arena->pike_ends.chunk_bytes;
    // Without room for a continuation, one walk covers its whole haystack.
    sz_size_t const span = fitting ? 2 * arena->positions_per_segment : arena->looks_mask + 1;
    sz_size_t const chunks = fitting ? (sz_size_t)1 << sz_size_log2i_nonzero(sz_min_of_two(fitting, span)) : 1;
    // A folded unit's walks step up to three runes, a rewrite's only the first, each a pass at most
    // once its record settles.
    sz_size_t const runes = engine->case_sensitivity != sz_cased_k && !round->offsets ? 3 : 1;
    sz_size_t const passes = runes * sz_size_divide_round_up(arena->candidates, sz_min_of_two(records, leaders)) + 1;
    sz_u32_t *const owners = (sz_u32_t *)sz_advance_bytes_(round->links_next, arena->pike_ends.owners_offset);
    sz_size_t *const waiting = round->plan + sz_regex_plan_waiting_simt_k;
    sz_size_t *const sliding = round->plan + sz_regex_plan_sliding_simt_k;
    void *walk_arguments[3], *round_arguments[1];
    sz_size_t pass;
    sz_status_t status = sz_success_k;
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round_arguments[0] = round;
    round->captures_chunks = chunks;
    round->ends_pike_records = records, round->ends_pike_leaders = leaders, round->ends_pike_span = span;
    for (pass = 0; status == sz_success_k && pass != passes; ++pass) {
        round->ends_pike_pass = pass, round->captures_window = 0;
        round->walks_count = pike_walks, round->walk_bytes = arena->pike_bytes;
        if (pass) {
            status = sz_regex_launch_simt_(entry_points->gate, 1, round_arguments, 0, launch, stream);
            round->gate = waiting;
        }
        if (status == sz_success_k) status = fill(owners, leaders * sizeof(sz_u32_t), 0, stream);
        if (status == sz_success_k)
            status = fill(round->counters + sz_regex_captures_paused_counter_simt_k, 2 * sizeof(sz_u32_t), 0, stream);
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(
                entry_points->ends_pike,
                (unsigned)sz_size_divide_round_up(pike_walks, sz_regex_threads_per_block_simt_k), walk_arguments, 0,
                launch, stream);
        if (!fitting) break;
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->ends_pike_intern,
                                           sz_regex_grid_simt_(records, multiprocessors), walk_arguments, 0, launch,
                                           stream);
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->ends_pike_reach, 1, walk_arguments, 0, launch, stream);
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->ends_pike_chunks,
                                           sz_regex_grid_simt_(chunks * entries, multiprocessors), walk_arguments, 0,
                                           launch, stream);
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->ends_pike_compose,
                                           sz_regex_grid_simt_(leaders, multiprocessors), walk_arguments, 0, launch,
                                           stream);
        // The first window ends short of the capacity only where more than two segments are left.
        if (status == sz_success_k && arena->segments - round->segment > 2) {
            round->captures_window = 1;
            status = sz_regex_launch_simt_(entry_points->gate, 1, round_arguments, 0, launch, stream);
            round->gate = sliding;
            if (status == sz_success_k)
                status = sz_regex_launch_simt_(entry_points->ends_pike_chunks,
                                               sz_regex_grid_simt_(chunks * entries, multiprocessors), walk_arguments,
                                               0, launch, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_simt_(entry_points->ends_pike_compose,
                                               sz_regex_grid_simt_(leaders, multiprocessors), walk_arguments, 0, launch,
                                               stream);
        }
        round->captures_window = 0, round->gate = pass ? waiting : STRINGZILLA_NULL;
        if (status == sz_success_k)
            status = fill(round->counters + sz_regex_captures_paused_counter_simt_k, 2 * sizeof(sz_u32_t), 0, stream);
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->ends_pike_settle,
                                           sz_regex_grid_simt_(records, multiprocessors), walk_arguments, 0, launch,
                                           stream);
    }
    round->gate = STRINGZILLA_NULL;
    if (status == sz_success_k)
        status = fill(round->counters + sz_regex_captures_paused_counter_simt_k, 2 * sizeof(sz_u32_t), 0, stream);
    round->walks_count = pike_walks, round->walk_bytes = arena->pike_bytes;
    return status;
}

/** Sweeps level @p level's lookbehind passes over the segments left to right when @p behind, else
 *  its lookahead passes right to left, each over the lower levels' table, handing their sets on. */
STRINGZILLA_INLINE sz_status_t sz_regex_handoffs_simt_(sz_regex_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                       sz_regex_arena_simt_t const *arena, sz_u32_t level,
                                                       sz_bool_t behind,
                                                       sz_regex_entry_points_simt_t const *entry_points,
                                                       sz_size_t multiprocessors, sz_fill_simt_t fill,
                                                       sz_launch_simt_t launch, sz_stream_t stream) {
    sz_u32_t negated;
    sz_size_t step;
    sz_status_t status = sz_success_k;
    if (!(sz_regex_members_simt_(engine, level, behind, &negated) & ~sz_regex_singles_simt_(engine))) return status;
    for (step = 0; status == sz_success_k && step != arena->segments; ++step) {
        sz_regex_segment_simt_(round, arena, behind ? step : arena->segments - 1 - step);
        status = sz_regex_launch_looks_simt_(engine, haystacks, round, arena, level - 1, entry_points, multiprocessors,
                                             fill, launch, stream);
        if (status == sz_success_k)
            status = sz_regex_passes_simt_(engine, haystacks, round, arena, level, behind, sz_false_k, entry_points,
                                           multiprocessors, launch, stream);
    }
    return status;
}

/**
 *  @brief Launches the whole call on @p stream over the segments @p workspace holds: the device
 *      writes each segment's extent, and the segments past the corpus retire there.
 *
 *  The lookaround passes hand sets across segments over lower levels' tables, so they sweep first,
 *  lookbehinds left to right and lookaheads right to left, then fill the table over the whole
 *  corpus, which is the window every walk reads. A start-finding walk primes each chunk from the
 *  one right of it, so the segments past the first prime right to left once, leaving each segment's
 *  edge for the one before it. Then each segment marks, walks, chains and stores the outputs of
 *  @p round, left to right, its carry handing the next where its straddling haystack resumes. End
 *  walks without links take one candidate per thread, listed first. A call over no haystacks only
 *  clears the overflow word.
 *
 *  @param[in] resident_chunks Chunks a segment spans on the device, its resident threads.
 *  @param[in] launch_scan Launches the scans, in the clusters the tier's @p entry_points name.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_rounds_simt_(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                     void *workspace, sz_size_t workspace_bytes,
                                                     sz_regex_entry_points_simt_t const *entry_points,
                                                     sz_size_t multiprocessors, sz_size_t resident_chunks,
                                                     sz_fill_simt_t fill, sz_launch_simt_t launch,
                                                     sz_launch_simt_t launch_scan, sz_stream_t stream) {
    sz_ptr_t const block = (sz_ptr_t)workspace;
    sz_regex_arena_simt_t arena = sz_regex_arena_fit_simt_(engine, workspace_bytes, resident_chunks);
    sz_size_t const segments = arena.segments;
    sz_bool_t const folded = (sz_bool_t)(engine->case_sensitivity != sz_cased_k);
    sz_u32_t const levels = sz_regex_levels_simt_(engine);
    sz_size_t const walks_bytes = arena.segment_blocks - arena.walks;
    sz_size_t const pike_walks = sz_min_of_two(walks_bytes / arena.pike_bytes, arena.chunks);
    sz_size_t const positions_walks = arena.positions_bytes
                                          ? sz_min_of_two(walks_bytes / arena.positions_bytes, arena.chunks)
                                          : arena.chunks;
    sz_size_t const stride = sz_regex_stride_(engine->classes_count, engine->lookarounds_count);
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_u32_t const *const images = sz_regex_images_simt_(&launched_engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_size_t segment, step, shared_bytes;
    sz_size_t *overflow = round->overflow;
    sz_regex_extent_simt_t *extents = (sz_regex_extent_simt_t *)sz_advance_bytes_(block, arena.extents);
    void *round_arguments[1], *walk_arguments[3], *chain_arguments[2], *plan_arguments[5], *budget_arguments[4];
    sz_size_t candidates = arena.candidates;
    unsigned const grid = sz_regex_grid_simt_(arena.chunks, multiprocessors);
    sz_u32_t level, lookaround;
    sz_status_t status;
    if (!haystacks->count) return fill(overflow, sizeof(sz_size_t), 0, stream);
    arena.block = block;

    round->reverse_images = images;
    round->forward_images = images +
                            sz_regex_images_bytes_(stride, 1 + sz_regex_priming_states_simt_k) / sizeof(sz_u32_t);
    round->plan = (sz_size_t *)sz_advance_bytes_(block, arena.plan), round->gate = STRINGZILLA_NULL;
    round->edges = (sz_u32_t *)sz_advance_bytes_(block, arena.edges);
    round->carry = (sz_regex_carry_simt_t *)sz_advance_bytes_(block, arena.carry);
    round->counters = (sz_u32_t *)sz_advance_bytes_(block, arena.counters),
    round->flags = (sz_u32_t *)sz_advance_bytes_(block, arena.flags);
    round->scan_chain = (sz_size_t *)sz_advance_bytes_(block, arena.scan_chain);
    round->scan_states = (sz_u64_t *)sz_advance_bytes_(block, arena.scan_states), round->scans = 0;
    round->handoffs = (sz_u64_t *)sz_advance_bytes_(block, arena.handoffs);
    round->undecided = (sz_regex_undecided_simt_t *)sz_advance_bytes_(block, arena.undecided);
    round->affines = (sz_regex_affine_simt_t *)sz_advance_bytes_(block, arena.affines);
    round->affines_next = (sz_regex_affine_simt_t *)sz_advance_bytes_(block, arena.affines_next);
    round->looks.table = engine->lookarounds_count ? (sz_u32_t *)sz_advance_bytes_(block, arena.looks)
                                                   : STRINGZILLA_NULL;
    round->looks.refused = round->counters + sz_regex_refused_counter_simt_k, round->looks.mask = arena.looks_mask;
    round->looks.begin = 0, round->looks.end = arena.looks_mask + 1, round->set_words = arena.set_words;
    round->body = sz_regex_none_simt_k;
    round->bodies_begin = engine->bodies_begin;
    round->captures_entries = round->offsets || round->rows_offsets || !engine->forward_rows ? engine->captures_entries
                                                                                             : 0;
    round->bodies_count = engine->nfa_states_count - round->bodies_begin;
    round->slots = (sz_u32_t *)sz_advance_bytes_(block, arena.slots),
    round->links_list = (sz_u32_t *)sz_advance_bytes_(block, arena.links_list);
    round->nexts = (sz_u32_t *)sz_advance_bytes_(block, arena.nexts),
    round->exits = (sz_u32_t *)sz_advance_bytes_(block, arena.exits);
    round->exits_next = (sz_u32_t *)sz_advance_bytes_(block, arena.exits_next),
    round->keep = (sz_u32_t *)sz_advance_bytes_(block, arena.keep);
    // Kept flags reuse the links' list, and drifts the exits, both dead once the chain is doubled.
    round->kept = round->links_list, round->drifts = (sz_size_t *)round->exits;
    round->results = (sz_regex_result_simt_t *)sz_advance_bytes_(block, arena.results);
    round->links = (sz_regex_result_simt_t *)sz_advance_bytes_(block, arena.links);
    round->links_next = (sz_regex_result_simt_t *)sz_advance_bytes_(block, arena.links_next);
    round->walks = (sz_u8_t *)block + arena.walks, round->pike_slots = arena.pike_slots;
    // The host fills every size from the capacity, which each kernel settles from the plan.
    round->chunk_shift = sz_size_log2i_nonzero(sz_regex_positions_per_chunk_k);
    round->step = 0, round->storing = 0;
    round->forward_cells = engine->forward_states_count * (sz_u32_t)stride;
    round->reverse_cells = engine->reverse_states_count * (sz_u32_t)stride;
    round->staged_cells = sz_max_of_two(round->forward_cells, round->reverse_cells);
    for (lookaround = 0; lookaround != engine->lookarounds_count; ++lookaround)
        round->staged_cells = sz_max_of_two(
            round->staged_cells,
            sz_regex_body_reach_simt_(engine, lookaround, STRINGZILLA_NULL) * (engine->classes_count + 1));
    round->staged_cells = sz_min_of_two(round->staged_cells, (sz_u32_t)sz_regex_staged_cells_simt_k);
    shared_bytes = sz_regex_staged_bytes_simt_(engine, round->staged_cells);
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    chain_arguments[0] = &launched_haystacks, chain_arguments[1] = round;
    round_arguments[0] = round;
    plan_arguments[0] = &launched_haystacks, plan_arguments[1] = &extents,
    plan_arguments[2] = &arena.positions_per_segment;
    plan_arguments[3] = &arena.segments, plan_arguments[4] = &overflow;
    budget_arguments[0] = round, budget_arguments[1] = &extents, budget_arguments[2] = &arena.segments;
    budget_arguments[3] = &candidates;
    sz_regex_segment_simt_(round, &arena, 0);

    // The extents come first; the plan and the carry, the ticket counter and both buffers of tile
    // states start clear.
    status = fill(round->plan, sz_regex_plan_words_simt_k * sizeof(sz_size_t), 0, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_simt_(entry_points->plan, sz_regex_grid_simt_(segments, multiprocessors),
                                       plan_arguments, 0, launch, stream);
    if (status == sz_success_k) status = fill(round->carry, sizeof(sz_regex_carry_simt_t), 0, stream);
    if (status == sz_success_k) status = fill(round->scan_chain, arena.handoffs - arena.scan_chain, 0, stream);

    // Each level's passes hand sets across segments over lower levels' tables, so they sweep first.
    for (level = 1; status == sz_success_k && segments > 1 && level <= levels; ++level) {
        status = sz_regex_handoffs_simt_(engine, haystacks, round, &arena, level, sz_true_k, entry_points,
                                         multiprocessors, fill, launch, stream);
        if (status == sz_success_k)
            status = sz_regex_handoffs_simt_(engine, haystacks, round, &arena, level, sz_false_k, entry_points,
                                             multiprocessors, fill, launch, stream);
    }
    for (segment = 0; status == sz_success_k && levels && segment != segments; ++segment) {
        sz_regex_segment_simt_(round, &arena, segment);
        status = sz_regex_launch_looks_simt_(engine, haystacks, round, &arena, levels, entry_points, multiprocessors,
                                             fill, launch, stream);
    }
    // Priming reads each segment's right neighbour, so the segments past the first prime right to
    // left; literal prefixes mark candidates without priming.
    for (segment = segments; status == sz_success_k && !engine->prefixes && segment-- > 1;) {
        sz_regex_segment_simt_(round, &arena, segment);
        status = sz_regex_prime_segment_simt_(engine, haystacks, round, &arena, entry_points, multiprocessors, launch,
                                              stream);
    }

    for (segment = 0; status == sz_success_k && segment != segments; ++segment) {
        sz_size_t *chunk_offsets, *chunk_kept, *chunk_sums, *chunk_covers;
        sz_regex_segment_simt_(round, &arena, segment);
        chunk_offsets = round->chunk_offsets, chunk_kept = round->chunk_kept;
        chunk_sums = round->chunk_sums, chunk_covers = round->chunk_covers;
        // A DFA's entries stay in each segment's own block, while positions hand their sets through
        // arrays every segment reuses, so they prime again.
        if (!engine->prefixes && (segment == 0 || !engine->reverse_rows))
            status = sz_regex_prime_segment_simt_(engine, haystacks, round, &arena, entry_points, multiprocessors,
                                                  launch, stream);

        // The links' counters and doubling flags, the two things a segment reads before writing.
        if (status == sz_success_k) status = fill(round->counters, arena.scan_chain - arena.counters, 0, stream);
        if (status == sz_success_k && engine->prefixes)
            status = sz_regex_launch_simt_(entry_points->mark_prefixes, grid, walk_arguments, 0, launch, stream);
        else if (status == sz_success_k && !engine->reverse_rows) {
            round->walks_count = positions_walks, round->walk_bytes = arena.positions_bytes;
            status = sz_regex_launch_simt_(
                folded ? entry_points->mark_positions_folded : entry_points->mark_positions,
                (unsigned)sz_size_divide_round_up(positions_walks, sz_regex_threads_per_block_simt_k), walk_arguments,
                0, launch, stream);
        }
        else if (status == sz_success_k)
            status = sz_regex_launch_simt_(
                folded ? entry_points->mark_folded : entry_points->mark, grid, walk_arguments,
                shared_bytes + (folded ? 0 : sz_regex_staged_text_bytes_simt_k), launch, stream);
        if (status == sz_success_k)
            status = sz_regex_scan_simt_(round, chunk_offsets, arena.chunks + 1, STRINGZILLA_NULL,
                                         entry_points->scan_bounded, entry_points->cluster_blocks, launch_scan, stream);
        // Candidates past the budget overflow, retiring this segment and every later one.
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->budget, 1, budget_arguments, 0, launch, stream);
        if (status == sz_success_k && !engine->forward_rows) {
            round->walks_count = pike_walks, round->walk_bytes = arena.pike_bytes;
            status = sz_regex_launch_simt_(entry_points->list, grid, round_arguments, 0, launch, stream);
            if (status == sz_success_k)
                status = sz_regex_ends_pike_slides_simt_(engine, haystacks, round, &arena, pike_walks, entry_points,
                                                         multiprocessors, fill, launch, stream);
        }
        else if (status == sz_success_k) {
            status = sz_regex_launch_simt_(entry_points->ends, grid, walk_arguments, shared_bytes, launch, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_simt_(entry_points->links, grid, walk_arguments, shared_bytes, launch, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_simt_(folded ? entry_points->continue_folded : entry_points->continue_cased,
                                               grid, walk_arguments, shared_bytes, launch, stream);
        }
        for (step = 0; status == sz_success_k && engine->forward_rows && step != round->rounds; ++step) {
            round->step = step;
            status = sz_regex_launch_simt_(entry_points->links_double, grid, round_arguments, 0, launch, stream);
        }
        // A rewrite takes only matches starting on a letter, so it tries no later runes.
        if (status == sz_success_k && engine->forward_rows && folded && !round->offsets)
            status = sz_regex_retries_simt_(engine, haystacks, round, &arena, entry_points, multiprocessors, launch,
                                            stream);
        if (status == sz_success_k && folded && round->offsets)
            status = sz_regex_spans_simt_(entry_points->whole, engine, haystacks, round, &arena, pike_walks, launch,
                                          stream);
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->chain, grid, chain_arguments, 0, launch, stream);
        for (step = 0; status == sz_success_k && step != round->rounds; ++step) {
            round->step = step;
            status = sz_regex_launch_simt_(entry_points->chain_double,
                                           sz_regex_grid_simt_(arena.candidates, multiprocessors), round_arguments, 0,
                                           launch, stream);
        }
        round->storing = 0;
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->sweep, grid, chain_arguments, 0, launch, stream);
        if (status == sz_success_k)
            status = sz_regex_scan_simt_(round, chunk_kept, arena.chunks + 1, STRINGZILLA_NULL, entry_points->scan,
                                         entry_points->cluster_blocks, launch_scan, stream);
        if (status == sz_success_k && folded && (round->matches || round->rows_offsets))
            status = sz_regex_spans_simt_(entry_points->tighten, engine, haystacks, round, &arena, pike_walks, launch,
                                          stream);
        if (status == sz_success_k && (round->offsets || round->rows_offsets))
            status = sz_regex_captures_simt_(engine, haystacks, round, &arena, entry_points, multiprocessors, fill,
                                             launch, launch_scan, stream);

        // A rewrite or an extraction runs on the walks between the counting sweep and the storing
        // one, which moves the carry's last match on.
        round->walks_count = pike_walks, round->walk_bytes = arena.pike_bytes;
        if (status == sz_success_k && round->offsets) {
            unsigned const walks_grid = (unsigned)sz_size_divide_round_up(pike_walks,
                                                                          sz_regex_threads_per_block_simt_k);
            status = sz_regex_launch_simt_(entry_points->expand, walks_grid, walk_arguments,
                                           sz_regex_staged_bytes_simt_k, launch, stream);
            if (status == sz_success_k) status = fill(chunk_covers, (arena.chunks + 1) * sizeof(sz_size_t), 0, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_simt_(entry_points->drift, grid, round_arguments, 0, launch, stream);
            if (status == sz_success_k)
                status = sz_regex_scan_simt_(round, chunk_sums, arena.chunks + 1, STRINGZILLA_NULL, entry_points->scan,
                                             entry_points->cluster_blocks, launch_scan, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_simt_(entry_points->rewrite, walks_grid, walk_arguments,
                                               sz_regex_staged_bytes_simt_k, launch, stream);
        }
        if (status == sz_success_k && round->rows_offsets) {
            unsigned const walks_grid = (unsigned)sz_size_divide_round_up(pike_walks,
                                                                          sz_regex_threads_per_block_simt_k);
            status = sz_regex_scan_simt_(round, chunk_sums, arena.chunks + 1, STRINGZILLA_NULL, entry_points->scan,
                                         entry_points->cluster_blocks, launch_scan, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_simt_(entry_points->firsts, walks_grid, walk_arguments,
                                               sz_regex_staged_bytes_simt_k, launch, stream);
            if (status == sz_success_k)
                status = sz_regex_scan_simt_(round, chunk_covers, arena.chunks + 1, STRINGZILLA_NULL,
                                             entry_points->scan, entry_points->cluster_blocks, launch_scan, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_simt_(entry_points->rows, walks_grid, walk_arguments,
                                               sz_regex_staged_bytes_simt_k, launch, stream);
        }
        round->storing = 1;
        if (status == sz_success_k)
            status = sz_regex_launch_simt_(entry_points->sweep, grid, chain_arguments, 0, launch, stream);
        if (status == sz_success_k) {
            dim3 one, carry_block;
            one.x = 1, one.y = 1, one.z = 1;
            carry_block.x = sz_regex_carry_threads_per_block_simt_k, carry_block.y = 1, carry_block.z = 1;
            status = launch(entry_points->carry, one, carry_block, chain_arguments, 0, stream);
        }
    }
    return status;
}

/** Whether the engine and the haystacks the device verbs read are ones a kernel can address. */
STRINGZILLA_INLINE sz_bool_t sz_regex_resident_simt_(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks,
                                                     sz_memory_accessible_simt_t memory_accessible,
                                                     sz_strings_accessible_simt_t strings_accessible) {
    return (sz_bool_t)(memory_accessible(engine->tables.device, engine->tables.bytes) && strings_accessible(haystacks));
}

/** The fastest size covers every byte and haystack end. The smallest covers only the ends. */
STRINGZILLA_INLINE sz_status_t sz_regex_workspace_simt_(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                        sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                        sz_size_t resident_chunks,
                                                        sz_memory_accessible_simt_t memory_accessible) {
    sz_size_t const positions = haystacks_bytes + haystacks_count;
    if (!engine->tables.host) return sz_missing_kernel_k;
    if (!memory_accessible(engine->tables.device, engine->tables.bytes)) return sz_device_memory_mismatch_k;
    if (positions < haystacks_bytes) return sz_unexpected_dimensions_k;
    sz_size_t const fastest_bytes = sz_regex_arena_sized_simt_(engine, positions, resident_chunks).total;
    if (fastest_bytes == STRINGZILLA_SIZE_MAX) return sz_unexpected_dimensions_k;
    sz_workspace_fill_device_(workspace, fastest_bytes,
                              sz_regex_arena_sized_simt_(engine, haystacks_count, resident_chunks).total, 0);
    return sz_success_k;
}

/** Refuses, before any launch, a null @p overflow, or a @p workspace null, misaligned or too short
 *  for one position per haystack, and either of them where the device cannot reach it. */
STRINGZILLA_INLINE sz_status_t sz_regex_workspace_check_simt_(sz_regex_engine_t const *engine,
                                                              sz_strings_view_t const *haystacks, sz_size_t *overflow,
                                                              void *workspace, sz_size_t workspace_bytes,
                                                              sz_size_t resident_chunks,
                                                              sz_memory_accessible_simt_t memory_accessible) {
    if (!engine->tables.host) return sz_missing_kernel_k;
    sz_regex_arena_simt_t arena;
    if (!overflow || !workspace) return sz_unexpected_dimensions_k;
    arena = sz_regex_arena_fit_simt_(engine, workspace_bytes, resident_chunks);
    if (!arena.chunks || arena.positions_per_segment * arena.segments < haystacks->count)
        return sz_unexpected_dimensions_k;
    if (!memory_accessible(overflow, sizeof(sz_size_t)) || !memory_accessible(workspace, workspace_bytes))
        return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_success_k;
}

/** Compiles @p patterns into the host block of @p engine for the tier whose @p entry_points its
 *  rounds launch, the column images included, leaving the device copy to the vendor. */
STRINGZILLA_INLINE sz_status_t sz_regex_engine_prepare_simt_(sz_regex_engine_t *engine,
                                                             sz_strings_view_t const *patterns,
                                                             sz_case_sensitivity_t case_sensitivity,
                                                             sz_size_t *malformed_index, sz_size_t matches_budget,
                                                             sz_regex_entry_points_simt_t const *entry_points,
                                                             sz_allocator_t *allocator, sz_stream_t stream) {
    sz_allocator_t host;
    sz_status_t status;
    memset(engine, 0, sizeof(*engine));
    if (allocator) host = *allocator;
    else if ((status = sz_allocator_init_heap(&host)) != sz_success_k) return status;
    status = sz_regex_engine_compile_(engine, patterns, case_sensitivity, malformed_index, entry_points->capability,
                                      &host, sz_regex_reverse_budget_k, sz_regex_forward_budget_k,
                                      1 + sz_regex_priming_states_simt_k,
                                      matches_budget ? matches_budget : sz_regex_gpu_matches_budget_default_k, stream);
    if (status != sz_success_k) return status;
    sz_regex_images_write_simt_(engine);
    return sz_success_k;
}

/** Clears a round's outputs, which each verb then sets for itself, and points it at @p overflow. */
STRINGZILLA_INLINE void sz_regex_round_init_simt_(sz_regex_round_simt_t *round, sz_size_t *overflow) {
    memset(round, 0, sizeof(*round));
    round->pattern_index = STRINGZILLA_SIZE_MAX, round->overflow = overflow;
}

/*  Each verb's arguments, checked before any launch, and the round pointed at its outputs. */

/** Checks a call marking the haystacks that hold a match, whose bitmap the caller clears. */
STRINGZILLA_INLINE sz_status_t sz_regex_contains_prepare_simt_(sz_regex_engine_t const *engine,
                                                               sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                               sz_size_t *overflow, void *workspace,
                                                               sz_size_t workspace_bytes, sz_size_t resident_chunks,
                                                               sz_memory_accessible_simt_t memory_accessible,
                                                               sz_strings_accessible_simt_t strings_accessible,
                                                               sz_regex_round_simt_t *round) {
    sz_status_t const status = sz_regex_workspace_check_simt_(engine, haystacks, overflow, workspace, workspace_bytes,
                                                              resident_chunks, memory_accessible);
    if (status != sz_success_k) return status;
    sz_regex_round_init_simt_(round, overflow);
    round->contained = contained;
    if (!haystacks->count) return sz_success_k;
    if (haystacks->layout == sz_strings_accessor_k ||
        !sz_regex_resident_simt_(engine, haystacks, memory_accessible, strings_accessible) ||
        !memory_accessible(contained, sz_size_divide_round_up(haystacks->count, 8)))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

/** Checks a counting call. */
STRINGZILLA_INLINE sz_status_t sz_regex_counts_prepare_simt_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_size_t *counts, sz_size_t counts_stride,
    sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes, sz_size_t resident_chunks,
    sz_memory_accessible_simt_t memory_accessible, sz_strings_accessible_simt_t strings_accessible,
    sz_regex_round_simt_t *round) {
    sz_size_t counts_stride_entries;
    sz_status_t status = sz_stride_entries_(counts_stride, sizeof(sz_size_t), 1, &counts_stride_entries);
    if (status != sz_success_k) return status;
    status = sz_regex_workspace_check_simt_(engine, haystacks, overflow, workspace, workspace_bytes, resident_chunks,
                                            memory_accessible);
    if (status != sz_success_k) return status;
    sz_regex_round_init_simt_(round, overflow);
    round->counts = counts, round->counts_stride = counts_stride_entries;
    if (!haystacks->count) return sz_success_k;
    sz_size_t const counts_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, counts_stride_entries), 1);
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t)) return sz_unexpected_dimensions_k;
    if (haystacks->layout == sz_strings_accessor_k ||
        !sz_regex_resident_simt_(engine, haystacks, memory_accessible, strings_accessible) ||
        !memory_accessible(counts, counts_entries * sizeof(sz_size_t)))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

/** Checks a call storing the matches. */
STRINGZILLA_INLINE sz_status_t sz_regex_search_prepare_simt_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_match_t *matches,
    sz_size_t matches_capacity, sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_size_t resident_chunks, sz_memory_accessible_simt_t memory_accessible,
    sz_strings_accessible_simt_t strings_accessible, sz_regex_round_simt_t *round) {
    sz_status_t const status = sz_regex_workspace_check_simt_(engine, haystacks, overflow, workspace, workspace_bytes,
                                                              resident_chunks, memory_accessible);
    if (status != sz_success_k) return status;
    sz_regex_round_init_simt_(round, overflow);
    round->matches = matches, round->matches_capacity = matches_capacity, round->matches_offsets = matches_offsets;
    if (!haystacks->count) return sz_success_k;
    if (haystacks->layout == sz_strings_accessor_k ||
        !sz_regex_resident_simt_(engine, haystacks, memory_accessible, strings_accessible) ||
        !memory_accessible(matches_offsets,
                           sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))) ||
        (matches_capacity && !memory_accessible(matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t)))))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

/** Checks a rewriting call. */
STRINGZILLA_INLINE sz_status_t sz_regex_replace_prepare_simt_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_strings_view_t const *replacements,
    sz_ptr_t target, sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_size_t resident_chunks, sz_memory_accessible_simt_t memory_accessible,
    sz_strings_accessible_simt_t strings_accessible, sz_regex_round_simt_t *round) {
    if (!engine->tables.host) return sz_missing_kernel_k;
    if (replacements->count != engine->patterns_count) return sz_unexpected_dimensions_k;
    sz_status_t const status = sz_regex_workspace_check_simt_(engine, haystacks, overflow, workspace, workspace_bytes,
                                                              resident_chunks, memory_accessible);
    if (status != sz_success_k) return status;
    sz_regex_round_init_simt_(round, overflow);
    round->replacements = *replacements, round->target = target, round->target_capacity = target_capacity;
    round->offsets = offsets;
    if (!haystacks->count) return sz_success_k;
    if (haystacks->layout == sz_strings_accessor_k ||
        !sz_regex_resident_simt_(engine, haystacks, memory_accessible, strings_accessible) ||
        replacements->layout == sz_strings_accessor_k || !strings_accessible(replacements) ||
        !memory_accessible(offsets,
                           sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))) ||
        (target_capacity && !memory_accessible(target, target_capacity)))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

/** Checks a call extracting the groups of one pattern. */
STRINGZILLA_INLINE sz_status_t sz_regex_extract_prepare_simt_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_size_t pattern_index, sz_match_t *groups,
    sz_size_t groups_capacity, sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_size_t resident_chunks, sz_memory_accessible_simt_t memory_accessible,
    sz_strings_accessible_simt_t strings_accessible, sz_regex_round_simt_t *round) {
    if (!engine->tables.host) return sz_missing_kernel_k;
    if (pattern_index >= engine->patterns_count) return sz_unexpected_dimensions_k;
    sz_status_t const status = sz_regex_workspace_check_simt_(engine, haystacks, overflow, workspace, workspace_bytes,
                                                              resident_chunks, memory_accessible);
    if (status != sz_success_k) return status;
    sz_regex_round_init_simt_(round, overflow);
    round->pattern_index = pattern_index, round->rows = groups, round->rows_capacity = groups_capacity;
    round->rows_offsets = groups_offsets;
    if (!haystacks->count) return sz_success_k;
    if (haystacks->layout == sz_strings_accessor_k ||
        !sz_regex_resident_simt_(engine, haystacks, memory_accessible, strings_accessible) ||
        !memory_accessible(groups_offsets,
                           sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))) ||
        (groups_capacity && !memory_accessible(groups, sz_size_saturating_mul(groups_capacity, sizeof(sz_match_t)))))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

#pragma endregion Launches

#ifdef __cplusplus
}
#endif
#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_REGEX_KERNELS_CUH_
