/**
 *  @file include/stringzilla/substrings/kernels.cuh
 *  @author Ash Vardanian
 *  @date August 8, 2026
 *  @brief StringZilla's own launch bodies over the walks of <tt>substrings/simt.cuh</tt>, and the
 *      host side of their launches, which products never include, as only the <tt>cuda.cuh</tt> and
 *      <tt>rocm.cuh</tt> beside this file launch them, handing over their own runtime steps.
 *
 *  No compute verb joins the stream or allocates. Every size a launch needs is either fixed when
 *  the engine is built - the chunk and match budgets - or derived on the device from one the host
 *  never sees, and what a round discovered reaches the caller through the boundaries it writes and
 *  one overflow word, read after the caller's own join. When a round outruns its match budget the
 *  gather, the cover, the compaction and the boundaries kernel each retire at their first
 *  instruction, so an output never holds a truncated answer.
 */
#ifndef STRINGZILLA_SUBSTRINGS_KERNELS_CUH_
#define STRINGZILLA_SUBSTRINGS_KERNELS_CUH_

#include "stringzilla/substrings/simt.cuh" // `sz_substrings_pairs_unroll_simt_k`, `sz_substrings_spill_simt_t`

#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_

#ifdef __cplusplus
extern "C" {
#endif

/*  The bodies each generation's own kernels wrap, which read @c blockIdx, declare @c __shared__
 *  and drive the multi-launch rounds each vendor's host side sizes; the walks of
 *  <tt>substrings/simt.cuh</tt> do the walking. */
#pragma region Kernels

/**
 *  @brief Scans the tile @p ticket hands the block in place with @p block_scan, seeded by the
 *      totals the tiles before it publish in @p states and @p look_back reads, so a whole scan is
 *      one launch; the tile's own total takes one @p block_sum over what each thread adds up of it.
 *  @param[in] live How many leading values the device wrote, scanned with one more slot for their
 *      total, or @c STRINGZILLA_NULL to scan all @p count.
 *  @param[in] states One zeroed word per tile, which this scan publishes its tile totals through.
 *  @param[out] stale The other buffer of words, which the next scan takes, zeroed by every launched
 *      block, live or not.
 *  @return Whether this block scanned the last tile, each of whose values only the thread that
 *      wrote it reads before a barrier.
 *
 *  The ticket slot starts zeroed and the last tile zeroes it again, so every scan of a round reuses
 *  the one slot the round's clear zeroed. Only blocks with values to scan take a ticket, so the
 *  last ticket is the slot's last touch however few of the launched blocks are live.
 */
STRINGZILLA_DEVICE sz_bool_t sz_substrings_scan_tile_simt_(
    sz_size_t *values, sz_size_t count, sz_size_t const *live, sz_size_t elements_per_tile, sz_size_t *chain,
    sz_u64_t *states, sz_u64_t *stale, sz_size_t (*block_scan)(sz_size_t, sz_size_t *, sz_size_t *, unsigned),
    sz_size_t (*block_sum)(sz_size_t, sz_size_t *, unsigned), sz_size_t (*ticket)(sz_size_t *, sz_size_t),
    sz_size_t (*look_back)(sz_u64_t *, sz_size_t, sz_size_t)) {
    __shared__ sz_size_t shared[sz_substrings_threads_per_block_simt_k];
    // A live count past the buffer means its producer outran it and wrote none of it.
    sz_size_t const counted = !live ? count : *live < count ? *live + 1 : 0;
    sz_size_t const tiles = sz_size_divide_round_up(counted, elements_per_tile);
    sz_size_t tile, begin, end, running = 0, first;
    for (first = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; first < sz_chain_tiles_max_k;
         first += (sz_size_t)gridDim.x * blockDim.x)
        stale[first] = 0;
    tile = ticket(chain, tiles);
    if (tile == STRINGZILLA_SIZE_MAX) return sz_false_k;
    begin = tile * elements_per_tile;
    end = sz_min_of_two(begin + elements_per_tile, counted);
    for (first = begin + threadIdx.x; first < end; first += blockDim.x) running += values[first];
    running = block_sum(running, shared, sz_substrings_threads_per_block_simt_k);
    // The look-back ends in the barrier that frees `shared` for the scans after it.
    running = look_back(states, tile, running);
    if (tile + 1 == tiles && threadIdx.x == 0) *chain = 0;
    for (first = begin; first < end; first += blockDim.x) {
        sz_size_t const index = first + threadIdx.x;
        sz_size_t const value = index < end ? values[index] : 0;
        sz_size_t total = 0;
        sz_size_t const exclusive = block_scan(value, shared, &total, sz_substrings_threads_per_block_simt_k);
        if (index < end) values[index] = running + exclusive;
        running += total;
    }
    return tile + 1 == tiles ? sz_true_k : sz_false_k;
}

/**
 *  @brief Scans the sizing walk's chunk slots with @p block_scan, @p block_sum, @p ticket and
 *      @p look_back, then publishes from the last tile what the walk found, which is the one place
 *      a round learns whether it fit.
 *  @param[in] chunks_count How many chunks the round holds, whose slots alone the walk wrote, the
 *      slot after them receiving the total.
 *  @param[in] emitting Whether the round reads the matches themselves, since a count that never
 *      does cannot overrun a match budget however many matches the corpus holds.
 *  @param[out] found The matches the walk found, which the cover's launches span.
 *  @param[out] exhausted The matches past @p matches_budget, which every later launch retires on.
 *  @param[out] overflow The caller's copy of @p exhausted, or @c STRINGZILLA_NULL without one.
 */
STRINGZILLA_DEVICE void sz_substrings_scan_sized_simt_(
    sz_size_t *chunk_slots, sz_size_t count, sz_size_t const *chunks_count, sz_size_t elements_per_tile,
    sz_size_t *chain, sz_u64_t *states, sz_u64_t *stale, sz_size_t matches_budget, sz_bool_t emitting, sz_size_t *found,
    sz_size_t *exhausted, sz_size_t *overflow, sz_size_t (*block_scan)(sz_size_t, sz_size_t *, sz_size_t *, unsigned),
    sz_size_t (*block_sum)(sz_size_t, sz_size_t *, unsigned), sz_size_t (*ticket)(sz_size_t *, sz_size_t),
    sz_size_t (*look_back)(sz_u64_t *, sz_size_t, sz_size_t)) {
    sz_size_t emitted, shortfall;
    if (!sz_substrings_scan_tile_simt_(chunk_slots, count, chunks_count, elements_per_tile, chain, states, stale,
                                       block_scan, block_sum, ticket, look_back))
        return;
    __syncthreads(); // ! The total's slot is the last write of whichever thread scanned it.
    if (threadIdx.x != 0) return;
    emitted = chunk_slots[*chunks_count];
    shortfall = emitting && emitted > matches_budget ? emitted - matches_budget : 0;
    *found = emitted, *exhausted = shortfall;
    if (overflow) *overflow = shortfall;
}

/**
 *  @brief Counts every chunk's matches into its slot, one thread per chunk, keeping them for
 *      @ref sz_substrings_gather_simt_ when @p kept is given, or tallies them into @p pairs.
 *  @param[in] pass Sizing, rewriting, tallying with @p pairs, or marking, where each chunk stops at
 *      its first match and sets the bit of its haystack.
 *  @param[out] kept Three words per kept match, a slot's count apart, the first
 *      @c sz_substrings_kept_matches_simt_k of each chunk, or @c STRINGZILLA_NULL for a round that
 *      reads no matches.
 *  @param[out] spills The rest, @p spills_capacity at most, counted in @p spilled.
 *  @param[out] pairs A scoring round's table, which takes every match instead of the chunk's slot,
 *      or @c STRINGZILLA_NULL.
 *  @param[in] increment The vendor's step counting into @p pairs , null where they are.
 */
STRINGZILLA_DEVICE void sz_substrings_walk_chunks_simt_(
    sz_substrings_engine_t const *engine, sz_case_sensitivity_t case_sensitivity, sz_substrings_gpu_pass_t pass,
    sz_u32_t staged_count, sz_strings_view_t haystacks, sz_size_t const *chunk_offsets, sz_size_t *chunk_slots,
    sz_size_t slots_count, sz_u32_t *kept, sz_substrings_spill_simt_t *spills, sz_size_t *spilled,
    sz_size_t spills_capacity, sz_substrings_pairs_simt_t const *pairs, sz_u32_t (*increment)(sz_u32_t *)) {
    extern __shared__ sz_u32_t sz_substrings_staged_simt_[];
    __shared__ sz_u8_t staged_classes[STRINGZILLA_U8_MAX + 1];
    sz_size_t const chunk_count = chunk_offsets[haystacks.count];
    sz_size_t const chunk_bytes = sz_substrings_round_chunk_bytes_simt_(engine, haystacks);
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t chunk_index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_substrings_staged_simt_t staged;
    sz_substrings_sink_simt_t sink;
    sz_substrings_stage_simt_(engine, staged_classes, sz_substrings_staged_simt_, staged_count);
    staged.classes = staged_classes, staged.rows = sz_substrings_staged_simt_, staged.rows_count = staged_count;
    staged.accepts_words = engine->accepts_words;
    sink.tally = STRINGZILLA_NULL, sink.shards = 1, sink.pairs = pairs, sink.increment = increment,
    sink.stride = slots_count;
    sink.spills = spills, sink.spilled = spilled, sink.spills_capacity = spills_capacity;

    for (; chunk_index < chunk_count; chunk_index += stride) {
        sz_size_t const haystack_index = sz_substrings_haystack_of_simt_(chunk_offsets, haystacks.count, chunk_index);
        sz_cptr_t const haystack = sz_strings_start_simt_(haystacks, haystack_index);
        sz_size_t const length = sz_strings_length_simt_(haystacks, haystack_index);
        sz_size_t const chunk_begin = (chunk_index - chunk_offsets[haystack_index]) * chunk_bytes;
        sz_size_t const chunk_end = sz_min_of_two(chunk_begin + chunk_bytes, length);
        sz_size_t found;
        sink.kept = kept ? kept + chunk_index : STRINGZILLA_NULL, sink.chunk_index = chunk_index;
        sink.haystack_index = haystack_index;
        if (chunk_begin >= chunk_end && length != 0) found = 0;
        else if (case_sensitivity == sz_uncased_k)
            found = sz_substrings_walk_chunk_uncased_simt_(engine, &staged, haystack, length, chunk_begin, chunk_end,
                                                           pass, &sink);
        else if (pass == sz_substrings_gpu_marking_k) {
            sz_u32_t carried = sz_substrings_prime_simt_(engine, &staged, haystack, chunk_begin);
            found = sz_substrings_first_chunk_simt_(engine, &staged, haystack, length, chunk_begin, chunk_end,
                                                    &carried);
        }
        else
            found = sz_substrings_walk_chunk_cased_simt_(engine, &staged, haystack, length, chunk_begin, chunk_end,
                                                         pass, &sink);
        if (!pairs) chunk_slots[chunk_index] = found;
    }
}

/*  A byte-exact and a folded walk are compiled apart, so the folding cursor's registers never cut
 *  the residency of a walk that does not fold, and so are a walk that only counts and one that also
 *  keeps, so a count never pays for the registers keeping takes, and one that stops at a chunk's
 *  first match, so neither pays for that test. */

/** What a scoring block keeps in its shared memory, which @ref sz_substrings_bm25_prepare_simt_
 *  lays out. */
typedef struct sz_substrings_bm25_block_simt_t {

    /** The block's own tally, zeroed. */
    sz_substrings_tally_simt_t tally;

    /** The class map, acceptance words and hot rows the block reads in place of the engine's. */
    sz_substrings_staged_simt_t staged;

    /** The block's fixed-point sum of one haystack's terms, zeroed. */
    unsigned long long *sum;
} sz_substrings_bm25_block_simt_t;

/**
 *  @brief Lays one scoring block's tally and staged rows out in its shared memory, zeroed and
 *      staged; every thread calls it, and it ends in a barrier.
 *  @param[in] overflow_rows The launch's spill rows, one per block, or @c STRINGZILLA_NULL for a
 *      vocabulary a block's own table holds.
 *  @param[in] staged_accepts_words Acceptance words staged in shared memory, all of them or zero.
 *  @param[in] staged_count Hot rows staged after them, a prefix of the tier.
 *
 *  Dynamic shared memory holds the counts, the keys when hashed, then the staged acceptance words
 *  and hot rows, in that order.
 */
STRINGZILLA_DEVICE sz_substrings_bm25_block_simt_t
sz_substrings_bm25_prepare_simt_(sz_substrings_engine_t const *engine, sz_u32_t *overflow_rows,
                                 sz_u32_t staged_accepts_words, sz_u32_t staged_count) {
    extern __shared__ sz_u32_t sz_substrings_scoring_simt_[];
    __shared__ sz_u8_t staged_classes[STRINGZILLA_U8_MAX + 1];
    __shared__ sz_u32_t overflowed;
    __shared__ unsigned long long block_sum;
    sz_size_t const needles_count = engine->needles_count;
    sz_size_t const table_slots = sz_substrings_tally_slots_for_simt_(needles_count);
    sz_substrings_bm25_block_simt_t block;
    sz_u32_t *staged_accepts, *staged_rows;
    sz_size_t slot;
    block.tally.layout = needles_count <= sz_substrings_tally_slots_simt_k ? sz_substrings_tally_direct_simt_k
                                                                           : sz_substrings_tally_hashed_simt_k;
    block.tally.counts = sz_substrings_scoring_simt_;
    block.tally.keys = block.tally.layout == sz_substrings_tally_hashed_simt_k ? block.tally.counts + table_slots
                                                                               : STRINGZILLA_NULL;
    block.tally.overflowed = &overflowed;
    block.tally.overflow = overflow_rows ? overflow_rows + (sz_size_t)blockIdx.x * needles_count : STRINGZILLA_NULL;
    block.sum = &block_sum;
    staged_accepts = block.tally.counts + (block.tally.keys ? 2 : 1) * table_slots;
    staged_rows = staged_accepts + staged_accepts_words;

    for (slot = threadIdx.x; slot < table_slots; slot += blockDim.x) {
        block.tally.counts[slot] = 0;
        if (block.tally.keys) block.tally.keys[slot] = 0;
    }
    for (slot = threadIdx.x; slot < staged_accepts_words; slot += blockDim.x)
        staged_accepts[slot] = engine->accepts_words[slot];
    if (threadIdx.x == 0) overflowed = 0, block_sum = 0;
    sz_substrings_stage_simt_(engine, staged_classes, staged_rows,
                              staged_count); // ! Ends in the barrier the zeroing needs.
    block.staged.classes = staged_classes, block.staged.rows = staged_rows, block.staged.rows_count = staged_count;
    block.staged.accepts_words = staged_accepts_words ? staged_accepts : engine->accepts_words;
    return block;
}

/**
 *  @brief Writes the score of every haystack the round's pairs table held whole, and says whether
 *      any haystack the caller walks missed it: every @p group th from @p first on.
 *
 *  Every thread of the block calls it, and it ends in a barrier, so the whole block agrees.
 */
STRINGZILLA_DEVICE sz_bool_t sz_substrings_bm25_finish_simt_(sz_strings_view_t haystacks, sz_f32_t *scores,
                                                             sz_size_t scores_stride, unsigned long long const *sums,
                                                             sz_size_t const *overflowed, sz_size_t first,
                                                             sz_size_t group) {
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t haystack_index;
    int missed = 0;
    for (haystack_index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; haystack_index < haystacks.count;
         haystack_index += stride)
        if (!overflowed[haystack_index])
            scores[haystack_index * scores_stride] = sz_substrings_bm25_fixed_score_simt_(sums[haystack_index]);
    // The caller's haystacks checked a thread each, rather than a block one by one.
    for (haystack_index = first + threadIdx.x * group; haystack_index < haystacks.count;
         haystack_index += (sz_size_t)blockDim.x * group)
        missed |= overflowed[haystack_index] != 0;
    return (sz_bool_t)(__syncthreads_or(missed) != 0);
}

/**
 *  @brief Writes the score of every haystack the round's pairs table held whole, and scores each of
 *      the rest with a block of its own: its threads walk contiguous chunks into one shared tally,
 *      then sum the tallied terms in fixed point.
 *  @param[in] sums Each haystack's fixed-point sum of the table's terms.
 *  @param[in] overflowed Each haystack's flag, set where one of its needles found no slot in the
 *      table, so its sum is partial.
 *  @param[in] scores_stride Entries from one haystack's score to the next, as the host turned the
 *      caller's bytes into, so one launch writes one column.
 *
 *  A block whose haystacks the table held whole stages nothing. Where a batch holds too few
 *  haystacks to fill the device, Hopper's tier walks each missed one with a cluster of blocks.
 *  The terms sum with @p lanes_sum, one atomic per group of 32 lanes.
 */
STRINGZILLA_DEVICE void sz_substrings_bm25_simt_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                                 sz_f32_t const *document_lengths, sz_substrings_bm25_t parameters,
                                                 sz_f32_t const *needle_weights, sz_u32_t *overflow_rows,
                                                 sz_f32_t *scores, sz_size_t scores_stride,
                                                 sz_u32_t staged_accepts_words, sz_u32_t staged_count,
                                                 unsigned long long const *sums, sz_size_t const *overflowed,
                                                 sz_u64_t (*lanes_sum)(sz_u64_t)) {
    sz_size_t const table_slots = sz_substrings_tally_slots_for_simt_(engine.needles_count);
    sz_size_t haystack_index;
    if (!sz_substrings_bm25_finish_simt_(haystacks, scores, scores_stride, sums, overflowed, blockIdx.x, gridDim.x))
        return;
    sz_substrings_bm25_block_simt_t const block = sz_substrings_bm25_prepare_simt_(&engine, overflow_rows,
                                                                                   staged_accepts_words, staged_count);
    for (haystack_index = blockIdx.x; haystack_index < haystacks.count; haystack_index += gridDim.x) {
        if (!overflowed[haystack_index]) continue;
        sz_cptr_t const haystack = sz_strings_start_simt_(haystacks, haystack_index);
        sz_size_t const length = sz_strings_length_simt_(haystacks, haystack_index);
        sz_f64_t const norm = sz_substrings_bm25_norm(
            &parameters, document_lengths ? (sz_f64_t)document_lengths[haystack_index] : (sz_f64_t)length);
        sz_substrings_bm25_walk_simt_(&engine, &block.staged, haystack, length, threadIdx.x, blockDim.x, &block.tally,
                                      1);
        __syncthreads();
        sz_substrings_bm25_score_simt_(&block.tally, table_slots, engine.needles_count, &parameters, norm,
                                       needle_weights, block.sum, scores + haystack_index * scores_stride, lanes_sum);
    }
}

/** Marks which haystacks own a match, a lane each, as a gap between its two boundaries, every
 *  group of 32 lanes storing what @p ballot gathers as four bytes of @p contained. */
STRINGZILLA_DEVICE void sz_substrings_contains_simt_(sz_size_t const *haystack_offsets, sz_u1x8_t *contained,
                                                     sz_size_t count, sz_u32_t (*ballot)(int)) {
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x, lanes = sz_size_divide_round_up(count, 32) * 32;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; index < lanes; index += stride) {
        sz_u32_t const bits = ballot(index < count && haystack_offsets[index + 1] > haystack_offsets[index]);
        if (index % 32 == 0) sz_u1x8_store_simt_(contained, count, index, bits);
    }
}

/**
 *  @brief Writes where each match's preceding gap lands, and how long each haystack becomes.
 *
 *  One block per haystack, threads striding its match range. A rewrite is a tiling of gaps and
 *  replacements, and every boundary in that tiling follows from one running quantity: how far the
 *  output has drifted from the input by the time a match is reached. So that drift is all this
 *  stores - one scanned offset per match - and the copy kernel derives the rest from the match list
 *  it already has.
 *
 *  Offsets are relative to the haystack's own start, because the base is only known after the scan
 *  across haystacks that this kernel feeds. The drift scans with @p block_scan.
 */
STRINGZILLA_DEVICE void sz_substrings_rewrite_offsets_simt_(
    sz_strings_view_t haystacks, sz_strings_view_t replacements, sz_size_t const *haystack_offsets,
    sz_match_t const *matches, sz_size_t const *exhausted, sz_size_t *gap_offsets, sz_size_t *output_sizes,
    sz_size_t (*block_scan)(sz_size_t, sz_size_t *, sz_size_t *, unsigned)) {
    __shared__ sz_size_t shared[sz_substrings_threads_per_block_simt_k];
    sz_size_t haystack_index;
    // The cover never ran, so there are no boundaries to tile the rewrite against.
    if (*exhausted) return;
    for (haystack_index = blockIdx.x; haystack_index < haystacks.count; haystack_index += gridDim.x) {
        sz_size_t const first = haystack_offsets[haystack_index], last = haystack_offsets[haystack_index + 1];
        // Every thread learns each tile's drift from the scan, so each keeps the carry itself.
        sz_size_t tile_first, drift_carry = 0;
        for (tile_first = first; tile_first < last; tile_first += blockDim.x) {
            sz_size_t const match_index = tile_first + threadIdx.x;
            sz_bool_t const owns = (sz_bool_t)(match_index < last);
            sz_size_t drift_here = 0, previous_end = 0, drift_before, drift_in_tile = 0;
            if (owns) {
                sz_size_t const needle = matches[match_index].needle_index;
                // Shrinking matches make this wrap, which is right: only the prefix sums are ever
                // read, each names a real offset, and modular arithmetic reproduces every one.
                drift_here = sz_strings_length_simt_(replacements, needle) - matches[match_index].byte_length;
                previous_end = match_index == first
                                   ? 0
                                   : matches[match_index - 1].byte_offset + matches[match_index - 1].byte_length;
            }
            drift_before = block_scan(drift_here, shared, &drift_in_tile, sz_substrings_threads_per_block_simt_k);
            if (owns) gap_offsets[match_index] = previous_end + drift_carry + drift_before;
            drift_carry += drift_in_tile;
        }

        // The scan's own aggregate is the haystack's total drift, so no second pass reduces it.
        if (threadIdx.x == 0)
            output_sizes[haystack_index] = sz_strings_length_simt_(haystacks, haystack_index) + drift_carry;
    }
}

/** Writes how many chunks each haystack is cut into, which the scan then turns into
 *  its chunk range. */
STRINGZILLA_DEVICE void sz_substrings_chunk_counts_simt_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                                         sz_size_t *chunk_offsets) {
    sz_size_t const chunk_bytes = sz_substrings_round_chunk_bytes_simt_(&engine, haystacks);
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; index < haystacks.count; index += stride)
        chunk_offsets[index] = sz_substrings_chunks_for_simt_(sz_strings_length_simt_(haystacks, index), chunk_bytes);
}

/**
 *  @brief Writes every match the sizing walk kept or spilled at the offset the scan left in its
 *      chunk's slot, so a round walks its haystacks once.
 *
 *  Every chunk owns a private, non-overlapping output range, so a write needs no atomic.
 */
STRINGZILLA_DEVICE void sz_substrings_gather_simt_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                                   sz_size_t const *chunk_offsets, sz_size_t const *exhausted,
                                                   sz_size_t const *chunk_slots, sz_size_t slots_count,
                                                   sz_u32_t const *kept, sz_substrings_spill_simt_t const *spills,
                                                   sz_size_t const *spilled, sz_match_t *matches) {
    sz_size_t const chunk_count = chunk_offsets[haystacks.count];
    sz_size_t const chunk_bytes = sz_substrings_round_chunk_bytes_simt_(&engine, haystacks);
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t const first = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_size_t index, slot;
    // The walk outran the budget, so there is nowhere to write.
    if (*exhausted) return;
    for (index = first; index < chunk_count; index += stride) {
        sz_size_t const offset = chunk_slots[index];
        sz_size_t const found = sz_min_of_two(chunk_slots[index + 1] - offset,
                                              (sz_size_t)sz_substrings_kept_matches_simt_k);
        if (!found) continue;
        sz_size_t const haystack_index = sz_substrings_haystack_of_simt_(chunk_offsets, haystacks.count, index);
        sz_size_t const chunk_begin = (index - chunk_offsets[haystack_index]) * chunk_bytes;
        for (slot = 0; slot != found; ++slot) {
            sz_u32_t const *const entry = kept + slot * 3 * slots_count + index;
            sz_match_t match;
            match.haystack_index = haystack_index;
            match.needle_index = entry[0];
            // A match starts at most its length before its chunk, so 32 offset bits restore it.
            match.byte_offset = chunk_begin +
                                (sz_size_t)(sz_i64_t)(sz_i32_t)(entry[slots_count] - (sz_u32_t)chunk_begin);
            match.byte_length = entry[2 * slots_count];
            matches[offset + slot] = match;
        }
    }
    // Within the budget every spill fit, as spills never outnumber the budget the pool is sized by.
    for (index = first; index < *spilled; index += stride) {
        sz_substrings_spill_simt_t const spill = spills[index];
        sz_match_t match;
        match.haystack_index = sz_substrings_haystack_of_simt_(chunk_offsets, haystacks.count, spill.chunk_index);
        match.needle_index = spill.needle_index;
        match.byte_offset = spill.byte_offset;
        match.byte_length = spill.byte_length;
        matches[chunk_slots[spill.chunk_index] + spill.slot] = match;
    }
}

/** Adds the term of every seated pair into its haystack's fixed-point word of @p sums, zeroing the
 *  table behind it, so the next scoring round finds it clear. */
STRINGZILLA_DEVICE void sz_substrings_bm25_pairs_simt_(sz_substrings_pairs_simt_t pairs, sz_strings_view_t haystacks,
                                                       sz_f32_t const *document_lengths,
                                                       sz_substrings_bm25_t parameters, sz_f32_t const *needle_weights,
                                                       unsigned long long *sums) {
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t first;
    sz_u32_t lane;
    // Most slots are free, so each thread loads several keys before it tests any.
    for (first = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x; first < pairs.capacity;
         first += sz_substrings_pairs_unroll_simt_k * stride) {
        sz_u64_t keys[sz_substrings_pairs_unroll_simt_k];
#pragma unroll sz_substrings_pairs_unroll_simt_k
        for (lane = 0; lane != sz_substrings_pairs_unroll_simt_k; ++lane)
            keys[lane] = first + lane * stride < pairs.capacity ? pairs.keys[first + lane * stride] : 0;
#pragma unroll sz_substrings_pairs_unroll_simt_k
        for (lane = 0; lane != sz_substrings_pairs_unroll_simt_k; ++lane)
            if (keys[lane])
                sz_substrings_bm25_pair_term_simt_(&pairs, first + lane * stride, keys[lane], haystacks,
                                                   document_lengths, &parameters, needle_weights, sums);
    }
}

/**
 *  @brief Links every match to its successor and marks each haystack's first chosen one in @p keep.
 *
 *  Within a haystack the walk emits matches in non-decreasing end order and each starts at most
 *  @p longest bytes before its end, so a successor's search window is bounded by the vocabulary,
 *  never by the text.
 */
STRINGZILLA_DEVICE void sz_substrings_link_simt_(sz_match_t const *matches, sz_size_t const *found,
                                                 sz_size_t const *exhausted, sz_size_t longest,
                                                 sz_substrings_overlap_policy_t policy, sz_size_t *jumps,
                                                 sz_size_t *keep) {
    sz_size_t const count = *found;
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    // Nothing was written, so there is nothing to cover.
    if (*exhausted) return;
    for (; index < count; index += stride) {
        sz_match_t const *match = &matches[index];
        jumps[index] = index + 1 < count && matches[index + 1].haystack_index == match->haystack_index
                           ? sz_substrings_successor_simt_(matches, count, longest, policy, index + 1,
                                                           match->byte_offset + match->byte_length)
                           : count;
        if (index == 0 || matches[index - 1].haystack_index != match->haystack_index)
            keep[sz_substrings_successor_simt_(matches, count, longest, policy, index, 0)] = 1;
    }
}

/** One doubling round: every marked match marks the matches its first hops reach, and jumps as far
 *  as all of them next round. */
STRINGZILLA_DEVICE void sz_substrings_double_simt_(sz_size_t const *found, sz_size_t const *exhausted,
                                                   sz_size_t const *jumps, sz_size_t *doubled, sz_size_t *keep) {
    sz_size_t const count = *found;
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (*exhausted) return;
    for (; index < count; index += stride) {
        sz_size_t jump = jumps[index];
        // A mark set in this round only reaches matches that are on the chain anyway.
        sz_bool_t const marked = (sz_bool_t)(keep[index] != 0);
        for (sz_size_t hop = 1; hop != sz_substrings_round_hops_simt_k && jump != count; ++hop) {
            if (marked) keep[jump] = 1;
            jump = jumps[jump];
        }
        doubled[index] = jump;
    }
}

/**
 *  @brief Gathers the surviving matches into their scanned slots, order preserved.
 *  @param[in] keep_offsets The scanned keep flags, one longer than the @p found count so the last
 *      has a successor.
 *
 *  The scan overwrote the flags it summed, so survival is read back out of it: a match was kept
 *  exactly when the scan steps across it.
 */
STRINGZILLA_DEVICE void sz_substrings_compact_simt_(sz_match_t const *matches, sz_size_t const *found,
                                                    sz_size_t const *exhausted, sz_size_t const *keep_offsets,
                                                    sz_match_t *survivors) {
    sz_size_t const count = *found;
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (*exhausted) return;
    for (; index < count; index += stride)
        if (keep_offsets[index + 1] > keep_offsets[index]) survivors[keep_offsets[index]] = matches[index];
}

/** Maps each haystack's match range onto the boundaries its reported matches occupy. */
STRINGZILLA_DEVICE void sz_substrings_haystack_offsets_simt_(sz_size_t const *chunk_offsets,
                                                             sz_size_t const *chunk_slots,
                                                             sz_size_t const *keep_offsets, sz_size_t const *exhausted,
                                                             sz_size_t *haystack_offsets, sz_size_t count) {
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (*exhausted) return;
    for (; index < count; index += stride) {
        sz_size_t const emitted_before = chunk_slots[chunk_offsets[index]];
        haystack_offsets[index] = keep_offsets ? keep_offsets[emitted_before] : emitted_before;
    }
}

/** Writes how many matches each haystack owns, as the gap between its two boundaries. */
STRINGZILLA_DEVICE void sz_substrings_counts_simt_(sz_size_t const *haystack_offsets, sz_size_t *counts,
                                                   sz_size_t counts_stride, sz_size_t count) {
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; index < count; index += stride)
        counts[index * counts_stride] = haystack_offsets[index + 1] - haystack_offsets[index];
}

/**
 *  @brief Copies the surviving matches into the caller's array, clipped at a capacity
 *      only it knows.
 *
 *  The survivor count lives on the device, so a host-issued @c cudaMemcpyAsync cannot express the
 *  clip; one grid-strided kernel can, reading the total the boundaries already end in, which no
 *  block of it changes.
 */
STRINGZILLA_DEVICE void sz_substrings_store_matches_simt_(sz_match_t const *reported, sz_size_t const *exhausted,
                                                          sz_size_t const *matches_offsets, sz_size_t haystacks_count,
                                                          sz_match_t *matches, sz_size_t matches_capacity) {
    sz_size_t const kept = *exhausted ? 0 : matches_offsets[haystacks_count];
    sz_size_t const fitting = sz_min_of_two(kept, matches_capacity);
    sz_size_t const stride = (sz_size_t)gridDim.x * blockDim.x;
    sz_size_t index = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; index < fitting; index += stride) matches[index] = reported[index];
}

/**
 *  @brief Copies the rewritten target, one fixed-width output tile per block, one warp per
 *      gap or replacement.
 *
 *  Tiling the output rather than the matches bounds how long any one block works: a corpus of
 *  one huge document with a single match and a corpus of a million tiny ones give every block
 *  the same slice. Within a block the warps take stretches in parallel, because a rewrite over
 *  prose has stretches of tens of bytes and striding a whole block across one of them would
 *  leave most lanes idle. A target shorter than the rewrite receives its leading bytes.
 */
STRINGZILLA_DEVICE void sz_substrings_rewrite_copy_simt_(sz_strings_view_t haystacks, sz_strings_view_t replacements,
                                                         sz_size_t const *haystack_offsets, sz_match_t const *matches,
                                                         sz_size_t const *gap_offsets, sz_size_t const *output_offsets,
                                                         sz_size_t const *exhausted, sz_ptr_t output,
                                                         sz_size_t output_capacity) {
    sz_size_t const output_bytes_total = sz_min_of_two(output_offsets[haystacks.count], output_capacity);
    sz_size_t const tile_count = sz_size_divide_round_up(output_bytes_total, sz_substrings_gpu_rewrite_tile_bytes_k);
    unsigned const warp_index = threadIdx.x / 32u, warps_per_block = blockDim.x / 32u, lane = threadIdx.x % 32u;
    sz_size_t tile_index;
    if (*exhausted) return;

    for (tile_index = blockIdx.x; tile_index < tile_count; tile_index += gridDim.x) {
        sz_size_t const tile_begin = tile_index * sz_substrings_gpu_rewrite_tile_bytes_k;
        sz_size_t const tile_end = sz_min_of_two(tile_begin + sz_substrings_gpu_rewrite_tile_bytes_k,
                                                 output_bytes_total);
        sz_size_t haystack_index = sz_substrings_last_not_above_simt_(output_offsets, haystacks.count + 1, tile_begin);

        for (; haystack_index < haystacks.count && output_offsets[haystack_index] < tile_end; ++haystack_index) {
            sz_cptr_t const haystack = sz_strings_start_simt_(haystacks, haystack_index);
            sz_size_t const haystack_length = sz_strings_length_simt_(haystacks, haystack_index);
            sz_size_t const base = output_offsets[haystack_index];
            sz_size_t const first = haystack_offsets[haystack_index], last = haystack_offsets[haystack_index + 1];
            // Every match adds a gap and a replacement; one more stretch closes the haystack.
            sz_size_t const stretches = last - first + 1;
            sz_size_t const wanted = tile_begin > base ? tile_begin - base : 0;
            sz_size_t const skip = first == last
                                       ? 0
                                       : sz_substrings_last_not_above_simt_(gap_offsets + first, last - first, wanted);
            // Past the last match the drift is whatever the whole haystack accumulated, which its
            // rewritten length already names - so the closing stretch needs no offset of its own.
            sz_size_t const total_drift = (output_offsets[haystack_index + 1] - base) - haystack_length;
            sz_size_t stretch;

            for (stretch = skip + warp_index; stretch < stretches; stretch += warps_per_block) {
                sz_size_t const match_index = first + stretch;
                sz_bool_t const closes = (sz_bool_t)(match_index == last);
                sz_size_t const previous_end = match_index == first ? 0
                                                                    : matches[match_index - 1].byte_offset +
                                                                          matches[match_index - 1].byte_length;
                sz_size_t const gap_source_end = closes ? haystack_length : matches[match_index].byte_offset;
                sz_size_t const gap_begin = base + (closes ? previous_end + total_drift : gap_offsets[match_index]);
                sz_size_t needle;

                sz_substrings_copy_clipped_simt_(output, tile_begin, tile_end, gap_begin, haystack + previous_end,
                                                 gap_source_end - previous_end, lane);
                if (closes) continue;
                needle = matches[match_index].needle_index;
                sz_substrings_copy_clipped_simt_(
                    output, tile_begin, tile_end, gap_begin + (gap_source_end - previous_end),
                    sz_strings_start_simt_(replacements, needle), sz_strings_length_simt_(replacements, needle), lane);
            }
        }
    }
}

#pragma endregion Kernels

/*  What each vendor's host side shares: the layout of a round's workspace, its launches and the
 *  checks before them, which take the vendor's own runtime steps and its device's figures. */
#pragma region Launches

/** Blocks one launch covers the device with, per multiprocessor, when the work is grid-strided. */
enum { sz_substrings_blocks_per_multiprocessor_simt_k = 8 };

/** Whether the caller reads the emitted matches, or only the boundaries the sizing
 *  walk already scanned. */
typedef enum sz_substrings_matches_simt_t {

    /** Counting under an overlapping policy: the scanned chunk slots are the whole answer. */
    sz_substrings_matches_unneeded_simt_k = 0,

    /** Searching, or any cover: the list has to exist before anything can read or thin it. */
    sz_substrings_matches_needed_simt_k = 1,

    /** Marking under any policy: each chunk stops at its first match, and its slot says whether a
     *  match exists, which a cover never changes. */
    sz_substrings_matches_first_simt_k = 2,

    /** Rewriting: as @c sz_substrings_matches_needed_simt_k , but only the matches covering every
     *  letter they span, between which alone the cover is then decided. */
    sz_substrings_matches_whole_simt_k = 3,
} sz_substrings_matches_simt_t;

/** The kernels a tier's rounds launch, the blocks each cluster of its tile scans spans, and the
 *  capability its engines record. */
typedef struct sz_substrings_entry_points_simt_t {

    /** Scans values in place. */
    void const *scan;

    /** Scans chunk counts and keep flags in 32 bits. */
    void const *scan_bounded;

    /** Scans the sizing walk's chunk slots, as @ref sz_substrings_scan_sized_simt_ does. */
    void const *scan_sized;

    /** Scans each haystack's drift into its gap offsets, as
     *  @ref sz_substrings_rewrite_offsets_simt_ does. */
    void const *rewrite_offsets;

    /** Writes how many chunks each haystack is cut into, as
     *  @ref sz_substrings_chunk_counts_simt_ does. */
    void const *chunk_counts;

    /** Sizes the cased walk's matches per chunk. */
    void const *walk_cased;

    /** Sizes the uncased walk's matches per chunk. */
    void const *walk_uncased;

    /** Stops each chunk of the cased walk at its first match. */
    void const *mark_cased;

    /** Stops each chunk of the uncased walk at its first match. */
    void const *mark_uncased;

    /** Sizes the cased walk's matches per chunk, keeping them. */
    void const *keep_cased;

    /** Sizes the uncased walk's matches per chunk, keeping them, or only those a rewrite takes. */
    void const *keep_uncased;

    /** Writes every kept or spilled match at its chunk's scanned offset, as
     *  @ref sz_substrings_gather_simt_ does. */
    void const *gather;

    /** Links every match to its successor, as @ref sz_substrings_link_simt_ does. */
    void const *link;

    /** Doubles the jumps between chosen matches for one round, as
     *  @ref sz_substrings_double_simt_ does. */
    void const *jumps_double;

    /** Gathers the surviving matches into their scanned slots, as
     *  @ref sz_substrings_compact_simt_ does. */
    void const *compact;

    /** Maps each haystack's match range onto its boundaries, as
     *  @ref sz_substrings_haystack_offsets_simt_ does. */
    void const *haystack_offsets;

    /** Writes how many matches each haystack owns, as @ref sz_substrings_counts_simt_
     *  does. */
    void const *counts;

    /** Copies the surviving matches into the caller's array, as
     *  @ref sz_substrings_store_matches_simt_ does. */
    void const *store_matches;

    /** Copies the rewritten target, one output tile per block, as
     *  @ref sz_substrings_rewrite_copy_simt_ does. */
    void const *rewrite_copy;

    /** Marks whether each haystack's boundaries enclose a match, as
     *  @ref sz_substrings_contains_simt_ does. */
    void const *contains;

    /** Tallies the cased walk's pairs for a scoring round. */
    void const *pairs_cased;

    /** Tallies the uncased walk's pairs for a scoring round. */
    void const *pairs_uncased;

    /** Adds the term of every seated pair into its haystack's sum, as
     *  @ref sz_substrings_bm25_pairs_simt_ does. */
    void const *bm25_pairs;

    /** Scores every haystack the pairs table did not hold whole, as
     *  @ref sz_substrings_bm25_simt_ does. */
    void const *bm25;

    /** Blocks each cluster of the tile scans spans, one where they launch without clusters. */
    sz_size_t cluster_blocks;

    /** The capability the tier's engines record. */
    sz_capability_t capability;
} sz_substrings_entry_points_simt_t;

/** The walk kernel of @p engine's case sensitivity, the one keeping matches when @p keeping. */
STRINGZILLA_INLINE void const *sz_substrings_walk_kernel_simt_(sz_substrings_engine_t const *engine, sz_bool_t keeping,
                                                               sz_substrings_entry_points_simt_t const *entry_points) {
    if (engine->case_sensitivity == sz_uncased_k)
        return keeping ? entry_points->keep_uncased : entry_points->walk_uncased;
    return keeping ? entry_points->keep_cased : entry_points->walk_cased;
}

/** The walk kernel of @p engine's case sensitivity that stops each chunk at its first match. */
STRINGZILLA_INLINE void const *sz_substrings_mark_kernel_simt_(sz_substrings_engine_t const *engine,
                                                               sz_substrings_entry_points_simt_t const *entry_points) {
    return engine->case_sensitivity == sz_uncased_k ? entry_points->mark_uncased : entry_points->mark_cased;
}

/** The walk kernel of @p engine's case sensitivity that tallies a scoring round's pairs. */
STRINGZILLA_INLINE void const *sz_substrings_pairs_kernel_simt_(sz_substrings_engine_t const *engine,
                                                                sz_substrings_entry_points_simt_t const *entry_points) {
    return engine->case_sensitivity == sz_uncased_k ? entry_points->pairs_uncased : entry_points->pairs_cased;
}

/** Blocks of @p kernel the device holds resident per multiprocessor at @p shared_bytes of dynamic
 *  shared memory, and never fewer than one. */
STRINGZILLA_INLINE sz_size_t sz_substrings_resident_blocks_simt_(void const *kernel, sz_size_t shared_bytes,
                                                                 sz_resident_blocks_simt_t resident_blocks) {
    sz_size_t const blocks = resident_blocks(kernel, sz_substrings_threads_per_block_simt_k, shared_bytes);
    return sz_max_of_two(blocks, (sz_size_t)1);
}

/**
 *  @brief Grid for a grid-strided kernel over @p items, covering the device without
 *      exceeding the work.
 *
 *  Capped at what @p kernel actually keeps resident rather than at a fixed
 *  blocks-per-multiprocessor guess, since a kernel's residency moves with its registers and its
 *  dynamic shared memory.
 */
STRINGZILLA_INLINE unsigned sz_substrings_grid_for_simt_(void const *kernel, sz_size_t shared_bytes, sz_size_t items,
                                                         sz_size_t multiprocessors,
                                                         sz_resident_blocks_simt_t resident_blocks) {
    sz_size_t blocks = sz_size_divide_round_up(items, sz_substrings_threads_per_block_simt_k);
    sz_size_t const covering = multiprocessors *
                               sz_substrings_resident_blocks_simt_(kernel, shared_bytes, resident_blocks);
    if (blocks == 0) blocks = 1;
    return (unsigned)sz_min_of_two(blocks, covering);
}

/** Grid for the flat helper kernels, none of which takes dynamic shared memory. */
STRINGZILLA_INLINE unsigned sz_substrings_grid_simt_(sz_size_t items, sz_size_t multiprocessors) {
    sz_size_t blocks = sz_size_divide_round_up(items, sz_substrings_threads_per_block_simt_k);
    sz_size_t const covering = multiprocessors * sz_substrings_blocks_per_multiprocessor_simt_k;
    if (blocks == 0) blocks = 1;
    return (unsigned)sz_min_of_two(blocks, covering);
}

/** Launches @p kernel over @p blocks blocks of the tier's fixed block size, on @p stream. */
STRINGZILLA_INLINE sz_status_t sz_substrings_launch_simt_(void const *kernel, unsigned blocks, void **arguments,
                                                          sz_size_t shared_bytes, sz_launch_simt_t launch,
                                                          sz_stream_t stream) {
    dim3 grid, block;
    grid.x = blocks, grid.y = 1, grid.z = 1;
    block.x = sz_substrings_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return launch(kernel, grid, block, arguments, shared_bytes, stream);
}

/** Launches the scan @p kernel over @p tiles tiles, the grid rounded up to whole clusters of
 *  @p cluster_blocks blocks, which @p launch_scan launches it in. */
STRINGZILLA_INLINE sz_status_t sz_substrings_launch_scan_simt_(void const *kernel, sz_size_t tiles,
                                                               sz_size_t cluster_blocks, void **arguments,
                                                               sz_launch_simt_t launch_scan, sz_stream_t stream) {
    sz_size_t const blocks = sz_size_divide_round_up(tiles, cluster_blocks) * cluster_blocks;
    return sz_substrings_launch_simt_(kernel, (unsigned)blocks, arguments, 0, launch_scan, stream);
}

/** Tiles the tier's fixed block size covers @p count elements in. */
STRINGZILLA_INLINE sz_size_t sz_substrings_tiles_simt_(sz_size_t count) {
    return sz_size_divide_round_up(count, sz_substrings_threads_per_block_simt_k);
}

/** How many hot rows a kernel may stage in shared memory. */
typedef enum sz_substrings_staging_simt_t {

    /** All of the hot tier or none of it: the walk pays no bounds test for a prefix
     *  most steps miss. */
    sz_substrings_stage_whole_simt_k = 0,

    /** The longest prefix that fits beside the reservation, for a kernel that shares
     *  its memory anyway. */
    sz_substrings_stage_prefix_simt_k = 1,
} sz_substrings_staging_simt_t;

/**
 *  @brief Hot rows one block of @p kernel stages beside @p reserved_bytes of its own
 *      dynamic shared memory.
 *
 *  Rows are staged only while they displace no resident block: the walk is latency-bound, so warps
 *  are worth more than rows. @p shared_ceiling is the block's default, since raising it needs an
 *  attribute set per kernel, and a launch asking for more than the default is rejected outright.
 */
STRINGZILLA_INLINE sz_u32_t sz_substrings_staged_rows_simt_(sz_substrings_engine_t const *engine, void const *kernel,
                                                            sz_size_t reserved_bytes,
                                                            sz_substrings_staging_simt_t staging,
                                                            sz_size_t shared_ceiling,
                                                            sz_resident_blocks_simt_t resident_blocks) {
    sz_size_t const row_bytes = engine->classes_count * sizeof(sz_u32_t);
    sz_size_t const unstaged_blocks = sz_substrings_resident_blocks_simt_(kernel, reserved_bytes, resident_blocks);
    sz_size_t fitting, low, high;
    if (!engine->hot_count) return 0;
    if (reserved_bytes >= shared_ceiling) return 0;
    fitting = sz_min_of_two((shared_ceiling - reserved_bytes) / row_bytes, (sz_size_t)engine->hot_count);
    if (staging == sz_substrings_stage_whole_simt_k) {
        if (fitting < engine->hot_count) return 0;
        return sz_substrings_resident_blocks_simt_(kernel, reserved_bytes + fitting * row_bytes, resident_blocks) <
                       unstaged_blocks
                   ? 0
                   : engine->hot_count;
    }
    // The longest prefix keeping the block count, found by bisection as residency only falls.
    low = 0, high = fitting;
    while (low < high) {
        sz_size_t const middle = low + sz_size_divide_round_up(high - low, 2);
        if (sz_substrings_resident_blocks_simt_(kernel, reserved_bytes + middle * row_bytes, resident_blocks) <
            unstaged_blocks)
            high = middle - 1;
        else low = middle;
    }
    return (sz_u32_t)low;
}

/** Hot rows this tier's walk stages, which fixes both its shared memory and its residency. */
STRINGZILLA_INLINE sz_u32_t sz_substrings_walk_rows_simt_(sz_substrings_engine_t const *engine,
                                                          sz_substrings_entry_points_simt_t const *entry_points,
                                                          sz_size_t shared_ceiling,
                                                          sz_resident_blocks_simt_t resident_blocks) {
    return sz_substrings_staged_rows_simt_(engine, sz_substrings_walk_kernel_simt_(engine, sz_false_k, entry_points), 0,
                                           sz_substrings_stage_whole_simt_k, shared_ceiling, resident_blocks);
}

/**
 *  @brief Global tally rows a hashed BM25 launch may spill into, which is zero for a direct one.
 *
 *  Occupancy is measured without the shared memory the launch will actually reserve, so the
 *  count is an upper bound on the blocks any later round can run - the one property a workspace
 *  sized once needs.
 */
STRINGZILLA_INLINE sz_size_t sz_substrings_bm25_rows_simt_(sz_substrings_engine_t const *engine,
                                                           sz_substrings_entry_points_simt_t const *entry_points,
                                                           sz_size_t multiprocessors,
                                                           sz_resident_blocks_simt_t resident_blocks) {
    if (engine->needles_count <= (sz_u32_t)sz_substrings_tally_slots_simt_k) return 0;
    return multiprocessors * sz_substrings_resident_blocks_simt_(entry_points->bm25, 0, resident_blocks);
}

/**
 *  @brief Byte offsets of the workspace every device round runs out of.
 *
 *  Everything past the boundaries is sized by the engine's budgets rather than by what a round
 *  discovers, so no launch waits on a count to reach the host first.
 */
typedef struct sz_substrings_arena_simt_t {

    /** Offset of the matches the sizing walk found, before any cover. */
    sz_size_t found;

    /** Offset of the matches past the budget, on which every later launch retires. */
    sz_size_t exhausted;

    /** Offset of the @b [haystacks + 1] exclusive chunk boundaries, per haystack. */
    sz_size_t chunk_offsets;

    /** Offset of the @b [haystacks + 1] boundaries of the reported matches, per haystack. */
    sz_size_t haystack_offsets;

    /** Offset of the @b [slots_count] per-chunk counts, which the scan turns
     *  into output offsets. */
    sz_size_t chunk_slots;

    /** Offset of the one slot every scan takes its tickets from. */
    sz_size_t scan_chain;

    /** Offset of the two buffers of @c sz_chain_tiles_max_k words scans publish their tile totals
     *  through. */
    sz_size_t scan_states;

    /** Offset of the counter of matches the sizing walk spilled. */
    sz_size_t spilled;

    /** Offset of the @b [slots_count] chunks' first matches the sizing walk keeps, three words per
     *  kept match. */
    sz_size_t kept;

    /** Offset of the @b [matches_budget] matches past what their chunks keep. */
    sz_size_t spills;

    /** Offset of the @b [matches_budget] emitted matches, before any cover thins them. */
    sz_size_t emitted;

    /** Offset of the cover's survivors, equal to @c emitted when no cover runs. */
    sz_size_t reported;

    /** Offset of the @b [matches_budget + 1] scanned keep flags, unallocated without a cover. */
    sz_size_t keep_offsets;

    /** Offset of the @b [matches_budget] rewrite drifts, unallocated without a cover. */
    sz_size_t gap_offsets;

    /** Offsets of the @b [matches_budget] successor jumps a cover doubles, and of their second
     *  buffer, unallocated without a cover. */
    sz_size_t jumps, doubled;

    /** Offset of the scoring rounds' pairs table, @b [pairs_capacity] keys then as many counts,
     *  zeroed by each scoring round. */
    sz_size_t pairs;

    /** Slots in the pairs table, a few per budgeted match. */
    sz_size_t pairs_capacity;

    /** Offset of the hashed BM25 tally rows, unallocated for a vocabulary a block's
     *  own table holds. */
    sz_size_t overflow_rows;

    /** Entries of @c chunk_slots, which bounds the chunk count by construction rather
     *  than by hope. */
    sz_size_t slots_count;

    /** Rows at @c overflow_rows, which caps how many blocks a hashed BM25 launch may run. */
    sz_size_t overflow_count;

    /** Bytes the whole workspace takes. */
    sz_size_t total;
} sz_substrings_arena_simt_t;

/** Lays the device workspace out for one round over @p haystacks_count texts, ending in
 *  @p overflow_count tally rows for the scoring rounds. */
STRINGZILLA_INLINE sz_substrings_arena_simt_t sz_substrings_arena_simt_(sz_substrings_engine_t const *engine,
                                                                        sz_size_t haystacks_count,
                                                                        sz_size_t overflow_count) {
    sz_size_t const boundaries = haystacks_count + 1;
    sz_size_t const matches = engine->matches_budget;
    sz_size_t const match_bytes = matches * sizeof(sz_match_t);
    sz_bool_t const covering = (sz_bool_t)(engine->overlap_policy != sz_substrings_overlapping_k);
    sz_substrings_arena_simt_t arena;
    // A chunk is at least the corpus over the budget wide, so the corpus contributes at most
    // `chunk_budget` chunks and each haystack's own remainder at most one more.
    arena.slots_count = engine->chunk_budget + haystacks_count + 1;
    // The chunk counts scan in 32 bits, which the round's chunks bound.
    sz_assert_(arena.slots_count <= 0x7FFFFFFFull);
    arena.overflow_count = overflow_count;
    arena.found = 0;
    arena.exhausted = arena.found + sizeof(sz_size_t);
    arena.chunk_offsets = arena.exhausted + sizeof(sz_size_t);
    arena.haystack_offsets = arena.chunk_offsets + boundaries * sizeof(sz_size_t);
    arena.chunk_slots = arena.haystack_offsets + boundaries * sizeof(sz_size_t);
    arena.scan_chain = arena.chunk_slots + arena.slots_count * sizeof(sz_size_t);
    arena.scan_states = arena.scan_chain + sizeof(sz_size_t);
    arena.spilled = arena.scan_states + 2 * sz_chain_tiles_max_k * sizeof(sz_u64_t);
    arena.kept = arena.spilled + sizeof(sz_size_t);
    arena.spills = arena.kept + arena.slots_count * sz_substrings_kept_matches_simt_k * 3 * sizeof(sz_u32_t);
    arena.emitted = arena.spills + matches * sizeof(sz_substrings_spill_simt_t);
    arena.reported = arena.emitted + match_bytes;
    arena.keep_offsets = arena.reported + (covering ? match_bytes : 0);
    arena.gap_offsets = arena.keep_offsets + (covering ? (matches + 1) * sizeof(sz_size_t) : 0);
    arena.jumps = arena.gap_offsets + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.doubled = arena.jumps + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.pairs = arena.doubled + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.pairs_capacity = matches * sz_substrings_pairs_per_match_simt_k;
    arena.overflow_rows = arena.pairs + arena.pairs_capacity * (sizeof(sz_u64_t) + sizeof(sz_u32_t));
    arena.total = arena.overflow_rows + arena.overflow_count * engine->needles_count * sizeof(sz_u32_t);
    return arena;
}

/** What one round's launches read out of the workspace, every pointer of it device-resident. */
typedef struct sz_substrings_round_simt_t {

    /** The matches the sizing walk found, and how many of them the budget could not hold. */
    sz_size_t *found, *exhausted;

    /** The @b [haystacks + 1] exclusive chunk boundaries. */
    sz_size_t *chunk_offsets;

    /** The @b [haystacks + 1] boundaries of the reported matches, which a verb may redirect
     *  to its output. */
    sz_size_t *haystack_offsets;

    /** One slot per chunk: its match count from the sizing pass, then its
     *  exclusive output offset. */
    sz_size_t *chunk_slots;

    /** The slot every scan takes its tickets from, zero between scans. */
    sz_size_t *scan_chain;

    /** Two buffers of one word per tile, each scan publishing through one and zeroing the other,
     *  which the next scan takes. */
    sz_u64_t *scan_states;

    /** Scans the round has launched, whose parity picks the next one's buffer. */
    sz_size_t scans;

    /** The chunks' first matches the sizing walk keeps, the rest it spills, and their count. */
    sz_u32_t *kept;
    sz_substrings_spill_simt_t *spills;
    sz_size_t *spilled;

    /** Every emitted match, before any cover thins them. */
    sz_match_t *emitted;

    /** The matches a cover kept, which is @c emitted itself when no cover ran. */
    sz_match_t *reported;

    /** The scanned keep flags, or @c STRINGZILLA_NULL when every match is reported. */
    sz_size_t *keep_offsets;

    /** One rewrite drift per reported match, or @c STRINGZILLA_NULL when no rewrite can run. */
    sz_size_t *gap_offsets;

    /** Each emitted match's successor, and the buffer its doubling writes, or @c STRINGZILLA_NULL
     *  without a cover. */
    sz_size_t *jumps, *doubled;

    /** Entries of @c chunk_slots, which bound the walks' grids and the scan of their slots. */
    sz_size_t slots_count;
} sz_substrings_round_simt_t;

/** Binds one round's pointers onto the caller's @p workspace, which a compute verb does
 *  before it launches. */
STRINGZILLA_INLINE void sz_substrings_round_bind_simt_(sz_substrings_engine_t const *engine, void *workspace,
                                                       sz_size_t haystacks_count, sz_substrings_round_simt_t *round) {
    sz_substrings_arena_simt_t const arena = sz_substrings_arena_simt_(engine, haystacks_count, 0);
    sz_bool_t const covering = (sz_bool_t)(engine->overlap_policy != sz_substrings_overlapping_k);
    sz_ptr_t const block = (sz_ptr_t)workspace;
    round->found = (sz_size_t *)sz_advance_bytes_(block, arena.found);
    round->exhausted = (sz_size_t *)sz_advance_bytes_(block, arena.exhausted);
    round->chunk_offsets = (sz_size_t *)sz_advance_bytes_(block, arena.chunk_offsets);
    round->haystack_offsets = (sz_size_t *)sz_advance_bytes_(block, arena.haystack_offsets);
    round->chunk_slots = (sz_size_t *)sz_advance_bytes_(block, arena.chunk_slots);
    round->scan_chain = (sz_size_t *)sz_advance_bytes_(block, arena.scan_chain);
    round->scan_states = (sz_u64_t *)sz_advance_bytes_(block, arena.scan_states);
    round->scans = 0;
    round->kept = (sz_u32_t *)sz_advance_bytes_(block, arena.kept);
    round->spills = (sz_substrings_spill_simt_t *)sz_advance_bytes_(block, arena.spills);
    round->spilled = (sz_size_t *)sz_advance_bytes_(block, arena.spilled);
    round->emitted = (sz_match_t *)sz_advance_bytes_(block, arena.emitted);
    round->reported = covering ? (sz_match_t *)sz_advance_bytes_(block, arena.reported) : round->emitted;
    round->keep_offsets = covering ? (sz_size_t *)sz_advance_bytes_(block, arena.keep_offsets) : STRINGZILLA_NULL;
    round->gap_offsets = covering ? (sz_size_t *)sz_advance_bytes_(block, arena.gap_offsets) : STRINGZILLA_NULL;
    round->jumps = covering ? (sz_size_t *)sz_advance_bytes_(block, arena.jumps) : STRINGZILLA_NULL;
    round->doubled = covering ? (sz_size_t *)sz_advance_bytes_(block, arena.doubled) : STRINGZILLA_NULL;
    round->slots_count = arena.slots_count;
}

/**
 *  @brief Turns @p values into its own exclusive prefix sum, leaving the grand total
 *      in @c values[count].
 *  @param[in] live How many leading values the device wrote, scanned with one more slot for their
 *      total, or @c STRINGZILLA_NULL to scan all @p count; the grid covers @p count either way.
 *  @param[in] kernel The tier's bounded scan where every step fits 32 bits, else its plain one.
 *  @param[in] cluster_blocks Blocks each of the tier's scan clusters spans.
 *
 *  One launch: each tile sums itself, publishes its total, and looks back over the totals before
 *  it, so no tile waits for its predecessors to finish one at a time.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_scan_simt_(sz_size_t *values, sz_size_t count, sz_size_t const *live,
                                                        void const *kernel, sz_size_t cluster_blocks,
                                                        sz_substrings_round_simt_t *round, sz_launch_simt_t launch_scan,
                                                        sz_stream_t stream) {
    sz_size_t const tiles = sz_min_of_two(sz_substrings_tiles_simt_(count), (sz_size_t)sz_chain_tiles_max_k);
    sz_u64_t *states = round->scan_states + (round->scans & 1) * sz_chain_tiles_max_k;
    sz_u64_t *stale = round->scan_states + (~round->scans & 1) * sz_chain_tiles_max_k;
    sz_size_t counted = count;
    sz_size_t elements_per_tile;
    void *arguments[7];
    if (!count) return sz_success_k;
    ++round->scans;
    elements_per_tile = sz_size_divide_round_up(count, tiles);
    arguments[0] = &values, arguments[1] = &counted, arguments[2] = &live, arguments[3] = &elements_per_tile;
    arguments[4] = &round->scan_chain, arguments[5] = &states, arguments[6] = &stale;
    return sz_substrings_launch_scan_simt_(kernel, tiles, cluster_blocks, arguments, launch_scan, stream);
}

/** Scans the sizing walk's @p chunk_slots as @ref sz_substrings_scan_simt_ does, as far as the
 *  round's @p chunks_count, its last tile then publishing what the walk found, whether it fit
 *  @p matches_budget, and into @p overflow, when given, by how much it did not. */
STRINGZILLA_INLINE sz_status_t sz_substrings_launch_scan_sized_simt_(
    sz_size_t *chunk_slots, sz_size_t count, sz_size_t const *chunks_count, sz_substrings_round_simt_t *round,
    sz_size_t matches_budget, sz_bool_t emitting, sz_size_t *overflow,
    sz_substrings_entry_points_simt_t const *entry_points, sz_launch_simt_t launch_scan, sz_stream_t stream) {
    sz_size_t const tiles = sz_min_of_two(sz_substrings_tiles_simt_(count), (sz_size_t)sz_chain_tiles_max_k);
    sz_u64_t *states = round->scan_states + (round->scans & 1) * sz_chain_tiles_max_k;
    sz_u64_t *stale = round->scan_states + (~round->scans & 1) * sz_chain_tiles_max_k;
    sz_size_t elements_per_tile = sz_size_divide_round_up(count, tiles);
    void *arguments[] = {&chunk_slots,      &count,   &chunks_count,   &elements_per_tile, &round->scan_chain,
                         &states,           &stale,   &matches_budget, &emitting,          &round->found,
                         &round->exhausted, &overflow};
    ++round->scans;
    return sz_substrings_launch_scan_simt_(entry_points->scan_sized, tiles, entry_points->cluster_blocks, arguments,
                                           launch_scan, stream);
}

/** Bytes of the workspace a round over @p haystacks_count texts takes, with @p overflow_count tally
 *  rows, refusing more haystacks than the engine's budget, and more than its chunks hold of the
 *  @p haystacks_bytes they span. */
STRINGZILLA_INLINE sz_status_t sz_substrings_workspace_simt_(sz_substrings_engine_t const *engine,
                                                             sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                             sz_size_t overflow_count, sz_size_t *workspace_bytes) {
    if (haystacks_count > engine->haystacks_budget) return sz_unexpected_dimensions_k;
    if (sz_substrings_chunk_bytes_simt_(engine, haystacks_bytes) > sz_substrings_gpu_chunk_bytes_max_k)
        return sz_overflow_risk_k;
    *workspace_bytes = sz_substrings_arena_simt_(engine, haystacks_count, overflow_count).total;
    return sz_success_k;
}

/** Refuses a round over @p haystacks_count texts a @p workspace cannot hold, or the device cannot
 *  reach, before any launch. */
STRINGZILLA_INLINE sz_status_t sz_substrings_workspace_check_simt_(sz_substrings_engine_t const *engine,
                                                                   sz_size_t haystacks_count, void *workspace,
                                                                   sz_size_t workspace_bytes, sz_size_t overflow_count,
                                                                   sz_memory_accessible_simt_t memory_accessible) {
    sz_size_t required_bytes;
    // The host must not read the tape's bytes, which it checked when it sized the workspace.
    sz_status_t const status = sz_substrings_workspace_simt_(engine, haystacks_count, 0, overflow_count,
                                                             &required_bytes);
    if (status != sz_success_k) return status;
    if (!workspace || workspace_bytes < required_bytes) return sz_unexpected_dimensions_k;
    if (!memory_accessible(workspace, workspace_bytes)) return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_success_k;
}

/** Zeroes everything a round reads before it writes: the found and exhausted words, the counters
 *  and the boundaries. */
STRINGZILLA_INLINE sz_status_t sz_substrings_arena_clear_simt_(sz_substrings_engine_t const *engine, void *workspace,
                                                               sz_size_t haystacks_count, sz_fill_simt_t fill,
                                                               sz_stream_t stream) {
    sz_substrings_arena_simt_t const arena = sz_substrings_arena_simt_(engine, haystacks_count, 0);
    // The head only, so no round pays a memset proportional to a budget it did not spend.
    return fill((sz_ptr_t)workspace + arena.found, arena.kept - arena.found, 0, stream);
}

/**
 *  @brief Walks every chunk and settles the cover, leaving @p round holding what the verbs read.
 *
 *  Every size this needs is either fixed at construction or derived on the device from one the host
 *  never sees, so the whole pass enqueues without a single join: the corpus total feeds a chunk
 *  width the device computes, the chunk count is bounded by the engine's own budget, and the
 *  emitted count reaches the later launches through the workspace, not through a copy back.
 *
 *  @param[in] wanted Whether the caller reads the matches, since an overlapping count answers from
 *      the boundaries its sizing walk already scanned and never touches the match buffers at all,
 *      nor does marking, under any policy.
 *  @param[out] haystack_offsets Where the per-haystack boundaries land, or @c STRINGZILLA_NULL to
 *      leave them in the workspace, as every verb but searching does.
 *  @param[out] overflow The caller's overflow word, or @c STRINGZILLA_NULL for a verb with none.
 *  @param[in] launch_scan Launches the scans, in the clusters the tier's @p entry_points name.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_walk_simt_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_substrings_matches_simt_t wanted,
    sz_size_t *haystack_offsets, sz_size_t *overflow, void *workspace, sz_substrings_round_simt_t *round,
    sz_substrings_entry_points_simt_t const *entry_points, sz_size_t multiprocessors, sz_size_t shared_ceiling,
    sz_resident_blocks_simt_t resident_blocks, sz_fill_simt_t fill, sz_launch_simt_t launch,
    sz_launch_simt_t launch_scan, sz_stream_t stream) {
    sz_u32_t staged_rows = sz_substrings_walk_rows_simt_(engine, entry_points, shared_ceiling, resident_blocks);
    sz_size_t const staged_bytes = (sz_size_t)staged_rows * engine->classes_count * sizeof(sz_u32_t);
    sz_size_t boundaries = haystacks->count + 1;
    sz_bool_t const marking = (sz_bool_t)(wanted == sz_substrings_matches_first_simt_k);
    sz_bool_t const covering = (sz_bool_t)(engine->overlap_policy != sz_substrings_overlapping_k && !marking);
    // A cover is decided between matches, so counting one costs what finding one costs; only an
    // overlapping count can answer from the boundaries its sizing walk already scanned.
    sz_bool_t rewriting = (sz_bool_t)(wanted == sz_substrings_matches_whole_simt_k);
    sz_bool_t emitting = (sz_bool_t)(covering || rewriting || wanted == sz_substrings_matches_needed_simt_k);
    void const *const walk = marking ? sz_substrings_mark_kernel_simt_(engine, entry_points)
                                     : sz_substrings_walk_kernel_simt_(engine, emitting, entry_points);
    sz_size_t matches_budget = engine->matches_budget;
    sz_size_t longest = engine->max_source_match_bytes;
    sz_substrings_overlap_policy_t overlap_policy = engine->overlap_policy;
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_substrings_engine_t launched_engine = sz_substrings_engine_on_device_(engine);
    void *arguments[11];
    sz_status_t status;
    sz_substrings_round_bind_simt_(engine, workspace, haystacks->count, round);
    if (haystack_offsets) round->haystack_offsets = haystack_offsets;
    status = sz_substrings_arena_clear_simt_(engine, workspace, haystacks->count, fill, stream);

    // Round one: how many chunks each haystack owns, scanned into the range its chunks take.
    if (status == sz_success_k) {
        arguments[0] = &launched_engine, arguments[1] = &launched_haystacks, arguments[2] = &round->chunk_offsets;
        status = sz_substrings_launch_simt_(entry_points->chunk_counts,
                                            sz_substrings_grid_simt_(haystacks->count, multiprocessors), arguments, 0,
                                            launch, stream);
    }
    if (status == sz_success_k)
        status = sz_substrings_scan_simt_(round->chunk_offsets, boundaries, STRINGZILLA_NULL,
                                          entry_points->scan_bounded, entry_points->cluster_blocks, round, launch_scan,
                                          stream);

    // Round two: the sizing walk, launched against the chunk budget, not a discovered count.
    if (status == sz_success_k) {
        arguments[0] = &launched_engine, arguments[1] = &staged_rows, arguments[2] = &launched_haystacks;
        arguments[3] = &round->chunk_offsets, arguments[4] = &round->chunk_slots, arguments[5] = &round->slots_count;
        arguments[6] = &round->kept, arguments[7] = &round->spills, arguments[8] = &round->spilled;
        arguments[9] = &matches_budget, arguments[10] = &rewriting; // ? Only the uncased keeping walk reads it
        status = sz_substrings_launch_simt_(
            walk,
            sz_substrings_grid_for_simt_(walk, staged_bytes, round->slots_count, multiprocessors, resident_blocks),
            arguments, staged_bytes, launch, stream);
    }
    if (status == sz_success_k)
        status = sz_substrings_launch_scan_sized_simt_(round->chunk_slots, round->slots_count,
                                                       round->chunk_offsets + haystacks->count, round, matches_budget,
                                                       emitting, overflow, entry_points, launch_scan, stream);

    // Round three: the gather of the kept matches, the cover over them, and the per-haystack
    // boundaries both feed. Each retires at its first instruction when the walk outran the budget.
    if (status == sz_success_k && emitting) {
        arguments[0] = &launched_engine, arguments[1] = &launched_haystacks, arguments[2] = &round->chunk_offsets;
        arguments[3] = &round->exhausted, arguments[4] = &round->chunk_slots, arguments[5] = &round->slots_count;
        arguments[6] = &round->kept, arguments[7] = &round->spills, arguments[8] = &round->spilled;
        arguments[9] = &round->emitted;
        status = sz_substrings_launch_simt_(entry_points->gather,
                                            sz_substrings_grid_simt_(round->slots_count, multiprocessors), arguments, 0,
                                            launch, stream);
    }
    if (status == sz_success_k && covering) {
        sz_size_t *jumps = round->jumps, *doubled = round->doubled, reach;
        // The link marks only each haystack's first kept match,
        // and the doubling only what the chain reaches.
        status = fill(round->keep_offsets, (matches_budget + 1) * sizeof(sz_size_t), 0, stream);
        if (status == sz_success_k) {
            arguments[0] = &round->emitted, arguments[1] = &round->found, arguments[2] = &round->exhausted;
            arguments[3] = &longest, arguments[4] = &overlap_policy, arguments[5] = &jumps;
            arguments[6] = &round->keep_offsets;
            status = sz_substrings_launch_simt_(entry_points->link,
                                                sz_substrings_grid_simt_(matches_budget, multiprocessors), arguments, 0,
                                                launch, stream);
        }
        // A chain holds at most the budget's matches; each round multiplies how far a mark reaches.
        for (reach = 1; status == sz_success_k && reach < matches_budget; reach *= sz_substrings_round_hops_simt_k) {
            sz_size_t *const swapped = jumps;
            arguments[0] = &round->found, arguments[1] = &round->exhausted, arguments[2] = &jumps;
            arguments[3] = &doubled, arguments[4] = &round->keep_offsets;
            status = sz_substrings_launch_simt_(entry_points->jumps_double,
                                                sz_substrings_grid_simt_(matches_budget, multiprocessors), arguments, 0,
                                                launch, stream);
            jumps = doubled, doubled = swapped;
        }
        if (status == sz_success_k)
            status = sz_substrings_scan_simt_(round->keep_offsets, matches_budget + 1, round->found,
                                              entry_points->scan_bounded, entry_points->cluster_blocks, round,
                                              launch_scan, stream);
        if (status == sz_success_k) {
            arguments[0] = &round->emitted, arguments[1] = &round->found, arguments[2] = &round->exhausted;
            arguments[3] = &round->keep_offsets, arguments[4] = &round->reported;
            status = sz_substrings_launch_simt_(entry_points->compact,
                                                sz_substrings_grid_simt_(matches_budget, multiprocessors), arguments, 0,
                                                launch, stream);
        }
    }
    if (status == sz_success_k) {
        sz_size_t *keep_offsets = covering ? round->keep_offsets : (sz_size_t *)STRINGZILLA_NULL;
        arguments[0] = &round->chunk_offsets, arguments[1] = &round->chunk_slots, arguments[2] = &keep_offsets;
        arguments[3] = &round->exhausted, arguments[4] = &round->haystack_offsets, arguments[5] = &boundaries;
        status = sz_substrings_launch_simt_(entry_points->haystack_offsets,
                                            sz_substrings_grid_simt_(boundaries, multiprocessors), arguments, 0, launch,
                                            stream);
    }
    return status;
}

/** Whether every argument the device verbs read or write is one a kernel can address. */
STRINGZILLA_INLINE sz_bool_t sz_substrings_resident_simt_(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks,
                                                          sz_memory_accessible_simt_t memory_accessible,
                                                          sz_strings_accessible_simt_t strings_accessible) {
    return (sz_bool_t)(memory_accessible(engine->tables.device, engine->tables.bytes) && strings_accessible(haystacks));
}

/** Compiles @p needles into the host block of @p engine for the tier whose @p entry_points its
 *  rounds launch, sizing the chunks for the current device, and refusing a longest match no chunk
 *  holds four times over. */
STRINGZILLA_INLINE sz_status_t sz_substrings_engine_prepare_simt_(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_substrings_entry_points_simt_t const *entry_points, sz_allocator_t *allocator,
    sz_size_t multiprocessors, sz_size_t shared_ceiling, sz_resident_blocks_simt_t resident_blocks,
    sz_stream_t stream) {
    sz_allocator_t host;
    sz_size_t staged_bytes;
    sz_status_t status;
    if (!allocator) {
        if ((status = sz_allocator_init_heap(&host)) != sz_success_k) return status;
        allocator = &host;
    }
    if (!matches_budget) matches_budget = (sz_size_t)sz_substrings_gpu_matches_budget_default_k;
    if (!haystacks_budget) haystacks_budget = (sz_size_t)sz_substrings_gpu_haystacks_budget_default_k;
    status = sz_substrings_engine_compile_(needles, case_sensitivity, overlap_policy, hot_states, matches_budget,
                                           entry_points->capability, allocator, stream, engine);
    if (status != sz_success_k) return status;
    if (sz_substrings_chunk_bytes_simt_(engine, 0) > sz_substrings_gpu_chunk_bytes_max_k) {
        sz_substrings_engine_free_(engine, stream);
        return sz_overflow_risk_k;
    }
    staged_bytes = (sz_size_t)sz_substrings_walk_rows_simt_(engine, entry_points, shared_ceiling, resident_blocks) *
                   engine->classes_count * sizeof(sz_u32_t);
    // A chunk's width derives from the threads the walk keeps resident across the whole device.
    engine->chunk_budget = multiprocessors *
                           sz_substrings_resident_blocks_simt_(
                               sz_substrings_walk_kernel_simt_(engine, sz_false_k, entry_points), staged_bytes,
                               resident_blocks) *
                           sz_substrings_threads_per_block_simt_k * sz_substrings_chunks_per_thread_simt_k;
    engine->haystacks_budget = haystacks_budget;
    return sz_success_k;
}

/** Writes what a verb over no haystacks owes the caller: a zero @p overflow, and the one
 *  boundary of @p offsets when given. */
STRINGZILLA_INLINE sz_status_t sz_substrings_empty_simt_(sz_size_t *offsets, sz_size_t *overflow, sz_fill_simt_t fill,
                                                         sz_stream_t stream) {
    sz_status_t const status = offsets ? fill(offsets, sizeof(sz_size_t), 0, stream) : sz_success_k;
    return status == sz_success_k ? fill(overflow, sizeof(sz_size_t), 0, stream) : status;
}

/*  Each verb's arguments, checked before any launch, with the @p overflow_count tally rows its
 *  workspace holds. A round over no haystacks passes with only its outputs checked. */

/** Checks the arguments of a round marking the haystacks that contain a match. */
STRINGZILLA_INLINE sz_status_t sz_substrings_contains_check_simt_(sz_substrings_engine_t const *engine,
                                                                  sz_strings_view_t const *haystacks,
                                                                  sz_u1x8_t const *contained, void *workspace,
                                                                  sz_size_t workspace_bytes, sz_size_t overflow_count,
                                                                  sz_memory_accessible_simt_t memory_accessible,
                                                                  sz_strings_accessible_simt_t strings_accessible) {
    if (!haystacks->count) return sz_success_k;
    if (!sz_substrings_resident_simt_(engine, haystacks, memory_accessible, strings_accessible))
        return sz_device_memory_mismatch_k;
    if (!memory_accessible(contained, sz_size_divide_round_up(haystacks->count, 8))) return sz_device_memory_mismatch_k;
    return sz_substrings_workspace_check_simt_(engine, haystacks->count, workspace, workspace_bytes, overflow_count,
                                               memory_accessible);
}

/** Checks the arguments of a counting round, reporting the entries from one count to the next. */
STRINGZILLA_INLINE sz_status_t sz_substrings_counts_check_simt_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_size_t const *counts,
    sz_size_t counts_stride, sz_size_t const *overflow, void *workspace, sz_size_t workspace_bytes,
    sz_size_t overflow_count, sz_memory_accessible_simt_t memory_accessible,
    sz_strings_accessible_simt_t strings_accessible, sz_size_t *counts_stride_entries) {
    sz_status_t const strided = sz_substrings_stride_check_(counts_stride, sizeof(sz_size_t), counts_stride_entries);
    if (strided != sz_success_k) return strided;
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!memory_accessible(overflow, sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    if (!haystacks->count) return sz_success_k;
    sz_size_t const counts_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, *counts_stride_entries), 1);
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t)) return sz_unexpected_dimensions_k;
    if (!sz_substrings_resident_simt_(engine, haystacks, memory_accessible, strings_accessible))
        return sz_device_memory_mismatch_k;
    if (!memory_accessible(counts, counts_entries * sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    return sz_substrings_workspace_check_simt_(engine, haystacks->count, workspace, workspace_bytes, overflow_count,
                                               memory_accessible);
}

/** Checks the arguments of a round storing the matches. */
STRINGZILLA_INLINE sz_status_t sz_substrings_search_check_simt_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_match_t const *matches,
    sz_size_t matches_capacity, sz_size_t const *matches_offsets, sz_size_t const *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_size_t overflow_count, sz_memory_accessible_simt_t memory_accessible,
    sz_strings_accessible_simt_t strings_accessible) {
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!memory_accessible(overflow, sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    if (!memory_accessible(matches_offsets,
                           sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))))
        return sz_device_memory_mismatch_k;
    if (!haystacks->count) return sz_success_k;
    if (!sz_substrings_resident_simt_(engine, haystacks, memory_accessible, strings_accessible))
        return sz_device_memory_mismatch_k;
    if (matches_capacity && !memory_accessible(matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t))))
        return sz_device_memory_mismatch_k;
    return sz_substrings_workspace_check_simt_(engine, haystacks->count, workspace, workspace_bytes, overflow_count,
                                               memory_accessible);
}

/** Checks the arguments of a rewriting round. */
STRINGZILLA_INLINE sz_status_t sz_substrings_replace_check_simt_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_strings_view_t const *replacements,
    sz_cptr_t target, sz_size_t target_capacity, sz_size_t const *offsets, sz_size_t const *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_size_t overflow_count, sz_memory_accessible_simt_t memory_accessible,
    sz_strings_accessible_simt_t strings_accessible) {
    // A substitution over matches that share bytes is no function, so there is no cover to apply.
    if (engine->overlap_policy == sz_substrings_overlapping_k) return sz_status_unknown_k;
    if (replacements->count != engine->needles_count) return sz_unexpected_dimensions_k;
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!memory_accessible(overflow, sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    if (!memory_accessible(offsets,
                           sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))))
        return sz_device_memory_mismatch_k;
    if (!haystacks->count) return sz_success_k;
    if (!sz_substrings_resident_simt_(engine, haystacks, memory_accessible, strings_accessible))
        return sz_device_memory_mismatch_k;
    if (!strings_accessible(replacements)) return sz_device_memory_mismatch_k;
    if (target_capacity && !memory_accessible(target, target_capacity)) return sz_device_memory_mismatch_k;
    return sz_substrings_workspace_check_simt_(engine, haystacks->count, workspace, workspace_bytes, overflow_count,
                                               memory_accessible);
}

/** Checks the arguments of a scoring round, reporting the entries from one score to the next. */
STRINGZILLA_INLINE sz_status_t sz_substrings_bm25_check_simt_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t const *scores,
    sz_size_t scores_stride, void *workspace, sz_size_t workspace_bytes, sz_size_t overflow_count,
    sz_memory_accessible_simt_t memory_accessible, sz_strings_accessible_simt_t strings_accessible,
    sz_size_t *scores_stride_entries) {
    sz_size_t const needles_count = engine->needles_count;
    sz_status_t const status = sz_substrings_bm25_check(parameters, needle_weights);
    if (status != sz_success_k) return status;
    sz_status_t const strided = sz_substrings_stride_check_(scores_stride, sizeof(sz_f32_t), scores_stride_entries);
    if (strided != sz_success_k) return strided;
    if (!haystacks->count) return sz_success_k;
    sz_size_t const scores_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, *scores_stride_entries), 1);
    if (scores_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_f32_t)) return sz_unexpected_dimensions_k;
    if (!sz_substrings_resident_simt_(engine, haystacks, memory_accessible, strings_accessible))
        return sz_device_memory_mismatch_k;
    if (!memory_accessible(scores, scores_entries * sizeof(sz_f32_t))) return sz_device_memory_mismatch_k;
    if (needles_count && !memory_accessible(needle_weights, needles_count * sizeof(sz_f32_t)))
        return sz_device_memory_mismatch_k;
    if (document_lengths &&
        !memory_accessible(document_lengths, sz_size_saturating_mul(haystacks->count, sizeof(sz_f32_t))))
        return sz_device_memory_mismatch_k;
    return sz_substrings_workspace_check_simt_(engine, haystacks->count, workspace, workspace_bytes, overflow_count,
                                               memory_accessible);
}

/**
 *  @brief Counts every needle of every haystack into the workspace's pairs table, walking the
 *      chunks a counting round walks, then adds each pair's term into its haystack's sum.
 *  @param[out] sums Each haystack's sum, in the round's chunk slots, which scoring leaves unused.
 *  @param[out] overflowed Each haystack's flag, set where the table missed one of its pairs, in the
 *      round's match boundaries, which scoring leaves unused as well.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_launch_bm25_pairs_simt_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, void *workspace, unsigned long long **sums,
    sz_size_t **overflowed, sz_substrings_entry_points_simt_t const *entry_points, sz_size_t multiprocessors,
    sz_size_t shared_ceiling, sz_resident_blocks_simt_t resident_blocks, sz_fill_simt_t fill, sz_launch_simt_t launch,
    sz_launch_simt_t launch_scan, sz_stream_t stream) {
    sz_substrings_arena_simt_t const arena = sz_substrings_arena_simt_(engine, haystacks->count, 0);
    void const *const walk = sz_substrings_pairs_kernel_simt_(engine, entry_points);
    sz_u32_t staged_rows = sz_substrings_staged_rows_simt_(engine, walk, 0, sz_substrings_stage_whole_simt_k,
                                                           shared_ceiling, resident_blocks);
    sz_size_t const staged_bytes = (sz_size_t)staged_rows * engine->classes_count * sizeof(sz_u32_t);
    sz_size_t boundaries = haystacks->count + 1;
    sz_substrings_engine_t launched_engine = sz_substrings_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_substrings_bm25_t launched_parameters = *parameters;
    sz_substrings_round_simt_t round;
    sz_substrings_pairs_simt_t pairs;
    void *arguments[6];
    sz_status_t status;
    sz_substrings_round_bind_simt_(engine, workspace, haystacks->count, &round);
    pairs.keys = (sz_u64_t *)sz_advance_bytes_(workspace, arena.pairs);
    pairs.counts = (sz_u32_t *)(pairs.keys + arena.pairs_capacity);
    pairs.capacity = arena.pairs_capacity, pairs.needles_count = engine->needles_count;
    pairs.overflowed = round.haystack_offsets;
    *sums = (unsigned long long *)round.chunk_slots, *overflowed = round.haystack_offsets;
    // Zeroes the flags and the sums with the rest of the round's head.
    status = sz_substrings_arena_clear_simt_(engine, workspace, haystacks->count, fill, stream);
    if (status == sz_success_k) {
        arguments[0] = &launched_engine, arguments[1] = &launched_haystacks, arguments[2] = &round.chunk_offsets;
        status = sz_substrings_launch_simt_(entry_points->chunk_counts,
                                            sz_substrings_grid_simt_(haystacks->count, multiprocessors), arguments, 0,
                                            launch, stream);
    }
    if (status == sz_success_k)
        status = sz_substrings_scan_simt_(round.chunk_offsets, boundaries, STRINGZILLA_NULL, entry_points->scan_bounded,
                                          entry_points->cluster_blocks, &round, launch_scan, stream);
    if (status == sz_success_k) {
        arguments[0] = &launched_engine, arguments[1] = &staged_rows, arguments[2] = &launched_haystacks;
        arguments[3] = &round.chunk_offsets, arguments[4] = &pairs;
        status = sz_substrings_launch_simt_(
            walk, sz_substrings_grid_for_simt_(walk, staged_bytes, round.slots_count, multiprocessors, resident_blocks),
            arguments, staged_bytes, launch, stream);
    }
    if (status == sz_success_k) {
        arguments[0] = &pairs, arguments[1] = &launched_haystacks, arguments[2] = &document_lengths;
        arguments[3] = &launched_parameters, arguments[4] = &needle_weights, arguments[5] = sums;
        status = sz_substrings_launch_simt_(entry_points->bm25_pairs,
                                            sz_substrings_grid_simt_(pairs.capacity, multiprocessors), arguments, 0,
                                            launch, stream);
    }
    return status;
}

/** What a scoring round's own launch stages and how many of its blocks fit, resolved per round. */
typedef struct sz_substrings_bm25_plan_simt_t {

    /** Whether a block's own table holds the vocabulary, or hashes it and spills. */
    sz_substrings_tally_layout_simt_t layout;

    /** Words of the acceptance bitmap a block stages, all of them or none. */
    sz_u32_t staged_accepts_words;

    /** Hot rows a block stages. */
    sz_u32_t staged_rows;

    /** Dynamic shared memory a block takes: its table, the bitmap and the rows. */
    sz_size_t shared_bytes;

    /** Blocks the device keeps resident with that memory. */
    sz_size_t resident;
} sz_substrings_bm25_plan_simt_t;

/** Plans the launch of @p kernel , a tier's scoring kernel, on the current device. */
STRINGZILLA_INLINE sz_substrings_bm25_plan_simt_t sz_substrings_bm25_plan_simt_(
    sz_substrings_engine_t const *engine, void const *kernel, sz_size_t multiprocessors, sz_size_t shared_ceiling,
    sz_resident_blocks_simt_t resident_blocks) {
    sz_substrings_bm25_plan_simt_t plan;
    sz_size_t const table_slots = sz_substrings_tally_slots_for_simt_(engine->needles_count);
    plan.layout = engine->needles_count <= sz_substrings_tally_slots_simt_k ? sz_substrings_tally_direct_simt_k
                                                                            : sz_substrings_tally_hashed_simt_k;
    sz_size_t const table_bytes = (plan.layout == sz_substrings_tally_hashed_simt_k ? 2 : 1) * table_slots *
                                  sizeof(sz_u32_t);
    sz_size_t const accepts_bytes = sz_substrings_accepts_words_simt_(engine) * sizeof(sz_u32_t);
    sz_size_t reserved_bytes = table_bytes;
    plan.staged_accepts_words = 0;
    // Every step reads the acceptance bitmap, so it is staged unless that costs a block.
    if (table_bytes + accepts_bytes <= shared_ceiling &&
        sz_substrings_resident_blocks_simt_(kernel, table_bytes + accepts_bytes, resident_blocks) >=
            sz_substrings_resident_blocks_simt_(kernel, table_bytes, resident_blocks))
        plan.staged_accepts_words = (sz_u32_t)(accepts_bytes / sizeof(sz_u32_t)), reserved_bytes += accepts_bytes;
    plan.staged_rows = sz_substrings_staged_rows_simt_(
        engine, kernel, reserved_bytes, sz_substrings_stage_prefix_simt_k, shared_ceiling, resident_blocks);
    plan.shared_bytes = reserved_bytes + (sz_size_t)plan.staged_rows * engine->classes_count * sizeof(sz_u32_t);
    plan.resident = multiprocessors * sz_substrings_resident_blocks_simt_(kernel, plan.shared_bytes, resident_blocks);
    return plan;
}

/** Launches @p kernel as @p plan sizes it over @p blocks blocks through @p launch , to score each
 *  haystack from its sum in @p sums , walking the ones @p overflowed flags. */
STRINGZILLA_INLINE sz_status_t sz_substrings_launch_bm25_simt_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores,
    sz_size_t scores_stride_entries, sz_u32_t *overflow_rows, unsigned long long *sums, sz_size_t *overflowed,
    void const *kernel, sz_size_t blocks, sz_substrings_bm25_plan_simt_t plan, sz_launch_simt_t launch,
    sz_stream_t stream) {
    sz_substrings_engine_t engine_copy = sz_substrings_engine_on_device_(engine);
    sz_strings_view_t haystacks_copy = *haystacks;
    sz_substrings_bm25_t parameters_copy = *parameters;
    void *arguments[12];
    arguments[0] = &engine_copy, arguments[1] = &haystacks_copy, arguments[2] = &document_lengths;
    arguments[3] = &parameters_copy, arguments[4] = &needle_weights, arguments[5] = &overflow_rows;
    arguments[6] = &scores, arguments[7] = &scores_stride_entries, arguments[8] = &plan.staged_accepts_words;
    arguments[9] = &plan.staged_rows, arguments[10] = &sums, arguments[11] = &overflowed;
    return sz_substrings_launch_simt_(kernel, (unsigned)blocks, arguments, plan.shared_bytes, launch, stream);
}

#pragma endregion Launches

#ifdef __cplusplus
}
#endif
#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_SUBSTRINGS_KERNELS_CUH_
