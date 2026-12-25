/**
 *  @file include/stringzilla/subdocuments/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief CUDA host side of path queries: the warp walk, the round block the walks run out of, the
 *      launches, and the @c _cuda exports, over the kernels of <tt>subdocuments/simt.cuh</tt>.
 *
 *  Every verb only enqueues, out of the caller's workspace, which the host splits by the plan the
 *  workspace holds, never by anything the documents hold. A routing launch settles which documents
 *  of the batch are large; the first launch counts, listing the documents needing more frames than
 *  its stacks hold, and a second launch walks the listed ones on as many stacks as fit. The large
 *  documents the counting walks list then walk over chunks in one pipeline past both launches'
 *  stacks, every launch spanning the most the workspace holds and reading from the header how much
 *  the call has. A find stages each walker's matches while counting, so its first storing launch
 *  moves them, scans the counts, and reruns only the walks it must. The last launch writes the
 *  first malformed document and the overflow into the caller's words.
 *
 *  @sa include/stringzilla/subdocuments/simt.cuh
 *  @sa include/stringzilla/subdocuments/rocm.cuh
 *  @sa include/stringzilla/subdocuments/metal.h, whose calls this mirrors launch for dispatch
 */
#ifndef STRINGZILLA_SUBDOCUMENTS_CUDA_CUH_
#define STRINGZILLA_SUBDOCUMENTS_CUDA_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_CUDA_

#include "stringzilla/cuda.cuh"                 // `sz_memory_accessible_cuda_`
#include "stringzilla/subdocuments/kernels.cuh" // `sz_subdocuments_walk_documents_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Scans

/** @ref sz_subdocuments_block_scan_simt_ over CUDA's warps: a sum scans through
 *  @ref sz_block_scan_cuda_ , and composing carries keeps to the shared scan. */
STRINGZILLA_DEVICE sz_u64_t sz_subdocuments_block_scan_cuda_(sz_u64_t value, sz_u64_t *shared, sz_u32_t compose,
                                                             sz_u64_t *total, unsigned threads) {
    sz_size_t sum, exclusive;
    if (compose) return sz_subdocuments_block_scan_simt_(value, shared, compose, total, threads, sz_shuffle_up_cuda_);
    exclusive = sz_block_scan_cuda_((sz_size_t)value, (sz_size_t *)shared, &sum, threads);
    *total = (sz_u64_t)sum;
    return (sz_u64_t)exclusive;
}

/** @ref sz_subdocuments_block_scan_cuda_ over one tile's own chunks, whose sums scan through
 *  @ref sz_block_scan_bounded_cuda_ , as no tile of at most @c sz_subdocuments_large_chunks_simt_k
 *  chunks of 256 bytes sums past 32 bits within a step. */
STRINGZILLA_DEVICE sz_u64_t sz_subdocuments_block_scan_bounded_cuda_(sz_u64_t value, sz_u64_t *shared, sz_u32_t compose,
                                                                     sz_u64_t *total, unsigned threads) {
    sz_size_t sum, exclusive;
    if (compose) return sz_subdocuments_block_scan_simt_(value, shared, compose, total, threads, sz_shuffle_up_cuda_);
    exclusive = sz_block_scan_bounded_cuda_((sz_size_t)value, (sz_size_t *)shared, &sum, threads);
    *total = (sz_u64_t)sum;
    return (sz_u64_t)exclusive;
}

#pragma endregion Scans

#pragma region Warp Walks

/** @ref sz_subdocuments_walk_documents_simt_ with a warp walking each JSON document. */
STRINGZILLA_DEVICE void sz_subdocuments_warp_walk_cuda_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                                        sz_subdocuments_round_simt_t round) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_simt_group_t const group = {32,
                                   (unsigned)(thread & 31),
                                   sz_lanes_any_cuda_,
                                   sz_lanes_ballot_cuda_,
                                   sz_lanes_first_cuda_,
                                   sz_lanes_below_cuda_,
                                   sz_shuffle_index_cuda_,
                                   sz_shuffle_up_cuda_,
                                   sz_u32_lanes_prefix_sum_cuda_,
                                   sz_i32_lanes_prefix_min_cuda_,
                                   sz_u64_lanes_sum_cuda_,
                                   sz_group_sync_cuda_};
    sz_subdocuments_walk_documents_simt_(&engine, &documents, &round, thread / 32, thread & 31, 32, &group);
}

/** Blocks of the dense warp walk each multiprocessor keeps resident: once every walker has a
 *  document, more warps hiding the walk's latency outweigh the registers they give up. */
enum { sz_subdocuments_walk_blocks_cuda_k = 4 };

#pragma endregion Warp Walks

#pragma region Host Plumbing

/** The kernels a tier's rounds launch, and the capability its engines record. */
typedef struct sz_subdocuments_entry_points_cuda_t {

    /** Scans the counts in place, as @ref sz_subdocuments_scan_cuda_kernel_ does. */
    void const *scan;

    /** Drops refused documents' chunks and publishes the deepest nesting, as
     *  @ref sz_subdocuments_large_drop_simt_ does. */
    void const *large_drop;

    /** Walks each XML document with a thread, as @ref sz_subdocuments_walk_documents_simt_ does. */
    void const *walk;

    /** Walks each JSON document with a warp, as @ref sz_subdocuments_warp_walk_cuda_ does, sparsely
     *  and then densely, for launches of every walker the device holds. */
    void const *warp_walk;
    void const *warp_walk_dense;

    /** Marks the documents a counting walk found a match in, as @ref sz_subdocuments_contains_simt_
     *  does. */
    void const *contains;

    /** Writes the call's verdicts into the caller's words, as @ref sz_subdocuments_publish_simt_
     *  does. */
    void const *publish;

    /** Settles the round's @c large_bytes, then the passes over the large documents' chunks in
     *  launch order, each as its @c _simt_ body in <tt>subdocuments/kernels.cuh</tt> runs it. */
    void const *route;
    void const *large_lengths;
    void const *large_summary;
    void const *large_count;
    void const *large_check;
    void const *large_tokens;
    void const *large_minima;
    void const *large_parents;
    void const *large_closes;
    void const *large_sums;
    void const *large_offsets;
    void const *large_selectors;
    void const *large_jump;
    void const *large_advance;
    void const *large_walk;
    void const *large_finish;

    /** The three launches of a scan over the large documents' chunks, as
     *  @ref sz_subdocuments_large_reduce_simt_ and the two after it run them. */
    void const *large_reduce;
    void const *large_carry;
    void const *large_apply;

    /** Blocks each cluster of the counts scan spans, one where it launches without clusters. */
    sz_size_t cluster_blocks;

    /** The capability the tier's engines record. */
    sz_capability_t capability;
} sz_subdocuments_entry_points_cuda_t;

/** Threads the current device keeps resident, which every call's walkers and grids scale with. */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_resident_threads_cuda_(void) {
    return sz_max_of_two(sz_device_multiprocessors_cuda_(), (sz_size_t)1) *
           sz_max_of_two(sz_device_threads_per_multiprocessor_cuda_(),
                         (sz_size_t)sz_subdocuments_threads_per_block_simt_k);
}

/** Walkers the current device keeps resident: a warp each in JSON, a thread each in XML. */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_walkers_cuda_(sz_subdocuments_engine_t const *engine) {
    return sz_subdocuments_resident_threads_cuda_() / (engine->format == sz_subdocuments_json_k ? 32 : 1);
}

/** Blocks of a grid-strided launch over @p items, at most the device's resident ones. */
STRINGZILLA_INLINE unsigned sz_subdocuments_grid_cuda_(sz_size_t items) {
    sz_size_t const resident = sz_subdocuments_resident_threads_cuda_() / sz_subdocuments_threads_per_block_simt_k;
    return (unsigned)sz_min_of_two(
        sz_max_of_two(sz_size_divide_round_up(items, sz_subdocuments_threads_per_block_simt_k), (sz_size_t)1),
        resident);
}

/** Points @p round into @p workspace as @p plan lays it out: the header, the counts, the list of
 *  deep documents, the list of large ones and where each one's matches are staged among @p count,
 *  then the key buffers of the threads, a word per tile of the matches scan, their staged matches,
 *  and their stacks. */
STRINGZILLA_INLINE void sz_subdocuments_round_cuda_(void *workspace, sz_size_t count,
                                                    sz_subdocuments_plan_simt_t const *plan,
                                                    sz_subdocuments_round_simt_t *round) {
    sz_ptr_t const block = (sz_ptr_t)workspace;
    sz_size_t const counted = sizeof(sz_subdocuments_header_simt_t), deep = counted + (count + 1) * sizeof(sz_size_t);
    sz_size_t const large = deep + count * sizeof(sz_u64_t);
    round->header = (sz_subdocuments_header_simt_t *)block;
    round->counted = round->counts ? (sz_size_t *)STRINGZILLA_NULL : (sz_size_t *)sz_advance_bytes_(block, counted);
    round->deep = (sz_u64_t *)sz_advance_bytes_(block, deep),
    round->large = (sz_u64_t *)sz_advance_bytes_(block, large);
    round->staged = (sz_u64_t *)sz_advance_bytes_(block, large + 2 * count * sizeof(sz_u64_t));
    round->keys = (sz_u64_t *)sz_advance_bytes_(block, large + 3 * count * sizeof(sz_u64_t));
    round->states = (sz_u64_t *)sz_advance_bytes_(block, plan->staging) - sz_chain_tiles_max_k;
    round->staging = (sz_match_t *)sz_advance_bytes_(block, plan->staging),
    round->stacks = (sz_u64_t *)sz_advance_bytes_(block, plan->stacks);
    round->stacks_bytes = plan->stacks_bytes, round->large_chunks = plan->chunks;
}

/** Launches one walk over @p round 's items, a warp each for JSON and a thread each for XML; the
 *  dense warp walk once there are as many walkers as the device holds warps. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_launch_cuda_(sz_subdocuments_engine_t const *engine,
                                                            sz_strings_view_t const *documents,
                                                            sz_subdocuments_round_simt_t const *round,
                                                            sz_subdocuments_entry_points_cuda_t const *entry_points,
                                                            sz_stream_t stream) {
    sz_subdocuments_engine_t launched_engine = sz_subdocuments_engine_on_device_(engine);
    sz_strings_view_t launched_documents = *documents;
    sz_subdocuments_round_simt_t launched_round = *round;
    sz_bool_t const warps = (sz_bool_t)(engine->format == sz_subdocuments_json_k);
    void *arguments[3];
    dim3 grid, block;
    arguments[0] = &launched_engine, arguments[1] = &launched_documents, arguments[2] = &launched_round;
    grid.x = (unsigned)sz_size_divide_round_up(round->threads * (warps ? 32 : 1),
                                               sz_subdocuments_threads_per_block_simt_k);
    grid.y = 1, grid.z = 1;
    block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
    sz_bool_t const dense = (sz_bool_t)(round->threads * 32 >= sz_subdocuments_resident_threads_cuda_());
    return sz_launch_cuda_(!warps  ? entry_points->walk
                           : dense ? entry_points->warp_walk_dense
                                   : entry_points->warp_walk,
                           grid, block, arguments, 0, stream);
}

/** Routes @p documents: settles the header's @c large_bytes, which every walk then reads. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_route_cuda_(sz_strings_view_t const *documents,
                                                           sz_subdocuments_round_simt_t const *round,
                                                           sz_subdocuments_entry_points_cuda_t const *entry_points,
                                                           sz_stream_t stream) {
    sz_strings_view_t launched_documents = *documents;
    sz_subdocuments_round_simt_t launched_round = *round;
    void *arguments[2];
    dim3 grid, block;
    arguments[0] = &launched_documents, arguments[1] = &launched_round;
    grid.x = sz_subdocuments_grid_cuda_(documents->count), grid.y = 1, grid.z = 1;
    block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return sz_launch_cuda_(entry_points->route, grid, block, arguments, 0, stream);
}

/** Launches cooperative @p kernel over @p blocks blocks with @p arguments. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_launch_cuda_(void const *kernel, sz_size_t blocks,
                                                                  void **arguments, sz_stream_t stream) {
    dim3 grid, block;
    grid.x = (unsigned)blocks, grid.y = 1, grid.z = 1;
    block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return sz_launch_cuda_(kernel, grid, block, arguments, 0, stream);
}

/** Scans the @p count values at @p values in place, exclusively, in three launches: summing them,
 *  or composing the chunks' effects on the carries when @p compose is set. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_scan_cuda_(sz_subdocuments_large_simt_t *large, sz_u64_t *values,
                                                                sz_size_t count, sz_u32_t compose,
                                                                sz_subdocuments_entry_points_cuda_t const *entry_points,
                                                                sz_stream_t stream) {
    void *arguments[1];
    sz_status_t status;
    large->scanned = values, large->scanned_count = count, large->compose = compose;
    large->scan_tiles = sz_min_of_two(sz_size_divide_round_up(count, sz_subdocuments_threads_per_block_simt_k),
                                      (sz_size_t)sz_subdocuments_scan_tiles_simt_k);
    arguments[0] = large;
    status = sz_subdocuments_large_launch_cuda_(entry_points->large_reduce, large->scan_tiles, arguments, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_carry, 1, arguments, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_apply, large->scan_tiles, arguments, stream);
    return status;
}

/** Launches the walk of @p large over @p round 's documents, counting or storing as @p large is. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_walk_cuda_(sz_subdocuments_engine_t const *engine,
                                                                sz_strings_view_t const *documents,
                                                                sz_subdocuments_round_simt_t const *round,
                                                                sz_subdocuments_large_simt_t const *large,
                                                                sz_subdocuments_entry_points_cuda_t const *entry_points,
                                                                sz_stream_t stream) {
    sz_subdocuments_engine_t launched_engine = sz_subdocuments_engine_on_device_(engine);
    sz_strings_view_t launched_documents = *documents;
    sz_subdocuments_round_simt_t launched_round = *round;
    sz_subdocuments_large_simt_t launched_large = *large;
    void *arguments[4];
    arguments[0] = &launched_engine, arguments[1] = &launched_documents, arguments[2] = &launched_round;
    arguments[3] = &launched_large;
    return sz_subdocuments_large_launch_cuda_(
        entry_points->large_walk, large->threads / sz_subdocuments_threads_per_block_simt_k, arguments, stream);
}

/** Walks every document the header lists for chunks, below its first malformed one, as one
 *  pipeline over the arrays @p plan lays out from its @c region on: counts their matches into
 *  their counts, refusing each where the serial walk would, and leaves @p large for a storing walk
 *  to rerun. Every launch spans the most the workspace holds, and each reads from the header and
 *  the scans how much the call has. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_cuda_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents,
    sz_subdocuments_round_simt_t const *round, sz_subdocuments_plan_simt_t const *plan, sz_size_t count,
    sz_subdocuments_large_simt_t *large, sz_subdocuments_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_size_t const blocks = plan->large_threads / sz_subdocuments_threads_per_block_simt_k;
    sz_size_t const iterations = sz_subdocuments_longest_path_(engine), chunks = plan->chunks;
    sz_size_t const containers = chunks * sz_subdocuments_chunk_bytes_simt_k / 2;
    sz_subdocuments_engine_t launched_engine = sz_subdocuments_engine_on_device_(engine);
    sz_strings_view_t launched_documents = *documents;
    sz_subdocuments_round_simt_t launched_round = *round;
    void *with_documents[2], *with_round[2], *with_engine[2], *with_text[3], *alone[1];
    sz_size_t level, iteration, jump, rounds = 0;
    sz_status_t status;
    sz_subdocuments_large_layout_simt_(engine, (sz_ptr_t)round->header + plan->region, count, chunks,
                                       plan->large_threads, round->key_bytes,
                                       chunks * sz_subdocuments_chunk_bytes_simt_k, containers, large);
    large->header = round->header, large->list = round->large, large->storing = 0, large->carried_buffer = 0;
    with_documents[0] = &launched_documents, with_documents[1] = large;
    with_round[0] = &launched_round, with_round[1] = large;
    with_engine[0] = &launched_engine, with_engine[1] = large;
    with_text[0] = &launched_engine, with_text[1] = &launched_documents, with_text[2] = large;
    alone[0] = large;

    // Each document's first chunk and the chunks' carries, then their tokens, containers and
    // depths, numbered by scans past the documents their depths or quotes refuse.
    status = sz_subdocuments_large_launch_cuda_(entry_points->large_lengths, blocks, alone, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_cuda_(large, large->firsts, count + 1, 0, entry_points, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_summary, blocks, with_documents, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_cuda_(large, large->transfers, chunks + 1, 1, entry_points, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_count, blocks, with_documents, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_cuda_(large, large->depths, chunks + 1, 0, entry_points, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_check, blocks, with_round, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_drop, blocks, with_round, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_cuda_(large, large->tokens, chunks + 1, 0, entry_points, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_cuda_(large, large->opens, chunks + 1, 0, entry_points, stream);

    // Tokens and containers, the parents the pyramid of minima finds, closes,
    // element counts and positions.
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_tokens, blocks, with_documents, stream);
    for (level = 1; status == sz_success_k && level != large->levels; ++level)
        large->round = level,
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_minima, blocks, alone, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_parents, blocks, alone, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_closes, blocks, alone, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_sums, blocks, alone, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_cuda_(large, large->sums, chunks + 1, 0, entry_points, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_offsets, blocks, alone, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_selectors, blocks, with_text, stream);

    // Live sets advance once per step of the longest path, each time after gathering what
    // ancestors carry, in as many rounds as the deepest container the workspace holds needs; the
    // launches read how deep the call nests and skip the rounds past it.
    while ((sz_size_t)1 << rounds < containers) ++rounds;
    for (iteration = 0; status == sz_success_k && iteration <= iterations; ++iteration) {
        for (jump = 0; large->descendants && status == sz_success_k && jump <= rounds; ++jump)
            large->round = jump,
            status = sz_subdocuments_large_launch_cuda_(entry_points->large_jump, blocks, with_engine, stream);
        if (status == sz_success_k && iteration != iterations)
            status = sz_subdocuments_large_launch_cuda_(entry_points->large_advance, blocks, with_engine, stream);
    }

    // Counting checks every token and scans the matches, from which storing walks again.
    if (status == sz_success_k)
        status = sz_subdocuments_large_walk_cuda_(engine, documents, round, large, entry_points, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_cuda_(large, large->matches, chunks + 1, 0, entry_points, stream);
    if (status == sz_success_k)
        status = sz_subdocuments_large_launch_cuda_(entry_points->large_finish, blocks, with_round, stream);
    return status;
}

/** Writes the header's verdicts into the caller's @p malformed_index and @p overflow words. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_publish_cuda_(sz_subdocuments_round_simt_t const *round, sz_size_t count,
                                                             sz_size_t *malformed_index, sz_size_t *overflow,
                                                             sz_subdocuments_entry_points_cuda_t const *entry_points,
                                                             sz_stream_t stream) {
    sz_subdocuments_header_simt_t *header = round->header;
    sz_size_t documents_count = count;
    void *arguments[4];
    dim3 grid, block;
    arguments[0] = &header, arguments[1] = &documents_count, arguments[2] = &malformed_index;
    arguments[3] = &overflow;
    grid.x = 1, grid.y = 1, grid.z = 1;
    block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return sz_launch_cuda_(entry_points->publish, grid, block, arguments, 0, stream);
}

/**
 *  @brief Marks every document holding a match into @p contained, counts every document into
 *      @p counts, or, with both null, finds every match into @p matches and @p matches_offsets,
 *      out of @p workspace, enqueueing everything and reading nothing back.
 *
 *  The second launch, the cooperative walk and the storing walks run whatever the first finds,
 *  each reading from the header what it has to do, and the last launch writes the first malformed
 *  document and the overflow into the caller's words.
 */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_walks_cuda_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_u1x8_t *contained, sz_size_t *counts,
    sz_size_t counts_stride, sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
    sz_size_t *malformed_index, sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
    sz_subdocuments_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_size_t const count = documents->count, resident = sz_subdocuments_resident_threads_cuda_();
    sz_subdocuments_plan_simt_t plan;
    sz_subdocuments_round_simt_t round;
    sz_subdocuments_large_simt_t large;
    sz_status_t status = sz_subdocuments_plan_fit_simt_(engine, count, workspace_bytes,
                                                        sz_subdocuments_walkers_cuda_(engine), resident, &plan);
    if (status != sz_success_k) return status;

    round.counts = counts, round.counts_stride = counts_stride, round.matches_offsets = matches_offsets;
    round.matches = matches, round.matches_capacity = matches_capacity;
    round.key_bytes = sz_subdocuments_key_bytes_(engine), round.items = count, round.threads = plan.threads;
    round.frames = sz_subdocuments_frames_simt_k, round.frame_words = sz_subdocuments_frame_words_simt_(engine);
    round.listed = 0, round.storing = 0;
    // Filters, XML and a workspace holding no chunks keep every document on one walker.
    round.large_bytes = plan.chunks ? (sz_size_t)sz_subdocuments_large_bytes_simt_k : STRINGZILLA_SIZE_MAX;
    round.large_shares = sz_max_of_two(sz_subdocuments_walkers_cuda_(engine) / sz_subdocuments_large_walkers_simt_k,
                                       (sz_size_t)1);
    // A find stages each warp's matches while counting, so storing moves them, not walking again.
    round.staging_capacity = !contained && !counts ? plan.staging_capacity : 0;
    sz_subdocuments_round_cuda_(workspace, count, &plan, &round);

    // The first malformed document and the routing bytes start at all ones, every count at zero.
    status = sz_fill_cuda_(round.header, sizeof(sz_subdocuments_header_simt_t), 0, stream);
    if (status == sz_success_k) status = sz_fill_cuda_(round.header, 2 * sizeof(sz_u64_t), 0xFF, stream);
    if (status == sz_success_k && round.large_bytes != STRINGZILLA_SIZE_MAX)
        status = sz_subdocuments_route_cuda_(documents, &round, entry_points, stream);
    if (status == sz_success_k) status = sz_subdocuments_launch_cuda_(engine, documents, &round, entry_points, stream);

    // The listed documents walk again side by side, on stacks as deep as the deepest needs.
    round.listed = 1;
    if (status == sz_success_k) status = sz_subdocuments_launch_cuda_(engine, documents, &round, entry_points, stream);
    // The large documents walk over chunks together, past none already known malformed, after the
    // stacks of both launches, so storing reruns those while keeping their arrays.
    if (status == sz_success_k && plan.chunks)
        status = sz_subdocuments_large_cuda_(engine, documents, &round, &plan, count, &large, entry_points, stream);

    if (status == sz_success_k && contained) {
        sz_size_t documents_count = count;
        void *arguments[3];
        dim3 grid, block;
        arguments[0] = &round.counted, arguments[1] = &contained, arguments[2] = &documents_count;
        grid.x = sz_subdocuments_grid_cuda_(count), grid.y = 1, grid.z = 1;
        block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
        status = sz_launch_cuda_(entry_points->contains, grid, block, arguments, 0, stream);
    }
    // Counts scan into each document's first match, the total after them, and every walk stores.
    if (status == sz_success_k && !contained && !counts) {
        sz_size_t const tiles = sz_min_of_two(
            sz_size_divide_round_up(count + 1, sz_subdocuments_threads_per_block_simt_k),
            (sz_size_t)sz_chain_tiles_max_k);
        sz_size_t values_count = count + 1, elements_per_tile = sz_size_divide_round_up(count + 1, tiles);
        sz_size_t *values = round.counted, *chain = (sz_size_t *)&round.header->chain;
        void *arguments[5];
        dim3 grid, block;
        arguments[0] = &values, arguments[1] = &values_count, arguments[2] = &elements_per_tile, arguments[3] = &chain;
        arguments[4] = &round.states;
        grid.x = (unsigned)(sz_size_divide_round_up(tiles, entry_points->cluster_blocks) *
                            entry_points->cluster_blocks);
        grid.y = 1, grid.z = 1;
        block.x = sz_subdocuments_threads_per_block_simt_k, block.y = 1, block.z = 1;
        status = sz_fill_cuda_(round.counted + count, sizeof(sz_size_t), 0, stream);
        if (status == sz_success_k) status = sz_fill_cuda_(round.states, tiles * sizeof(sz_u64_t), 0, stream);
        if (status == sz_success_k)
            status = sz_launch_clustered_cuda_(entry_points->scan, grid, block, arguments, 0,
                                               entry_points->cluster_blocks, stream);
        round.storing = 1, round.listed = 0;
        if (status == sz_success_k)
            status = sz_subdocuments_launch_cuda_(engine, documents, &round, entry_points, stream);
        round.listed = 1;
        if (status == sz_success_k)
            status = sz_subdocuments_launch_cuda_(engine, documents, &round, entry_points, stream);
        if (status == sz_success_k && plan.chunks)
            large.storing = 1,
            status = sz_subdocuments_large_walk_cuda_(engine, documents, &round, &large, entry_points, stream);
    }
    if (status == sz_success_k)
        status = sz_subdocuments_publish_cuda_(&round, count, malformed_index, overflow, entry_points, stream);
    return status;
}

#pragma endregion Host Plumbing

#pragma region Construction

/** Compiles @p paths on the device the caller made current, as
 *  @ref sz_subdocuments_engine_init_cuda does. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_engine_init_scoped_cuda_(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index,
    sz_subdocuments_entry_points_cuda_t const *entry_points, sz_allocator_t *allocator, sz_stream_t stream) {
    sz_subdocuments_engine_t built;
    sz_allocator_t host;
    sz_status_t status;
    memset(&built, 0, sizeof(built));
    if (!sz_device_multiprocessors_cuda_()) return sz_missing_gpu_k;
    if (allocator) host = *allocator;
    else if ((status = sz_allocator_init_heap(&host)) != sz_success_k) return status;
    status = sz_subdocuments_engine_compile_(&built, paths, format, options, malformed_index, entry_points->capability,
                                             &host, stream);
    if (status != sz_success_k) return status;
    // `match()` and `search()` walk the forward DFA, which a pattern set past
    // its state budget lacks.
    if (built.patterns_count && !built.regex.forward_rows) {
        sz_subdocuments_engine_free_(&built, stream);
        return sz_device_code_mismatch_k;
    }
    if (built.patterns_count) {
        sz_regex_engine_t *const regex = &built.regex;
        sz_regex_body_t bodies[sz_regex_lookarounds_limit_k];
        status = sz_engine_mirror_cuda_(regex->memory, regex->memory_bytes, &regex->memory_device, stream);
        // The patterns compile on the host alone, so their device copy is released as this tier's.
        if (status == sz_success_k) regex->capability = built.capability;
        // The bodies hold pointers to their rows, so the device copy gets its own moved ones.
        if (status == sz_success_k && regex->bodies) {
            status = sz_copy_cuda_((void *)sz_regex_engine_on_device_(regex).bodies, bodies,
                                   sz_regex_bodies_on_device_(regex, bodies), stream);
            // The moved bodies live on this frame and a refusal frees the block the mirror reads.
            sz_status_t const joined = sz_stream_synchronize_cuda_(stream);
            if (status == sz_success_k) status = joined;
        }
    }
    if (status == sz_success_k)
        status = sz_engine_mirror_cuda_(built.memory, built.memory_bytes, &built.memory_device, stream);
    if (status != sz_success_k) sz_subdocuments_engine_free_(&built, stream);
    else *engine = built;
    return status;
}

#pragma endregion Construction

#pragma region Verbs

/** The workspace of a call over up to @p documents_count documents of @p documents_bytes: the plan
 *  for them all, and the plan for empty ones, whose stacks seat the first launch alone. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_workspace_scoped_cuda_(sz_subdocuments_engine_t const *engine,
                                                                      sz_size_t documents_count,
                                                                      sz_size_t documents_bytes,
                                                                      sz_workspace_t *workspace) {
    if (!engine->steps_count) return sz_missing_kernel_k;
    if (!sz_memory_accessible_cuda_(engine->memory_device, engine->memory_bytes)) return sz_device_memory_mismatch_k;
    sz_size_t const walkers = sz_subdocuments_walkers_cuda_(engine);
    sz_size_t const resident_threads = sz_subdocuments_resident_threads_cuda_();
    sz_size_t const fastest_bytes =
        sz_subdocuments_plan_simt_(engine, documents_count, documents_bytes, walkers, resident_threads).bytes;
    if (fastest_bytes == STRINGZILLA_SIZE_MAX) return sz_unexpected_dimensions_k;
    sz_workspace_fill_device_(workspace, fastest_bytes,
                              sz_subdocuments_plan_simt_(engine, documents_count, 0, walkers, resident_threads).bytes,
                              0);
    return sz_success_k;
}

/** Refuses an empty or unreachable engine, null or unreachable verdict words, and a null,
 *  misaligned, short or unreachable workspace, before any launch, even for no documents, as
 *  every tier does. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_open_cuda_(sz_subdocuments_engine_t const *engine,
                                                          sz_strings_view_t const *documents,
                                                          sz_size_t *malformed_index, sz_size_t *overflow,
                                                          void *workspace, sz_size_t workspace_bytes) {
    if (!engine->steps_count) return sz_missing_kernel_k;
    if (!malformed_index || !overflow || !workspace ||
        sz_subdocuments_plan_simt_(engine, documents->count, 0, sz_subdocuments_walkers_cuda_(engine),
                                   sz_subdocuments_resident_threads_cuda_())
                .bytes > workspace_bytes)
        return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_cuda_(engine->memory_device, engine->memory_bytes) ||
        (documents->count && !sz_strings_accessible_cuda_(documents)) ||
        !sz_memory_accessible_cuda_(malformed_index, sizeof(sz_size_t)) ||
        !sz_memory_accessible_cuda_(overflow, sizeof(sz_size_t)) ||
        !sz_memory_accessible_cuda_(workspace, workspace_bytes))
        return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_success_k;
}

/** Writes the verdicts of a call over no documents: none malformed, nothing past the workspace. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_empty_cuda_(sz_size_t *malformed_index, sz_size_t *overflow,
                                                           sz_stream_t stream) {
    sz_status_t const status = sz_fill_cuda_(malformed_index, sizeof(sz_size_t), 0, stream);
    return status == sz_success_k ? sz_fill_cuda_(overflow, sizeof(sz_size_t), 0, stream) : status;
}

STRINGZILLA_INLINE sz_status_t sz_subdocuments_contains_scoped_cuda_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_u1x8_t *contained,
    sz_size_t *malformed_index, sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
    sz_subdocuments_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_status_t const status = sz_subdocuments_open_cuda_(engine, documents, malformed_index, overflow, workspace,
                                                          workspace_bytes);
    if (status != sz_success_k) return status;
    if (documents->count && !sz_memory_accessible_cuda_(contained, sz_size_divide_round_up(documents->count, 8)))
        return sz_device_memory_mismatch_k;
    if (!documents->count) return sz_subdocuments_empty_cuda_(malformed_index, overflow, stream);
    return sz_subdocuments_walks_cuda_(engine, documents, contained, STRINGZILLA_NULL, 0, STRINGZILLA_NULL, 0,
                                       STRINGZILLA_NULL, malformed_index, overflow, workspace, workspace_bytes,
                                       entry_points, stream);
}

STRINGZILLA_INLINE sz_status_t sz_subdocuments_counts_scoped_cuda_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_size_t *counts,
    sz_size_t counts_stride, sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_subdocuments_entry_points_cuda_t const *entry_points, sz_stream_t stream) {
    sz_size_t counts_stride_entries;
    sz_status_t status = sz_stride_entries_(counts_stride, sizeof(sz_size_t), 1, &counts_stride_entries);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_open_cuda_(engine, documents, malformed_index, overflow, workspace, workspace_bytes);
    if (status != sz_success_k) return status;
    if (!documents->count) return sz_subdocuments_empty_cuda_(malformed_index, overflow, stream);
    sz_size_t const counts_entries = sz_size_saturating_add(
        sz_size_saturating_mul(documents->count - 1, counts_stride_entries), 1);
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t)) return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_cuda_(counts, counts_entries * sizeof(sz_size_t))) return sz_device_memory_mismatch_k;
    return sz_subdocuments_walks_cuda_(engine, documents, STRINGZILLA_NULL, counts, counts_stride_entries,
                                       STRINGZILLA_NULL, 0, STRINGZILLA_NULL, malformed_index, overflow, workspace,
                                       workspace_bytes, entry_points, stream);
}

STRINGZILLA_INLINE sz_status_t sz_subdocuments_find_scoped_cuda_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_match_t *matches,
    sz_size_t matches_capacity, sz_size_t *matches_offsets, sz_size_t *malformed_index, sz_size_t *overflow,
    void *workspace, sz_size_t workspace_bytes, sz_subdocuments_entry_points_cuda_t const *entry_points,
    sz_stream_t stream) {
    sz_status_t status = sz_subdocuments_open_cuda_(engine, documents, malformed_index, overflow, workspace,
                                                    workspace_bytes);
    if (status != sz_success_k) return status;
    if (!sz_memory_accessible_cuda_(
            matches_offsets, sz_size_saturating_mul(sz_size_saturating_add(documents->count, 1), sizeof(sz_size_t))) ||
        (matches_capacity &&
         !sz_memory_accessible_cuda_(matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t)))))
        return sz_device_memory_mismatch_k;
    if (!documents->count) {
        status = sz_fill_cuda_(matches_offsets, sizeof(sz_size_t), 0, stream);
        return status == sz_success_k ? sz_subdocuments_empty_cuda_(malformed_index, overflow, stream) : status;
    }
    return sz_subdocuments_walks_cuda_(engine, documents, STRINGZILLA_NULL, STRINGZILLA_NULL, 0, matches,
                                       matches_capacity, matches_offsets, malformed_index, overflow, workspace,
                                       workspace_bytes, entry_points, stream);
}

#pragma endregion Verbs

/*  The shared passes, each over its body in <tt>subdocuments/kernels.cuh</tt>. */
#if STRINGZILLA_TARGET_CUDA
#if STRINGZILLA_FAMILY_SUBDOCUMENTS

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_walk_cuda_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                      sz_subdocuments_round_simt_t round) {
    sz_subdocuments_walk_documents_simt_(&engine, &documents, &round, (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x,
                                         0, 1, (sz_simt_group_t const *)STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_contains_cuda_kernel_(sz_size_t const *counted, sz_u1x8_t *contained, sz_size_t count) {
    sz_subdocuments_contains_simt_(counted, contained, count, sz_lanes_ballot_cuda_);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_publish_cuda_kernel_(sz_subdocuments_header_simt_t const *header, sz_size_t count,
                                         sz_size_t *malformed_index, sz_size_t *overflow) {
    sz_subdocuments_publish_simt_(header, count, malformed_index, overflow);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_route_cuda_kernel_(sz_strings_view_t documents, sz_subdocuments_round_simt_t round) {
    sz_subdocuments_route_simt_(documents, round);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_lengths_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_lengths_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_summary_cuda_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_summary_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_count_cuda_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_count_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_check_cuda_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_check_simt_(round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_tokens_cuda_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_tokens_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_minima_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_minima_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_parents_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_parents_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_closes_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_closes_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_sums_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_sums_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_offsets_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_offsets_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_selectors_cuda_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                                 sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_selectors_simt_(engine, documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_jump_cuda_kernel_(sz_subdocuments_engine_t engine, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_jump_simt_(engine, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_advance_cuda_kernel_(sz_subdocuments_engine_t engine, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_advance_simt_(engine, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_walk_cuda_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                            sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_walk_simt_(engine, documents, round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_finish_cuda_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_finish_simt_(round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_drop_cuda_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_drop_simt_(round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_warp_walk_cuda_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                           sz_subdocuments_round_simt_t round) {
    sz_subdocuments_warp_walk_cuda_(engine, documents, round);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k, sz_subdocuments_walk_blocks_cuda_k)
    sz_subdocuments_warp_walk_dense_cuda_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                                 sz_subdocuments_round_simt_t round) {
    sz_subdocuments_warp_walk_cuda_(engine, documents, round);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_reduce_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_reduce_simt_(&large, sz_subdocuments_block_scan_bounded_cuda_);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_carry_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_carry_simt_(&large, sz_subdocuments_block_scan_cuda_);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_apply_cuda_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_apply_simt_(&large, sz_subdocuments_block_scan_bounded_cuda_);
}

/** @ref sz_subdocuments_scan_tile_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_scan_cuda_kernel_(sz_size_t *values, sz_size_t count, sz_size_t elements_per_tile, sz_size_t *chain,
                                      sz_u64_t *states) {
    sz_subdocuments_scan_tile_simt_(values, count, elements_per_tile, chain, states, sz_block_scan_cuda_,
                                    sz_block_sum_cuda_, sz_chain_tile_simt_, sz_chain_look_back_cuda_);
}

/*  Each export makes the stream's device current around its helper, and restores the caller's. */

/** The CUDA tier's entry points, scanning through @c shfl.sync and publishing depths by atomics. */
static sz_subdocuments_entry_points_cuda_t const sz_subdocuments_entry_points_cuda_ = {
    (void const *)sz_subdocuments_scan_cuda_kernel_,
    (void const *)sz_subdocuments_large_drop_cuda_kernel_,
    (void const *)sz_subdocuments_walk_cuda_kernel_,
    (void const *)sz_subdocuments_warp_walk_cuda_kernel_,
    (void const *)sz_subdocuments_warp_walk_dense_cuda_kernel_,
    (void const *)sz_subdocuments_contains_cuda_kernel_,
    (void const *)sz_subdocuments_publish_cuda_kernel_,
    (void const *)sz_subdocuments_route_cuda_kernel_,
    (void const *)sz_subdocuments_large_lengths_cuda_kernel_,
    (void const *)sz_subdocuments_large_summary_cuda_kernel_,
    (void const *)sz_subdocuments_large_count_cuda_kernel_,
    (void const *)sz_subdocuments_large_check_cuda_kernel_,
    (void const *)sz_subdocuments_large_tokens_cuda_kernel_,
    (void const *)sz_subdocuments_large_minima_cuda_kernel_,
    (void const *)sz_subdocuments_large_parents_cuda_kernel_,
    (void const *)sz_subdocuments_large_closes_cuda_kernel_,
    (void const *)sz_subdocuments_large_sums_cuda_kernel_,
    (void const *)sz_subdocuments_large_offsets_cuda_kernel_,
    (void const *)sz_subdocuments_large_selectors_cuda_kernel_,
    (void const *)sz_subdocuments_large_jump_cuda_kernel_,
    (void const *)sz_subdocuments_large_advance_cuda_kernel_,
    (void const *)sz_subdocuments_large_walk_cuda_kernel_,
    (void const *)sz_subdocuments_large_finish_cuda_kernel_,
    (void const *)sz_subdocuments_large_reduce_cuda_kernel_,
    (void const *)sz_subdocuments_large_carry_cuda_kernel_,
    (void const *)sz_subdocuments_large_apply_cuda_kernel_,
    1,
    sz_cap_cuda_k,
};

STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_cuda(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_engine_init_scoped_cuda_(engine, paths, format, options, malformed_index,
                                                      &sz_subdocuments_entry_points_cuda_, allocator, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_workspace_cuda(sz_subdocuments_engine_t const *engine,
                                                           sz_size_t documents_count, sz_size_t documents_bytes,
                                                           sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_workspace_scoped_cuda_(engine, documents_count, documents_bytes, workspace);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_contains_cuda(sz_subdocuments_engine_t const *engine,
                                                          sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                          sz_size_t *malformed_index, sz_size_t *overflow,
                                                          void *workspace, sz_size_t workspace_bytes,
                                                          sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_contains_scoped_cuda_(engine, documents, contained, malformed_index, overflow, workspace,
                                                   workspace_bytes, &sz_subdocuments_entry_points_cuda_, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_counts_cuda(sz_subdocuments_engine_t const *engine,
                                                        sz_strings_view_t const *documents, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *malformed_index,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_counts_scoped_cuda_(engine, documents, counts, counts_stride, malformed_index, overflow,
                                                 workspace, workspace_bytes, &sz_subdocuments_entry_points_cuda_,
                                                 stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_find_cuda(sz_subdocuments_engine_t const *engine,
                                                      sz_strings_view_t const *documents, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_find_scoped_cuda_(engine, documents, matches, matches_capacity, matches_offsets,
                                               malformed_index, overflow, workspace, workspace_bytes,
                                               &sz_subdocuments_entry_points_cuda_, stream);
    sz_device_leave_cuda_(caller);
    return status;
}
#endif // STRINGZILLA_FAMILY_SUBDOCUMENTS

#endif // STRINGZILLA_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_SUBDOCUMENTS_CUDA_CUH_
