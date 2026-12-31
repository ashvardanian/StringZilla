/**
 *  @file include/stringzilla/substrings/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief CUDA host side of multi-pattern search: the steps and figures of the device that the
 *      launches of <tt>substrings/kernels.cuh</tt> take, the kernels, and the @c _cuda exports.
 *
 *  Everything but the exports serves the Hopper tier too, whose BM25 scoring walks each haystack
 *  the round's pairs table missed with a whole cluster of blocks where the batch holds fewer
 *  haystacks than resident blocks.
 *
 *  @sa include/stringzilla/substrings/simt.cuh
 *  @sa include/stringzilla/substrings/hopper.cuh
 *  @sa include/stringzilla/substrings/rocm.cuh
 */
#ifndef STRINGZILLA_SUBSTRINGS_CUDA_CUH_
#define STRINGZILLA_SUBSTRINGS_CUDA_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_CUDA_

#include "stringzilla/cuda.cuh"               // `sz_launch_cuda_`
#include "stringzilla/substrings/kernels.cuh" // `sz_substrings_walk_chunks_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Host Plumbing

/** Multiprocessors on the current device, or one when the driver will not say, since chunk widths
 *  divide by what this scales. */
STRINGZILLA_INLINE sz_size_t sz_substrings_multiprocessors_cuda_(void) {
    sz_size_t const multiprocessors = sz_device_multiprocessors_cuda_();
    return sz_max_of_two(multiprocessors, (sz_size_t)1);
}

/** The launch of the tile scans, in the clusters @p entry_points name. */
STRINGZILLA_INLINE sz_launch_simt_t sz_substrings_scan_launch_cuda_(
    sz_substrings_entry_points_simt_t const *entry_points) {
    return entry_points->cluster_blocks == 1 ? sz_launch_cuda_ : sz_launch_clustered_cuda_;
}

/** @ref sz_substrings_bm25_rows_simt_ on the current device. */
STRINGZILLA_INLINE sz_size_t sz_substrings_bm25_rows_cuda_(sz_substrings_engine_t const *engine,
                                                           sz_substrings_entry_points_simt_t const *entry_points) {
    return sz_substrings_bm25_rows_simt_(engine, entry_points, sz_substrings_multiprocessors_cuda_(),
                                         sz_resident_blocks_cuda_);
}

/** Launches the flat helper @p kernel over @p items on the current device. */
STRINGZILLA_INLINE sz_status_t sz_substrings_launch_cuda_(void const *kernel, sz_size_t items, void **arguments,
                                                          sz_stream_t stream) {
    unsigned const blocks = sz_substrings_grid_simt_(items, sz_substrings_multiprocessors_cuda_());
    return sz_substrings_launch_simt_(kernel, blocks, arguments, 0, sz_launch_cuda_, stream);
}

/** @ref sz_substrings_walk_simt_ on the current device. */
STRINGZILLA_INLINE sz_status_t sz_substrings_walk_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_substrings_matches_simt_t wanted,
    sz_size_t *haystack_offsets, sz_size_t *overflow, void *workspace, sz_substrings_round_simt_t *round,
    sz_substrings_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    return sz_substrings_walk_simt_(engine, haystacks, wanted, haystack_offsets, overflow, workspace, round,
                                    entry_points, sz_substrings_multiprocessors_cuda_(),
                                    sz_device_shared_bytes_per_block_cuda_(), sz_resident_blocks_cuda_, sz_fill_cuda_,
                                    sz_launch_cuda_, sz_substrings_scan_launch_cuda_(entry_points), stream);
}

#pragma endregion Host Plumbing

/*  Each launcher makes the engine's device current around its steps, and restores the caller's. */
#pragma region Backends

/** Compiles @p needles on the device of @p stream for the tier whose @p entry_points its rounds
 *  launch: the host compiles the vocabulary into a host block and queues one copy of it into the
 *  stream's device memory. */
STRINGZILLA_INLINE sz_status_t sz_substrings_engine_init_scoped_cuda_(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_substrings_entry_points_simt_t const *entry_points, sz_allocator_t *allocator,
    sz_stream_t stream) {
    int caller = 0;
    sz_substrings_engine_t built;
    memset(&built, 0, sizeof(built));
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_engine_prepare_simt_(
        &built, needles, case_sensitivity, overlap_policy, hot_states, matches_budget, haystacks_budget, entry_points,
        allocator, sz_substrings_multiprocessors_cuda_(), sz_device_shared_bytes_per_block_cuda_(),
        sz_resident_blocks_cuda_, stream);
    if (status == sz_success_k) {
        status = sz_engine_mirror_cuda_(&built.tables, stream);
        if (status != sz_success_k) sz_substrings_engine_free_(&built, stream);
    }
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) *engine = built;
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_workspace_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_size_t haystacks_count, sz_size_t haystacks_bytes,
    sz_workspace_t *workspace, sz_substrings_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_size_t bytes;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_memory_accessible_cuda_(engine->tables.device, engine->tables.bytes)
                 ? sz_substrings_workspace_simt_(engine, haystacks_count, haystacks_bytes,
                                                 sz_substrings_bm25_rows_cuda_(engine, entry_points), &bytes)
                 : sz_device_memory_mismatch_k;
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_contains_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_u1x8_t *contained, void *workspace,
    sz_size_t workspace_bytes, sz_substrings_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_substrings_round_simt_t round;
    sz_size_t haystacks_count = 0;
    void *arguments[] = {&round.haystack_offsets, &contained, &haystacks_count};
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_contains_check_simt_(engine, haystacks, contained, workspace, workspace_bytes,
                                                sz_substrings_bm25_rows_cuda_(engine, entry_points),
                                                sz_memory_accessible_cuda_, sz_strings_accessible_cuda_);
    if (status == sz_success_k) haystacks_count = haystacks->count;
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_walk_cuda_(engine, haystacks, sz_substrings_matches_first_simt_k, STRINGZILLA_NULL,
                                          STRINGZILLA_NULL, workspace, &round, entry_points, stream);
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_launch_cuda_(entry_points->contains, haystacks_count, arguments, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_counts_scoped_cuda_(sz_substrings_engine_t const *engine,
                                                                 sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                                 sz_size_t counts_stride, sz_size_t *overflow,
                                                                 void *workspace, sz_size_t workspace_bytes,
                                                                 sz_substrings_entry_points_simt_t const *entry_points,
                                                                 sz_stream_t stream) {
    int caller = 0;
    sz_substrings_round_simt_t round;
    sz_size_t haystacks_count = 0, counts_stride_entries;
    void *arguments[] = {&round.haystack_offsets, &counts, &counts_stride_entries, &haystacks_count};
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_counts_check_simt_(engine, haystacks, counts, counts_stride, overflow, workspace,
                                              workspace_bytes, sz_substrings_bm25_rows_cuda_(engine, entry_points),
                                              sz_memory_accessible_cuda_, sz_strings_accessible_cuda_,
                                              &counts_stride_entries);
    if (status == sz_success_k) haystacks_count = haystacks->count;
    if (status == sz_success_k && !haystacks_count)
        status = sz_substrings_empty_simt_(STRINGZILLA_NULL, overflow, sz_fill_cuda_, stream);
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_walk_cuda_(engine, haystacks, sz_substrings_matches_unneeded_simt_k, STRINGZILLA_NULL,
                                          overflow, workspace, &round, entry_points, stream);
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_launch_cuda_(entry_points->counts, haystacks_count, arguments, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_search_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_match_t *matches,
    sz_size_t matches_capacity, sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_substrings_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_substrings_round_simt_t round;
    sz_size_t haystacks_count = 0;
    void *arguments[] = {&round.reported,  &round.exhausted, &matches_offsets,
                         &haystacks_count, &matches,         &matches_capacity};
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_search_check_simt_(
        engine, haystacks, matches, matches_capacity, matches_offsets, overflow, workspace, workspace_bytes,
        sz_substrings_bm25_rows_cuda_(engine, entry_points), sz_memory_accessible_cuda_, sz_strings_accessible_cuda_);
    if (status == sz_success_k) haystacks_count = haystacks->count;
    if (status == sz_success_k && !haystacks_count)
        status = sz_substrings_empty_simt_(matches_offsets, overflow, sz_fill_cuda_, stream);
    // The boundaries land straight in the caller's array, the shape a rewrite takes too.
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_walk_cuda_(engine, haystacks, sz_substrings_matches_needed_simt_k, matches_offsets,
                                          overflow, workspace, &round, entry_points, stream);
    // The survivor count lives on the device, so a kernel clips at the capacity, not a copy.
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_launch_cuda_(entry_points->store_matches, matches_capacity, arguments, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_replace_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_strings_view_t const *replacements,
    sz_ptr_t target, sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_substrings_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_substrings_round_simt_t round;
    sz_strings_view_t launched_haystacks, launched_replacements;
    sz_size_t haystacks_count = 0;
    void *offsets_arguments[] = {&launched_haystacks,
                                 &launched_replacements,
                                 &round.haystack_offsets,
                                 &round.reported,
                                 &round.exhausted,
                                 &round.gap_offsets,
                                 &offsets};
    void *copy_arguments[] = {&launched_haystacks,     &launched_replacements,
                              &round.haystack_offsets, &round.reported,
                              &round.gap_offsets,      &offsets,
                              &round.exhausted,        &target,
                              &target_capacity};
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_replace_check_simt_(
        engine, haystacks, replacements, target, target_capacity, offsets, overflow, workspace, workspace_bytes,
        sz_substrings_bm25_rows_cuda_(engine, entry_points), sz_memory_accessible_cuda_, sz_strings_accessible_cuda_);
    if (status == sz_success_k)
        haystacks_count = haystacks->count, launched_haystacks = *haystacks, launched_replacements = *replacements;
    if (status == sz_success_k && !haystacks_count)
        status = sz_substrings_empty_simt_(offsets, overflow, sz_fill_cuda_, stream);
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_walk_cuda_(engine, haystacks, sz_substrings_matches_whole_simt_k, STRINGZILLA_NULL,
                                          overflow, workspace, &round, entry_points, stream);
    // One block per haystack, so the drift scan a rewrite needs stays inside one block's carry.
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_launch_cuda_(entry_points->rewrite_offsets,
                                            haystacks_count * sz_substrings_threads_per_block_simt_k, offsets_arguments,
                                            stream);
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_scan_simt_(offsets, haystacks_count + 1, STRINGZILLA_NULL, entry_points->scan,
                                          entry_points->cluster_blocks, &round,
                                          sz_substrings_scan_launch_cuda_(entry_points), stream);
    // The copy's grid comes from the caller's capacity, the last host number a rewrite needs.
    if (status == sz_success_k && haystacks_count)
        status = sz_substrings_launch_cuda_(entry_points->rewrite_copy, target_capacity, copy_arguments, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

/**
 *  @brief Scores every haystack through a round of the pairs table, the ones it missed with a
 *      block of their own, or, given @p clustered, each with a whole cluster of blocks where the
 *      batch holds too few haystacks to fill the device.
 *  @param[in] clustered The kernel walking one haystack per cluster, which Hopper's tier passes,
 *      or @c STRINGZILLA_NULL.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_bm25_scores_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, void const *clustered,
    sz_substrings_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    sz_substrings_arena_simt_t const arena = sz_substrings_arena_simt_(
        engine, haystacks->count, sz_substrings_bm25_rows_cuda_(engine, entry_points));
    unsigned long long *sums = STRINGZILLA_NULL;
    sz_size_t *overflowed = STRINGZILLA_NULL;
    sz_size_t scores_stride_entries;
    sz_status_t status = sz_substrings_bm25_check_simt_(engine, haystacks, document_lengths, parameters, needle_weights,
                                                        scores, scores_stride, workspace, workspace_bytes,
                                                        arena.overflow_count, sz_memory_accessible_cuda_,
                                                        sz_strings_accessible_cuda_, &scores_stride_entries);
    if (status != sz_success_k || !haystacks->count) return status;

    sz_substrings_bm25_plan_simt_t const plan = sz_substrings_bm25_plan_simt_(
        engine, entry_points->bm25, sz_substrings_multiprocessors_cuda_(), sz_device_shared_bytes_per_block_cuda_(),
        sz_resident_blocks_cuda_);
    sz_bool_t const hashed = (sz_bool_t)(plan.layout == sz_substrings_tally_hashed_simt_k);
    sz_u32_t *const overflow_rows = hashed ? (sz_u32_t *)sz_advance_bytes_(workspace, arena.overflow_rows)
                                           : (sz_u32_t *)STRINGZILLA_NULL;
    sz_size_t blocks = sz_min_of_two(haystacks->count, plan.resident);
    // Fewer haystacks than resident blocks would leave each one the table missed to a lone block,
    // so where the tier groups blocks, each takes a whole cluster instead.
    sz_size_t clusters = clustered && haystacks->count < plan.resident
                             ? sz_resident_clusters_cuda_(clustered, sz_substrings_threads_per_block_simt_k,
                                                          plan.shared_bytes, sz_cluster_blocks_cuda_k)
                             : 0;
    if (hashed) clusters = sz_min_of_two(clusters, arena.overflow_count / sz_cluster_blocks_cuda_k);
    if (clusters) blocks = sz_min_of_two(haystacks->count, clusters) * sz_cluster_blocks_cuda_k;
    // A hashed tally spills into one workspace row per block, so the block count is capped by the
    // rows the workspace was sized for rather than by what the device has free at this moment.
    else if (hashed) blocks = sz_max_of_two(sz_min_of_two(blocks, arena.overflow_count), (sz_size_t)1);

    // Whatever the workspace held, the pairs table and the spill rows are read before written.
    status = sz_fill_cuda_((sz_ptr_t)workspace + arena.pairs, arena.total - arena.pairs, 0, stream);
    if (status == sz_success_k)
        status = sz_substrings_launch_bm25_pairs_simt_(
            engine, haystacks, document_lengths, parameters, needle_weights, workspace, &sums, &overflowed,
            entry_points, sz_substrings_multiprocessors_cuda_(), sz_device_shared_bytes_per_block_cuda_(),
            sz_resident_blocks_cuda_, sz_fill_cuda_, sz_launch_cuda_, sz_substrings_scan_launch_cuda_(entry_points),
            stream);
    if (status == sz_success_k)
        status = sz_substrings_launch_bm25_simt_(engine, haystacks, document_lengths, parameters, needle_weights,
                                                 scores, scores_stride_entries, overflow_rows, sums, overflowed,
                                                 clusters ? clustered : entry_points->bm25, blocks, plan,
                                                 clusters ? sz_launch_clustered_cuda_ : sz_launch_cuda_, stream);
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_substrings_bm25_scores_scoped_cuda_(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, void const *clustered,
    sz_substrings_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_substrings_bm25_scores_cuda_(engine, haystacks, document_lengths, parameters, needle_weights, scores,
                                             scores_stride, workspace, workspace_bytes, clustered, entry_points,
                                             stream);
    sz_device_leave_cuda_(caller);
    return status;
}

#pragma endregion Backends

#if STRINGZILLA_TARGET_CUDA
#if STRINGZILLA_FAMILY_SUBSTRINGS

/** Scans values in place, as @ref sz_substrings_scan_tile_simt_ does, over CUDA's warps. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_scan_cuda_kernel_(sz_size_t *values, sz_size_t count, sz_size_t const *live,
                                    sz_size_t elements_per_tile, sz_size_t *chain, sz_u64_t *states, sz_u64_t *stale) {
    sz_substrings_scan_tile_simt_(values, count, live, elements_per_tile, chain, states, stale, sz_block_scan_cuda_,
                                  sz_block_sum_cuda_, sz_chain_tile_simt_, sz_chain_look_back_cuda_);
}

/** Scans chunk counts and keep flags in place, as @ref sz_substrings_scan_tile_simt_ does, over
 *  CUDA's warps in 32 bits, which a round's chunks bound. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_scan_bounded_cuda_kernel_(sz_size_t *values, sz_size_t count, sz_size_t const *live,
                                            sz_size_t elements_per_tile, sz_size_t *chain, sz_u64_t *states,
                                            sz_u64_t *stale) {
    sz_substrings_scan_tile_simt_(values, count, live, elements_per_tile, chain, states, stale,
                                  sz_block_scan_bounded_cuda_, sz_block_sum_cuda_, sz_chain_tile_simt_,
                                  sz_chain_look_back_cuda_);
}

/** @ref sz_substrings_scan_sized_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_scan_sized_cuda_kernel_(sz_size_t *chunk_slots, sz_size_t count, sz_size_t const *chunks_count,
                                          sz_size_t elements_per_tile, sz_size_t *chain, sz_u64_t *states,
                                          sz_u64_t *stale, sz_size_t matches_budget, sz_bool_t emitting,
                                          sz_size_t *found, sz_size_t *exhausted, sz_size_t *overflow) {
    sz_substrings_scan_sized_simt_(chunk_slots, count, chunks_count, elements_per_tile, chain, states, stale,
                                   matches_budget, emitting, found, exhausted, overflow, sz_block_scan_cuda_,
                                   sz_block_sum_cuda_, sz_chain_tile_simt_, sz_chain_look_back_cuda_);
}

/** @ref sz_substrings_chunk_counts_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_chunk_counts_cuda_kernel_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                            sz_size_t *chunk_offsets) {
    sz_substrings_chunk_counts_simt_(engine, haystacks, chunk_offsets);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_walk_cased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                          sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                          sz_size_t *chunk_slots) {
    sz_substrings_walk_chunks_simt_(&engine, sz_cased_k, sz_substrings_gpu_sizing_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, 0, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    0, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_walk_uncased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                            sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                            sz_size_t *chunk_slots) {
    sz_substrings_walk_chunks_simt_(&engine, sz_uncased_k, sz_substrings_gpu_sizing_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, 0, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    0, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_mark_cased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                          sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                          sz_size_t *chunk_slots) {
    sz_substrings_walk_chunks_simt_(&engine, sz_cased_k, sz_substrings_gpu_marking_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, 0, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    0, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_mark_uncased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                            sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                            sz_size_t *chunk_slots) {
    sz_substrings_walk_chunks_simt_(&engine, sz_uncased_k, sz_substrings_gpu_marking_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, 0, STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    0, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_keep_cased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                          sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                          sz_size_t *chunk_slots, sz_size_t slots_count, sz_u32_t *kept,
                                          sz_substrings_spill_simt_t *spills, sz_size_t *spilled,
                                          sz_size_t spills_capacity) {
    sz_substrings_walk_chunks_simt_(&engine, sz_cased_k, sz_substrings_gpu_sizing_k, staged_count, haystacks,
                                    chunk_offsets, chunk_slots, slots_count, kept, spills, spilled, spills_capacity,
                                    STRINGZILLA_NULL, STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_keep_uncased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                            sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                            sz_size_t *chunk_slots, sz_size_t slots_count, sz_u32_t *kept,
                                            sz_substrings_spill_simt_t *spills, sz_size_t *spilled,
                                            sz_size_t spills_capacity, sz_bool_t rewriting) {
    sz_substrings_walk_chunks_simt_(&engine, sz_uncased_k,
                                    rewriting ? sz_substrings_gpu_rewriting_k : sz_substrings_gpu_sizing_k,
                                    staged_count, haystacks, chunk_offsets, chunk_slots, slots_count, kept, spills,
                                    spilled, spills_capacity, STRINGZILLA_NULL, STRINGZILLA_NULL);
}

/** @ref sz_substrings_gather_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_gather_cuda_kernel_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                      sz_size_t const *chunk_offsets, sz_size_t const *exhausted,
                                      sz_size_t const *chunk_slots, sz_size_t slots_count, sz_u32_t const *kept,
                                      sz_substrings_spill_simt_t const *spills, sz_size_t const *spilled,
                                      sz_match_t *matches) {
    sz_substrings_gather_simt_(engine, haystacks, chunk_offsets, exhausted, chunk_slots, slots_count, kept, spills,
                               spilled, matches);
}

/** @ref sz_substrings_bm25_pairs_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_bm25_pairs_cuda_kernel_(sz_substrings_pairs_simt_t pairs, sz_strings_view_t haystacks,
                                          sz_f32_t const *document_lengths, sz_substrings_bm25_t parameters,
                                          sz_f32_t const *needle_weights, unsigned long long *sums) {
    sz_substrings_bm25_pairs_simt_(pairs, haystacks, document_lengths, parameters, needle_weights, sums);
}

/** @ref sz_substrings_link_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_link_cuda_kernel_(sz_match_t const *matches, sz_size_t const *found, sz_size_t const *exhausted,
                                    sz_size_t longest, sz_substrings_overlap_policy_t policy, sz_size_t *jumps,
                                    sz_size_t *keep) {
    sz_substrings_link_simt_(matches, found, exhausted, longest, policy, jumps, keep);
}

/** @ref sz_substrings_double_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_double_cuda_kernel_(sz_size_t const *found, sz_size_t const *exhausted, sz_size_t const *jumps,
                                      sz_size_t *doubled, sz_size_t *keep) {
    sz_substrings_double_simt_(found, exhausted, jumps, doubled, keep);
}

/** @ref sz_substrings_compact_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_compact_cuda_kernel_(sz_match_t const *matches, sz_size_t const *found, sz_size_t const *exhausted,
                                       sz_size_t const *keep_offsets, sz_match_t *survivors) {
    sz_substrings_compact_simt_(matches, found, exhausted, keep_offsets, survivors);
}

/** @ref sz_substrings_haystack_offsets_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_haystack_offsets_cuda_kernel_(sz_size_t const *chunk_offsets, sz_size_t const *chunk_slots,
                                                sz_size_t const *keep_offsets, sz_size_t const *exhausted,
                                                sz_size_t *haystack_offsets, sz_size_t count) {
    sz_substrings_haystack_offsets_simt_(chunk_offsets, chunk_slots, keep_offsets, exhausted, haystack_offsets, count);
}

/** @ref sz_substrings_counts_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_counts_cuda_kernel_(sz_size_t const *haystack_offsets, sz_size_t *counts, sz_size_t counts_stride,
                                      sz_size_t count) {
    sz_substrings_counts_simt_(haystack_offsets, counts, counts_stride, count);
}

/** @ref sz_substrings_store_matches_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_store_matches_cuda_kernel_(sz_match_t const *reported, sz_size_t const *exhausted,
                                             sz_size_t const *matches_offsets, sz_size_t haystacks_count,
                                             sz_match_t *matches, sz_size_t matches_capacity) {
    sz_substrings_store_matches_simt_(reported, exhausted, matches_offsets, haystacks_count, matches, matches_capacity);
}

/** @ref sz_substrings_rewrite_copy_simt_ . */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_rewrite_copy_cuda_kernel_(sz_strings_view_t haystacks, sz_strings_view_t replacements,
                                            sz_size_t const *haystack_offsets, sz_match_t const *matches,
                                            sz_size_t const *gap_offsets, sz_size_t const *output_offsets,
                                            sz_size_t const *exhausted, sz_ptr_t output, sz_size_t output_capacity) {
    sz_substrings_rewrite_copy_simt_(haystacks, replacements, haystack_offsets, matches, gap_offsets, output_offsets,
                                     exhausted, output, output_capacity);
}

/** One lane per haystack marks whether its boundaries enclose a match, with CUDA's ballot. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_contains_cuda_kernel_(sz_size_t const *haystack_offsets, sz_u1x8_t *contained, sz_size_t count) {
    sz_substrings_contains_simt_(haystack_offsets, contained, count, sz_lanes_ballot_cuda_);
}

/** @ref sz_substrings_bm25_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_bm25_cuda_kernel_(sz_substrings_engine_t engine, sz_strings_view_t haystacks,
                                    sz_f32_t const *document_lengths, sz_substrings_bm25_t parameters,
                                    sz_f32_t const *needle_weights, sz_u32_t *overflow_rows, sz_f32_t *scores,
                                    sz_size_t scores_stride, sz_u32_t staged_accepts_words, sz_u32_t staged_count,
                                    unsigned long long const *sums, sz_size_t const *overflowed) {
    sz_substrings_bm25_simt_(engine, haystacks, document_lengths, parameters, needle_weights, overflow_rows, scores,
                             scores_stride, staged_accepts_words, staged_count, sums, overflowed,
                             sz_u64_lanes_sum_cuda_);
}

/** The cased pairs walk, counting each pair once per counter among the warp's lanes. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_pairs_cased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                           sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                           sz_substrings_pairs_simt_t pairs) {
    sz_substrings_walk_chunks_simt_(&engine, sz_cased_k, sz_substrings_gpu_tallying_k, staged_count, haystacks,
                                    chunk_offsets, STRINGZILLA_NULL, 0, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    STRINGZILLA_NULL, 0, &pairs, sz_u32_increment_cuda_);
}

/** The uncased pairs walk, counting each pair once per counter among the warp's lanes. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_pairs_uncased_cuda_kernel_(sz_substrings_engine_t engine, sz_u32_t staged_count,
                                             sz_strings_view_t haystacks, sz_size_t const *chunk_offsets,
                                             sz_substrings_pairs_simt_t pairs) {
    sz_substrings_walk_chunks_simt_(&engine, sz_uncased_k, sz_substrings_gpu_tallying_k, staged_count, haystacks,
                                    chunk_offsets, STRINGZILLA_NULL, 0, STRINGZILLA_NULL, STRINGZILLA_NULL,
                                    STRINGZILLA_NULL, 0, &pairs, sz_u32_increment_cuda_);
}

/** @ref sz_substrings_rewrite_offsets_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_substrings_threads_per_block_simt_k)
    sz_substrings_rewrite_offsets_cuda_kernel_(sz_strings_view_t haystacks, sz_strings_view_t replacements,
                                               sz_size_t const *haystack_offsets, sz_match_t const *matches,
                                               sz_size_t const *exhausted, sz_size_t *gap_offsets,
                                               sz_size_t *output_sizes) {
    sz_substrings_rewrite_offsets_simt_(haystacks, replacements, haystack_offsets, matches, exhausted, gap_offsets,
                                        output_sizes, sz_block_scan_cuda_);
}

/** The CUDA tier's entry points, scanning through @c shfl.sync . */
static sz_substrings_entry_points_simt_t const sz_substrings_entry_points_cuda_ = {
    (void const *)sz_substrings_scan_cuda_kernel_,
    (void const *)sz_substrings_scan_bounded_cuda_kernel_,
    (void const *)sz_substrings_scan_sized_cuda_kernel_,
    (void const *)sz_substrings_rewrite_offsets_cuda_kernel_,
    (void const *)sz_substrings_chunk_counts_cuda_kernel_,
    (void const *)sz_substrings_walk_cased_cuda_kernel_,
    (void const *)sz_substrings_walk_uncased_cuda_kernel_,
    (void const *)sz_substrings_mark_cased_cuda_kernel_,
    (void const *)sz_substrings_mark_uncased_cuda_kernel_,
    (void const *)sz_substrings_keep_cased_cuda_kernel_,
    (void const *)sz_substrings_keep_uncased_cuda_kernel_,
    (void const *)sz_substrings_gather_cuda_kernel_,
    (void const *)sz_substrings_link_cuda_kernel_,
    (void const *)sz_substrings_double_cuda_kernel_,
    (void const *)sz_substrings_compact_cuda_kernel_,
    (void const *)sz_substrings_haystack_offsets_cuda_kernel_,
    (void const *)sz_substrings_counts_cuda_kernel_,
    (void const *)sz_substrings_store_matches_cuda_kernel_,
    (void const *)sz_substrings_rewrite_copy_cuda_kernel_,
    (void const *)sz_substrings_contains_cuda_kernel_,
    (void const *)sz_substrings_pairs_cased_cuda_kernel_,
    (void const *)sz_substrings_pairs_uncased_cuda_kernel_,
    (void const *)sz_substrings_bm25_pairs_cuda_kernel_,
    (void const *)sz_substrings_bm25_cuda_kernel_,
    1,
    sz_cap_cuda_k,
};

STRINGZILLA_API sz_status_t sz_substrings_engine_init_cuda(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream) {
    return sz_substrings_engine_init_scoped_cuda_(engine, needles, case_sensitivity, overlap_policy, hot_states,
                                                  matches_budget, haystacks_budget, &sz_substrings_entry_points_cuda_,
                                                  allocator, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_workspace_cuda(sz_substrings_engine_t const *engine,
                                                         sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                         sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_workspace_scoped_cuda_(engine, haystacks_count, haystacks_bytes, workspace,
                                                &sz_substrings_entry_points_cuda_, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_contains_cuda(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                        void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_contains_scoped_cuda_(engine, haystacks, contained, workspace, workspace_bytes,
                                               &sz_substrings_entry_points_cuda_, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_counts_cuda(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                      sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_counts_scoped_cuda_(engine, haystacks, counts, counts_stride, overflow, workspace,
                                             workspace_bytes, &sz_substrings_entry_points_cuda_, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_search_cuda(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_search_scoped_cuda_(engine, haystacks, matches, matches_capacity, matches_offsets, overflow,
                                             workspace, workspace_bytes, &sz_substrings_entry_points_cuda_, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_replace_cuda(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks,
                                                       sz_strings_view_t const *replacements, sz_ptr_t target,
                                                       sz_size_t target_capacity, sz_size_t *offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_replace_scoped_cuda_(engine, haystacks, replacements, target, target_capacity, offsets,
                                              overflow, workspace, workspace_bytes, &sz_substrings_entry_points_cuda_,
                                              stream);
}

STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_cuda(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_substrings_bm25_scores_scoped_cuda_(engine, haystacks, document_lengths, parameters, needle_weights,
                                                  scores, scores_stride, workspace, workspace_bytes, STRINGZILLA_NULL,
                                                  &sz_substrings_entry_points_cuda_, stream);
}
#endif // STRINGZILLA_FAMILY_SUBSTRINGS

#endif // STRINGZILLA_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_SUBSTRINGS_CUDA_CUH_
