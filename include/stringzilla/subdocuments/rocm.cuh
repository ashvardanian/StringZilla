/**
 *  @file include/stringzilla/subdocuments/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief ROCm host side of path queries: the steps and figures of the device that the launches of
 *      <tt>subdocuments/kernels.cuh</tt> take, the kernels, and the @c _rocm exports.
 *
 *  Unlike CUDA, it has no dense warp walk and no clustered scan of the counts.
 *
 *  @sa include/stringzilla/subdocuments/simt.cuh
 *  @sa include/stringzilla/subdocuments/cuda.cuh, which this mirrors launch for launch
 */
#ifndef STRINGZILLA_SUBDOCUMENTS_ROCM_CUH_
#define STRINGZILLA_SUBDOCUMENTS_ROCM_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_ROCM_

#include "stringzilla/rocm.cuh"                 // `sz_memory_accessible_rocm_`
#include "stringzilla/subdocuments/kernels.cuh" // `sz_subdocuments_walk_documents_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Scans

/** @ref sz_subdocuments_block_scan_simt_ over ROCm's 32-lane halves of wavefronts: a sum scans
 *  through @ref sz_block_scan_rocm_ , and composing carries keeps to the shared scan. */
STRINGZILLA_DEVICE sz_u64_t sz_subdocuments_block_scan_rocm_(sz_u64_t value, sz_u64_t *shared, sz_u32_t compose,
                                                             sz_u64_t *total, unsigned threads) {
    sz_size_t sum, exclusive;
    if (compose) return sz_subdocuments_block_scan_simt_(value, shared, compose, total, threads, sz_shuffle_up_rocm_);
    exclusive = sz_block_scan_rocm_((sz_size_t)value, (sz_size_t *)shared, &sum, threads);
    *total = (sz_u64_t)sum;
    return (sz_u64_t)exclusive;
}

/** @ref sz_subdocuments_block_scan_rocm_ over one tile's own chunks, whose sums scan through
 *  @ref sz_block_scan_bounded_rocm_ , as no tile of at most @c sz_subdocuments_large_chunks_simt_k
 *  chunks of 256 bytes sums past 32 bits within a step. */
STRINGZILLA_DEVICE sz_u64_t sz_subdocuments_block_scan_bounded_rocm_(sz_u64_t value, sz_u64_t *shared, sz_u32_t compose,
                                                                     sz_u64_t *total, unsigned threads) {
    sz_size_t sum, exclusive;
    if (compose) return sz_subdocuments_block_scan_simt_(value, shared, compose, total, threads, sz_shuffle_up_rocm_);
    exclusive = sz_block_scan_bounded_rocm_((sz_size_t)value, (sz_size_t *)shared, &sum, threads);
    *total = (sz_u64_t)sum;
    return (sz_u64_t)exclusive;
}

#pragma endregion Scans

#pragma region Host Plumbing

/** Threads the current device keeps resident, which every call's walkers and grids scale with. */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_resident_threads_rocm_(void) {
    return sz_max_of_two(sz_device_multiprocessors_rocm_(), (sz_size_t)1) *
           sz_max_of_two(sz_device_threads_per_multiprocessor_rocm_(),
                         (sz_size_t)sz_subdocuments_threads_per_block_simt_k);
}

/** @ref sz_subdocuments_walks_simt_ on the current device. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_walks_rocm_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_u1x8_t *contained, sz_size_t *counts,
    sz_size_t counts_stride, sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
    sz_size_t *malformed_index, sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
    sz_subdocuments_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    return sz_subdocuments_walks_simt_(engine, documents, contained, counts, counts_stride, matches, matches_capacity,
                                       matches_offsets, malformed_index, overflow, workspace, workspace_bytes,
                                       entry_points, sz_subdocuments_resident_threads_rocm_(), sz_fill_rocm_,
                                       sz_launch_rocm_, sz_launch_rocm_, stream);
}

#pragma endregion Host Plumbing

#pragma region Construction

/** Compiles @p paths on the device the caller made current, as
 *  @ref sz_subdocuments_engine_init_rocm does. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_engine_init_scoped_rocm_(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index,
    sz_subdocuments_entry_points_simt_t const *entry_points, sz_allocator_t *allocator, sz_stream_t stream) {
    sz_subdocuments_engine_t built;
    sz_status_t status = sz_subdocuments_engine_prepare_simt_(&built, paths, format, options, malformed_index,
                                                              entry_points, allocator, stream);
    if (status != sz_success_k) return status;
    if (built.regex.patterns_count) {
        sz_regex_engine_t *const regex = &built.regex;
        sz_regex_body_t bodies[sz_regex_lookarounds_limit_k];
        status = sz_engine_mirror_rocm_(&regex->tables, stream);
        // The patterns compile on the host alone, so their device copy is released as this tier's.
        if (status == sz_success_k) regex->capability = built.capability;
        // The bodies hold pointers to their rows, so the device copy gets its own moved ones.
        if (status == sz_success_k && regex->bodies) {
            status = sz_copy_rocm_((void *)sz_regex_engine_on_device_(regex).bodies, bodies,
                                   sz_regex_bodies_on_device_(regex, bodies), stream);
            // The moved bodies live on this frame and a refusal frees the block the mirror reads.
            sz_status_t const joined = sz_stream_synchronize_rocm_(stream);
            if (status == sz_success_k) status = joined;
        }
    }
    if (status == sz_success_k) status = sz_engine_mirror_rocm_(&built.tables, stream);
    if (status != sz_success_k) sz_subdocuments_engine_free_(&built, stream);
    else *engine = built;
    return status;
}

#pragma endregion Construction

#pragma region Verbs

/** The workspace of a call over up to @p documents_count documents of @p documents_bytes: the plan
 *  for them all, and the plan for empty ones, whose stacks seat the first launch alone. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_workspace_scoped_rocm_(sz_subdocuments_engine_t const *engine,
                                                                      sz_size_t documents_count,
                                                                      sz_size_t documents_bytes,
                                                                      sz_workspace_t *workspace) {
    return sz_subdocuments_workspace_simt_(engine, documents_count, documents_bytes, workspace,
                                           sz_subdocuments_resident_threads_rocm_(), sz_memory_accessible_rocm_);
}

STRINGZILLA_INLINE sz_status_t sz_subdocuments_contains_scoped_rocm_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_u1x8_t *contained,
    sz_size_t *malformed_index, sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
    sz_subdocuments_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    sz_status_t const status = sz_subdocuments_contains_check_simt_(
        engine, documents, contained, malformed_index, overflow, workspace, workspace_bytes,
        sz_subdocuments_resident_threads_rocm_(), sz_memory_accessible_rocm_, sz_strings_accessible_rocm_);
    if (status != sz_success_k) return status;
    return sz_subdocuments_walks_rocm_(engine, documents, contained, STRINGZILLA_NULL, 0, STRINGZILLA_NULL, 0,
                                       STRINGZILLA_NULL, malformed_index, overflow, workspace, workspace_bytes,
                                       entry_points, stream);
}

STRINGZILLA_INLINE sz_status_t sz_subdocuments_counts_scoped_rocm_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_size_t *counts,
    sz_size_t counts_stride, sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_subdocuments_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    sz_size_t counts_stride_entries;
    sz_status_t const status = sz_subdocuments_counts_check_simt_(
        engine, documents, counts, counts_stride, malformed_index, overflow, workspace, workspace_bytes,
        sz_subdocuments_resident_threads_rocm_(), sz_memory_accessible_rocm_, sz_strings_accessible_rocm_,
        &counts_stride_entries);
    if (status != sz_success_k) return status;
    return sz_subdocuments_walks_rocm_(engine, documents, STRINGZILLA_NULL, counts, counts_stride_entries,
                                       STRINGZILLA_NULL, 0, STRINGZILLA_NULL, malformed_index, overflow, workspace,
                                       workspace_bytes, entry_points, stream);
}

STRINGZILLA_INLINE sz_status_t sz_subdocuments_search_scoped_rocm_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_match_t *matches,
    sz_size_t matches_capacity, sz_size_t *matches_offsets, sz_size_t *malformed_index, sz_size_t *overflow,
    void *workspace, sz_size_t workspace_bytes, sz_subdocuments_entry_points_simt_t const *entry_points,
    sz_stream_t stream) {
    sz_status_t const status = sz_subdocuments_search_check_simt_(
        engine, documents, matches, matches_capacity, matches_offsets, malformed_index, overflow, workspace,
        workspace_bytes, sz_subdocuments_resident_threads_rocm_(), sz_memory_accessible_rocm_,
        sz_strings_accessible_rocm_);
    if (status != sz_success_k) return status;
    return sz_subdocuments_walks_rocm_(engine, documents, STRINGZILLA_NULL, STRINGZILLA_NULL, 0, matches,
                                       matches_capacity, matches_offsets, malformed_index, overflow, workspace,
                                       workspace_bytes, entry_points, stream);
}

#pragma endregion Verbs

/*  The shared passes, each over its body in <tt>subdocuments/kernels.cuh</tt>. */
#if STRINGZILLA_TARGET_ROCM
#if STRINGZILLA_FAMILY_SUBDOCUMENTS

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_walk_rocm_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                      sz_subdocuments_round_simt_t round) {
    sz_subdocuments_walk_documents_simt_(&engine, &documents, &round, (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x,
                                         0, 1, (sz_simt_group_t const *)STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_publish_rocm_kernel_(sz_subdocuments_header_simt_t const *header, sz_size_t count,
                                         sz_size_t *malformed_index, sz_size_t *overflow) {
    sz_subdocuments_publish_simt_(header, count, malformed_index, overflow);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_contains_rocm_kernel_(sz_size_t const *counted, sz_u1x8_t *contained, sz_size_t count) {
    sz_subdocuments_contains_simt_(counted, contained, count, sz_lanes_ballot_rocm_);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_route_rocm_kernel_(sz_strings_view_t documents, sz_subdocuments_round_simt_t round) {
    sz_subdocuments_route_simt_(documents, round);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_lengths_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_lengths_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_summary_rocm_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_summary_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_count_rocm_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_count_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_check_rocm_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_check_simt_(round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_tokens_rocm_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_tokens_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_minima_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_minima_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_parents_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_parents_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_closes_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_closes_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_sums_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_sums_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_offsets_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_offsets_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_selectors_rocm_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                                 sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_selectors_simt_(engine, documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_jump_rocm_kernel_(sz_subdocuments_engine_t engine, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_jump_simt_(engine, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_advance_rocm_kernel_(sz_subdocuments_engine_t engine, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_advance_simt_(engine, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_walk_rocm_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                            sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_walk_simt_(engine, documents, round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_finish_rocm_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_finish_simt_(round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_drop_rocm_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_drop_simt_(round, large);
}

/** @ref sz_subdocuments_scan_tile_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_scan_rocm_kernel_(sz_size_t *values, sz_size_t count, sz_size_t elements_per_tile, sz_size_t *chain,
                                      sz_u64_t *states) {
    sz_subdocuments_scan_tile_simt_(values, count, elements_per_tile, chain, states, sz_block_scan_rocm_,
                                    sz_block_sum_rocm_, sz_chain_tile_simt_, sz_chain_look_back_rocm_);
}

/** @ref sz_subdocuments_large_reduce_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_reduce_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_reduce_simt_(&large, sz_subdocuments_block_scan_bounded_rocm_);
}

/** @ref sz_subdocuments_large_carry_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_carry_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_carry_simt_(&large, sz_subdocuments_block_scan_rocm_);
}

/** @ref sz_subdocuments_large_apply_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_apply_rocm_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_apply_simt_(&large, sz_subdocuments_block_scan_bounded_rocm_);
}

/** @ref sz_subdocuments_walk_documents_simt_ with 32 lanes walking each JSON document. */
static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_warp_walk_rocm_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                           sz_subdocuments_round_simt_t round) {
    sz_size_t const thread = (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x;
    sz_simt_group_t const group = {32,
                                   (unsigned)(thread & 31),
                                   sz_lanes_any_rocm_,
                                   sz_lanes_ballot_rocm_,
                                   sz_lanes_first_rocm_,
                                   sz_lanes_below_rocm_,
                                   sz_shuffle_index_rocm_,
                                   sz_shuffle_up_rocm_,
                                   sz_u32_lanes_prefix_sum_rocm_,
                                   sz_i32_lanes_prefix_min_rocm_,
                                   sz_u64_lanes_sum_rocm_,
                                   sz_group_sync_rocm_};
    sz_subdocuments_walk_documents_simt_(&engine, &documents, &round, thread / 32, thread & 31, 32, &group);
}

/*  Each export makes the stream's device current around its helper, and restores the caller's. */

/** The ROCm tier's entry points, walking and scanning through @c ds_bpermute . */
static sz_subdocuments_entry_points_simt_t const sz_subdocuments_entry_points_rocm_ = {
    (void const *)sz_subdocuments_scan_rocm_kernel_,
    (void const *)sz_subdocuments_large_drop_rocm_kernel_,
    (void const *)sz_subdocuments_walk_rocm_kernel_,
    (void const *)sz_subdocuments_warp_walk_rocm_kernel_,
    (void const *)sz_subdocuments_warp_walk_rocm_kernel_,
    (void const *)sz_subdocuments_contains_rocm_kernel_,
    (void const *)sz_subdocuments_publish_rocm_kernel_,
    (void const *)sz_subdocuments_route_rocm_kernel_,
    (void const *)sz_subdocuments_large_lengths_rocm_kernel_,
    (void const *)sz_subdocuments_large_summary_rocm_kernel_,
    (void const *)sz_subdocuments_large_count_rocm_kernel_,
    (void const *)sz_subdocuments_large_check_rocm_kernel_,
    (void const *)sz_subdocuments_large_tokens_rocm_kernel_,
    (void const *)sz_subdocuments_large_minima_rocm_kernel_,
    (void const *)sz_subdocuments_large_parents_rocm_kernel_,
    (void const *)sz_subdocuments_large_closes_rocm_kernel_,
    (void const *)sz_subdocuments_large_sums_rocm_kernel_,
    (void const *)sz_subdocuments_large_offsets_rocm_kernel_,
    (void const *)sz_subdocuments_large_selectors_rocm_kernel_,
    (void const *)sz_subdocuments_large_jump_rocm_kernel_,
    (void const *)sz_subdocuments_large_advance_rocm_kernel_,
    (void const *)sz_subdocuments_large_walk_rocm_kernel_,
    (void const *)sz_subdocuments_large_finish_rocm_kernel_,
    (void const *)sz_subdocuments_large_reduce_rocm_kernel_,
    (void const *)sz_subdocuments_large_carry_rocm_kernel_,
    (void const *)sz_subdocuments_large_apply_rocm_kernel_,
    1,
    sz_cap_rocm_k,
};

STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_rocm(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_engine_init_scoped_rocm_(engine, paths, format, options, malformed_index,
                                                      &sz_subdocuments_entry_points_rocm_, allocator, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_workspace_rocm(sz_subdocuments_engine_t const *engine,
                                                           sz_size_t documents_count, sz_size_t documents_bytes,
                                                           sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_workspace_scoped_rocm_(engine, documents_count, documents_bytes, workspace);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_contains_rocm(sz_subdocuments_engine_t const *engine,
                                                          sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                          sz_size_t *malformed_index, sz_size_t *overflow,
                                                          void *workspace, sz_size_t workspace_bytes,
                                                          sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_contains_scoped_rocm_(engine, documents, contained, malformed_index, overflow, workspace,
                                                   workspace_bytes, &sz_subdocuments_entry_points_rocm_, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_counts_rocm(sz_subdocuments_engine_t const *engine,
                                                        sz_strings_view_t const *documents, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *malformed_index,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_counts_scoped_rocm_(engine, documents, counts, counts_stride, malformed_index, overflow,
                                                 workspace, workspace_bytes, &sz_subdocuments_entry_points_rocm_,
                                                 stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_search_rocm(sz_subdocuments_engine_t const *engine,
                                                        sz_strings_view_t const *documents, sz_match_t *matches,
                                                        sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                        sz_size_t *malformed_index, sz_size_t *overflow,
                                                        void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_search_scoped_rocm_(engine, documents, matches, matches_capacity, matches_offsets,
                                                 malformed_index, overflow, workspace, workspace_bytes,
                                                 &sz_subdocuments_entry_points_rocm_, stream);
    sz_device_leave_rocm_(caller);
    return status;
}
#endif // STRINGZILLA_FAMILY_SUBDOCUMENTS

#endif // STRINGZILLA_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_SUBDOCUMENTS_ROCM_CUH_
