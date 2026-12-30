/**
 *  @file include/stringzilla/subdocuments/cdna5.cuh
 *  @author Ash Vardanian
 *  @date November 14, 2026
 *  @brief CDNA5 tier of path queries: the warp walk scanning its lanes through DPP, the scans over
 *      the DPP block scan of gfx1250 and gfx1251, and the @c _cdna5 exports.
 *
 *  A JSON walk sums and bounds depths across its 32 lanes several times per window, which the ROCm
 *  group does in five @c ds_bpermute shuffles through the LDS crossbar, and here in four DPP row
 *  shifts and one @c v_permlanex16 between the rows of the 32-lane wavefront. The counts and the
 *  large documents' chunks scan through @c sz_block_scan_cdna5_ , each wavefront scanning itself
 *  through DPP; composing the chunks' carries is no sum, so that scan keeps to the shared one.
 *
 *  @sa include/stringzilla/subdocuments/rocm.cuh
 */
#ifndef STRINGZILLA_SUBDOCUMENTS_CDNA5_CUH_
#define STRINGZILLA_SUBDOCUMENTS_CDNA5_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_ROCM_
#if STRINGZILLA_ARCH_ROCM_CDNA5_

#include "stringzilla/subdocuments/rocm.cuh" // `sz_subdocuments_engine_init_scoped_rocm_`
#include "stringzilla/strings/cdna5.cuh"     // `sz_block_scan_bounded_cdna5_`, `sz_block_scan_cdna5_` & kin

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Composed Scans

/** @ref sz_subdocuments_block_scan_simt_ over 32-lane wavefronts: a sum scans through
 *  @ref sz_block_scan_cdna5_ , and composing carries keeps to the shared scan. */
STRINGZILLA_DEVICE sz_u64_t sz_subdocuments_block_scan_cdna5_(sz_u64_t value, sz_u64_t *shared, sz_u32_t compose,
                                                              sz_u64_t *total, unsigned threads) {
    sz_size_t sum, exclusive;
    if (compose) return sz_subdocuments_block_scan_simt_(value, shared, compose, total, threads, sz_shuffle_up_rocm_);
    exclusive = sz_block_scan_cdna5_((sz_size_t)value, (sz_size_t *)shared, &sum, threads);
    *total = (sz_u64_t)sum;
    return (sz_u64_t)exclusive;
}

/** @ref sz_subdocuments_block_scan_cdna5_ over one tile's own chunks, whose sums scan through
 *  @ref sz_block_scan_bounded_cdna5_ , as no tile of at most @c sz_subdocuments_large_chunks_simt_k
 *  chunks of 256 bytes sums past 32 bits within a step. */
STRINGZILLA_DEVICE sz_u64_t sz_subdocuments_block_scan_bounded_cdna5_(sz_u64_t value, sz_u64_t *shared,
                                                                      sz_u32_t compose, sz_u64_t *total,
                                                                      unsigned threads) {
    sz_size_t sum, exclusive;
    if (compose) return sz_subdocuments_block_scan_simt_(value, shared, compose, total, threads, sz_shuffle_up_rocm_);
    exclusive = sz_block_scan_bounded_cdna5_((sz_size_t)value, (sz_size_t *)shared, &sum, threads);
    *total = (sz_u64_t)sum;
    return (sz_u64_t)exclusive;
}

#pragma endregion Composed Scans

#if STRINGZILLA_TARGET_CDNA5
#if STRINGZILLA_FAMILY_SUBDOCUMENTS

/*  The shared passes, each over its body in <tt>subdocuments/kernels.cuh</tt>. */
#pragma region Entry Points

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_walk_cdna5_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                       sz_subdocuments_round_simt_t round) {
    sz_subdocuments_walk_documents_simt_(&engine, &documents, &round, (sz_size_t)blockIdx.x * blockDim.x + threadIdx.x,
                                         0, 1, (sz_simt_group_t const *)STRINGZILLA_NULL);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_publish_cdna5_kernel_(sz_subdocuments_header_simt_t const *header, sz_size_t count,
                                          sz_size_t *malformed_index, sz_size_t *overflow) {
    sz_subdocuments_publish_simt_(header, count, malformed_index, overflow);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_contains_cdna5_kernel_(sz_size_t const *counted, sz_u1x8_t *contained, sz_size_t count) {
    sz_subdocuments_contains_simt_(counted, contained, count, sz_lanes_ballot_rocm_);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_route_cdna5_kernel_(sz_strings_view_t documents, sz_subdocuments_round_simt_t round) {
    sz_subdocuments_route_simt_(documents, round);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_lengths_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_lengths_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_summary_cdna5_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_summary_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_count_cdna5_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_count_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_check_cdna5_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_check_simt_(round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_tokens_cdna5_kernel_(sz_strings_view_t documents, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_tokens_simt_(documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_minima_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_minima_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_parents_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_parents_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_closes_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_closes_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_sums_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_sums_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_offsets_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_offsets_simt_(large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_selectors_cdna5_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                                  sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_selectors_simt_(engine, documents, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_jump_cdna5_kernel_(sz_subdocuments_engine_t engine, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_jump_simt_(engine, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_advance_cdna5_kernel_(sz_subdocuments_engine_t engine, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_advance_simt_(engine, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_walk_cdna5_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
                                             sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_walk_simt_(engine, documents, round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_finish_cdna5_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_finish_simt_(round, large);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_drop_cdna5_kernel_(sz_subdocuments_round_simt_t round, sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_drop_simt_(round, large);
}

/** @ref sz_subdocuments_walk_documents_simt_ with 32 lanes walking each JSON document, scanning
 *  them through DPP. */
static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_warp_walk_cdna5_kernel_(sz_subdocuments_engine_t engine, sz_strings_view_t documents,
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
                                   sz_u32_lanes_prefix_sum_cdna5,
                                   sz_i32_lanes_prefix_min_cdna5_,
                                   sz_u64_lanes_sum_cdna5_,
                                   sz_group_sync_rocm_};
    sz_subdocuments_walk_documents_simt_(&engine, &documents, &round, thread / 32, thread & 31, 32, &group);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_scan_cdna5_kernel_(sz_size_t *values, sz_size_t count, sz_size_t elements_per_tile,
                                       sz_size_t *chain, sz_u64_t *states) {
    sz_subdocuments_scan_tile_simt_(values, count, elements_per_tile, chain, states, sz_block_scan_cdna5_,
                                    sz_block_sum_cdna5_, sz_chain_tile_simt_, sz_chain_look_back_rocm_);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_reduce_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_reduce_simt_(&large, sz_subdocuments_block_scan_bounded_cdna5_);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_carry_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_carry_simt_(&large, sz_subdocuments_block_scan_cdna5_);
}

static __global__ void __launch_bounds__(sz_subdocuments_threads_per_block_simt_k)
    sz_subdocuments_large_apply_cdna5_kernel_(sz_subdocuments_large_simt_t large) {
    sz_subdocuments_large_apply_simt_(&large, sz_subdocuments_block_scan_bounded_cdna5_);
}

/** The CDNA5 tier's entry points, walking and scanning through DPP. */
static sz_subdocuments_entry_points_simt_t const sz_subdocuments_entry_points_cdna5_ = {
    (void const *)sz_subdocuments_scan_cdna5_kernel_,
    (void const *)sz_subdocuments_large_drop_cdna5_kernel_,
    (void const *)sz_subdocuments_walk_cdna5_kernel_,
    (void const *)sz_subdocuments_warp_walk_cdna5_kernel_,
    (void const *)sz_subdocuments_warp_walk_cdna5_kernel_,
    (void const *)sz_subdocuments_contains_cdna5_kernel_,
    (void const *)sz_subdocuments_publish_cdna5_kernel_,
    (void const *)sz_subdocuments_route_cdna5_kernel_,
    (void const *)sz_subdocuments_large_lengths_cdna5_kernel_,
    (void const *)sz_subdocuments_large_summary_cdna5_kernel_,
    (void const *)sz_subdocuments_large_count_cdna5_kernel_,
    (void const *)sz_subdocuments_large_check_cdna5_kernel_,
    (void const *)sz_subdocuments_large_tokens_cdna5_kernel_,
    (void const *)sz_subdocuments_large_minima_cdna5_kernel_,
    (void const *)sz_subdocuments_large_parents_cdna5_kernel_,
    (void const *)sz_subdocuments_large_closes_cdna5_kernel_,
    (void const *)sz_subdocuments_large_sums_cdna5_kernel_,
    (void const *)sz_subdocuments_large_offsets_cdna5_kernel_,
    (void const *)sz_subdocuments_large_selectors_cdna5_kernel_,
    (void const *)sz_subdocuments_large_jump_cdna5_kernel_,
    (void const *)sz_subdocuments_large_advance_cdna5_kernel_,
    (void const *)sz_subdocuments_large_walk_cdna5_kernel_,
    (void const *)sz_subdocuments_large_finish_cdna5_kernel_,
    (void const *)sz_subdocuments_large_reduce_cdna5_kernel_,
    (void const *)sz_subdocuments_large_carry_cdna5_kernel_,
    (void const *)sz_subdocuments_large_apply_cdna5_kernel_,
    1,
    sz_cap_cdna5_k,
};

#pragma endregion Entry Points

STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_cdna5(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_engine_init_scoped_rocm_(engine, paths, format, options, malformed_index,
                                                      &sz_subdocuments_entry_points_cdna5_, allocator, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_workspace_cdna5(sz_subdocuments_engine_t const *engine,
                                                            sz_size_t documents_count, sz_size_t documents_bytes,
                                                            sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_cdna5_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_workspace_scoped_rocm_(engine, documents_count, documents_bytes, workspace);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_contains_cdna5(sz_subdocuments_engine_t const *engine,
                                                           sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                           sz_size_t *malformed_index, sz_size_t *overflow,
                                                           void *workspace, sz_size_t workspace_bytes,
                                                           sz_stream_t stream) {
    if (engine->capability != sz_cap_cdna5_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_contains_scoped_rocm_(engine, documents, contained, malformed_index, overflow, workspace,
                                                   workspace_bytes, &sz_subdocuments_entry_points_cdna5_, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_counts_cdna5(sz_subdocuments_engine_t const *engine,
                                                         sz_strings_view_t const *documents, sz_size_t *counts,
                                                         sz_size_t counts_stride, sz_size_t *malformed_index,
                                                         sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_cdna5_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_counts_scoped_rocm_(engine, documents, counts, counts_stride, malformed_index, overflow,
                                                 workspace, workspace_bytes, &sz_subdocuments_entry_points_cdna5_,
                                                 stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_search_cdna5(sz_subdocuments_engine_t const *engine,
                                                         sz_strings_view_t const *documents, sz_match_t *matches,
                                                         sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                         sz_size_t *malformed_index, sz_size_t *overflow,
                                                         void *workspace, sz_size_t workspace_bytes,
                                                         sz_stream_t stream) {
    if (engine->capability != sz_cap_cdna5_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_subdocuments_search_scoped_rocm_(engine, documents, matches, matches_capacity, matches_offsets,
                                                 malformed_index, overflow, workspace, workspace_bytes,
                                                 &sz_subdocuments_entry_points_cdna5_, stream);
    sz_device_leave_rocm_(caller);
    return status;
}
#endif // STRINGZILLA_FAMILY_SUBDOCUMENTS

#endif // STRINGZILLA_TARGET_CDNA5

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_ROCM_CDNA5_
#endif // STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_SUBDOCUMENTS_CDNA5_CUH_
