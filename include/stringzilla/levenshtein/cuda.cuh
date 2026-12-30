/**
 *  @file include/stringzilla/levenshtein/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief CUDA host side of Levenshtein distances: the staging of the byte planes, the @c _cuda
 *      exports, and the steps and figures of the device that the launches of
 *      <tt>levenshtein/simt.cuh</tt> take.
 *
 *  Everything but the CUDA tier's own entry points and exports serves the Blackwell tier too, whose
 *  warped blocks take over the tiles of blocks not yet started.
 *
 *  @sa include/stringzilla/levenshtein/simt.cuh
 *  @sa include/stringzilla/levenshtein/blackwell.cuh
 *  @sa include/stringzilla/levenshtein/rocm.cuh
 */
#ifndef STRINGZILLA_LEVENSHTEIN_CUDA_CUH_
#define STRINGZILLA_LEVENSHTEIN_CUDA_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_CUDA_

#include "stringzilla/cuda.cuh"             // `sz_lanes_broadcast_cuda_`
#include "stringzilla/levenshtein/simt.cuh" // `sz_levenshtein_long_arguments_simt_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Entry Points

/** Candidates per warp one block's tile holds on a warped rung: one, its grid as wide as the batch,
 *  as the device then balances whole warps across its multiprocessors. */
enum { sz_levenshtein_warp_tile_rounds_cuda_k = 1 };

/** Threads one tiled block runs: a tile-column per warp. */
enum { sz_levenshtein_tiled_threads_per_block_cuda_k = sz_levenshtein_tiled_warps_per_block_simt_k * 32 };

/**
 *  @brief Publishes that @p tile_column finished the tile-row @p counter belongs to, releasing
 *      the frontier writes before it.
 *
 *  The release is spelled in PTX because the library's C tiers cannot reach @c cuda::atomic_ref,
 *  and because the alternative - a @c __threadfence next to a @c volatile store - orders every
 *  prior access of the thread where one location's release is all the protocol needs, and costs a
 *  membar this form does not. Only the lane that wrote the frontier calls it, so the release orders
 *  its own stores and nothing has to argue about what a warp barrier carries across lanes.
 */
STRINGZILLA_DEVICE void sz_levenshtein_publish_cuda_(sz_u32_t *counter, sz_u32_t tile_column) {
    sz_u32_t const published = tile_column + 1u;
    asm volatile("st.release.gpu.u32 [%0], %1;" : : "l"(counter), "r"(published) : "memory");
}

/**
 *  @brief Spins until @p tile_column finished the tile-row @p counter belongs to, acquiring
 *      its frontier writes.
 *
 *  Every lane of the warp polls, not just one: the warp's loads of a single address collapse into
 *  one transaction, so the traffic is a lane-0 poll's, and each lane's own acquire orders each
 *  lane's own reads.
 */
STRINGZILLA_DEVICE void sz_levenshtein_await_cuda_(sz_u32_t const *counter, sz_u32_t tile_column) {
    sz_u32_t observed = 0;
    do asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(observed) : "l"(counter) : "memory");
    while (observed <= tile_column);
}

#pragma endregion Entry Points

#pragma region Myers Engine

/**
 *  @brief Stages the batch's query texts where the device reads them and builds every
 *      byte plane there.
 *  @note Joins @p stream, which is what lets the staging be released; only an init is allowed to.
 */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_build_masks_cuda_(sz_levenshtein_engine_t *engine,
                                                                sz_strings_view_t const *queries, void const *kernel,
                                                                sz_stream_t stream) {
    if (!queries->count) return sz_success_k;
    sz_allocator_t const host = engine->tables.allocator;
    sz_size_t const staged_bytes = queries->count * sizeof(sz_string_view_t) +
                                   sz_levenshtein_texts_bytes_simt_(queries);
    sz_ptr_t const staged = (sz_ptr_t)host.allocate(staged_bytes, host.handle, stream);
    if (!staged) return sz_bad_alloc_k;
    sz_ptr_t const staged_device = (sz_ptr_t)sz_allocate_device_cuda_(staged_bytes, STRINGZILLA_NULL, stream);
    if (!staged_device) {
        host.free(staged, staged_bytes, host.handle, stream);
        return sz_bad_alloc_k;
    }
    sz_levenshtein_stage_texts_simt_(queries, staged, staged_device);

    sz_levenshtein_engine_t const device_engine = sz_levenshtein_engine_on_device_(engine);
    sz_size_t const masks_bytes = engine->masks_offsets[engine->count] * sizeof(sz_u64_t);
    sz_status_t status = sz_copy_cuda_(staged_device, staged, staged_bytes, stream);
    if (status == sz_success_k) status = sz_fill_cuda_((void *)device_engine.masks, masks_bytes, 0, stream);
    if (status == sz_success_k)
        status = sz_levenshtein_launch_masks_simt_(device_engine, (sz_string_view_t const *)staged_device, kernel,
                                                   sz_launch_cuda_, stream);
    // Both stagings outlive the builder only as long as the join below takes, even after a refusal.
    sz_status_t const joined = sz_stream_synchronize_cuda_(stream);
    if (status == sz_success_k) status = joined;
    sz_free_device_cuda_(staged_device, staged_bytes, STRINGZILLA_NULL, stream);
    host.free(staged, staged_bytes, host.handle, stream);
    return status;
}

/** Prepares @p queries on the device the caller already made current, for the tier whose
 *  @p entry_points the rounds will launch, which is every step of
 *  @c sz_levenshtein_engine_init_scoped_cuda_ but the device scope. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_init_cuda_(sz_levenshtein_engine_t *engine,
                                                                sz_strings_view_t const *queries,
                                                                sz_levenshtein_symbol_t symbol,
                                                                sz_levenshtein_entry_points_simt_t const *entry_points,
                                                                sz_allocator_t *allocator, sz_stream_t stream) {
    sz_status_t status = sz_levenshtein_engine_prepare_simt_(
        engine, queries, symbol, entry_points, allocator, sz_device_multiprocessors_cuda_(),
        sz_device_threads_per_multiprocessor_cuda_(), sz_levenshtein_tiled_threads_per_block_cuda_k,
        sz_block_size_cuda_, sz_resident_blocks_cuda_, stream);
    if (status != sz_success_k) return status;
    sz_levenshtein_head_simt_t *const head = (sz_levenshtein_head_simt_t *)engine->tables.host;
    if (head->tiled_cooperative && !sz_device_attribute_cuda_(cudaDevAttrCooperativeLaunch))
        head->tiled_cooperative = sz_false_k;
    status = sz_engine_mirror_cuda_(&engine->tables, stream);
    if (status != sz_success_k) {
        sz_levenshtein_engine_free_(engine, stream);
        return status;
    }
    if (symbol != sz_levenshtein_runes_k)
        status = sz_levenshtein_build_masks_cuda_(engine, queries, entry_points->masks, stream);
    if (status != sz_success_k) {
        sz_free_device_cuda_(engine->tables.device, engine->tables.bytes, STRINGZILLA_NULL, stream);
        sz_levenshtein_engine_free_(engine, stream);
    }
    return status;
}

STRINGZILLA_INLINE sz_status_t sz_levenshtein_engine_init_scoped_cuda_(
    sz_levenshtein_engine_t *engine, sz_strings_view_t const *queries, sz_levenshtein_symbol_t symbol,
    sz_levenshtein_entry_points_simt_t const *entry_points, sz_allocator_t *allocator, sz_stream_t stream) {
    int caller = 0;
    sz_levenshtein_engine_t built;
    memset(&built, 0, sizeof(built));
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_levenshtein_engine_init_cuda_(&built, queries, symbol, entry_points, allocator, stream);
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) *engine = built;
    return status;
}

/** Sizes a round's workspace on the device @p stream names, which must reach @p engine . */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_distances_workspace_scoped_cuda_(sz_levenshtein_engine_t const *engine,
                                                                               sz_size_t candidates_count,
                                                                               sz_workspace_t *workspace,
                                                                               sz_stream_t stream) {
    int caller = 0;
    sz_size_t order_bytes, bytes;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_memory_accessible_cuda_(engine->tables.device, engine->tables.bytes)
                 ? sz_levenshtein_workspace_simt_(engine, candidates_count, &order_bytes, &bytes)
                 : sz_device_memory_mismatch_k;
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return status;
}

/** Checks one round over the tier's @p entry_points and enqueues it on the device of @p stream. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_distances_scoped_cuda_(
    sz_levenshtein_engine_t const *engine, sz_strings_view_t const *candidates, sz_size_t *distances,
    sz_size_t distances_stride, sz_size_t bound, void *workspace, sz_size_t workspace_bytes,
    sz_levenshtein_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    int caller = 0;
    sz_size_t distances_stride_entries, order_bytes;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_levenshtein_distances_check_simt_(engine, candidates, distances, distances_stride, workspace,
                                                  workspace_bytes, sz_memory_accessible_cuda_,
                                                  sz_strings_accessible_cuda_, &distances_stride_entries, &order_bytes);
    if (status == sz_success_k)
        status = sz_levenshtein_distances_launch_simt_(
            engine, candidates, distances, distances_stride_entries, bound, workspace, order_bytes, entry_points,
            sz_device_multiprocessors_cuda_() * sz_device_threads_per_multiprocessor_cuda_(),
            sz_levenshtein_warp_tile_rounds_cuda_k, sz_fill_cuda_, sz_launch_cuda_, sz_launch_cooperative_cuda_,
            stream);
    sz_device_leave_cuda_(caller);
    return status;
}

#pragma endregion Myers Engine

#if STRINGZILLA_TARGET_CUDA
#if STRINGZILLA_FAMILY_LEVENSHTEIN

/*  Threaded byte rung: one entry point per word count, each passing its own literal, so every query
 *  length gets its own register budget - thirty-eight registers at one word against ninety-six at
 *  sixteen, which one kernel for every word count would have to spend on every launch. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w1_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 1,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w2_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 2,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w3_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 3,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w4_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 4,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w5_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 5,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w6_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 6,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w7_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 7,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w8_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 8,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w9_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 9,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w10_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 10,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w11_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 11,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w12_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 12,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w13_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 13,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w14_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 14,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w15_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 15,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_w16_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 16,
                              sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

/*  Threaded rune rung: one entry point per word count, for the reason the byte rung states: a word
 *  count the compiler cannot see spills the verticals to local memory. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w1_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 1,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w2_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 2,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w3_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 3,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w4_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 4,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w5_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 5,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w6_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 6,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w7_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 7,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w8_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 8,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w9_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 9,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w10_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 10,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w11_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 11,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w12_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 12,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w13_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 13,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w14_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 14,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w15_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 15,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_w16_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound, sz_size_t const *candidate_order) {
    sz_levenshtein_walk_utf8_simt_(engine, order, candidates, distances, distances_stride, bound, candidate_order, 16,
                                   sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

/*  Narrow byte rungs: one entry point per lane width, each passing its own literals, as a width the
 *  compiler cannot see turns the lane arrays into local memory. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_u8x4_cuda_kernel_(sz_levenshtein_engine_t engine, sz_u32_t const *order,
                                               sz_strings_view_t candidates, sz_size_t *distances,
                                               sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_lanes_simt_(engine, order, candidates, distances, distances_stride, bound, 8, 4);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_u16x2_cuda_kernel_(sz_levenshtein_engine_t engine, sz_u32_t const *order,
                                                sz_strings_view_t candidates, sz_size_t *distances,
                                                sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_lanes_simt_(engine, order, candidates, distances, distances_stride, bound, 16, 2);
}

/** @ref sz_levenshtein_masks_simt_ , one block per query. */
static __global__ void __launch_bounds__(sz_levenshtein_masks_threads_simt_k)
    sz_levenshtein_masks_cuda_kernel_(sz_levenshtein_engine_t engine, sz_string_view_t const *texts, sz_size_t first) {
    sz_levenshtein_masks_simt_(engine, texts, first);
}

/** @ref sz_levenshtein_length_counts_simt_ over a resident wave of blocks. */
static __global__ void __launch_bounds__(sz_levenshtein_length_keys_simt_k)
    sz_levenshtein_length_counts_cuda_kernel_(sz_strings_view_t candidates, sz_size_t *counts) {
    sz_levenshtein_length_counts_simt_(candidates, counts);
}

/** @ref sz_levenshtein_length_offsets_simt_ in one block. */
static __global__ void __launch_bounds__(sz_levenshtein_length_keys_simt_k)
    sz_levenshtein_length_offsets_cuda_kernel_(sz_size_t *counts) {
    sz_levenshtein_length_offsets_simt_(counts, sz_block_scan_bounded_cuda_);
}

/** @ref sz_levenshtein_length_scatter_simt_ ranking a warp's lanes on one key with one atomic. */
static __global__ void __launch_bounds__(sz_levenshtein_length_keys_simt_k)
    sz_levenshtein_length_scatter_cuda_kernel_(sz_strings_view_t candidates, sz_size_t *cursors,
                                               sz_size_t *candidate_order) {
    sz_levenshtein_length_scatter_simt_(candidates, cursors, candidate_order, sz_u32_increment_cuda_);
}

/** @ref sz_levenshtein_long_simt_ , one thread per pair. */
static __global__ void __launch_bounds__(sz_levenshtein_long_threads_simt_k)
    sz_levenshtein_long_cuda_kernel_(sz_levenshtein_engine_t engine, sz_strings_view_t candidates, sz_size_t *distances,
                                     sz_ptr_t workspace, sz_levenshtein_long_arguments_simt_t batch) {
    sz_levenshtein_long_simt_(engine, candidates, distances, workspace, batch);
}

/*  Warped byte rung: one entry point per words-per-lane. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w1_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 1,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w2_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 2,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w3_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 3,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w4_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 4,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w5_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 5,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w6_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 6,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w7_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 7,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_warp_w8_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 8,
                                   sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                   sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

/*  Warped rune rung: one entry point per words-per-lane. */
static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w1_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 1,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w2_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 2,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w3_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 3,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w4_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 4,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w5_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 5,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w6_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 6,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w7_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 7,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__ void __launch_bounds__(sz_levenshtein_candidates_per_block_max_simt_k)
    sz_levenshtein_distances_utf8_warp_w8_cuda_kernel_( //
        sz_levenshtein_engine_t engine, sz_u32_t const *order, sz_strings_view_t candidates, sz_size_t *distances,
        sz_size_t distances_stride, sz_size_t bound) {
    sz_levenshtein_walk_utf8_warp_simt_(engine, order, candidates, distances, distances_stride, bound, 8,
                                        sz_group_shuffle_up_cuda_, sz_group_shuffle_index_cuda_, STRINGZILLA_NULL,
                                        sz_lanes_broadcast_cuda_, sz_tile_queue_open_simt_, sz_tile_queue_draw_simt_);
}

static __global__
__launch_bounds__(sz_levenshtein_tiled_threads_per_block_cuda_k) void sz_levenshtein_tiled_batch_cuda_kernel_(
    sz_levenshtein_engine_t engine, sz_strings_view_t candidates, sz_size_t *distances, sz_ptr_t workspace,
    sz_levenshtein_long_arguments_simt_t batch) {
    sz_levenshtein_tiled_batch_simt_(engine, candidates, distances, workspace, batch, sz_levenshtein_lanes_simt_k,
                                     sz_shuffle_up_cuda_, sz_levenshtein_publish_cuda_, sz_levenshtein_await_cuda_);
}

/** The CUDA tier's entry points, whose blocks each run their own tile. */
static sz_levenshtein_entry_points_simt_t const sz_levenshtein_entry_points_cuda_ = {
    {
        (void const *)sz_levenshtein_distances_w1_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w2_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w3_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w5_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w6_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w7_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w8_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w9_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w10_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w11_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w12_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w13_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w14_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w15_cuda_kernel_,
        (void const *)sz_levenshtein_distances_w16_cuda_kernel_,
    },
    {
        (void const *)sz_levenshtein_distances_utf8_w1_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w2_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w3_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w5_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w6_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w7_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w8_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w9_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w10_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w11_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w12_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w13_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w14_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w15_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_w16_cuda_kernel_,
    },
    {
        (void const *)sz_levenshtein_distances_warp_w1_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w2_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w3_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w5_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w6_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w7_cuda_kernel_,
        (void const *)sz_levenshtein_distances_warp_w8_cuda_kernel_,
    },
    {
        (void const *)sz_levenshtein_distances_utf8_warp_w1_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w2_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w3_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w5_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w6_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w7_cuda_kernel_,
        (void const *)sz_levenshtein_distances_utf8_warp_w8_cuda_kernel_,
    },
    (void const *)sz_levenshtein_tiled_batch_cuda_kernel_,
    {
        (void const *)sz_levenshtein_distances_u8x4_cuda_kernel_,
        (void const *)sz_levenshtein_distances_u16x2_cuda_kernel_,
    },
    (void const *)sz_levenshtein_long_cuda_kernel_,
    (void const *)sz_levenshtein_masks_cuda_kernel_,
    (void const *)sz_levenshtein_length_counts_cuda_kernel_,
    (void const *)sz_levenshtein_length_offsets_cuda_kernel_,
    (void const *)sz_levenshtein_length_scatter_cuda_kernel_,
    sz_cap_cuda_k,
};

STRINGZILLA_API sz_status_t sz_levenshtein_engine_init_cuda(sz_levenshtein_engine_t *engine,
                                                            sz_strings_view_t const *queries,
                                                            sz_levenshtein_symbol_t symbol, sz_allocator_t *allocator,
                                                            sz_stream_t stream) {
    return sz_levenshtein_engine_init_scoped_cuda_(engine, queries, symbol, &sz_levenshtein_entry_points_cuda_,
                                                   allocator, stream);
}

STRINGZILLA_API sz_status_t sz_levenshtein_distances_workspace_cuda(sz_levenshtein_engine_t const *engine,
                                                                    sz_size_t candidates_count,
                                                                    sz_size_t candidates_bytes,
                                                                    sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    sz_unused_(candidates_bytes);
    return sz_levenshtein_distances_workspace_scoped_cuda_(engine, candidates_count, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_levenshtein_distances_cuda(sz_levenshtein_engine_t const *engine,
                                                          sz_strings_view_t const *candidates,
                                                          sz_size_t const *symbol_counts, sz_size_t const *order,
                                                          sz_size_t bound, sz_size_t *distances,
                                                          sz_size_t distances_stride, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    sz_unused_(symbol_counts), sz_unused_(order);
    return sz_levenshtein_distances_scoped_cuda_(engine, candidates, distances, distances_stride, bound, workspace,
                                                 workspace_bytes, &sz_levenshtein_entry_points_cuda_, stream);
}
#endif // STRINGZILLA_FAMILY_LEVENSHTEIN

#endif // STRINGZILLA_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_LEVENSHTEIN_CUDA_CUH_
