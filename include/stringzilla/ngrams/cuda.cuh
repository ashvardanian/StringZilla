/**
 *  @file include/stringzilla/ngrams/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 3, 2026
 *  @brief CUDA host side of N-grams: the steps and figures of the device that the launches of
 *      <tt>ngrams/simt.cuh</tt> take, and the @c _cuda exports.
 *
 *  The tables are filled by the host, as filing a few thousand N-grams per query is no launch's
 *  worth and the host already hashes them for every other tier.
 *
 *  Everything but the CUDA tier's own kernels and exports serves the Ampere and Blackwell tiers
 *  too, which launch their own kernels through the same host side.
 *
 *  @sa include/stringzilla/ngrams/simt.cuh
 *  @sa include/stringzilla/ngrams/ampere.cuh
 *  @sa include/stringzilla/ngrams/blackwell.cuh
 *  @sa include/stringzilla/ngrams/rocm.cuh
 */
#ifndef STRINGZILLA_NGRAMS_CUDA_CUH_
#define STRINGZILLA_NGRAMS_CUDA_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_CUDA_

#include "stringzilla/cuda.cuh"        // `sz_memory_accessible_cuda_`
#include "stringzilla/ngrams/simt.cuh" // `sz_ngrams_sketches_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

/** Candidates one block's tile holds, a warp scoring one at a time, and the threads of the block,
 *  at most, which each tier's kernel compiles to beside its blocks per multiprocessor. */
enum { sz_ngrams_candidates_per_block_cuda_k = 128 };

/** Blocks one multiprocessor keeps resident, which caps the walk at 64 registers where it would
 *  take 72. A register budget per multiprocessor, so it holds on any count of them and on MIG
 *  slices alike; eight is what every code this tier compiles holds, Turing's 1,024 threads
 *  included, and the Blackwell tier keeps twelve. */
enum { sz_ngrams_blocks_per_multiprocessor_cuda_k = 8 };

/** Prepares the tables on the device the caller already made current, for the tier whose @p kernel
 *  the rounds will launch and whose @p capability the engine records, which is every step of
 *  @ref sz_ngrams_engine_init_scoped_cuda_ but the device scope. */
STRINGZILLA_INLINE sz_status_t sz_ngrams_engine_init_cuda_(sz_ngrams_engine_t *engine, sz_strings_view_t const *queries,
                                                           sz_size_t const *window_widths,
                                                           sz_size_t window_widths_count, void const *kernel,
                                                           sz_capability_t capability, sz_allocator_t *allocator,
                                                           sz_stream_t stream) {
    sz_status_t status = sz_ngrams_engine_prepare_simt_(
        engine, queries, window_widths, window_widths_count, kernel, allocator, sz_ngrams_candidates_per_block_cuda_k,
        sz_device_multiprocessors_cuda_(), sz_device_shared_bytes_per_block_cuda_(), sz_block_size_cuda_,
        sz_resident_blocks_cuda_, stream);
    if (status != sz_success_k) return status;
    engine->capability = capability;
    status = sz_engine_mirror_cuda_(&engine->tables, stream);
    if (status != sz_success_k) sz_ngrams_engine_free_(engine, stream);
    return status;
}

/**
 *  @brief Prepares every query of @p queries into one block on the device of @p stream and
 *      resolves the launch geometry.
 *
 *  The prefixes that feed the tables are host working space no kernel ever reads, so they come from
 *  the host allocator rather than from @p allocator .
 *
 *  @param[in] queries Read on the @b host , so in any layout, unlike a round's candidates; null or
 *      empty for an engine that only sketches.
 *  @param[in] candidates_budget Ignored, as rounds keep no per-candidate state on this backend.
 *  @param[in] kernel The tier's overlaps kernel, which the launch geometry is resolved for.
 *  @param[in] capability The tier's capability, which the engine records.
 *  @param[in] allocator Source of the block the host fills, or @c STRINGZILLA_NULL for the heap.
 *  @param[in] stream Names the device; the host fills the tables and the call queues their copy
 *      into the stream's device memory, which the kernels read.
 *  @return @c sz_success_k , @c sz_unexpected_dimensions_k for widths the host refuses or a query
 *      whose hit words outgrow a warp's shared memory, @c sz_bad_alloc_k when either block cannot
 *      be taken, or @c sz_missing_gpu_k for a missing device.
 *  @sa sz_ngrams_engine_init
 */
STRINGZILLA_INLINE sz_status_t sz_ngrams_engine_init_scoped_cuda_(
    sz_ngrams_engine_t *engine, sz_strings_view_t const *queries, sz_size_t const *window_widths,
    sz_size_t window_widths_count, sz_size_t candidates_budget, void const *kernel, sz_capability_t capability,
    sz_allocator_t *allocator, sz_stream_t stream) {
    int caller = 0;
    sz_ngrams_engine_t built;
    sz_unused_(candidates_budget);
    memset(&built, 0, sizeof(built));
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_ngrams_engine_init_cuda_(&built, queries, window_widths, window_widths_count, kernel, capability,
                                         allocator, stream);
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) *engine = built;
    return status;
}

/**
 *  @brief The tier's @p kernel of @ref sz_ngrams_overlaps on the engine's device.
 *  @pre @p candidates is a tape the device reaches.
 *  @return @c sz_success_k , @c sz_device_memory_mismatch_k when the engine, the shares or the
 *      candidates are memory the device of @p stream cannot reach, or @c sz_device_code_mismatch_k
 *      when the launch itself is refused.
 *  @note Enqueues on @p stream and returns; the caller joins it before reading @p shares .
 */
STRINGZILLA_INLINE sz_status_t sz_ngrams_overlaps_scoped_cuda_(sz_ngrams_engine_t const *engine,
                                                               sz_strings_view_t const *candidates, sz_f32_t radius,
                                                               sz_f32_t *shares, sz_size_t shares_query_stride,
                                                               sz_size_t shares_candidate_stride, void const *kernel,
                                                               sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_ngrams_overlaps_launch_simt_(engine, candidates, radius, shares, shares_query_stride,
                                             shares_candidate_stride, kernel, sz_memory_accessible_cuda_,
                                             sz_strings_accessible_cuda_, sz_launch_cuda_, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

/**
 *  @brief The tier's @p kernel of @ref sz_ngrams_sketches on the engine's device.
 *  @pre @p texts is a tape the device reaches.
 *  @return @c sz_success_k , @c sz_unexpected_dimensions_k for no slots, a stride under them or
 *      ranks past one block's shared memory, @c sz_device_memory_mismatch_k when the engine, the
 *      sketches or the texts are memory the device of @p stream cannot reach, or
 *      @c sz_device_code_mismatch_k when the launch itself is refused.
 *  @note Enqueues on @p stream and returns; the caller joins it before reading @p sketches .
 */
STRINGZILLA_INLINE sz_status_t sz_ngrams_sketches_scoped_cuda_(sz_ngrams_engine_t const *engine,
                                                               sz_strings_view_t const *texts, sz_size_t slots,
                                                               sz_u8_t *sketches, sz_size_t sketches_stride,
                                                               void const *kernel, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_ngrams_sketches_launch_simt_(engine, texts, slots, sketches, sketches_stride, kernel,
                                             sz_memory_accessible_cuda_, sz_strings_accessible_cuda_, sz_launch_cuda_,
                                             stream);
    sz_device_leave_cuda_(caller);
    return status;
}

/** Fills @p workspace for either verb of @p engine, which takes none, once the device of @p stream
 *  reaches the engine's block, as the verbs require. */
STRINGZILLA_INLINE sz_status_t sz_ngrams_workspace_scoped_cuda_(sz_ngrams_engine_t const *engine,
                                                                sz_workspace_t *workspace, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_memory_accessible_cuda_(engine->tables.device, engine->tables.bytes) ? sz_success_k
                                                                                     : sz_device_memory_mismatch_k;
    sz_device_leave_cuda_(caller);
    if (status == sz_success_k) sz_workspace_fill_device_(workspace, 0, 0, 0);
    return status;
}

#if STRINGZILLA_TARGET_CUDA
#if STRINGZILLA_FAMILY_NGRAMS

static __global__ __launch_bounds__(sz_ngrams_candidates_per_block_cuda_k,
                                    sz_ngrams_blocks_per_multiprocessor_cuda_k) void sz_ngrams_overlaps_cuda_kernel_( //
    sz_ngrams_engine_t engine, sz_strings_view_t candidates, sz_f32_t *shares, sz_size_t shares_query_stride,
    sz_size_t shares_candidate_stride, sz_size_t staged_slots_count, sz_size_t hit_words_per_warp,
    sz_u32_t misses_bound) {
    sz_simt_group_t const group = {32,
                                   threadIdx.x & 31u,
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
    sz_ngrams_overlaps_simt_(engine, candidates, shares, shares_query_stride, shares_candidate_stride,
                             staged_slots_count, hit_words_per_warp, misses_bound, &group);
}

static __global__ __launch_bounds__(sz_ngrams_sketch_threads_per_block_simt_k) void sz_ngrams_sketches_cuda_kernel_( //
    sz_size_t const *widths, sz_size_t widths_count, sz_strings_view_t texts, sz_size_t slots, sz_u8_t *sketches,
    sz_size_t sketches_stride) {
    sz_ngrams_sketches_simt_(widths, widths_count, texts, slots, sketches, sketches_stride);
}

STRINGZILLA_API sz_status_t sz_ngrams_engine_init_cuda(sz_ngrams_engine_t *engine, sz_strings_view_t const *queries,
                                                       sz_size_t const *window_widths, sz_size_t window_widths_count,
                                                       sz_size_t candidates_budget, sz_allocator_t *allocator,
                                                       sz_stream_t stream) {
    return sz_ngrams_engine_init_scoped_cuda_(engine, queries, window_widths, window_widths_count, candidates_budget,
                                              (void const *)sz_ngrams_overlaps_cuda_kernel_, sz_cap_cuda_k, allocator,
                                              stream);
}

STRINGZILLA_API sz_status_t sz_ngrams_overlaps_workspace_cuda(sz_ngrams_engine_t const *engine,
                                                              sz_size_t candidates_count, sz_size_t candidates_bytes,
                                                              sz_workspace_t *workspace, sz_stream_t stream) {
    sz_unused_(candidates_count), sz_unused_(candidates_bytes);
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_ngrams_workspace_scoped_cuda_(engine, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_ngrams_sketches_workspace_cuda(sz_ngrams_engine_t const *engine, sz_size_t texts_count,
                                                              sz_size_t texts_bytes, sz_size_t slots,
                                                              sz_workspace_t *workspace, sz_stream_t stream) {
    sz_unused_(texts_count), sz_unused_(texts_bytes), sz_unused_(slots);
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_ngrams_workspace_scoped_cuda_(engine, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_ngrams_overlaps_cuda(sz_ngrams_engine_t const *engine,
                                                    sz_strings_view_t const *candidates, sz_f32_t radius,
                                                    sz_f32_t *shares, sz_size_t shares_query_stride,
                                                    sz_size_t shares_candidate_stride, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(workspace), sz_unused_(workspace_bytes);
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_ngrams_overlaps_scoped_cuda_(engine, candidates, radius, shares, shares_query_stride,
                                           shares_candidate_stride, (void const *)sz_ngrams_overlaps_cuda_kernel_,
                                           stream);
}

STRINGZILLA_API sz_status_t sz_ngrams_sketches_cuda(sz_ngrams_engine_t const *engine, sz_strings_view_t const *texts,
                                                    sz_size_t slots, sz_u8_t *sketches, sz_size_t sketches_stride,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(workspace), sz_unused_(workspace_bytes);
    if (engine->capability != sz_cap_cuda_k) return sz_device_code_mismatch_k;
    return sz_ngrams_sketches_scoped_cuda_(engine, texts, slots, sketches, sketches_stride,
                                           (void const *)sz_ngrams_sketches_cuda_kernel_, stream);
}
#endif // STRINGZILLA_FAMILY_NGRAMS

#endif // STRINGZILLA_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_NGRAMS_CUDA_CUH_
