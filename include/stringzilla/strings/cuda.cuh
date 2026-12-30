/**
 *  @file include/stringzilla/strings/cuda.cuh
 *  @author Ash Vardanian
 *  @date October 4, 2026
 *  @brief CUDA host side of the string collection kernels in <tt>strings/simt.cuh</tt>: the residency
 *      checks, the launches, and the @c _cuda exports.
 *
 *  Every verb reads tapes and writes into the caller's tape, both where the device reaches them,
 *  and only queues work: it measures, scans and decides what fits on the device, in the caller's
 *  workspace, and the device writes every offset, and the malformed report, in stream order.
 *
 *  @sa include/stringzilla/strings/simt.cuh
 *  @sa include/stringzilla/strings/rocm.cuh
 */
#ifndef STRINGZILLA_STRINGS_CUDA_CUH_
#define STRINGZILLA_STRINGS_CUDA_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_CUDA_

#include "stringzilla/cuda.cuh"                // `sz_device_leave_cuda_`
#include "stringzilla/strings/simt.cuh"        // `sz_strings_threads_simt_k`, `sz_strings_lut_simt_t`
#include "stringzilla/utf8_normalize/cuda.cuh" // `sz_utf8_normalize_tables_cuda_`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_CUDA

#if STRINGZILLA_FAMILY_STRINGS
/** @ref sz_strings_scan_offsets_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_scan_offsets_cuda_kernel_(sz_u64_t *offsets, sz_size_t count, sz_size_t const *blocks) {
    sz_strings_scan_offsets_simt_(offsets, count, blocks);
}

/** @ref sz_strings_fit_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_fit_threads_simt_k)
    sz_strings_fit_cuda_kernel_(sz_u64_t *offsets, sz_size_t count, sz_strings_span_t tape,
                                sz_size_t *malformed_index) {
    sz_strings_fit_simt_(offsets, count, tape, malformed_index);
}

/** @ref sz_strings_lengths_simt_ as a CUDA kernel, taking the table a gather maps through. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_lengths_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                    sz_strings_lut_simt_t lut, sz_u64_t *lengths) {
    sz_unused_(lut);
    sz_strings_lengths_simt_(strings, order, count, lengths);
}

/** @ref sz_strings_escape_lengths_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_escape_lengths_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                           sz_escape_kind_t kind, sz_u64_t *lengths) {
    sz_strings_escape_lengths_simt_(strings, order, count, kind, lengths);
}

/** @ref sz_strings_unescape_lengths_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_unescape_lengths_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                             sz_escape_kind_t kind, sz_u64_t *lengths) {
    sz_strings_unescape_lengths_simt_(strings, order, count, kind, lengths);
}

/** @ref sz_strings_escape_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_escape_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                   sz_escape_kind_t kind, sz_u64_t const *offsets, sz_strings_span_t tape) {
    sz_strings_escape_simt_(strings, order, count, kind, offsets, tape);
}

/** @ref sz_strings_unescape_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_unescape_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                     sz_escape_kind_t kind, sz_u64_t const *offsets, sz_strings_span_t tape) {
    sz_strings_unescape_simt_(strings, order, count, kind, offsets, tape);
}

/** @ref sz_strings_gather_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_gather_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                   sz_strings_lut_simt_t lut, sz_u64_t const *offsets, sz_strings_span_t tape) {
    sz_strings_gather_simt_(strings, order, count, lut, offsets, tape);
}

/** @ref sz_strings_lookup_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_lookup_cuda_kernel_(sz_strings_span_t tape, sz_size_t count, sz_strings_lut_simt_t lut) {
    sz_strings_lookup_simt_(tape, count, lut);
}

/** @ref sz_strings_to_rows_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_to_rows_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                    sz_strings_rows_t rows, sz_size_t *longest) {
    sz_strings_to_rows_simt_(strings, order, count, rows, longest);
}

/** @ref sz_strings_normalize_lengths_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_normalize_lengths_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                              sz_utf8_normalize_launch_simt_t launch, sz_u64_t *lengths) {
    sz_strings_normalize_lengths_simt_(strings, order, count, launch.form, lengths, &launch.tables);
}

/** @ref sz_strings_normalize_simt_ as a CUDA kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_normalize_cuda_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                      sz_utf8_normalize_launch_simt_t launch, sz_u64_t const *offsets,
                                      sz_strings_span_t tape) {
    sz_strings_normalize_simt_(strings, order, count, launch.form, offsets, tape, &launch.tables);
}

/** @ref sz_strings_scan_local_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_scan_local_cuda_kernel_(sz_u64_t *offsets, sz_u64_t const *lengths, sz_size_t count, sz_size_t *blocks) {
    sz_strings_scan_local_simt_(offsets, lengths, count, blocks, sz_block_scan_cuda_);
}

/** @ref sz_strings_scan_blocks_simt_ over CUDA's warps. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_scan_blocks_cuda_kernel_(sz_size_t *blocks, sz_size_t block_count, sz_u64_t *offsets, sz_size_t count) {
    sz_strings_scan_blocks_simt_(blocks, block_count, offsets, count, sz_block_scan_cuda_);
}
#endif // STRINGZILLA_FAMILY_STRINGS

/** Answers a sizing query for a verb over @p count strings whose payload needs @p capacity bytes,
 *  once the device of @p stream is one this backend runs on. */
STRINGZILLA_INLINE sz_status_t sz_strings_workspace_cuda_(sz_size_t count, sz_size_t capacity,
                                                          sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                          sz_stream_t stream) {
    int caller = 0;
    if (sz_device_enter_cuda_(stream, &caller) != sz_success_k) return sz_device_memory_mismatch_k;
    sz_device_leave_cuda_(caller);
    sz_size_t const bytes = sz_strings_workspace_bytes_simt_(count);
    *payload_capacity = capacity;
    sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return sz_success_k;
}

#if STRINGZILLA_FAMILY_STRINGS

/** Queues on @p stream a verb writing @p count strings into the caller's @p tape. @p measure takes
 *  the strings, their order and count, the kind, table or launch @p mode points at, and the scratch
 *  in @p workspace; the scan and the fit follow, writing the malformed report, and then @p write
 *  takes the same and the tape, over @p write_threads threads. */
STRINGZILLA_INLINE sz_status_t sz_strings_rewrite_cuda_(void const *measure, void const *write, sz_size_t write_threads,
                                                        sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, void *mode, sz_strings_span_t const *tape,
                                                        sz_size_t *malformed_index, void *workspace,
                                                        sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_strings_view_t launch_strings = *strings;
    sz_strings_span_t launch_tape = *tape;
    sz_size_t launch_count = count;
    sz_size_t blocks_count = sz_size_divide_round_up(count, (sz_size_t)sz_strings_threads_simt_k);
    sz_u64_t *scratch = (sz_u64_t *)workspace;
    sz_size_t *blocks = STRINGZILLA_NULL;
    void *measure_arguments[] = {&launch_strings, &order, &launch_count, mode, &scratch};
    void *local_arguments[] = {&scratch, &scratch, &launch_count, &blocks};
    void *blocks_arguments[] = {&blocks, &blocks_count, &scratch, &launch_count};
    void *offsets_arguments[] = {&scratch, &launch_count, &blocks};
    void *fit_arguments[] = {&scratch, &launch_count, &launch_tape, &malformed_index};
    void *write_arguments[] = {&launch_strings, &order, &launch_count, mode, &scratch, &launch_tape};
    dim3 const grid((unsigned)blocks_count), block(sz_strings_threads_simt_k), single(1);
    sz_status_t status = sz_strings_check_tape_simt_(strings, order, count, tape, malformed_index, workspace,
                                                     workspace_bytes, sz_false_k, sz_memory_accessible_cuda_,
                                                     sz_strings_accessible_cuda_);
    if (status != sz_success_k) return status;
    blocks = (sz_size_t *)(scratch + count + 3);
    if (count && malformed_index) status = sz_fill_cuda_(scratch + count + 1, sizeof(sz_u64_t), 0xFF, stream);
    if (status == sz_success_k && count)
        status = sz_strings_launch_simt_(measure, count, sz_strings_threads_simt_k, measure_arguments, sz_launch_cuda_,
                                         stream);
    if (status == sz_success_k && count)
        status = sz_launch_cuda_((void const *)&sz_strings_scan_local_cuda_kernel_, grid, block, local_arguments, 0,
                                 stream);
    if (status == sz_success_k && count)
        status = sz_launch_cuda_((void const *)&sz_strings_scan_blocks_cuda_kernel_, single, block, blocks_arguments, 0,
                                 stream);
    if (status == sz_success_k && count)
        status = sz_launch_cuda_((void const *)&sz_strings_scan_offsets_cuda_kernel_, grid, block, offsets_arguments, 0,
                                 stream);
    if (status == sz_success_k)
        status = sz_launch_cuda_((void const *)&sz_strings_fit_cuda_kernel_, single, single, fit_arguments, 0, stream);
    if (status == sz_success_k && count)
        status = sz_strings_launch_simt_(write, write_threads, sz_strings_threads_simt_k, write_arguments,
                                         sz_launch_cuda_, stream);
    return status;
}

/** Gathers @p count strings into the caller's @p tape through @p lut: a warp to a string through
 *  @p order, or the bytes of a tape read in its own order across the grid. */
STRINGZILLA_INLINE sz_status_t sz_strings_gather_cuda_(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_strings_lut_simt_t *lut,
                                                       sz_strings_span_t const *tape, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_size_t const threads = order ? sz_size_saturating_mul(count, (sz_size_t)sz_strings_lanes_simt_k)
                                    : sz_max_of_two(tape->payload_bytes, count);
    return sz_strings_rewrite_cuda_((void const *)&sz_strings_lengths_cuda_kernel_,
                                    (void const *)&sz_strings_gather_cuda_kernel_, threads, strings, order, count, lut,
                                    tape, STRINGZILLA_NULL, workspace, workspace_bytes, stream);
}

/** Gathers @p count strings into the caller's @p tape through @p lut, or maps their bytes in place
 *  across the grid when @p strings is that very tape read in its own order. */
STRINGZILLA_INLINE sz_status_t sz_strings_map_cuda_(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_lut_simt_t *lut,
                                                    sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream) {
    if (order || !sz_strings_aliases_(strings, tape))
        return sz_strings_gather_cuda_(strings, order, count, lut, tape, workspace, workspace_bytes, stream);
    sz_strings_span_t launch_tape = *tape;
    sz_size_t launch_count = count;
    void *arguments[] = {&launch_tape, &launch_count, lut};
    sz_status_t const status = sz_strings_check_tape_simt_(strings, order, count, tape, STRINGZILLA_NULL, workspace,
                                                           workspace_bytes, sz_true_k, sz_memory_accessible_cuda_,
                                                           sz_strings_accessible_cuda_);
    if (status != sz_success_k) return status;
    sz_size_t const threads = count ? sz_max_of_two(tape->payload_bytes, (sz_size_t)1) : 1;
    return sz_strings_launch_simt_((void const *)&sz_strings_lookup_cuda_kernel_, threads, sz_strings_threads_simt_k,
                                   arguments, sz_launch_cuda_, stream);
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    sz_strings_lut_simt_t identity;
    for (sz_size_t byte = 0; byte != 256; ++byte) identity.bytes[byte] = (sz_u8_t)byte;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_gather_cuda_(strings, order, count, &identity, tape, workspace, workspace_bytes, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_to_rows_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_to_rows_launch_simt_(strings, order, count, rows, longest,
                                             (void const *)&sz_strings_to_rows_cuda_kernel_, sz_memory_accessible_cuda_,
                                             sz_strings_accessible_cuda_, sz_fill_cuda_, sz_launch_cuda_, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_escape_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_rewrite_cuda_((void const *)&sz_strings_escape_lengths_cuda_kernel_,
                                      (void const *)&sz_strings_escape_cuda_kernel_, count, strings, order, count,
                                      &kind, tape, STRINGZILLA_NULL, workspace, workspace_bytes, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_unescape_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    if (!malformed_index) return sz_unexpected_dimensions_k;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_rewrite_cuda_((void const *)&sz_strings_unescape_lengths_cuda_kernel_,
                                      (void const *)&sz_strings_unescape_cuda_kernel_, count, strings, order, count,
                                      &kind, tape, malformed_index, workspace, workspace_bytes, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_lookup_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    sz_strings_lut_simt_t table;
    memcpy(table.bytes, lut, sizeof(table.bytes));
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_map_cuda_(strings, order, count, &table, tape, workspace, workspace_bytes, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_normalize_cuda(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    sz_utf8_normalize_launch_simt_t launch;
    sz_status_t status = sz_device_enter_cuda_(stream, &caller);
    if (status != sz_success_k) return status;
    launch.form = form;
    sz_utf8_normalize_tables_cuda_(stream, &launch.tables);
    status = sz_strings_rewrite_cuda_((void const *)&sz_strings_normalize_lengths_cuda_kernel_,
                                      (void const *)&sz_strings_normalize_cuda_kernel_, count, strings, order, count,
                                      &launch, tape, STRINGZILLA_NULL, workspace, workspace_bytes, stream);
    sz_device_leave_cuda_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_cuda(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_stream_t stream) {
    return sz_strings_workspace_cuda_(count, bytes, payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_cuda(sz_size_t count, sz_size_t bytes,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_stream_t stream) {
    return sz_strings_workspace_cuda_(count, bytes, payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_escape_workspace_cuda(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_stream_t stream) {
    return sz_strings_workspace_cuda_(count, sz_strings_escape_capacity_(count, bytes, kind), payload_capacity,
                                      workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_cuda(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_stream_t stream) {
    return sz_strings_workspace_cuda_(count, bytes, payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_cuda(sz_size_t count, sz_size_t bytes, sz_normal_form_t form,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_stream_t stream) {
    return sz_strings_workspace_cuda_(count, sz_utf8_normalize_target_capacity(bytes, form), payload_capacity,
                                      workspace, stream);
}
#endif // STRINGZILLA_FAMILY_STRINGS

#endif // STRINGZILLA_TARGET_CUDA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_CUDA_
#endif // STRINGZILLA_STRINGS_CUDA_CUH_
