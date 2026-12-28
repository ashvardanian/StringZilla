/**
 *  @file include/stringzilla/strings/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 4, 2026
 *  @brief ROCm host side of the string collection kernels in <tt>strings/simt.cuh</tt>: the residency
 *      checks, the launches, and the @c _rocm exports.
 *
 *  Every verb reads tapes and writes into the caller's tape, both where the device reaches them,
 *  and only queues work: it measures, scans and decides what fits on the device, in the caller's
 *  workspace, and the device writes every offset, and the malformed report, in stream order.
 *
 *  @sa include/stringzilla/strings/simt.cuh
 *  @sa include/stringzilla/strings/cuda.cuh
 */
#ifndef STRINGZILLA_STRINGS_ROCM_CUH_
#define STRINGZILLA_STRINGS_ROCM_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_ROCM_

#include "stringzilla/rocm.cuh"                // `sz_device_leave_rocm_`
#include "stringzilla/strings/simt.cuh"        // `sz_strings_threads_simt_k`, `sz_strings_lut_simt_t`
#include "stringzilla/utf8_normalize/rocm.cuh" // `sz_utf8_normalize_tables_rocm_`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_ROCM

#if STRINGZILLA_FAMILY_STRINGS
/** @ref sz_strings_scan_offsets_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_scan_offsets_rocm_kernel_(sz_u64_t *offsets, sz_size_t count, sz_size_t const *blocks) {
    sz_strings_scan_offsets_simt_(offsets, count, blocks);
}

/** @ref sz_strings_fit_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_fit_threads_simt_k)
    sz_strings_fit_rocm_kernel_(sz_u64_t *offsets, sz_size_t count, sz_strings_span_t tape,
                                sz_size_t *malformed_index) {
    sz_strings_fit_simt_(offsets, count, tape, malformed_index);
}

/** @ref sz_strings_lengths_simt_ as a ROCM kernel, taking the table a gather maps through. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_lengths_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                    sz_strings_lut_simt_t lut, sz_u64_t *lengths) {
    sz_unused_(lut);
    sz_strings_lengths_simt_(strings, order, count, lengths);
}

/** @ref sz_strings_escape_lengths_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_escape_lengths_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                           sz_escape_kind_t kind, sz_u64_t *lengths) {
    sz_strings_escape_lengths_simt_(strings, order, count, kind, lengths);
}

/** @ref sz_strings_unescape_lengths_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_unescape_lengths_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                             sz_escape_kind_t kind, sz_u64_t *lengths) {
    sz_strings_unescape_lengths_simt_(strings, order, count, kind, lengths);
}

/** @ref sz_strings_escape_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_escape_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                   sz_escape_kind_t kind, sz_u64_t const *offsets, sz_strings_span_t tape) {
    sz_strings_escape_simt_(strings, order, count, kind, offsets, tape);
}

/** @ref sz_strings_unescape_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_unescape_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                     sz_escape_kind_t kind, sz_u64_t const *offsets, sz_strings_span_t tape) {
    sz_strings_unescape_simt_(strings, order, count, kind, offsets, tape);
}

/** @ref sz_strings_gather_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_gather_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                   sz_strings_lut_simt_t lut, sz_u64_t const *offsets, sz_strings_span_t tape) {
    sz_strings_gather_simt_(strings, order, count, lut, offsets, tape);
}

/** @ref sz_strings_lookup_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_lookup_rocm_kernel_(sz_strings_span_t tape, sz_size_t count, sz_strings_lut_simt_t lut) {
    sz_strings_lookup_simt_(tape, count, lut);
}

/** @ref sz_strings_to_rows_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_to_rows_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                    sz_strings_rows_t rows, sz_size_t *longest) {
    sz_strings_to_rows_simt_(strings, order, count, rows, longest);
}

/** @ref sz_strings_normalize_lengths_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_normalize_lengths_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                              sz_utf8_normalize_launch_simt_t launch, sz_u64_t *lengths) {
    sz_strings_normalize_lengths_simt_(strings, order, count, launch.form, lengths, &launch.tables);
}

/** @ref sz_strings_normalize_simt_ as a ROCM kernel. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_normalize_rocm_kernel_(sz_strings_view_t strings, sz_size_t const *order, sz_size_t count,
                                      sz_utf8_normalize_launch_simt_t launch, sz_u64_t const *offsets,
                                      sz_strings_span_t tape) {
    sz_strings_normalize_simt_(strings, order, count, launch.form, offsets, tape, &launch.tables);
}

/** @ref sz_strings_scan_local_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_scan_local_rocm_kernel_(sz_u64_t *offsets, sz_u64_t const *lengths, sz_size_t count, sz_size_t *blocks) {
    sz_strings_scan_local_simt_(offsets, lengths, count, blocks, sz_block_scan_rocm_);
}

/** @ref sz_strings_scan_blocks_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_strings_threads_simt_k)
    sz_strings_scan_blocks_rocm_kernel_(sz_size_t *blocks, sz_size_t block_count, sz_u64_t *offsets, sz_size_t count) {
    sz_strings_scan_blocks_simt_(blocks, block_count, offsets, count, sz_block_scan_rocm_);
}
#endif // STRINGZILLA_FAMILY_STRINGS

/** Whether the device reaches the tape @p strings views and @p order, for @p count strings. */
STRINGZILLA_INLINE sz_status_t sz_strings_check_rocm_(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count) {
    if (strings->layout == sz_strings_accessor_k) return sz_device_memory_mismatch_k;
    if (count && (!sz_strings_accessible_rocm_(strings) ||
                  (order && !sz_memory_accessible_rocm_(order, sz_size_saturating_mul(count, sizeof(sz_size_t))))))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

/** Launches @p kernel over @p items, @p items_per_block to a block, capping the grid where the
 *  kernel strides past it. */
STRINGZILLA_INLINE sz_status_t sz_strings_launch_rocm_(void const *kernel, sz_size_t items, sz_size_t items_per_block,
                                                       void **arguments, sz_stream_t stream) {
    sz_size_t const blocks = sz_min_of_two(sz_size_divide_round_up(items, items_per_block),
                                           (sz_size_t)sz_strings_blocks_max_simt_k);
    return sz_launch_rocm_(kernel, dim3((unsigned)blocks), dim3(sz_strings_threads_simt_k), arguments, 0, stream);
}

/** The scratch bytes of a verb over @p count strings, or @c STRINGZILLA_SIZE_MAX past the address
 *  space: their offsets, the first malformed position, the count that fits, and the block sums. */
STRINGZILLA_INLINE sz_size_t sz_strings_workspace_bytes_rocm_(sz_size_t count) {
    if (count > STRINGZILLA_SIZE_MAX / (2 * sizeof(sz_u64_t))) return STRINGZILLA_SIZE_MAX;
    return (count + 3 + sz_size_divide_round_up(count, (sz_size_t)sz_strings_threads_simt_k)) * sizeof(sz_u64_t);
}

/** Checks the output of a verb writing @p count strings into the caller's @p tape, as every backend
 *  does, then @p workspace against the scratch, then that the device reaches the blocks of @p tape,
 *  a non-null @p malformed_index, the scratch, and the strings through @p order unless @p in_place,
 *  where they are @p tape. */
STRINGZILLA_INLINE sz_status_t sz_strings_check_tape_rocm_(sz_strings_view_t const *strings, sz_size_t const *order,
                                                           sz_size_t count, sz_strings_span_t const *tape,
                                                           sz_size_t const *malformed_index, void const *workspace,
                                                           sz_size_t workspace_bytes, sz_bool_t in_place) {
    sz_size_t const scratch_bytes = sz_strings_workspace_bytes_rocm_(count);
    sz_status_t const status = sz_strings_check_output_(strings, count, tape, workspace, in_place);
    if (status != sz_success_k) return status;
    if (!workspace || workspace_bytes < scratch_bytes) return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_rocm_(sz_strings_offsets_block_(tape),
                                    sz_strings_offsets_bytes_(tape->layout, tape->count)) ||
        (tape->payload_bytes && !sz_memory_accessible_rocm_(sz_strings_payload_(tape), tape->payload_bytes)) ||
        (malformed_index && !sz_memory_accessible_rocm_(malformed_index, sizeof(sz_size_t))) ||
        !sz_memory_accessible_rocm_(workspace, scratch_bytes))
        return sz_device_memory_mismatch_k;
    return in_place ? sz_success_k : sz_strings_check_rocm_(strings, order, count);
}

/** Answers a sizing query for a verb over @p count strings whose payload needs @p capacity bytes,
 *  once the device of @p stream is one this backend runs on. */
STRINGZILLA_INLINE sz_status_t sz_strings_workspace_rocm_(sz_size_t count, sz_size_t capacity,
                                                          sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                          sz_stream_t stream) {
    int caller = 0;
    if (sz_device_enter_rocm_(stream, &caller) != sz_success_k) return sz_device_memory_mismatch_k;
    sz_device_leave_rocm_(caller);
    sz_size_t const bytes = sz_strings_workspace_bytes_rocm_(count);
    *payload_capacity = capacity;
    sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return sz_success_k;
}

#if STRINGZILLA_FAMILY_STRINGS

/** Queues on @p stream a verb writing @p count strings into the caller's @p tape. @p measure takes
 *  the strings, their order and count, the kind, table or launch @p mode points at, and the scratch
 *  in @p workspace; the scan and the fit follow, writing the malformed report, and then @p write
 *  takes the same and the tape, over @p write_threads threads. */
STRINGZILLA_INLINE sz_status_t sz_strings_rewrite_rocm_(void const *measure, void const *write, sz_size_t write_threads,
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
    sz_status_t status = sz_strings_check_tape_rocm_(strings, order, count, tape, malformed_index, workspace,
                                                     workspace_bytes, sz_false_k);
    if (status != sz_success_k) return status;
    blocks = (sz_size_t *)(scratch + count + 3);
    if (count && malformed_index) status = sz_fill_rocm_(scratch + count + 1, sizeof(sz_u64_t), 0xFF, stream);
    if (status == sz_success_k && count)
        status = sz_strings_launch_rocm_(measure, count, sz_strings_threads_simt_k, measure_arguments, stream);
    if (status == sz_success_k && count)
        status = sz_launch_rocm_((void const *)&sz_strings_scan_local_rocm_kernel_, grid, block, local_arguments, 0,
                                 stream);
    if (status == sz_success_k && count)
        status = sz_launch_rocm_((void const *)&sz_strings_scan_blocks_rocm_kernel_, single, block, blocks_arguments, 0,
                                 stream);
    if (status == sz_success_k && count)
        status = sz_launch_rocm_((void const *)&sz_strings_scan_offsets_rocm_kernel_, grid, block, offsets_arguments, 0,
                                 stream);
    if (status == sz_success_k)
        status = sz_launch_rocm_((void const *)&sz_strings_fit_rocm_kernel_, single, single, fit_arguments, 0, stream);
    if (status == sz_success_k && count)
        status = sz_strings_launch_rocm_(write, write_threads, sz_strings_threads_simt_k, write_arguments, stream);
    return status;
}

/** Gathers @p count strings into the caller's @p tape through @p lut: a warp to a string through
 *  @p order, or the bytes of a tape read in its own order across the grid. */
STRINGZILLA_INLINE sz_status_t sz_strings_gather_rocm_(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_strings_lut_simt_t *lut,
                                                       sz_strings_span_t const *tape, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_size_t const threads = order ? sz_size_saturating_mul(count, (sz_size_t)sz_strings_lanes_simt_k)
                                    : sz_max_of_two(tape->payload_bytes, count);
    return sz_strings_rewrite_rocm_((void const *)&sz_strings_lengths_rocm_kernel_,
                                    (void const *)&sz_strings_gather_rocm_kernel_, threads, strings, order, count, lut,
                                    tape, STRINGZILLA_NULL, workspace, workspace_bytes, stream);
}

/** Gathers @p count strings into the caller's @p tape through @p lut, or maps their bytes in place
 *  across the grid when @p strings is that very tape read in its own order. */
STRINGZILLA_INLINE sz_status_t sz_strings_map_rocm_(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_lut_simt_t *lut,
                                                    sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream) {
    if (order || !sz_strings_aliases_(strings, tape))
        return sz_strings_gather_rocm_(strings, order, count, lut, tape, workspace, workspace_bytes, stream);
    sz_strings_span_t launch_tape = *tape;
    sz_size_t launch_count = count;
    void *arguments[] = {&launch_tape, &launch_count, lut};
    sz_status_t const status = sz_strings_check_tape_rocm_(strings, order, count, tape, STRINGZILLA_NULL, workspace,
                                                           workspace_bytes, sz_true_k);
    if (status != sz_success_k) return status;
    sz_size_t const threads = count ? sz_max_of_two(tape->payload_bytes, (sz_size_t)1) : 1;
    return sz_strings_launch_rocm_((void const *)&sz_strings_lookup_rocm_kernel_, threads, sz_strings_threads_simt_k,
                                   arguments, stream);
}

STRINGZILLA_INLINE sz_status_t sz_strings_to_rows_rocm_(sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, sz_strings_rows_t const *rows,
                                                        sz_size_t *longest, sz_stream_t stream) {
    sz_strings_view_t launch_strings = *strings;
    sz_strings_rows_t launch_rows = *rows;
    sz_size_t launch_count = count;
    void *arguments[] = {&launch_strings, &order, &launch_count, &launch_rows, &longest};
    sz_status_t status = sz_strings_check_rocm_(strings, order, count);
    if (status != sz_success_k) return status;
    if (count > 1 && rows->width && rows->stride > (STRINGZILLA_SIZE_MAX - rows->width) / (count - 1))
        return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_rocm_(longest, sizeof(sz_size_t)) ||
        (count && rows->width && !sz_memory_accessible_rocm_(rows->data, (count - 1) * rows->stride + rows->width)))
        return sz_device_memory_mismatch_k;
    status = sz_fill_rocm_(longest, sizeof(sz_size_t), 0, stream);
    if (status == sz_success_k && count)
        status = sz_strings_launch_rocm_((void const *)&sz_strings_to_rows_rocm_kernel_, count,
                                         sz_strings_threads_simt_k / sz_strings_lanes_simt_k, arguments, stream);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    sz_strings_lut_simt_t identity;
    for (sz_size_t byte = 0; byte != 256; ++byte) identity.bytes[byte] = (sz_u8_t)byte;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_gather_rocm_(strings, order, count, &identity, tape, workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_to_rows_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                    sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_to_rows_rocm_(strings, order, count, rows, longest, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_escape_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, sz_escape_kind_t kind,
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_rewrite_rocm_((void const *)&sz_strings_escape_lengths_rocm_kernel_,
                                      (void const *)&sz_strings_escape_rocm_kernel_, count, strings, order, count,
                                      &kind, tape, STRINGZILLA_NULL, workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_unescape_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_escape_kind_t kind,
                                                     sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    if (!malformed_index) return sz_unexpected_dimensions_k;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_rewrite_rocm_((void const *)&sz_strings_unescape_lengths_rocm_kernel_,
                                      (void const *)&sz_strings_unescape_rocm_kernel_, count, strings, order, count,
                                      &kind, tape, malformed_index, workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_lookup_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                   sz_size_t count, char const lut[sz_at_least_(256)],
                                                   sz_strings_span_t const *tape, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    sz_strings_lut_simt_t table;
    memcpy(table.bytes, lut, sizeof(table.bytes));
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_strings_map_rocm_(strings, order, count, &table, tape, workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_normalize_rocm(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_normal_form_t form,
                                                      sz_strings_span_t const *tape, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream) {
    int caller = 0;
    sz_utf8_normalize_launch_simt_t launch;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    launch.form = form;
    sz_utf8_normalize_tables_rocm_(stream, &launch.tables);
    status = sz_strings_rewrite_rocm_((void const *)&sz_strings_normalize_lengths_rocm_kernel_,
                                      (void const *)&sz_strings_normalize_rocm_kernel_, count, strings, order, count,
                                      &launch, tape, STRINGZILLA_NULL, workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_rocm(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_stream_t stream) {
    return sz_strings_workspace_rocm_(count, bytes, payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_rocm(sz_size_t count, sz_size_t bytes,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_stream_t stream) {
    return sz_strings_workspace_rocm_(count, bytes, payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_escape_workspace_rocm(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                             sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                             sz_stream_t stream) {
    return sz_strings_workspace_rocm_(count, sz_strings_escape_capacity_(count, bytes, kind), payload_capacity,
                                      workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_rocm(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_stream_t stream) {
    return sz_strings_workspace_rocm_(count, bytes, payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_rocm(sz_size_t count, sz_size_t bytes, sz_normal_form_t form,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_stream_t stream) {
    return sz_strings_workspace_rocm_(count, sz_utf8_normalize_target_capacity(bytes, form), payload_capacity,
                                      workspace, stream);
}
#endif // STRINGZILLA_FAMILY_STRINGS

#endif // STRINGZILLA_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_STRINGS_ROCM_CUH_
