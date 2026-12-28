/**
 *  @file include/stringzilla/strings/metal.h
 *  @author Ash Vardanian
 *  @date October 4, 2026
 *  @brief Metal host side of the string collection kernels in <tt>strings/metal.metal</tt>: the bindings,
 *      the launches, and the @c _metal exports.
 *
 *  Every block a verb reads or writes must come from a Metal allocator of this library on the
 *  device of its stream, and the strings it reads must be tapes. A tape-writing verb fills the
 *  caller's tape out of the caller's workspace in one command buffer, which it leaves running:
 *  it measures every string, scans the lengths into offsets, decides on the device the longest
 *  prefix of whole strings that fits the payload, and writes every offset and those strings.
 *
 *  @sa include/stringzilla/strings/metal.metal, the kernels this embeds
 *  @sa include/stringzilla/strings/cuda.cuh, the CUDA sibling
 */
#ifndef STRINGZILLA_STRINGS_METAL_H_
#define STRINGZILLA_STRINGS_METAL_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_METAL_

#include "stringzilla/metal.h"          // `sz_metal_bound_t`
#include "stringzilla/strings/serial.h" // `sz_strings_payload_`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_METAL

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"

#if STRINGZILLA_FAMILY_STRINGS
/** The MSL source of the strings kernels, compiled once per device behind the shared prelude and
 *  the normalization tables and engine its normalizing kernels call. */
static char const sz_strings_source_metal_[] = {
#embed "stringzilla/utf8_normalize/tables.h"
    ,
#embed "stringzilla/utf8_normalize/metal.metal"
    ,
#embed "stringzilla/strings/metal.metal"
    , 0};
#endif // STRINGZILLA_FAMILY_STRINGS
#pragma clang diagnostic pop

/** The launch shape every strings kernel shares, and the buffers a dispatch binds, in the order the
 *  kernels number them, the launch record after the last. */
enum {

    /** Threads to a threadgroup, which the scans and the staged lookup table assume. */
    sz_strings_threads_metal_k = 256,

    /** Strings to a threadgroup in the kernels giving each string a simdgroup of 32. */
    sz_strings_simdgroups_metal_k = 8,

    /** The payload of the strings read. */
    sz_strings_data_buffer_metal_k = 0,

    /** Their offsets. */
    sz_strings_offsets_buffer_metal_k = 1,

    /** The order they are read in, when one is given. */
    sz_strings_order_buffer_metal_k = 2,

    /** The scratch: the lengths, then the offsets, the strings that fit, the first malformed one,
     *  and the reports. */
    sz_strings_scratch_buffer_metal_k = 3,

    /** The payload or the rows written. */
    sz_strings_target_buffer_metal_k = 4,

    /** The offsets written, or the longest length. */
    sz_strings_target_offsets_buffer_metal_k = 5,

    /** The caller's malformed index word, for unescape. */
    sz_strings_malformed_buffer_metal_k = 6,

    /** Buffers a dispatch binds before its launch record. */
    sz_strings_buffers_metal_k = 7,
};

#if STRINGZILLA_FAMILY_STRINGS
/** The launch record, laid out as the kernels' record of the same name. */
typedef struct sz_strings_arguments_metal_t {

    /** Strings a dispatch reads or writes. */
    sz_u64_t count;

    /** The host address of the order, or zero for the strings read in their own. */
    sz_u64_t order;

    /** The layout of the tape read, as @c sz_strings_layout_t numbers it. */
    sz_u64_t layout;

    /** The layout of the tape written. */
    sz_u64_t target_layout;

    /** The escape kind or the normal form, as @c sz_escape_kind_t or @c sz_normal_form_t. */
    sz_u64_t mode;

    /** Bytes in every row. */
    sz_u64_t width;

    /** Bytes between the starts of consecutive rows. */
    sz_u64_t stride;

    /** Scan tiles of @c count strings, or the threadgroups of the rows dispatch. */
    sz_u64_t tiles;

    /** Threadgroups of the measuring dispatch reporting their first malformed string, none but in
     *  unescape. */
    sz_u64_t reports;

    /** Payload bytes the tape written holds. */
    sz_u64_t capacity;

    /** Whether the fit names the first malformed string, as unescape does. */
    sz_u64_t malformed;

    /** The table a lookup maps every byte through. */
    sz_u8_t lut[256];
} sz_strings_arguments_metal_t;

/** The launch record of the scans, laid out as the kernels' record of the same name. */
typedef struct sz_strings_scan_arguments_metal_t {

    /** Lengths scanned. */
    sz_u64_t count;

    /** Block sums between the two scan levels. */
    sz_u64_t blocks;
} sz_strings_scan_arguments_metal_t;

/** Encodes @p pipeline over @p groups threadgroups into @p call, refusing one that failed to build,
 *  runs fewer threads to a group, or other than 32 to a simdgroup, as the kernels assume. */
STRINGZILLA_INLINE sz_status_t sz_strings_encode_pipeline_metal_(sz_metal_call_t *call, void *pipeline,
                                                                 sz_metal_bound_t const *buffers,
                                                                 sz_size_t buffers_count, void const *arguments,
                                                                 sz_size_t arguments_bytes, sz_size_t groups) {
    sz_metal_size_t const grid = {groups, 1, 1}, threads = {sz_strings_threads_metal_k, 1, 1};
    if (!pipeline || sz_metal_count_(pipeline, "maxTotalThreadsPerThreadgroup") < sz_strings_threads_metal_k ||
        sz_metal_count_(pipeline, "threadExecutionWidth") != 32)
        return sz_device_code_mismatch_k;
    sz_metal_enqueue_(call->encoder, pipeline, buffers, buffers_count, arguments, arguments_bytes, grid, threads);
    return sz_success_k;
}

/** Encodes kernel @p name over @p groups threadgroups into @p call, as
 *  @ref sz_strings_encode_pipeline_metal_ does. */
STRINGZILLA_INLINE sz_status_t sz_strings_encode_metal_(sz_metal_call_t *call, char const *name,
                                                        sz_metal_bound_t const *buffers, sz_size_t buffers_count,
                                                        void const *arguments, sz_size_t arguments_bytes,
                                                        sz_size_t groups) {
    void *const pipeline = sz_metal_pipeline_(call->record, sz_strings_source_metal_, name);
    return sz_strings_encode_pipeline_metal_(call, pipeline, buffers, buffers_count, arguments, arguments_bytes,
                                             groups);
}

/** Threadgroups @p pipeline takes over @p threads threads: enough for all, at most those resident
 *  on the device of @p call, or zero for a pipeline that failed to build. */
STRINGZILLA_INLINE sz_size_t sz_strings_groups_metal_(sz_metal_call_t const *call, void *pipeline, sz_size_t threads) {
    sz_size_t const needed = threads / sz_strings_threads_metal_k + (threads % sz_strings_threads_metal_k != 0);
    return pipeline ? sz_min_of_two(needed, sz_resident_groups_metal_(call, sz_strings_threads_metal_k)) : 0;
}

/** Encodes grid-strided kernel @p name over @p threads threads into @p call, on the threadgroups
 *  @ref sz_strings_groups_metal_ gives it, looking its pipeline up once. */
STRINGZILLA_INLINE sz_status_t sz_strings_encode_strided_metal_(sz_metal_call_t *call, char const *name,
                                                                sz_metal_bound_t const *buffers,
                                                                sz_size_t buffers_count, void const *arguments,
                                                                sz_size_t arguments_bytes, sz_size_t threads) {
    void *const pipeline = sz_metal_pipeline_(call->record, sz_strings_source_metal_, name);
    return sz_strings_encode_pipeline_metal_(call, pipeline, buffers, buffers_count, arguments, arguments_bytes,
                                             sz_strings_groups_metal_(call, pipeline, threads));
}

/** Scan tiles of @p count strings. */
STRINGZILLA_INLINE sz_size_t sz_strings_tiles_metal_(sz_size_t count) {
    return count / sz_strings_threads_metal_k + (count % sz_strings_threads_metal_k != 0);
}

/** Bytes of the scratch writing @p count strings takes on the device of @p call, with the
 *  @p reports of kernel @p reporting when it names one, the measure finding malformed ones. */
STRINGZILLA_INLINE sz_status_t sz_strings_scratch_metal_(sz_metal_call_t const *call, sz_size_t count,
                                                         char const *reporting, sz_size_t *reports, sz_size_t *bytes) {
    sz_size_t const words = sz_size_saturating_add(sz_size_saturating_add(count, 3), sz_strings_tiles_metal_(count));
    *reports = reporting && count
                   ? sz_strings_groups_metal_(
                         call, sz_metal_pipeline_(call->record, sz_strings_source_metal_, reporting), count)
                   : 0;
    *bytes = sz_size_saturating_mul(sz_size_saturating_add(words, *reports), sizeof(sz_u64_t));
    return reporting && count && !*reports ? sz_device_code_mismatch_k : sz_success_k;
}

/** Answers a sizing query for a verb over @p count strings whose payload needs @p capacity bytes:
 *  the workspace @ref sz_strings_scratch_metal_ sizes on the device of @p stream. */
STRINGZILLA_INLINE sz_status_t sz_strings_workspace_metal_(sz_size_t count, sz_size_t capacity, char const *reporting,
                                                           sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                           sz_stream_t stream) {
    sz_metal_call_t const call = {sz_stream_record_metal_(stream), STRINGZILLA_NULL, STRINGZILLA_NULL};
    sz_size_t reports = 0, bytes = 0;
    if (!call.record) return sz_device_memory_mismatch_k;
    sz_status_t const status = sz_strings_scratch_metal_(&call, count, reporting, &reports, &bytes);
    if (status != sz_success_k) return status;
    *payload_capacity = capacity;
    sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return sz_success_k;
}

/** Binds the tape @p strings views and the @p count indices of @p order into @p buffers, or none
 *  for no strings, which no kernel then reads. Reads no offset on the host, so a call never waits
 *  for the queued verbs still writing that tape. */
STRINGZILLA_INLINE sz_status_t sz_strings_bind_metal_(sz_metal_call_t *call, sz_strings_view_t const *strings,
                                                      sz_size_t const *order, sz_size_t count,
                                                      sz_metal_bound_t *buffers) {
    if (strings->layout == sz_strings_accessor_k) return sz_device_memory_mismatch_k;
    if (!count) return sz_success_k;
    sz_cptr_t const data = sz_strings_view_data_(strings);
    void const *const offsets = sz_strings_view_offsets_block_(strings);
    if ((data && !sz_metal_resolve_call_(call, data, 0, buffers + sz_strings_data_buffer_metal_k)) ||
        !sz_metal_resolve_call_(call, offsets, sz_strings_offsets_bytes_(strings->layout, strings->count),
                                buffers + sz_strings_offsets_buffer_metal_k) ||
        (order && !sz_metal_resolve_call_(call, order, sz_size_saturating_mul(count, sizeof(sz_size_t)),
                                          buffers + sz_strings_order_buffer_metal_k)))
        return sz_device_memory_mismatch_k;
    return sz_success_k;
}

/**
 *  @brief Opens @p call for a verb writing @p count strings of @p strings into the caller's
 *      @p tape, and binds the tape, the @p malformed_index word, the workspace and the strings into
 *      @p buffers, refusing before any launch what the verbs refuse.
 *  @param[in] reporting The measuring kernel naming malformed strings, or null outside unescape.
 *  @param[out] reports The threadgroups of that kernel, each reporting into the workspace.
 */
STRINGZILLA_INLINE sz_status_t sz_strings_enter_metal_(sz_metal_call_t *call, sz_strings_view_t const *strings,
                                                       sz_size_t const *order, sz_size_t count,
                                                       sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                       void *workspace, sz_size_t workspace_bytes,
                                                       char const *reporting, sz_bool_t in_place, sz_size_t *reports,
                                                       sz_metal_bound_t *buffers, sz_stream_t stream) {
    sz_ptr_t const payload = sz_strings_payload_(tape);
    sz_size_t const offsets_bytes = sz_strings_offsets_bytes_(tape->layout, tape->count);
    sz_size_t bytes = 0;
    call->record = STRINGZILLA_NULL, call->commands = call->encoder = STRINGZILLA_NULL;
    sz_status_t status = sz_strings_check_output_(strings, count, tape, workspace, in_place);
    if (status == sz_success_k) status = sz_device_enter_metal_(stream, call);
    if (status == sz_success_k) status = sz_strings_scratch_metal_(call, count, reporting, reports, &bytes);
    if (status == sz_success_k && (!workspace || workspace_bytes < bytes)) status = sz_unexpected_dimensions_k;
    if (status != sz_success_k) return status;
    if ((tape->payload_bytes &&
         !sz_metal_resolve_call_(call, payload, tape->payload_bytes, buffers + sz_strings_target_buffer_metal_k)) ||
        !sz_metal_resolve_call_(call, sz_strings_offsets_block_(tape), offsets_bytes,
                                buffers + sz_strings_target_offsets_buffer_metal_k) ||
        (malformed_index && !sz_metal_resolve_call_(call, malformed_index, sizeof(sz_size_t),
                                                    buffers + sz_strings_malformed_buffer_metal_k)) ||
        !sz_metal_resolve_call_(call, workspace, bytes, buffers + sz_strings_scratch_buffer_metal_k))
        return sz_device_memory_mismatch_k;
    if (in_place) {
        buffers[sz_strings_data_buffer_metal_k] = buffers[sz_strings_target_buffer_metal_k];
        buffers[sz_strings_offsets_buffer_metal_k] = buffers[sz_strings_target_offsets_buffer_metal_k];
        return sz_success_k;
    }
    status = sz_strings_bind_metal_(call, strings, order, count, buffers);
    if (status != sz_success_k) return status;
    void *const data_buffer = buffers[sz_strings_data_buffer_metal_k].buffer;
    void *const offsets_buffer = buffers[sz_strings_offsets_buffer_metal_k].buffer;
    void *const target_buffer = buffers[sz_strings_target_buffer_metal_k].buffer;
    void *const target_offsets_buffer = buffers[sz_strings_target_offsets_buffer_metal_k].buffer;
    if ((data_buffer && (data_buffer == target_buffer || data_buffer == target_offsets_buffer)) ||
        (offsets_buffer && (offsets_buffer == target_buffer || offsets_buffer == target_offsets_buffer)))
        return sz_unexpected_dimensions_k;
    return sz_success_k;
}

/** Encodes the three scans turning the @p count lengths at the front of @p scratch into offsets. */
STRINGZILLA_INLINE sz_status_t sz_strings_scan_metal_(sz_metal_call_t *call, sz_metal_bound_t scratch,
                                                      sz_size_t count) {
    sz_size_t const tiles = sz_strings_tiles_metal_(count);
    sz_strings_scan_arguments_metal_t const arguments = {count, tiles};
    sz_metal_bound_t buffers[3] = {scratch, scratch, scratch};
    buffers[2].offset += (count + 1) * sizeof(sz_u64_t);
    sz_status_t status = sz_strings_encode_metal_(call, "sz_strings_scan_local_metal_kernel_", buffers, 3, &arguments,
                                                  sizeof(arguments), tiles);
    if (status == sz_success_k)
        status = sz_strings_encode_metal_(call, "sz_strings_scan_blocks_metal_kernel_", buffers, 3, &arguments,
                                          sizeof(arguments), 1);
    if (status == sz_success_k)
        status = sz_strings_encode_metal_(call, "sz_strings_scan_offsets_metal_kernel_", buffers, 3, &arguments,
                                          sizeof(arguments), tiles);
    return status;
}

/** Rewrites @p count strings for @p mode, an escape kind or a normal form, through @p lut when
 *  it is not null, into the caller's @p tape: kernel @p measure measures them, the scans and the
 *  fit place them, and kernel @p write writes them over @p write_threads threads. Names the
 *  first malformed string in @p malformed_index when it is not null, as unescape does. */
STRINGZILLA_INLINE sz_status_t sz_strings_rewrite_metal_(char const *measure, char const *write,
                                                         sz_size_t write_threads, sz_strings_view_t const *strings,
                                                         sz_size_t const *order, sz_size_t count, sz_u64_t mode,
                                                         sz_u8_t const *lut, sz_strings_span_t const *tape,
                                                         sz_size_t *malformed_index, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_strings_arguments_metal_t arguments;
    sz_metal_bound_t buffers[sz_strings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_metal_call_t call;
    sz_size_t reports = 0;
    sz_status_t status = sz_strings_enter_metal_(&call, strings, order, count, tape, malformed_index, workspace,
                                                 workspace_bytes, malformed_index ? measure : STRINGZILLA_NULL,
                                                 sz_false_k, &reports, buffers, stream);
    memset(&arguments, 0, sizeof(arguments));
    if (lut) memcpy(arguments.lut, lut, sizeof(arguments.lut));
    arguments.count = count, arguments.order = (sz_u64_t)order, arguments.layout = strings->layout;
    arguments.target_layout = tape->layout, arguments.mode = mode, arguments.tiles = sz_strings_tiles_metal_(count);
    arguments.reports = reports, arguments.capacity = tape->payload_bytes, arguments.malformed = !!malformed_index;
    if (status == sz_success_k && count)
        status = sz_strings_encode_strided_metal_(&call, measure, buffers, sz_strings_buffers_metal_k, &arguments,
                                                  sizeof(arguments), count);
    if (status == sz_success_k && count)
        status = sz_strings_scan_metal_(&call, buffers[sz_strings_scratch_buffer_metal_k], count);
    if (status == sz_success_k)
        status = sz_strings_encode_metal_(&call, "sz_strings_fit_metal_kernel_", buffers, sz_strings_buffers_metal_k,
                                          &arguments, sizeof(arguments), 1);
    if (status == sz_success_k && count)
        status = sz_strings_encode_strided_metal_(&call, write, buffers, sz_strings_buffers_metal_k, &arguments,
                                                  sizeof(arguments), write_threads);
    return sz_metal_commit_(&call, status);
}

/** Gathers @p count strings into the caller's @p tape through @p lut: a simdgroup to a string
 *  through @p order, or the bytes of a tape read in its own order across the grid. */
STRINGZILLA_INLINE sz_status_t sz_strings_gather_metal_(sz_strings_view_t const *strings, sz_size_t const *order,
                                                        sz_size_t count, sz_u8_t const *lut,
                                                        sz_strings_span_t const *tape, void *workspace,
                                                        sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_size_t const lanes = sz_strings_threads_metal_k / sz_strings_simdgroups_metal_k;
    sz_size_t const threads = order ? sz_size_saturating_mul(count, lanes) : sz_max_of_two(tape->payload_bytes, count);
    return sz_strings_rewrite_metal_("sz_strings_lengths_metal_kernel_", "sz_strings_gather_metal_kernel_", threads,
                                     strings, order, count, 0, lut, tape, STRINGZILLA_NULL, workspace, workspace_bytes,
                                     stream);
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_workspace_metal(sz_size_t count, sz_size_t bytes,
                                                               sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                               sz_stream_t stream) {
    return sz_strings_workspace_metal_(count, bytes, STRINGZILLA_NULL, payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_lookup_workspace_metal(sz_size_t count, sz_size_t bytes,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_stream_t stream) {
    return sz_strings_workspace_metal_(count, bytes, STRINGZILLA_NULL, payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_escape_workspace_metal(sz_size_t count, sz_size_t bytes, sz_escape_kind_t kind,
                                                              sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                              sz_stream_t stream) {
    return sz_strings_workspace_metal_(count, sz_strings_escape_capacity_(count, bytes, kind), STRINGZILLA_NULL,
                                       payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_unescape_workspace_metal(sz_size_t count, sz_size_t bytes,
                                                                sz_size_t *payload_capacity, sz_workspace_t *workspace,
                                                                sz_stream_t stream) {
    return sz_strings_workspace_metal_(count, bytes, "sz_strings_unescape_lengths_metal_kernel_", payload_capacity,
                                       workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_normalize_workspace_metal(sz_size_t count, sz_size_t bytes,
                                                                 sz_normal_form_t form, sz_size_t *payload_capacity,
                                                                 sz_workspace_t *workspace, sz_stream_t stream) {
    return sz_strings_workspace_metal_(count, sz_utf8_normalize_target_capacity(bytes, form), STRINGZILLA_NULL,
                                       payload_capacity, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_strings_to_tape_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_strings_span_t const *tape, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_u8_t identity[256];
    for (sz_size_t byte = 0; byte != 256; ++byte) identity[byte] = (sz_u8_t)byte;
    return sz_strings_gather_metal_(strings, order, count, identity, tape, workspace, workspace_bytes, stream);
}

STRINGZILLA_API sz_status_t sz_strings_lookup_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, char const lut[sz_at_least_(256)],
                                                    sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_strings_arguments_metal_t arguments;
    sz_metal_bound_t buffers[sz_strings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_metal_call_t call;
    sz_size_t reports = 0;
    if (order || !sz_strings_aliases_(strings, tape))
        return sz_strings_gather_metal_(strings, order, count, (sz_u8_t const *)lut, tape, workspace, workspace_bytes,
                                        stream);
    sz_status_t status = sz_strings_enter_metal_(&call, strings, order, count, tape, STRINGZILLA_NULL, workspace,
                                                 workspace_bytes, STRINGZILLA_NULL, sz_true_k, &reports, buffers,
                                                 stream);
    memset(&arguments, 0, sizeof(arguments));
    memcpy(arguments.lut, lut, sizeof(arguments.lut));
    arguments.count = count, arguments.layout = strings->layout, arguments.capacity = tape->payload_bytes;
    if (status == sz_success_k)
        status = sz_strings_encode_strided_metal_(&call, "sz_strings_lookup_metal_kernel_", buffers,
                                                  sz_strings_buffers_metal_k, &arguments, sizeof(arguments),
                                                  count ? sz_max_of_two(tape->payload_bytes, (sz_size_t)1) : 1);
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_strings_to_rows_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                     sz_size_t count, sz_strings_rows_t const *rows, sz_size_t *longest,
                                                     sz_stream_t stream) {
    sz_strings_arguments_metal_t arguments;
    sz_metal_bound_t buffers[sz_strings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_metal_call_t call;
    if (strings->layout == sz_strings_accessor_k) return sz_device_memory_mismatch_k;
    if (count > 1 && rows->width && rows->stride > (STRINGZILLA_SIZE_MAX - rows->width) / (count - 1))
        return sz_unexpected_dimensions_k;
    memset(&arguments, 0, sizeof(arguments));
    arguments.count = count, arguments.order = (sz_u64_t)order, arguments.layout = strings->layout;
    arguments.width = rows->width, arguments.stride = rows->stride;
    sz_status_t status = sz_device_enter_metal_(stream, &call);
    if (status == sz_success_k) status = sz_strings_bind_metal_(&call, strings, order, count, buffers);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    if (!sz_metal_resolve_call_(&call, longest, sizeof(sz_size_t),
                                buffers + sz_strings_target_offsets_buffer_metal_k) ||
        (count && rows->width &&
         !sz_metal_resolve_call_(&call, rows->data, (count - 1) * rows->stride + rows->width,
                                 buffers + sz_strings_target_buffer_metal_k)))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    if (count) {
        sz_size_t const lanes = sz_strings_threads_metal_k / sz_strings_simdgroups_metal_k;
        void *const pipeline = sz_metal_pipeline_(call.record, sz_strings_source_metal_,
                                                  "sz_strings_to_rows_metal_kernel_");
        arguments.tiles = sz_strings_groups_metal_(&call, pipeline, sz_size_saturating_mul(count, lanes));
        status = sz_strings_encode_pipeline_metal_(&call, pipeline, buffers, sz_strings_buffers_metal_k, &arguments,
                                                   sizeof(arguments), arguments.tiles);
    }
    if (status == sz_success_k)
        status = sz_strings_encode_metal_(&call, "sz_strings_longest_metal_kernel_", buffers,
                                          sz_strings_buffers_metal_k, &arguments, sizeof(arguments), 1);
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_strings_escape_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                    sz_size_t count, sz_escape_kind_t kind,
                                                    sz_strings_span_t const *tape, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream) {
    return sz_strings_rewrite_metal_("sz_strings_escape_lengths_metal_kernel_", "sz_strings_escape_metal_kernel_",
                                     count, strings, order, count, kind, STRINGZILLA_NULL, tape, STRINGZILLA_NULL,
                                     workspace, workspace_bytes, stream);
}

STRINGZILLA_API sz_status_t sz_strings_unescape_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                      sz_size_t count, sz_escape_kind_t kind,
                                                      sz_strings_span_t const *tape, sz_size_t *malformed_index,
                                                      void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (!malformed_index) return sz_unexpected_dimensions_k;
    return sz_strings_rewrite_metal_("sz_strings_unescape_lengths_metal_kernel_", "sz_strings_unescape_metal_kernel_",
                                     count, strings, order, count, kind, STRINGZILLA_NULL, tape, malformed_index,
                                     workspace, workspace_bytes, stream);
}

STRINGZILLA_API sz_status_t sz_strings_normalize_metal(sz_strings_view_t const *strings, sz_size_t const *order,
                                                       sz_size_t count, sz_normal_form_t form,
                                                       sz_strings_span_t const *tape, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream) {
    return sz_strings_rewrite_metal_("sz_strings_normalize_lengths_metal_kernel_", "sz_strings_normalize_metal_kernel_",
                                     count, strings, order, count, form, STRINGZILLA_NULL, tape, STRINGZILLA_NULL,
                                     workspace, workspace_bytes, stream);
}
#endif // STRINGZILLA_FAMILY_STRINGS

#endif // STRINGZILLA_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_METAL_
#endif // STRINGZILLA_STRINGS_METAL_H_
