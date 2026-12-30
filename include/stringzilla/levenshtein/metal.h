/**
 *  @file include/stringzilla/levenshtein/metal.h
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Metal backend for Levenshtein distances on Apple7 and newer: the batch prepared on the
 *      host into one shared block, and one call per round, a dispatch per rung the batch reaches.
 *
 *  @sa include/stringzilla/levenshtein/metal.metal, the kernels this embeds
 *  @sa include/stringzilla/levenshtein/simt.cuh, the CUDA sibling
 *
 *  The verbs keep the CUDA tier's shape, with a record of @c sz_stream_init_metal or
 *  @c sz_stream_adopt_metal as the stream. Every block the kernels read, the engine's, the
 *  candidates' tape and the distances, must come from a Metal allocator of this library on that
 *  stream's device, and a round's candidates must be a tape, as @ref sz_strings_to_tape_best writes
 *  one with that allocator, since the kernels read the tape itself. Accessors and memory outside
 *  the registry draw @c sz_device_memory_mismatch_k.
 *
 *  The helpers mirror the CUDA tier's one for one, but where noted here. The planes are built on
 *  the host, bytes and runes alike, since the block is memory both sides address, so there is no
 *  @c build_masks step. The CUDA tier's narrow byte lanes are a throughput rung only, so their
 *  queries take the one-word threaded rung here and there is no @c narrow test. The call is the
 *  device scope, so the init and the verb have no separate scoped forms. The longest-first order is
 *  reserved for a single candidate too, so the kernels that draw through it need no flag for its
 *  absence. A tiled pair runs on one threadgroup, its simdgroups meeting at a barrier per diagonal,
 *  as Apple GPUs promise no forward progress between threadgroups, so no cooperative launch.
 */
#ifndef STRINGZILLA_LEVENSHTEIN_METAL_H_
#define STRINGZILLA_LEVENSHTEIN_METAL_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_METAL_

#include "stringzilla/metal.h"              // `sz_metal_size_t`
#include "stringzilla/levenshtein/serial.h" // `sz_size_t`, `sz_levenshtein_length_bucket_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_METAL

#pragma region Metal

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"

#if STRINGZILLA_FAMILY_LEVENSHTEIN
/** Levenshtein MSL source, compiled once per device. */
static char const sz_levenshtein_source_metal_[] = {
#embed "stringzilla/levenshtein/metal.metal"
    , 0};
#endif // STRINGZILLA_FAMILY_LEVENSHTEIN
#pragma clang diagnostic pop

/** Threads a threadgroup runs at most, so a group schedules as finely as the CUDA tier's blocks. */
enum { sz_levenshtein_threads_per_group_max_metal_k = 256 };

#if STRINGZILLA_FAMILY_LEVENSHTEIN
/** Entry points by word count and words per lane, over bytes and runes, as <tt>metal.metal</tt> names. */
static char const *const sz_levenshtein_threaded_names_metal_[2][sz_levenshtein_gpu_warp_words_min_k - 1] = {
    {"sz_levenshtein_distances_w1_metal_kernel_", "sz_levenshtein_distances_w2_metal_kernel_",
     "sz_levenshtein_distances_w3_metal_kernel_", "sz_levenshtein_distances_w4_metal_kernel_",
     "sz_levenshtein_distances_w5_metal_kernel_", "sz_levenshtein_distances_w6_metal_kernel_",
     "sz_levenshtein_distances_w7_metal_kernel_", "sz_levenshtein_distances_w8_metal_kernel_",
     "sz_levenshtein_distances_w9_metal_kernel_", "sz_levenshtein_distances_w10_metal_kernel_",
     "sz_levenshtein_distances_w11_metal_kernel_", "sz_levenshtein_distances_w12_metal_kernel_",
     "sz_levenshtein_distances_w13_metal_kernel_", "sz_levenshtein_distances_w14_metal_kernel_",
     "sz_levenshtein_distances_w15_metal_kernel_"},
    {"sz_levenshtein_distances_utf8_w1_metal_kernel_", "sz_levenshtein_distances_utf8_w2_metal_kernel_",
     "sz_levenshtein_distances_utf8_w3_metal_kernel_", "sz_levenshtein_distances_utf8_w4_metal_kernel_",
     "sz_levenshtein_distances_utf8_w5_metal_kernel_", "sz_levenshtein_distances_utf8_w6_metal_kernel_",
     "sz_levenshtein_distances_utf8_w7_metal_kernel_", "sz_levenshtein_distances_utf8_w8_metal_kernel_",
     "sz_levenshtein_distances_utf8_w9_metal_kernel_", "sz_levenshtein_distances_utf8_w10_metal_kernel_",
     "sz_levenshtein_distances_utf8_w11_metal_kernel_", "sz_levenshtein_distances_utf8_w12_metal_kernel_",
     "sz_levenshtein_distances_utf8_w13_metal_kernel_", "sz_levenshtein_distances_utf8_w14_metal_kernel_",
     "sz_levenshtein_distances_utf8_w15_metal_kernel_"},
};
static char const *const sz_levenshtein_warped_names_metal_[2][sz_levenshtein_gpu_warp_words_per_lane_max_k] = {
    {"sz_levenshtein_distances_warp_w1_metal_kernel_", "sz_levenshtein_distances_warp_w2_metal_kernel_",
     "sz_levenshtein_distances_warp_w3_metal_kernel_", "sz_levenshtein_distances_warp_w4_metal_kernel_",
     "sz_levenshtein_distances_warp_w5_metal_kernel_", "sz_levenshtein_distances_warp_w6_metal_kernel_",
     "sz_levenshtein_distances_warp_w7_metal_kernel_", "sz_levenshtein_distances_warp_w8_metal_kernel_"},
    {"sz_levenshtein_distances_utf8_warp_w1_metal_kernel_", "sz_levenshtein_distances_utf8_warp_w2_metal_kernel_",
     "sz_levenshtein_distances_utf8_warp_w3_metal_kernel_", "sz_levenshtein_distances_utf8_warp_w4_metal_kernel_",
     "sz_levenshtein_distances_utf8_warp_w5_metal_kernel_", "sz_levenshtein_distances_utf8_warp_w6_metal_kernel_",
     "sz_levenshtein_distances_utf8_warp_w7_metal_kernel_", "sz_levenshtein_distances_utf8_warp_w8_metal_kernel_"},
};

/** The entry point @p bucket 's queries, of one more word each than the bucket's index, launch
 *  from: one candidate per thread, or one per simdgroup past the crossing. */
STRINGZILLA_INLINE char const *sz_levenshtein_entry_point_metal_(sz_levenshtein_symbol_t symbol, sz_size_t bucket) {
    sz_size_t const alphabet = symbol == sz_levenshtein_runes_k ? 1 : 0, words = bucket + 1;
    if (words < sz_levenshtein_gpu_warp_words_min_k) return sz_levenshtein_threaded_names_metal_[alphabet][words - 1];
    return sz_levenshtein_warped_names_metal_[alphabet]
                                             [sz_size_divide_round_up(words, sz_levenshtein_gpu_warp_lanes_k) - 1];
}

/** Query buckets and launch geometry at the start of the engine's allocation. */
typedef struct sz_levenshtein_head_metal_t {

    /** Number of query word-count buckets. */
    sz_size_t buckets;

    /** Byte offset of @b [buckets+1] bucket boundaries in @c order. */
    sz_size_t bucket_offsets;

    /** Byte offset of @b [buckets] thread counts per threadgroup. */
    sz_size_t per_group;

    /** Byte offset of @b [count] query indices grouped by word count. */
    sz_size_t order;

    /** Byte offset of @b [count+1] query boundaries relative to @c query_text. */
    sz_size_t query_offsets;

    /** Byte offset of packed long byte queries used by the tiled kernel. */
    sz_size_t query_text;

    /** Scratch bytes one pass of long queries takes at most, from the device's working set. */
    sz_size_t long_budget;

    /** Threads per threadgroup for the tiled walk, zero without long byte queries. */
    sz_size_t tiled_per_group;

    /** Threadgroups of the one-thread long pass resident at once, zero without long queries. */
    sz_size_t long_resident;

    /** Threadgroups of the tiled walk the device holds at once, zero without long byte queries. */
    sz_size_t tiled_resident;

    /** Empty and long queries, grouped by length in the tail of @c order. */
    sz_levenshtein_length_bucket_t long_buckets[sz_levenshtein_length_buckets_k];
} sz_levenshtein_head_metal_t;

/** Bytes required for the header and bucket tables of @p count queries in @p buckets buckets. */
STRINGZILLA_CONSTEXPR sz_size_t sz_levenshtein_head_bytes_metal_(sz_size_t count, sz_size_t buckets) {
    return sizeof(sz_levenshtein_head_metal_t) + (2 * buckets + 1) * sizeof(sz_size_t) + count * sizeof(sz_u32_t);
}

/** The launch record, laid out as the kernels' record of the same name. */
typedef struct {
    sz_u64_t engine_host;
    sz_u64_t masks, masks_offsets, symbol_to_class, lengths, order;
    sz_u64_t candidates_count, distances_stride, bound, candidates_layout;
} sz_levenshtein_arguments_metal_t;

/** Length keys a round sorts its candidates into, as @c sz_levenshtein_length_keys_simt_k , which
 *  is also every order kernel's threadgroup width. */
enum { sz_levenshtein_length_keys_metal_k = 256 };

/** Threads one tiled threadgroup runs at most, a tile at a time per simdgroup, as many simdgroups
 *  as the kernel's threadgroup memory stages. */
enum { sz_levenshtein_tiled_threads_per_group_max_metal_k = 256 };

/** Whether byte queries of up to @p query_max bytes march the tiled wavefront, against every
 *  candidate the wavefront takes. */
STRINGZILLA_CONSTEXPR sz_bool_t sz_levenshtein_long_tiled_metal_(sz_levenshtein_symbol_t symbol, sz_size_t query_max) {
    return symbol == sz_levenshtein_bytes_k && query_max > sz_levenshtein_gpu_words_max_k * 64 ? sz_true_k : sz_false_k;
}

/**
 *  @brief Groups queries by word count, prepares their kernel pipelines, and asks the device its
 *      working set once, for the long queries' scratch.
 *  @return @c sz_success_k, or @c sz_device_code_mismatch_k if a pipeline is unusable.
 */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_bind_head_metal_(sz_levenshtein_engine_t *engine, sz_size_t buckets_bound,
                                                               sz_stream_metal_t_ *context) {
    char *const block = (char *)engine->tables.host;
    sz_levenshtein_head_metal_t *const head = (sz_levenshtein_head_metal_t *)block;
    head->buckets = sz_min_of_two(sz_levenshtein_engine_words_max_(engine), (sz_size_t)sz_levenshtein_gpu_words_max_k);
    head->bucket_offsets = sizeof(sz_levenshtein_head_metal_t);
    head->per_group = head->bucket_offsets + (buckets_bound + 1) * sizeof(sz_size_t);
    head->order = head->per_group + buckets_bound * sizeof(sz_size_t);
    sz_size_t *const bucket_offsets = (sz_size_t *)sz_advance_bytes_(block, head->bucket_offsets);
    sz_size_t *const per_group = (sz_size_t *)sz_advance_bytes_(block, head->per_group);
    sz_u32_t *const order = (sz_u32_t *)sz_advance_bytes_(block, head->order);
    sz_size_t cursors[sz_levenshtein_gpu_words_max_k];

    // Group queries by word count so each dispatch uses one kernel.
    for (sz_size_t bucket = 0; bucket != head->buckets + 1; ++bucket) bucket_offsets[bucket] = 0;
    for (sz_size_t index = 0; index != engine->count; ++index) {
        sz_size_t const words = sz_levenshtein_query_words(engine->lengths[index]);
        if (words && words <= head->buckets) ++bucket_offsets[words];
    }
    for (sz_size_t bucket = 1; bucket != head->buckets + 1; ++bucket)
        bucket_offsets[bucket] += bucket_offsets[bucket - 1];
    for (sz_size_t bucket = 0; bucket != head->buckets; ++bucket) cursors[bucket] = bucket_offsets[bucket];
    for (sz_size_t index = 0; index != engine->count; ++index) {
        sz_size_t const words = sz_levenshtein_query_words(engine->lengths[index]);
        if (words && words <= head->buckets) order[cursors[words - 1]++] = (sz_u32_t)index;
    }

    for (sz_size_t bucket = 0; bucket != sz_levenshtein_length_buckets_k; ++bucket) {
        head->long_buckets[bucket].offset = 0;
        head->long_buckets[bucket].count = 0;
        head->long_buckets[bucket].length_max = 0;
    }
    for (sz_size_t index = 0; index != engine->count; ++index) {
        sz_size_t const length = engine->lengths[index];
        sz_size_t const words = sz_levenshtein_query_words(length);
        if (words && words <= head->buckets) continue;
        sz_levenshtein_length_bucket_t *const bucket = head->long_buckets + sz_levenshtein_length_bucket_(length);
        ++bucket->count;
        bucket->length_max = sz_max_of_two(bucket->length_max, length);
    }
    sz_size_t cursor = bucket_offsets[head->buckets];
    for (sz_size_t bucket = 0; bucket != sz_levenshtein_length_buckets_k; ++bucket) {
        head->long_buckets[bucket].offset = cursor;
        cursors[bucket] = cursor;
        cursor += head->long_buckets[bucket].count;
    }
    for (sz_size_t index = 0; index != engine->count; ++index) {
        sz_size_t const length = engine->lengths[index];
        sz_size_t const words = sz_levenshtein_query_words(length);
        if (!words || words > head->buckets) order[cursors[sz_levenshtein_length_bucket_(length)]++] = (sz_u32_t)index;
    }

    // Compile pipelines once during initialization and cache their threadgroup sizes.
    for (sz_size_t bucket = 0; bucket != head->buckets; ++bucket) {
        per_group[bucket] = 0;
        if (bucket_offsets[bucket] == bucket_offsets[bucket + 1]) continue;
        void *const pipeline = sz_metal_pipeline_(context, sz_levenshtein_source_metal_,
                                                  sz_levenshtein_entry_point_metal_(engine->symbol, bucket));
        if (!pipeline) return sz_device_code_mismatch_k;
        sz_size_t const ceiling = sz_metal_count_(pipeline, "maxTotalThreadsPerThreadgroup");
        sz_size_t const width = sz_metal_count_(pipeline, "threadExecutionWidth");
        if (width != sz_levenshtein_gpu_warp_lanes_k || ceiling < width) return sz_device_code_mismatch_k;
        sz_size_t const threads = sz_min_of_two(ceiling, (sz_size_t)sz_levenshtein_threads_per_group_max_metal_k);
        per_group[bucket] = threads / width * width;
    }
    sz_metal_call_t const device = {context, STRINGZILLA_NULL, STRINGZILLA_NULL};
    head->long_resident = 0, head->tiled_resident = 0;
    if (bucket_offsets[head->buckets] != engine->count) {
        char const *const name = engine->symbol == sz_levenshtein_runes_k ? "sz_levenshtein_long_utf8_metal_kernel_"
                                                                          : "sz_levenshtein_long_metal_kernel_";
        void *const pipeline = sz_metal_pipeline_(context, sz_levenshtein_source_metal_, name);
        if (!pipeline || sz_metal_count_(pipeline, "maxTotalThreadsPerThreadgroup") < 32)
            return sz_device_code_mismatch_k;
        head->long_resident = sz_resident_groups_metal_(&device, 32);
    }
    head->tiled_per_group = 0;
    if (engine->symbol == sz_levenshtein_bytes_k &&
        sz_levenshtein_engine_words_max_(engine) > sz_levenshtein_gpu_words_max_k) {
        void *const pipeline = sz_metal_pipeline_(context, sz_levenshtein_source_metal_,
                                                  "sz_levenshtein_tiled_metal_kernel_");
        sz_size_t const ceiling = pipeline ? sz_metal_count_(pipeline, "maxTotalThreadsPerThreadgroup") : 0;
        if (!pipeline || sz_metal_count_(pipeline, "threadExecutionWidth") != 32 || ceiling < 32)
            return sz_device_code_mismatch_k;
        head->tiled_per_group = sz_min_of_two(ceiling, (sz_size_t)sz_levenshtein_tiled_threads_per_group_max_metal_k) /
                                32 * 32;
        head->tiled_resident = sz_resident_groups_metal_(&device, head->tiled_per_group);
    }
    // The order's scan assumes simdgroups of 32 filling a threadgroup as wide as the length keys.
    char const *const names[] = {
        "sz_levenshtein_length_clear_metal_kernel_", "sz_levenshtein_length_counts_metal_kernel_",
        "sz_levenshtein_length_offsets_metal_kernel_", "sz_levenshtein_length_scatter_metal_kernel_"};
    for (sz_size_t index = 0; index != 4; ++index) {
        void *const pipeline = sz_metal_pipeline_(context, sz_levenshtein_source_metal_, names[index]);
        if (!pipeline || sz_metal_count_(pipeline, "threadExecutionWidth") != 32 ||
            sz_metal_count_(pipeline, "maxTotalThreadsPerThreadgroup") < sz_levenshtein_length_keys_metal_k)
            return sz_device_code_mismatch_k;
    }
    sz_size_t const working_set = sz_metal_count_(context->state->device, "recommendedMaxWorkingSetSize");
    head->long_budget = sz_max_of_two((sz_size_t)4 * 1024 * 1024,
                                      sz_min_of_two(working_set / 128, (sz_size_t)64 * 1024 * 1024));
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_levenshtein_engine_init_metal(sz_levenshtein_engine_t *engine,
                                                             sz_strings_view_t const *queries,
                                                             sz_levenshtein_symbol_t symbol, sz_allocator_t *allocator,
                                                             sz_stream_t stream) {
    sz_levenshtein_engine_t built;
    memset(&built, 0, sizeof(built));
    sz_stream_metal_t_ *const record = sz_stream_record_metal_(stream);
    if (!record) return sz_missing_gpu_k;
    if (queries->count > 0xFFFFFFFFu) return sz_unexpected_dimensions_k;
    sz_status_t status = sz_stream_synchronize_metal_(stream);
    if (status != sz_success_k) return status;

    sz_size_t longest = 0, text_bytes = 0;
    sz_string_view_t views[sz_strings_block_views_k];
    for (sz_size_t index = 0; index != queries->count; ++index) {
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, views);
        sz_size_t const bytes = views[index % sz_strings_block_views_k].length;
        longest = sz_max_of_two(longest, bytes);
        if (symbol == sz_levenshtein_bytes_k && bytes > sz_levenshtein_gpu_words_max_k * 64) {
            if (bytes > 0xFFFFFF00u || text_bytes > STRINGZILLA_SIZE_MAX - bytes) return sz_unexpected_dimensions_k;
            text_bytes += bytes;
        }
    }
    sz_allocator_t unified;
    if (allocator) unified = *allocator;
    else sz_unused_(sz_allocator_init_unified_metal_(&unified));
    sz_size_t const buckets_bound = sz_min_of_two(sz_levenshtein_query_words(longest),
                                                  (sz_size_t)sz_levenshtein_gpu_words_max_k);
    sz_size_t const head_bytes = sz_levenshtein_head_bytes_metal_(queries->count, buckets_bound);
    sz_size_t const offsets_bytes = (queries->count + 1) * sizeof(sz_size_t);
    sz_size_t const aligned_head_bytes = sz_size_divide_round_up(head_bytes, sizeof(sz_size_t)) * sizeof(sz_size_t);
    if (aligned_head_bytes > STRINGZILLA_SIZE_MAX - offsets_bytes ||
        text_bytes > STRINGZILLA_SIZE_MAX - offsets_bytes - aligned_head_bytes)
        return sz_unexpected_dimensions_k;
    status = sz_levenshtein_engine_init_(queries, symbol, sz_cap_metal_k,
                                         aligned_head_bytes + offsets_bytes + text_bytes, &unified, stream, &built);
    if (status != sz_success_k) return status;
    sz_metal_bound_t memory;
    if (!sz_metal_resolve_(record, built.tables.host, built.tables.bytes, &memory))
        status = sz_device_memory_mismatch_k;
    else status = sz_levenshtein_bind_head_metal_(&built, buckets_bound, record);
    if (status != sz_success_k) {
        sz_levenshtein_engine_free_(&built, stream);
        return status;
    }
    sz_levenshtein_head_metal_t *const head = (sz_levenshtein_head_metal_t *)built.tables.host;
    head->query_offsets = aligned_head_bytes;
    head->query_text = head->query_offsets + offsets_bytes;
    sz_size_t *const offsets = (sz_size_t *)sz_advance_bytes_(built.tables.host, head->query_offsets);
    char *const text = (char *)built.tables.host + head->query_text;
    sz_size_t cursor = 0;
    for (sz_size_t index = 0; index != queries->count; ++index) {
        offsets[index] = cursor;
        if (index % sz_strings_block_views_k == 0) sz_strings_get_block_(queries, index, views);
        sz_string_view_t const query = views[index % sz_strings_block_views_k];
        if (symbol == sz_levenshtein_bytes_k && query.length > sz_levenshtein_gpu_words_max_k * 64) {
            for (sz_size_t byte = 0; byte != query.length; ++byte) text[cursor + byte] = query.start[byte];
            cursor += query.length;
        }
    }
    offsets[queries->count] = cursor;
    sz_levenshtein_engine_fill_(&built, queries);
    *engine = built;
    return sz_success_k;
}

/** Launch parameters for the long-query kernels, shared with the Metal source. */
typedef struct sz_levenshtein_long_arguments_metal_t {
    sz_levenshtein_arguments_metal_t common;
    sz_u64_t candidate_first, candidate_count, words_stride;
    sz_u64_t query_offsets, query_text, scratch_stride;
} sz_levenshtein_long_arguments_metal_t;

/** Workspace and pair capacity of one pass of a bucket of long queries over a round's candidates:
 *  @c pairs strides of scratch. */
typedef struct sz_levenshtein_long_layout_metal_t {
    sz_size_t scratch_stride, pairs, bytes;
    sz_bool_t tiled;
} sz_levenshtein_long_layout_metal_t;

/** One pass of the bucket of long @p queries over @p candidates_count candidates within the
 *  engine's @p budget , four waves of the @p resident threadgroups, from the query side alone: the
 *  @p tiled wavefront keeps three planes of tile edges along the shorter text of a pair, never
 *  longer than the query, a threadgroup each, and the one-thread pass sweeps verticals of the
 *  query's words, 32 pairs a threadgroup. */
STRINGZILLA_INLINE sz_levenshtein_long_layout_metal_t sz_levenshtein_long_layout_metal_(
    sz_levenshtein_length_bucket_t queries, sz_size_t candidates_count, sz_size_t budget, sz_size_t resident,
    sz_bool_t tiled) {
    sz_levenshtein_long_layout_metal_t layout = {0, 0, 0, tiled};
    layout.scratch_stride = tiled ? sz_size_divide_round_up(queries.length_max, sz_levenshtein_tile_side_k) * 396
                                  : sz_levenshtein_query_words(queries.length_max) * 2 * sizeof(sz_u64_t);
    sz_size_t capacity = sz_min_of_two(tiled ? resident * 4 : resident * 32 * 4,
                                       (sz_size_t)sz_levenshtein_gpu_grid_rows_max_k);
    if (layout.scratch_stride)
        capacity = sz_min_of_two(capacity, sz_max_of_two(budget / layout.scratch_stride, (sz_size_t)1));
    layout.pairs = candidates_count > capacity / queries.count ? capacity : queries.count * candidates_count;
    layout.bytes = layout.pairs * layout.scratch_stride;
    return layout;
}

/** Encodes whichever rung's @p kernel the caller chose over a grid of candidate groups by prepared
 *  queries, binding all of @p buffers , as a rung reads only those its kernel declares. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_launch_metal_(char const *kernel, sz_size_t groups, sz_size_t queries,
                                                            sz_size_t per_group, sz_metal_call_t *call,
                                                            sz_levenshtein_arguments_metal_t arguments,
                                                            sz_metal_bound_t const *buffers) {
    sz_metal_size_t const grid = {groups, queries, 1}, group = {per_group, 1, 1};
    return sz_metal_encode_(call, sz_levenshtein_source_metal_, kernel, buffers, 6, &arguments, sizeof(arguments), grid,
                            group);
}

/** Enqueues the longest-first order of @p candidates into the storage @p buffers bind after their
 *  tape: the cursors of every length key, then the order itself. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_order_longest_metal_(sz_strings_view_t candidates,
                                                                   sz_metal_bound_t const *buffers,
                                                                   sz_metal_call_t *call) {
    // The length keys' offsets scan in 32 bits.
    sz_assert_(candidates.count <= 0x7FFFFFFFull);
    sz_levenshtein_arguments_metal_t arguments = {0};
    arguments.candidates_count = candidates.count, arguments.candidates_layout = (sz_u64_t)candidates.layout;
    sz_metal_size_t const single = {1, 1, 1}, block = {sz_levenshtein_length_keys_metal_k, 1, 1};
    // One resident wave of threadgroups walks the batch, as wider grids only add tallies to merge.
    sz_size_t const groups = sz_size_divide_round_up(candidates.count, sz_levenshtein_length_keys_metal_k);
    sz_metal_size_t const grid = {
        sz_min_of_two(groups, sz_resident_groups_metal_(call, sz_levenshtein_length_keys_metal_k)), 1, 1};
    char const *const kernels[] = {
        "sz_levenshtein_length_clear_metal_kernel_", "sz_levenshtein_length_counts_metal_kernel_",
        "sz_levenshtein_length_offsets_metal_kernel_", "sz_levenshtein_length_scatter_metal_kernel_"};
    sz_metal_size_t const grids[] = {single, grid, single, grid};
    sz_status_t status = sz_success_k;
    for (sz_size_t pass = 0; pass != 4 && status == sz_success_k; ++pass)
        status = sz_metal_encode_(call, sz_levenshtein_source_metal_, kernels[pass], buffers, 3, &arguments,
                                  sizeof(arguments), grids[pass], block);
    return status;
}

/** Encodes @p pairs tiled threadgroups of @p per_group threads, one per pair, as Apple GPUs promise
 *  no forward progress between threadgroups for a pair spread over several. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_launch_tiled_metal_(sz_size_t pairs, sz_size_t per_group,
                                                                  sz_metal_bound_t const *buffers,
                                                                  sz_levenshtein_long_arguments_metal_t const *batch,
                                                                  sz_metal_call_t *call) {
    sz_metal_size_t const grid = {1, pairs, 1}, group = {per_group, 1, 1};
    return sz_metal_encode_(call, sz_levenshtein_source_metal_, "sz_levenshtein_tiled_metal_kernel_", buffers, 6, batch,
                            sizeof(*batch), grid, group);
}

/** Enqueues one pass of the bucket of long @p queries over all of @p candidates in slices of
 *  @p layout , drawn in the longest-first order @p buffers bind last. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_long_pass_metal_(sz_levenshtein_engine_t const *engine,
                                                               sz_strings_view_t const *candidates,
                                                               sz_levenshtein_length_bucket_t queries,
                                                               sz_levenshtein_long_layout_metal_t layout,
                                                               sz_levenshtein_long_arguments_metal_t batch,
                                                               sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_levenshtein_head_metal_t const *const head = (sz_levenshtein_head_metal_t const *)engine->tables.host;
    sz_u32_t const *const query_order = (sz_u32_t const *)sz_advance_bytes_const_(engine->tables.host, head->order);
    char const *const kernel = engine->symbol == sz_levenshtein_runes_k ? "sz_levenshtein_long_utf8_metal_kernel_"
                                                                        : "sz_levenshtein_long_metal_kernel_";
    sz_metal_size_t const threads = {32, 1, 1};
    batch.scratch_stride = layout.scratch_stride;
    sz_size_t const query_chunk = sz_min_of_two(queries.count, layout.pairs);
    for (sz_size_t query = 0; query < queries.count;) {
        sz_size_t const query_count = sz_min_of_two(queries.count - query, query_chunk);
        sz_size_t const candidates_chunk = layout.pairs / query_count;
        batch.common.order = (sz_u64_t)(query_order + queries.offset + query);
        for (sz_size_t candidate = 0; candidate < candidates->count;) {
            batch.candidate_first = candidate;
            batch.candidate_count = sz_min_of_two(candidates->count - candidate, candidates_chunk);
            sz_status_t status;
            if (layout.tiled)
                status = sz_levenshtein_launch_tiled_metal_(query_count * batch.candidate_count, head->tiled_per_group,
                                                            buffers, &batch, call);
            else {
                sz_metal_size_t const groups = {sz_size_divide_round_up(batch.candidate_count, threads.width),
                                                query_count, 1};
                status = sz_metal_encode_(call, sz_levenshtein_source_metal_, kernel, buffers, 6, &batch, sizeof(batch),
                                          groups, threads);
            }
            if (status != sz_success_k) return status;
            candidate += batch.candidate_count;
        }
        query += query_count;
    }
    return sz_success_k;
}

/** Enqueues every bucket of long queries against all of @p candidates : the tiled pass over a byte
 *  bucket, then the one-thread pass over the rest. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_long_metal_(sz_levenshtein_engine_t const *engine,
                                                          sz_strings_view_t const *candidates,
                                                          sz_metal_bound_t const *buffers,
                                                          sz_levenshtein_arguments_metal_t arguments,
                                                          sz_metal_call_t *call) {
    sz_levenshtein_head_metal_t const *const head = (sz_levenshtein_head_metal_t const *)engine->tables.host;
    sz_levenshtein_long_arguments_metal_t batch = {0};
    batch.common = arguments;
    batch.query_offsets = head->query_offsets, batch.query_text = head->query_text;
    for (sz_size_t query_bucket = 0; query_bucket != sz_levenshtein_length_buckets_k; ++query_bucket) {
        sz_levenshtein_length_bucket_t const queries = head->long_buckets[query_bucket];
        if (!queries.count) continue;
        sz_bool_t const tiled = sz_levenshtein_long_tiled_metal_(engine->symbol, queries.length_max);
        batch.words_stride = sz_levenshtein_query_words(queries.length_max);
        sz_status_t status = sz_success_k;
        if (tiled)
            status = sz_levenshtein_long_pass_metal_(
                engine, candidates, queries,
                sz_levenshtein_long_layout_metal_(queries, candidates->count, head->long_budget, head->tiled_resident,
                                                  sz_true_k),
                batch, buffers, call);
        if (status == sz_success_k)
            status = sz_levenshtein_long_pass_metal_(
                engine, candidates, queries,
                sz_levenshtein_long_layout_metal_(queries, candidates->count, head->long_budget, head->long_resident,
                                                  sz_false_k),
                batch, buffers, call);
        if (status != sz_success_k) return status;
    }
    return sz_success_k;
}

/** Launches every short-query bucket's rung over @p candidates , one grid for the consecutive
 *  buckets sharing an entry point, the threaded rungs drawing them in the longest-first order. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_rounds_metal_(sz_levenshtein_engine_t const *engine,
                                                            sz_strings_view_t const *candidates,
                                                            sz_metal_bound_t const *buffers,
                                                            sz_levenshtein_arguments_metal_t arguments,
                                                            sz_metal_call_t *call) {
    char const *const block = (char const *)engine->tables.host;
    sz_levenshtein_head_metal_t const *const head = (sz_levenshtein_head_metal_t const *)block;
    sz_size_t const *const bucket_offsets = (sz_size_t const *)sz_advance_bytes_const_(block, head->bucket_offsets);
    sz_size_t const *const per_group = (sz_size_t const *)sz_advance_bytes_const_(block, head->per_group);
    sz_u32_t const *const query_order = (sz_u32_t const *)sz_advance_bytes_const_(block, head->order);
    for (sz_size_t bucket = 0, next = 0; bucket != head->buckets; bucket = next) {
        char const *const kernel = sz_levenshtein_entry_point_metal_(engine->symbol, bucket);
        // Each row reads its own query's word count, so an entry point's buckets share one grid.
        sz_size_t threads = per_group[bucket];
        for (next = bucket + 1;
             next != head->buckets && sz_levenshtein_entry_point_metal_(engine->symbol, next) == kernel; ++next)
            threads = sz_max_of_two(threads, per_group[next]);
        sz_size_t const first = bucket_offsets[bucket], last = bucket_offsets[next];
        if (first == last) continue;
        sz_size_t const candidates_per_group = bucket + 1 < sz_levenshtein_gpu_warp_words_min_k
                                                   ? threads
                                                   : threads / sz_levenshtein_gpu_warp_lanes_k;
        sz_size_t const groups = sz_size_divide_round_up(candidates->count, candidates_per_group);
        for (sz_size_t row = first; row < last; row += sz_levenshtein_gpu_grid_rows_max_k) {
            sz_size_t const rows = sz_min_of_two(last - row, (sz_size_t)sz_levenshtein_gpu_grid_rows_max_k);
            arguments.order = (sz_u64_t)(query_order + row);
            sz_status_t const launched = sz_levenshtein_launch_metal_(kernel, groups, rows, threads, call, arguments,
                                                                      buffers);
            if (launched != sz_success_k) return launched;
        }
    }
    return sz_success_k;
}

/** Whether a round launches a threaded rung, which draws its candidates in the longest-first
 *  order. */
STRINGZILLA_INLINE sz_bool_t sz_levenshtein_threaded_metal_(sz_levenshtein_engine_t const *engine) {
    sz_levenshtein_head_metal_t const *const head = (sz_levenshtein_head_metal_t const *)engine->tables.host;
    sz_size_t const *const bucket_offsets = (sz_size_t const *)sz_advance_bytes_const_(engine->tables.host,
                                                                                       head->bucket_offsets);
    for (sz_size_t bucket = 0; bucket != head->buckets && bucket + 1 < sz_levenshtein_gpu_warp_words_min_k; ++bucket)
        if (bucket_offsets[bucket] != bucket_offsets[bucket + 1]) return sz_true_k;
    return sz_false_k;
}

/** Bytes a round over @p candidates_count candidates takes from the caller's workspace: the
 *  longest-first order the threaded rungs and the long queries draw candidates in, which
 *  @p order_bytes reports alone, then the long queries' scratch. */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_workspace_metal_(sz_levenshtein_engine_t const *engine,
                                                               sz_size_t candidates_count, sz_size_t *order_bytes,
                                                               sz_size_t *workspace_bytes) {
    sz_levenshtein_head_metal_t const *const head = (sz_levenshtein_head_metal_t const *)engine->tables.host;
    sz_size_t const *const bucket_offsets = (sz_size_t const *)sz_advance_bytes_const_(engine->tables.host,
                                                                                       head->bucket_offsets);
    *order_bytes = 0, *workspace_bytes = 0;
    if (!candidates_count || !engine->count) return sz_success_k;
    sz_bool_t const long_queries = bucket_offsets[head->buckets] != engine->count ? sz_true_k : sz_false_k;
    if (long_queries || sz_levenshtein_threaded_metal_(engine)) {
        // The length keys' offsets scan in 32 bits.
        if (candidates_count > 0x7FFFFFFFu) return sz_unexpected_dimensions_k;
        *order_bytes = sz_levenshtein_align64_((sz_levenshtein_length_keys_metal_k + candidates_count) *
                                               sizeof(sz_size_t));
    }
    sz_size_t scratch_bytes = 0;
    for (sz_size_t bucket = 0; long_queries && bucket != sz_levenshtein_length_buckets_k; ++bucket) {
        sz_levenshtein_length_bucket_t const queries = head->long_buckets[bucket];
        if (!queries.count) continue;
        if (sz_levenshtein_long_tiled_metal_(engine->symbol, queries.length_max))
            scratch_bytes = sz_max_of_two(
                scratch_bytes, sz_levenshtein_long_layout_metal_(queries, candidates_count, head->long_budget,
                                                                 head->tiled_resident, sz_true_k)
                                   .bytes);
        scratch_bytes = sz_max_of_two(scratch_bytes,
                                      sz_levenshtein_long_layout_metal_(queries, candidates_count, head->long_budget,
                                                                        head->long_resident, sz_false_k)
                                          .bytes);
    }
    if (scratch_bytes > STRINGZILLA_SIZE_MAX - *order_bytes) return sz_unexpected_dimensions_k;
    *workspace_bytes = *order_bytes + scratch_bytes;
    return sz_success_k;
}

/** Encodes one round into @p call : the longest-first order where a rung will draw through it, the
 *  short-query rungs, then the long queries, all in the caller's @p workspace . */
STRINGZILLA_INLINE sz_status_t sz_levenshtein_distances_metal_(sz_levenshtein_engine_t const *engine,
                                                               sz_strings_view_t const *candidates,
                                                               sz_size_t *distances, sz_size_t distances_stride,
                                                               sz_size_t bound, void *workspace,
                                                               sz_size_t workspace_bytes, sz_metal_call_t *call) {
    sz_size_t distances_stride_entries;
    sz_status_t status = sz_stride_entries_(distances_stride, sizeof(sz_size_t), candidates->count,
                                            &distances_stride_entries);
    if (status != sz_success_k) return status;
    if (candidates->count == 0 || engine->count == 0) return sz_success_k;
    if (engine->count > 1 &&
        distances_stride_entries > (STRINGZILLA_SIZE_MAX - candidates->count) / (engine->count - 1))
        return sz_unexpected_dimensions_k;
    sz_size_t const distances_count = (engine->count - 1) * distances_stride_entries + candidates->count;
    if (distances_count > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t)) return sz_unexpected_dimensions_k;

    // The engine's block, the candidates' payload and offsets, the distances, the long queries'
    // scratch and the candidates' order, in kernel order.
    sz_metal_bound_t buffers[6] = {{0}};
    if (!sz_metal_resolve_call_(call, engine->tables.host, engine->tables.bytes, &buffers[0]) ||
        !sz_metal_resolve_call_(call, distances, distances_count * sizeof(sz_size_t), &buffers[3]))
        return sz_device_memory_mismatch_k;
    status = sz_metal_tape_call_(call, candidates, &buffers[1], &buffers[2]);
    if (status != sz_success_k) return status;

    sz_size_t order_bytes, required_bytes;
    status = sz_levenshtein_workspace_metal_(engine, candidates->count, &order_bytes, &required_bytes);
    if (status != sz_success_k) return status;
    if (required_bytes && (!workspace || workspace_bytes < required_bytes)) return sz_unexpected_dimensions_k;
    sz_metal_bound_t storage = {STRINGZILLA_NULL, 0};
    if (required_bytes && !sz_metal_resolve_call_(call, workspace, workspace_bytes, &storage))
        return sz_device_memory_mismatch_k;
    if (required_bytes && (sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;

    // Empty long queries take no scratch, but the long kernel still declares the slot.
    if (required_bytes != order_bytes)
        buffers[4].buffer = storage.buffer, buffers[4].offset = storage.offset + order_bytes;
    else if (required_bytes) buffers[4] = storage;
    if (order_bytes) {
        buffers[5].buffer = storage.buffer;
        buffers[5].offset = storage.offset + sz_levenshtein_length_keys_metal_k * sizeof(sz_size_t);
        sz_metal_bound_t const order_buffers[3] = {buffers[1], buffers[2], storage};
        status = sz_levenshtein_order_longest_metal_(*candidates, order_buffers, call);
    }
    sz_levenshtein_arguments_metal_t arguments;
    arguments.engine_host = (sz_u64_t)engine->tables.host;
    arguments.masks = (sz_u64_t)engine->masks, arguments.masks_offsets = (sz_u64_t)engine->masks_offsets;
    arguments.symbol_to_class = (sz_u64_t)engine->symbol_to_class, arguments.lengths = (sz_u64_t)engine->lengths;
    arguments.order = 0;
    arguments.candidates_count = candidates->count, arguments.distances_stride = distances_stride_entries;
    arguments.bound = bound;
    arguments.candidates_layout = (sz_u64_t)candidates->layout;
    if (status == sz_success_k) status = sz_levenshtein_rounds_metal_(engine, candidates, buffers, arguments, call);
    if (status != sz_success_k) return status;
    sz_levenshtein_head_metal_t const *const head = (sz_levenshtein_head_metal_t const *)engine->tables.host;
    sz_size_t const *const bucket_offsets = (sz_size_t const *)sz_advance_bytes_const_(engine->tables.host,
                                                                                       head->bucket_offsets);
    if (bucket_offsets[head->buckets] == engine->count) return sz_success_k;
    return sz_levenshtein_long_metal_(engine, candidates, buffers, arguments, call);
}

STRINGZILLA_API sz_status_t sz_levenshtein_distances_workspace_metal(sz_levenshtein_engine_t const *engine,
                                                                     sz_size_t candidates_count,
                                                                     sz_size_t candidates_bytes,
                                                                     sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_unused_(candidates_bytes);
    sz_stream_metal_t_ *const record = sz_stream_record_metal_(stream);
    sz_metal_bound_t memory;
    if (!record) return sz_missing_gpu_k;
    if (!sz_metal_resolve_(record, engine->tables.host, engine->tables.bytes, &memory))
        return sz_device_memory_mismatch_k;
    sz_size_t order_bytes, bytes;
    sz_status_t const status = sz_levenshtein_workspace_metal_(engine, candidates_count, &order_bytes, &bytes);
    if (status == sz_success_k) sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return status;
}

STRINGZILLA_API sz_status_t sz_levenshtein_distances_metal(sz_levenshtein_engine_t const *engine,
                                                           sz_strings_view_t const *candidates,
                                                           sz_size_t const *symbol_counts, sz_size_t const *order,
                                                           sz_size_t bound, sz_size_t *distances,
                                                           sz_size_t distances_stride, void *workspace,
                                                           sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_unused_(symbol_counts), sz_unused_(order);
    sz_metal_call_t call;
    sz_status_t const status = sz_device_enter_tape_metal_(stream, engine->count ? candidates->count : 0, &call);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    return sz_metal_commit_(&call, sz_levenshtein_distances_metal_(engine, candidates, distances, distances_stride,
                                                                   bound, workspace, workspace_bytes, &call));
}
#endif // STRINGZILLA_FAMILY_LEVENSHTEIN

#pragma endregion Metal

#endif // STRINGZILLA_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_METAL_
#endif // STRINGZILLA_LEVENSHTEIN_METAL_H_
