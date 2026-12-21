/**
 *  @file include/stringzilla/subdocuments/metal.h
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief Metal backend for path queries on Apple7 and newer: the paths compiled on the host into
 *      one shared block, and the CUDA tier's launches as dispatches.
 *
 *  @sa include/stringzilla/subdocuments/metal.metal, the kernels this embeds
 *  @sa include/stringzilla/subdocuments/cuda.cuh, the CUDA sibling
 *
 *  The verbs keep the serial tier's shape, with a record of @c sz_stream_init_metal or
 *  @c sz_stream_adopt_metal as the stream. Every block the kernels read must come from a Metal
 *  allocator of this library on that stream's device, the caller's workspace and verdict words
 *  included, and documents must be tapes.
 *  Nonempty calls wait once before checking tape extents. Kernels clear the header, route the
 *  batch, walk, walk the listed documents again, walk the large ones over chunks, scan the counts
 *  and store, and write the first malformed document and the overflow into the caller's words.
 */
#ifndef STRINGZILLA_SUBDOCUMENTS_METAL_H_
#define STRINGZILLA_SUBDOCUMENTS_METAL_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_METAL_

#include "stringzilla/metal.h"               // `sz_metal_bound_t`
#include "stringzilla/subdocuments/serial.h" // `sz_subdocuments_key_bytes_`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_METAL

#pragma region Metal

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"

#if STRINGZILLA_FAMILY_SUBDOCUMENTS
/** The MSL source of the walks, compiled once per device behind the shared prelude. */
static char const sz_subdocuments_source_metal_[] = {
#embed "stringzilla/subdocuments/metal.metal"
    , 0};
#endif // STRINGZILLA_FAMILY_SUBDOCUMENTS
#pragma clang diagnostic pop

/** Threads every threadgroup runs. */
enum { sz_subdocuments_threads_per_group_metal_k = 256 };

/** Threads of a SIMD group, 32 on every Apple GPU, which walk one JSON document together. */
enum { sz_subdocuments_group_lanes_metal_k = 32 };

/** Frames a thread's stack holds in the first walk, past which a document waits for the second. */
enum { sz_subdocuments_frames_metal_k = 16 };

/** Frames past which a document the cooperative walk takes goes to it rather than to the second
 *  walk, as the kernels' constant of the same name. */
enum { sz_subdocuments_deep_frames_metal_k = 1 << 16 };

/** Bytes a JSON document under paths without filters must pass for its batch to take the
 *  cooperative walk at all, as a thread may walk a shorter one sooner than its dispatches end. */
enum { sz_subdocuments_large_bytes_metal_k = 1 << 17 };

/** Threads whose share of a batch's bytes a document must pass to walk over chunks once the batch
 *  takes the cooperative walk, as its one thread would still be walking after the others end. */
enum { sz_subdocuments_large_walkers_metal_k = 4 };

/** Bytes of each chunk a large document is cut into, as the kernels' constant of the same name. */
enum { sz_subdocuments_chunk_bytes_metal_k = 256 };

/** Chunks the listed documents span together at most, 4 GiB of text, so 32-bit numbers address
 *  their tokens; a workspace may hold fewer. */
enum { sz_subdocuments_large_chunks_metal_k = 1 << 24 };

/** Entries of one level of depth minima each entry of the level above summarizes. */
enum { sz_subdocuments_minima_fanout_metal_k = 32 };

/** Tiles a cooperative scan cuts its values into at most, one threadgroup each. */
enum { sz_subdocuments_scan_tiles_metal_k = 1024 };

/** Words of the header the kernels publish through: the first malformed document, the listed deep
 *  ones and the frames the deepest needs, the listed large ones and their chunks, the deepest
 *  nesting, the listed documents no stack fits, and the routed bytes. */
enum { sz_subdocuments_header_words_metal_k = 8 };

/** The buffers a call binds, in the kernels' numbering, the launch record after the last. */
enum {
    sz_subdocuments_memory_buffer_metal_k,
    sz_subdocuments_scratch_buffer_metal_k,
    sz_subdocuments_documents_buffer_metal_k,
    sz_subdocuments_documents_offsets_buffer_metal_k,
    sz_subdocuments_matches_buffer_metal_k,
    sz_subdocuments_matches_offsets_buffer_metal_k,
    sz_subdocuments_counts_buffer_metal_k,
    sz_subdocuments_regex_buffer_metal_k,
    sz_subdocuments_malformed_buffer_metal_k,
    sz_subdocuments_overflow_buffer_metal_k,
    sz_subdocuments_buffers_metal_k,
};

/** The kernels a call dispatches, by their names in the embedded source, as
 *  @c sz_subdocuments_entry_points_cuda_t holds the CUDA tier's. */
typedef struct sz_subdocuments_entry_points_metal_t {

    /** Clears the header, as @c sz_subdocuments_start_metal_kernel_ does where CUDA memsets it. */
    char const *start;

    /** Settles the routed bytes, as @c sz_subdocuments_route_metal_kernel_ does. */
    char const *route;

    /** Writes the call's verdicts into the caller's words, as
     *  @c sz_subdocuments_publish_metal_kernel_ does. */
    char const *publish;

    /** Drops refused documents' chunks and publishes the deepest nesting, as
     *  @c sz_subdocuments_large_drop_metal_kernel_ does. */
    char const *large_drop;

    /** Walks each document, or each listed one, with a thread, as
     *  @c sz_subdocuments_walk_metal_kernel_ does. */
    char const *walk;

    /** Walks each JSON document of the first walk with a SIMD group, as
     *  @c sz_subdocuments_walk_group_metal_kernel_ does. */
    char const *group_walk;

    /** Marks the documents a counting walk found a match in, as
     *  @c sz_subdocuments_contains_metal_kernel_ does. */
    char const *contains;

    /** The passes over the large documents' chunks in dispatch order, each as its
     *  @c _metal_kernel_ runs it. */
    char const *large_lengths;
    char const *large_summary;
    char const *large_count;
    char const *large_check;
    char const *large_tokens;
    char const *large_minima;
    char const *large_parents;
    char const *large_closes;
    char const *large_sums;
    char const *large_offsets;
    char const *large_selectors;
    char const *large_jump;
    char const *large_advance;
    char const *large_walk;
    char const *large_finish;

    /** The three dispatches of a scan over the large documents' chunks or the counts, as
     *  @c sz_subdocuments_large_reduce_metal_kernel_ and the two after it run them. */
    char const *large_reduce;
    char const *large_carry;
    char const *large_apply;
} sz_subdocuments_entry_points_metal_t;

/** The Metal tier's entry points. */
static sz_subdocuments_entry_points_metal_t const sz_subdocuments_entry_points_metal_ = {
    "sz_subdocuments_start_metal_kernel_",         "sz_subdocuments_route_metal_kernel_",
    "sz_subdocuments_publish_metal_kernel_",       "sz_subdocuments_large_drop_metal_kernel_",
    "sz_subdocuments_walk_metal_kernel_",          "sz_subdocuments_walk_group_metal_kernel_",
    "sz_subdocuments_contains_metal_kernel_",      "sz_subdocuments_large_lengths_metal_kernel_",
    "sz_subdocuments_large_summary_metal_kernel_", "sz_subdocuments_large_count_metal_kernel_",
    "sz_subdocuments_large_check_metal_kernel_",   "sz_subdocuments_large_tokens_metal_kernel_",
    "sz_subdocuments_large_minima_metal_kernel_",  "sz_subdocuments_large_parents_metal_kernel_",
    "sz_subdocuments_large_closes_metal_kernel_",  "sz_subdocuments_large_sums_metal_kernel_",
    "sz_subdocuments_large_offsets_metal_kernel_", "sz_subdocuments_large_selectors_metal_kernel_",
    "sz_subdocuments_large_jump_metal_kernel_",    "sz_subdocuments_large_advance_metal_kernel_",
    "sz_subdocuments_large_walk_metal_kernel_",    "sz_subdocuments_large_finish_metal_kernel_",
    "sz_subdocuments_large_reduce_metal_kernel_",  "sz_subdocuments_large_carry_metal_kernel_",
    "sz_subdocuments_large_apply_metal_kernel_",
};

/** The cooperative walk of the listed large documents as host addresses inside the workspace and
 *  its shape, laid out as the kernels' record of the same name. */
typedef struct {
    sz_u64_t firsts, malformed, transfers, tokens, opens, depths, extremes, sums, matches, tiles, scanned;
    sz_u64_t starts, positions, openers, closers, minima, parents, elements, jumps;
    sz_u64_t keys, kinds, offsets, selectors, lives, carried;
    sz_u64_t listed, bound, chunks, containers, containers_count, threads, key_bytes, levels;
    sz_u64_t minima_offsets[8];
    sz_u64_t scanned_count, scan_tiles, round, rounds;
    sz_u32_t compose, storing, carried_buffer, descendants;
} sz_subdocuments_large_metal_t;

/** The launch record, laid out as the kernels' record of the same name. */
typedef struct {
    sz_u64_t engine_host, scratch_host, regex_host;
    sz_u64_t names_data, names_offsets, names_slots, names_steps, wildcard_steps, descendant_steps, relative_steps;
    sz_u64_t attribute_steps, text_steps, filter_steps, filters_roots, filters, instructions, strings_data, final_steps;
    sz_u64_t root_steps, slices, slices_offsets, steps_paths, byte_to_class, forward_rows;
    sz_u64_t header, counted, deep, keys, stacks, large_list;
    sz_u64_t documents_count, documents_layout, counts_stride, matches_capacity, items, threads, frames, frame_words;
    sz_u64_t key_bytes, large_bytes, stacks_bytes, large_chunks, large_shares;
    sz_u32_t words_count, names_slots_count, filters_count, format, listed, storing;
    sz_u32_t forward_start, forward_accepts_begin, classes_count;
    sz_subdocuments_large_metal_t large;
} sz_subdocuments_arguments_metal_t;

/** Opens one call on @p stream with every buffer the kernels name bound into @p buffers, the
 *  caller's @p workspace standing in for the outputs a verb has not got; the caller commits the
 *  call whatever this returns. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_open_metal_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, void *outputs, sz_size_t outputs_bytes,
    sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets, sz_size_t *malformed_index,
    sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes, sz_metal_call_t *call, sz_metal_bound_t *buffers,
    sz_stream_t stream) {
    sz_status_t status = sz_device_enter_tape_metal_(stream, documents->count, call);
    for (sz_size_t index = 0; index != sz_subdocuments_buffers_metal_k; ++index)
        buffers[index].buffer = STRINGZILLA_NULL, buffers[index].offset = 0;
    if (status != sz_success_k) return status;
    if (!sz_metal_resolve_call_(call, engine->memory, engine->memory_bytes,
                                buffers + sz_subdocuments_memory_buffer_metal_k) ||
        !sz_metal_resolve_call_(call, workspace, workspace_bytes, buffers + sz_subdocuments_scratch_buffer_metal_k) ||
        !sz_metal_resolve_call_(call, malformed_index, sizeof(sz_size_t),
                                buffers + sz_subdocuments_malformed_buffer_metal_k) ||
        !sz_metal_resolve_call_(call, overflow, sizeof(sz_size_t), buffers + sz_subdocuments_overflow_buffer_metal_k) ||
        (outputs &&
         !sz_metal_resolve_call_(call, outputs, outputs_bytes, buffers + sz_subdocuments_counts_buffer_metal_k)) ||
        (matches_offsets &&
         !sz_metal_resolve_call_(call, matches_offsets,
                                 sz_size_saturating_mul(sz_size_saturating_add(documents->count, 1), sizeof(sz_size_t)),
                                 buffers + sz_subdocuments_matches_offsets_buffer_metal_k)) ||
        (matches_capacity &&
         !sz_metal_resolve_call_(call, matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t)),
                                 buffers + sz_subdocuments_matches_buffer_metal_k)) ||
        (engine->patterns_count && !sz_metal_resolve_call_(call, engine->regex.memory, engine->regex.memory_bytes,
                                                           buffers + sz_subdocuments_regex_buffer_metal_k)))
        return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    // A batch of none reads no tape, which may be the empty view's null offsets.
    if (documents->count)
        status = sz_metal_tape_call_(call, documents, buffers + sz_subdocuments_documents_buffer_metal_k,
                                     buffers + sz_subdocuments_documents_offsets_buffer_metal_k);
    for (sz_size_t index = sz_subdocuments_documents_buffer_metal_k; index != sz_subdocuments_buffers_metal_k; ++index)
        if (!buffers[index].buffer) buffers[index] = buffers[sz_subdocuments_scratch_buffer_metal_k];
    return status;
}

#if STRINGZILLA_FAMILY_SUBDOCUMENTS

/** Encodes @p pipeline over @p groups threadgroups with @p arguments into @p call. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_dispatch_pipeline_metal_(
    sz_metal_call_t *call, sz_metal_bound_t const *buffers, void *pipeline,
    sz_subdocuments_arguments_metal_t const *arguments, sz_size_t groups) {
    sz_metal_size_t const grid = {groups, 1, 1}, threads = {sz_subdocuments_threads_per_group_metal_k, 1, 1};
    return sz_metal_encode_pipeline_(call, pipeline, buffers, sz_subdocuments_buffers_metal_k, arguments,
                                     sizeof(*arguments), grid, threads);
}

/** Encodes kernel @p name as @ref sz_subdocuments_dispatch_pipeline_metal_ does. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_dispatch_metal_(sz_metal_call_t *call, sz_metal_bound_t const *buffers,
                                                               char const *name,
                                                               sz_subdocuments_arguments_metal_t const *arguments,
                                                               sz_size_t groups) {
    void *const pipeline = sz_metal_pipeline_(call->record, sz_subdocuments_source_metal_, name);
    return sz_subdocuments_dispatch_pipeline_metal_(call, buffers, pipeline, arguments, groups);
}
#endif // STRINGZILLA_FAMILY_SUBDOCUMENTS

/** Whether a SIMD group walks each JSON document the first walk takes: filters and relative paths
 *  keep a frame per structural byte, past what a group's stack holds, and XML walks each document
 *  on one thread. */
STRINGZILLA_INLINE sz_bool_t sz_subdocuments_grouped_metal_(sz_subdocuments_engine_t const *engine) {
    sz_u64_t relative = 0;
    for (sz_size_t word = 0; word != engine->words_count; ++word) relative |= engine->relative_steps[word];
    return (sz_bool_t)(engine->format == sz_subdocuments_json_k && !engine->filters_count && !relative);
}

#if STRINGZILLA_FAMILY_SUBDOCUMENTS

/** Threads the device of @p call keeps resident on the first walk of @p engine, which every call's
 *  walkers and grids scale with, as @c sz_subdocuments_resident_threads_cuda_ counts them. */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_resident_threads_metal_(sz_subdocuments_engine_t const *engine,
                                                                     sz_metal_call_t const *call) {
    char const *const walk = sz_subdocuments_grouped_metal_(engine) ? sz_subdocuments_entry_points_metal_.group_walk
                                                                    : sz_subdocuments_entry_points_metal_.walk;
    void *const pipeline = sz_metal_pipeline_(call->record, sz_subdocuments_source_metal_, walk);
    return sz_resident_groups_metal_(call, pipeline, sz_subdocuments_threads_per_group_metal_k) *
           sz_subdocuments_threads_per_group_metal_k;
}

/** Walkers among the @p resident_threads of the first walk of @p engine: a SIMD group each where it
 *  walks grouped, a thread each otherwise, as @c sz_subdocuments_walkers_cuda_ counts them. */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_walkers_metal_(sz_subdocuments_engine_t const *engine,
                                                            sz_size_t resident_threads) {
    return resident_threads / (sz_subdocuments_grouped_metal_(engine) ? sz_subdocuments_group_lanes_metal_k : 1);
}
#endif // STRINGZILLA_FAMILY_SUBDOCUMENTS

/** Takes @p bytes past @p offset, each array 64-byte aligned, and returns where they start. */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_take_metal_(sz_size_t *offset, sz_size_t bytes) {
    sz_size_t const taken = *offset;
    *offset += sz_size_divide_round_up(bytes, 64) * 64;
    return taken;
}

/**
 *  @brief Points @p large at host addresses from @p region on for up to @p listed documents over
 *      @p chunks chunks: the values of the documents and the chunks, @p tokens tokens and
 *      @p containers containers.
 *
 *  The layout is the one @c sz_subdocuments_large_layout_simt_ gives the CUDA walk.
 *
 *  @return Bytes the region spans.
 */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_large_layout_metal_(sz_subdocuments_engine_t const *engine,
                                                                 sz_u64_t region, sz_size_t listed, sz_size_t chunks,
                                                                 sz_size_t threads, sz_size_t key_bytes,
                                                                 sz_size_t tokens, sz_size_t containers,
                                                                 sz_subdocuments_large_metal_t *large) {
    sz_size_t const values = (chunks + 1) * sizeof(sz_u64_t), words = engine->words_count;
    sz_size_t offset = 0, level = 1, size = containers, minima = containers, word;
    sz_u64_t descendants = 0;
    for (word = 0; word != words; ++word) descendants |= engine->descendant_steps[word];
    large->firsts = region + sz_subdocuments_take_metal_(&offset, (listed + 1) * sizeof(sz_u64_t));
    large->malformed = region + sz_subdocuments_take_metal_(&offset, listed * sizeof(sz_u32_t));
    large->transfers = region + sz_subdocuments_take_metal_(&offset, values);
    large->tokens = region + sz_subdocuments_take_metal_(&offset, values);
    large->opens = region + sz_subdocuments_take_metal_(&offset, values);
    large->depths = region + sz_subdocuments_take_metal_(&offset, values);
    large->extremes = region + sz_subdocuments_take_metal_(&offset, values);
    large->sums = region + sz_subdocuments_take_metal_(&offset, values);
    large->matches = region + sz_subdocuments_take_metal_(&offset, values);
    large->tiles = region + sz_subdocuments_take_metal_(&offset, sz_subdocuments_scan_tiles_metal_k * sizeof(sz_u64_t));
    large->starts = region + sz_subdocuments_take_metal_(&offset, chunks * sizeof(sz_u32_t));
    large->keys = region + sz_subdocuments_take_metal_(&offset, threads * key_bytes);
    large->positions = region + sz_subdocuments_take_metal_(&offset, tokens * sizeof(sz_u32_t));
    large->kinds = region + sz_subdocuments_take_metal_(&offset, tokens);
    large->openers = region + sz_subdocuments_take_metal_(&offset, containers * sizeof(sz_u32_t));
    large->closers = region + sz_subdocuments_take_metal_(&offset, containers * sizeof(sz_u32_t));
    large->parents = region + sz_subdocuments_take_metal_(&offset, containers * sizeof(sz_u32_t));
    large->elements = region + sz_subdocuments_take_metal_(&offset, containers * sizeof(sz_u32_t));
    large->minima_offsets[0] = 0;
    for (; size > sz_subdocuments_minima_fanout_metal_k; ++level) {
        size = sz_size_divide_round_up(size, sz_subdocuments_minima_fanout_metal_k);
        large->minima_offsets[level] = minima, minima += size;
    }
    large->minima_offsets[level] = minima, large->levels = level;
    large->minima = region + sz_subdocuments_take_metal_(&offset, minima * sizeof(sz_u32_t));
    large->offsets = region + sz_subdocuments_take_metal_(&offset, containers * sizeof(sz_u64_t));
    large->selectors = region + sz_subdocuments_take_metal_(&offset, containers * sizeof(sz_u64_t));
    large->lives = region + sz_subdocuments_take_metal_(&offset, 2 * containers * words * sizeof(sz_u64_t));
    // Without descendant segments every live set is its parent's advanced, and nothing is gathered.
    large->descendants = descendants != 0;
    large->jumps = region + sz_subdocuments_take_metal_(&offset, descendants ? 2 * containers * sizeof(sz_u32_t) : 0);
    large->carried = region +
                     sz_subdocuments_take_metal_(&offset, descendants ? 4 * containers * words * sizeof(sz_u64_t) : 0);
    large->listed = listed, large->chunks = chunks, large->containers_count = containers, large->threads = threads;
    large->key_bytes = key_bytes;
    return offset;
}

/** Words of one frame of the kernels' walks, as @c sz_subdocuments_frame_words_simt_ counts them:
 *  the header, the live set, and in XML the positional counters, two to a word. */
STRINGZILLA_INLINE sz_size_t sz_subdocuments_frame_words_metal_(sz_subdocuments_engine_t const *engine) {
    sz_size_t const counters = engine->format == sz_subdocuments_xml_k
                                   ? sz_size_divide_round_up(engine->slices_offsets[engine->steps_count], 2)
                                   : 0;
    return sz_subdocuments_frame_header_words_() + engine->words_count + counters;
}

/** Where a call's workspace keeps each part, as @c sz_subdocuments_plan_simt_ plans the CUDA
 *  tier's: the header, the counts, the deep and the large lists, the key buffers and the
 *  tiles of the counts' scan of @c threads first-walk walkers, the stacks both walks share,
 *  and the cooperative walk's arrays for @c chunks chunks and @c large_threads threads from
 *  @c region on. */
typedef struct sz_subdocuments_plan_metal_t {
    sz_size_t threads, counted, deep, large, keys, tiles, stacks, stacks_bytes, region, chunks, large_threads, bytes;
} sz_subdocuments_plan_metal_t;

/** Plans a call over up to @p count documents of @p documents_bytes bytes together, walked by up
 *  to @p walkers walkers at once and the cooperative walk by @p resident_threads threads, with the
 *  bounds @c sz_subdocuments_plan_simt_ takes. */
STRINGZILLA_INLINE sz_subdocuments_plan_metal_t sz_subdocuments_plan_metal_(sz_subdocuments_engine_t const *engine,
                                                                            sz_size_t count, sz_size_t documents_bytes,
                                                                            sz_size_t walkers,
                                                                            sz_size_t resident_threads) {
    sz_size_t const frame_bytes = sz_subdocuments_frame_words_metal_(engine) * sizeof(sz_u64_t);
    sz_size_t const key_bytes = sz_subdocuments_key_bytes_(engine);
    sz_bool_t const cooperative = (sz_bool_t)(engine->format == sz_subdocuments_json_k && !engine->filters_count);
    sz_size_t const deep_frames = cooperative
                                      ? sz_min_of_two(documents_bytes, (sz_size_t)sz_subdocuments_deep_frames_metal_k)
                                      : documents_bytes;
    sz_subdocuments_plan_metal_t plan;
    sz_subdocuments_large_metal_t large;
    plan.threads = sz_min_of_two(count, walkers);
    plan.counted = sz_subdocuments_header_words_metal_k * sizeof(sz_u32_t);
    plan.deep = plan.counted + (count + 1) * sizeof(sz_u64_t);
    plan.large = plan.deep + sz_size_divide_round_up(count, 2) * sizeof(sz_u64_t);
    plan.keys = plan.large + 2 * count * sizeof(sz_u64_t);
    plan.tiles = plan.keys + plan.threads * key_bytes;
    plan.stacks = plan.tiles + sz_subdocuments_scan_tiles_metal_k * sizeof(sz_u64_t);
    plan.stacks_bytes = sz_max_of_two(plan.threads * sz_subdocuments_frames_metal_k,
                                      deep_frames + sz_subdocuments_spare_frames_(engine)) *
                        frame_bytes;
    plan.region = sz_size_divide_round_up(plan.stacks + plan.stacks_bytes, 64) * 64;
    // Frame- and length-routed documents both pass this floor, each rounding up one more chunk.
    sz_size_t const listed_floor = sz_subdocuments_deep_frames_metal_k - sz_subdocuments_spare_frames_(engine);
    plan.chunks = cooperative && documents_bytes > listed_floor
                      ? sz_min_of_two(sz_size_divide_round_up(documents_bytes, sz_subdocuments_chunk_bytes_metal_k) +
                                          documents_bytes / listed_floor,
                                      (sz_size_t)sz_subdocuments_large_chunks_metal_k)
                      : 0;
    plan.large_threads = sz_min_of_two(resident_threads,
                                       sz_size_divide_round_up(plan.chunks * sz_subdocuments_chunk_bytes_metal_k / 2,
                                                               sz_subdocuments_threads_per_group_metal_k) *
                                           sz_subdocuments_threads_per_group_metal_k);
    plan.bytes = plan.region;
    if (plan.chunks)
        plan.bytes += sz_subdocuments_large_layout_metal_(engine, 0, count, plan.chunks, plan.large_threads, key_bytes,
                                                          plan.chunks * sz_subdocuments_chunk_bytes_metal_k,
                                                          plan.chunks * sz_subdocuments_chunk_bytes_metal_k / 2,
                                                          &large);
    return plan;
}

/** The plan of the most bytes of documents @p workspace_bytes holds for @p count documents, as
 *  @c sz_subdocuments_plan_fit_simt_ finds it. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_plan_fit_metal_(sz_subdocuments_engine_t const *engine, sz_size_t count,
                                                               sz_size_t workspace_bytes, sz_size_t walkers,
                                                               sz_size_t resident_threads,
                                                               sz_subdocuments_plan_metal_t *plan) {
    sz_bool_t const cooperative = (sz_bool_t)(engine->format == sz_subdocuments_json_k && !engine->filters_count);
    sz_size_t const frame_bytes = sz_subdocuments_frame_words_metal_(engine) * sizeof(sz_u64_t);
    // A plan without chunks takes a frame per byte, and one with them caps every part that grows.
    sz_size_t low = 0, high = cooperative ? workspace_bytes : workspace_bytes / frame_bytes;
    *plan = sz_subdocuments_plan_metal_(engine, count, 0, walkers, resident_threads);
    if (plan->bytes > workspace_bytes) return sz_unexpected_dimensions_k;
    while (low != high) {
        sz_size_t const middle = high - (high - low) / 2;
        if (sz_subdocuments_plan_metal_(engine, count, middle, walkers, resident_threads).bytes <= workspace_bytes)
            low = middle;
        else high = middle - 1;
    }
    *plan = sz_subdocuments_plan_metal_(engine, count, low, walkers, resident_threads);
    return sz_success_k;
}

#if STRINGZILLA_FAMILY_SUBDOCUMENTS
/** Encodes an exclusive scan of the @p count values at host address @p values in three dispatches:
 *  summing them, or composing the chunks' effects on the carries when @p compose is set. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_scan_metal_(sz_metal_call_t *call, sz_metal_bound_t const *buffers,
                                                                 sz_subdocuments_arguments_metal_t *arguments,
                                                                 sz_u64_t values, sz_size_t count, sz_u32_t compose) {
    sz_size_t const tiles = sz_min_of_two(sz_size_divide_round_up(count, sz_subdocuments_threads_per_group_metal_k),
                                          (sz_size_t)sz_subdocuments_scan_tiles_metal_k);
    sz_status_t status;
    arguments->large.scanned = values, arguments->large.scanned_count = count, arguments->large.compose = compose;
    arguments->large.scan_tiles = tiles;
    status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_reduce, arguments,
                                             tiles);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_carry,
                                                 arguments, 1);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_apply,
                                                 arguments, tiles);
    return status;
}

/** Encodes the walk of every document the header lists for chunks, below its first malformed one,
 *  as one pipeline over the arrays @p plan lays out from its @c region on, as
 *  @c sz_subdocuments_large_cuda_ does: counts their matches into their counts, refusing each where
 *  the serial walk would, and leaves the record of @p arguments for a storing walk to rerun. Every
 *  dispatch spans the most the workspace holds and reads from the header how much the call has. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_large_metal_(sz_subdocuments_engine_t const *engine,
                                                            sz_metal_call_t *call, sz_metal_bound_t const *buffers,
                                                            sz_subdocuments_plan_metal_t const *plan, sz_size_t count,
                                                            sz_subdocuments_arguments_metal_t *arguments) {
    sz_size_t const threads = plan->large_threads;
    sz_size_t const groups = threads / sz_subdocuments_threads_per_group_metal_k;
    sz_size_t const iterations = sz_subdocuments_longest_path_(engine), chunks = plan->chunks;
    sz_size_t const containers = chunks * sz_subdocuments_chunk_bytes_metal_k / 2;
    sz_subdocuments_large_metal_t *const large = &arguments->large;
    sz_size_t level, iteration, jump, rounds = 0;
    sz_status_t status;
    sz_subdocuments_large_layout_metal_(engine, arguments->scratch_host + plan->region, count, chunks, threads,
                                        arguments->key_bytes, chunks * sz_subdocuments_chunk_bytes_metal_k, containers,
                                        large);
    large->storing = 0, large->carried_buffer = 0;

    // Each document's first chunk and the chunks' carries, then their tokens, containers and
    // depths, numbered by scans past the documents their depths or quotes refuse.
    status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_lengths,
                                             arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_metal_(call, buffers, arguments, large->firsts, count + 1, 0);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_summary,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_metal_(call, buffers, arguments, large->transfers, chunks + 1, 1);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_count,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_metal_(call, buffers, arguments, large->depths, chunks + 1, 0);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_check,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_drop,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_metal_(call, buffers, arguments, large->tokens, chunks + 1, 0);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_metal_(call, buffers, arguments, large->opens, chunks + 1, 0);

    // Tokens and containers, the parents the pyramid of minima finds, closes,
    // element counts and positions.
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_tokens,
                                                 arguments, groups);
    for (level = 1; status == sz_success_k && level != large->levels; ++level)
        large->round = level, status = sz_subdocuments_dispatch_metal_(
                                  call, buffers, sz_subdocuments_entry_points_metal_.large_minima, arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_parents,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_closes,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_sums,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_metal_(call, buffers, arguments, large->sums, chunks + 1, 0);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_offsets,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_selectors,
                                                 arguments, groups);

    // Live sets advance once per step of the longest path, each time after gathering what
    // ancestors carry, in as many rounds as the deepest container the workspace holds needs; the
    // dispatches read how deep the call nests and skip the rounds past it.
    while ((sz_size_t)1 << rounds < containers) ++rounds;
    for (iteration = 0; status == sz_success_k && iteration <= iterations; ++iteration) {
        for (jump = 0; large->descendants && status == sz_success_k && jump <= rounds; ++jump)
            large->round = jump, status = sz_subdocuments_dispatch_metal_(
                                     call, buffers, sz_subdocuments_entry_points_metal_.large_jump, arguments, groups);
        if (status == sz_success_k && iteration != iterations)
            status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_advance,
                                                     arguments, groups);
    }

    // Counting checks every token and scans the matches, from which storing walks again.
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_walk,
                                                 arguments, groups);
    if (status == sz_success_k)
        status = sz_subdocuments_large_scan_metal_(call, buffers, arguments, large->matches, chunks + 1, 0);
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(call, buffers, sz_subdocuments_entry_points_metal_.large_finish,
                                                 arguments, groups);
    return status;
}

/** Encodes one walk over the documents @p arguments names, a SIMD group each in the first walk of
 *  a grouped engine and a thread each otherwise. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_walk_dispatch_metal_(
    sz_subdocuments_engine_t const *engine, sz_metal_call_t *call, sz_metal_bound_t const *buffers,
    sz_subdocuments_arguments_metal_t const *arguments) {
    // Listed documents stay on threads, as a group may need more frames than they measured.
    sz_bool_t const grouped = (sz_bool_t)(!arguments->listed && sz_subdocuments_grouped_metal_(engine));
    sz_size_t const lanes = grouped ? sz_subdocuments_group_lanes_metal_k : 1;
    return sz_subdocuments_dispatch_metal_(
        call, buffers,
        grouped ? sz_subdocuments_entry_points_metal_.group_walk : sz_subdocuments_entry_points_metal_.walk, arguments,
        sz_size_divide_round_up((sz_size_t)arguments->threads * lanes, sz_subdocuments_threads_per_group_metal_k));
}

/**
 *  @brief Marks every document holding a match into @p contained, counts every document into
 *      @p counts, or, with both null, finds every match into @p matches and @p matches_offsets,
 *      out of @p workspace, as @c sz_subdocuments_walks_cuda_ does: one command buffer, committed
 *      and never waited for, whose last dispatch writes the verdicts into the caller's words.
 *
 *  Over JSON without filters or relative paths, the first walk takes each document a SIMD group,
 *  as the CUDA tier walks it with a warp, on the stacks of the threads, while the listed second
 *  walk stays on threads.
 */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_walks_metal_(
    sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents, sz_u1x8_t *contained, sz_size_t *counts,
    sz_size_t counts_stride, sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
    sz_size_t *malformed_index, sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_size_t const count = documents->count;
    sz_u64_t const block = (sz_u64_t)workspace;
    void *const outputs = contained ? (void *)contained : (void *)counts;
    sz_size_t const outputs_bytes = contained ? sz_size_divide_round_up(count, 8)
                                    : counts  ? ((count - 1) * counts_stride + 1) * sizeof(sz_size_t)
                                              : 0;
    sz_subdocuments_arguments_metal_t arguments[2];
    sz_subdocuments_plan_metal_t plan;
    sz_metal_bound_t buffers[sz_subdocuments_buffers_metal_k];
    sz_metal_call_t call;
    sz_metal_call_t const device = {sz_stream_record_metal_(stream), STRINGZILLA_NULL, STRINGZILLA_NULL};
    sz_status_t status;
    if (count >> 32) return sz_unexpected_dimensions_k;
    if (!device.record) return sz_missing_gpu_k;
    sz_size_t const resident_threads = sz_subdocuments_resident_threads_metal_(engine, &device);
    sz_size_t const walkers = sz_subdocuments_walkers_metal_(engine, resident_threads);
    status = sz_subdocuments_plan_fit_metal_(engine, count, workspace_bytes, walkers, resident_threads, &plan);
    if (status != sz_success_k) return status;

    memset(arguments, 0, sizeof(arguments));
    arguments[0].engine_host = (sz_u64_t)engine->memory, arguments[0].scratch_host = block;
    arguments[0].names_data = (sz_u64_t)engine->names_data,
    arguments[0].names_offsets = (sz_u64_t)engine->names_offsets;
    arguments[0].names_slots = (sz_u64_t)engine->names_slots, arguments[0].names_steps = (sz_u64_t)engine->names_steps;
    arguments[0].wildcard_steps = (sz_u64_t)engine->wildcard_steps;
    arguments[0].descendant_steps = (sz_u64_t)engine->descendant_steps;
    arguments[0].relative_steps = (sz_u64_t)engine->relative_steps;
    arguments[0].attribute_steps = (sz_u64_t)engine->attribute_steps;
    arguments[0].text_steps = (sz_u64_t)engine->text_steps, arguments[0].filter_steps = (sz_u64_t)engine->filter_steps;
    arguments[0].filters_roots = (sz_u64_t)engine->filters_roots, arguments[0].filters = (sz_u64_t)engine->filters;
    arguments[0].instructions = (sz_u64_t)engine->instructions;
    arguments[0].strings_data = (sz_u64_t)engine->strings_data;
    arguments[0].final_steps = (sz_u64_t)engine->final_steps, arguments[0].root_steps = (sz_u64_t)engine->root_steps;
    arguments[0].slices = (sz_u64_t)engine->slices, arguments[0].slices_offsets = (sz_u64_t)engine->slices_offsets;
    arguments[0].steps_paths = (sz_u64_t)engine->steps_paths;
    if (engine->patterns_count) {
        arguments[0].regex_host = (sz_u64_t)engine->regex.memory;
        arguments[0].byte_to_class = (sz_u64_t)engine->regex.byte_to_class;
        arguments[0].forward_rows = (sz_u64_t)engine->regex.forward_rows;
        arguments[0].forward_start = engine->regex.forward_starts[0];
        arguments[0].forward_accepts_begin = engine->regex.forward_accepts_begin;
        arguments[0].classes_count = engine->regex.classes_count;
    }
    arguments[0].header = block, arguments[0].counted = counts ? 0 : block + plan.counted;
    arguments[0].deep = block + plan.deep, arguments[0].keys = block + plan.keys;
    arguments[0].stacks = block + plan.stacks, arguments[0].large_list = block + plan.large;
    // Filters, XML and a workspace holding no chunks keep every document on one walker.
    arguments[0].large_bytes = plan.chunks ? (sz_u64_t)sz_subdocuments_large_bytes_metal_k
                                           : (sz_u64_t)STRINGZILLA_SIZE_MAX;
    arguments[0].large_shares = sz_max_of_two(walkers / sz_subdocuments_large_walkers_metal_k, (sz_size_t)1);
    arguments[0].stacks_bytes = plan.stacks_bytes, arguments[0].large_chunks = plan.chunks;
    arguments[0].documents_count = count, arguments[0].documents_layout = (sz_u64_t)documents->layout;
    arguments[0].counts_stride = counts_stride, arguments[0].matches_capacity = matches_capacity;
    arguments[0].items = count, arguments[0].threads = plan.threads;
    arguments[0].frames = sz_subdocuments_frames_metal_k;
    arguments[0].frame_words = sz_subdocuments_frame_words_metal_(engine);
    arguments[0].key_bytes = sz_subdocuments_key_bytes_(engine);
    arguments[0].words_count = (sz_u32_t)engine->words_count;
    arguments[0].names_slots_count = engine->names_slots_count;
    arguments[0].filters_count = engine->filters_count, arguments[0].format = (sz_u32_t)engine->format;
    arguments[0].large.tiles = block + plan.tiles;
    // A find over no documents stores only its boundary, which the start kernel writes in order.
    arguments[0].storing = !count && !contained && !counts;

    status = sz_subdocuments_open_metal_(engine, documents, outputs, outputs_bytes, matches, matches_capacity,
                                         matches_offsets, malformed_index, overflow, workspace, workspace_bytes, &call,
                                         buffers, stream);
    // A compute encoder runs no memset, so a kernel clears the header.
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(&call, buffers, sz_subdocuments_entry_points_metal_.start, arguments,
                                                 1);
    if (status == sz_success_k && count && arguments[0].large_bytes != (sz_u64_t)STRINGZILLA_SIZE_MAX) {
        void *const route = sz_metal_pipeline_(call.record, sz_subdocuments_source_metal_,
                                               sz_subdocuments_entry_points_metal_.route);
        status = sz_subdocuments_dispatch_pipeline_metal_(
            &call, buffers, route, arguments,
            sz_min_of_two(sz_size_divide_round_up(count, sz_subdocuments_threads_per_group_metal_k),
                          sz_resident_groups_metal_(&call, route, sz_subdocuments_threads_per_group_metal_k)));
    }
    if (status == sz_success_k && count)
        status = sz_subdocuments_walk_dispatch_metal_(engine, &call, buffers, arguments);

    // The listed documents walk again side by side, on stacks as deep as the deepest needs.
    arguments[1] = arguments[0], arguments[1].listed = 1;
    if (status == sz_success_k && count)
        status = sz_subdocuments_walk_dispatch_metal_(engine, &call, buffers, arguments + 1);
    // The large documents walk over chunks together, past none already known malformed, after the
    // stacks of both walks, so storing reruns those while keeping their arrays.
    if (status == sz_success_k && count && plan.chunks)
        status = sz_subdocuments_large_metal_(engine, &call, buffers, &plan, count, arguments);

    if (status == sz_success_k && count && contained) {
        void *const contains = sz_metal_pipeline_(call.record, sz_subdocuments_source_metal_,
                                                  sz_subdocuments_entry_points_metal_.contains);
        status = sz_subdocuments_dispatch_pipeline_metal_(
            &call, buffers, contains, arguments,
            sz_min_of_two(sz_size_divide_round_up(count, sz_subdocuments_threads_per_group_metal_k),
                          sz_resident_groups_metal_(&call, contains, sz_subdocuments_threads_per_group_metal_k)));
    }
    // Counts become each document's first match, the total after them, and every walk stores.
    if (status == sz_success_k && count && !contained && !counts) {
        status = sz_subdocuments_large_scan_metal_(&call, buffers, arguments, arguments[0].counted, count + 1, 0);
        arguments[0].storing = 1, arguments[1].storing = 1;
        if (status == sz_success_k) status = sz_subdocuments_walk_dispatch_metal_(engine, &call, buffers, arguments);
        if (status == sz_success_k)
            status = sz_subdocuments_walk_dispatch_metal_(engine, &call, buffers, arguments + 1);
        arguments[0].large.storing = 1;
        if (status == sz_success_k && plan.chunks)
            status = sz_subdocuments_dispatch_metal_(&call, buffers, sz_subdocuments_entry_points_metal_.large_walk,
                                                     arguments,
                                                     plan.large_threads / sz_subdocuments_threads_per_group_metal_k);
    }
    if (status == sz_success_k)
        status = sz_subdocuments_dispatch_metal_(&call, buffers, sz_subdocuments_entry_points_metal_.publish, arguments,
                                                 1);
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_metal(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream) {
    sz_stream_metal_t_ *const context = sz_stream_record_metal_(stream);
    sz_subdocuments_engine_t built;
    sz_allocator_t unified;
    sz_metal_bound_t bound;
    sz_status_t status;
    if (!context) return sz_missing_gpu_k;
    status = sz_stream_synchronize_metal_(stream);
    if (status != sz_success_k) return status;
    if (allocator) unified = *allocator;
    else sz_allocator_init_unified_metal_(&unified);
    memset(&built, 0, sizeof(built));
    status = sz_subdocuments_engine_compile_(&built, paths, format, options, malformed_index, sz_cap_metal_k, &unified,
                                             stream);
    if (status != sz_success_k) return status;
    // `match()` and `search()` walk the forward DFA, which a pattern set past
    // its state budget lacks.
    if (built.patterns_count && !built.regex.forward_rows) status = sz_device_code_mismatch_k;
    else if (!sz_metal_resolve_(context, built.memory, built.memory_bytes, &bound))
        status = sz_device_memory_mismatch_k;
    // Building the first walk's pipeline here keeps the compile out of the calls.
    else if (!sz_metal_pipeline_(context, sz_subdocuments_source_metal_,
                                 sz_subdocuments_grouped_metal_(&built) ? sz_subdocuments_entry_points_metal_.group_walk
                                                                        : sz_subdocuments_entry_points_metal_.walk))
        status = sz_device_code_mismatch_k;
    if (status == sz_success_k) *engine = built;
    else sz_subdocuments_engine_free_(&built, stream);
    return status;
}

STRINGZILLA_API sz_status_t sz_subdocuments_workspace_metal(sz_subdocuments_engine_t const *engine,
                                                            sz_size_t documents_count, sz_size_t documents_bytes,
                                                            sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_call_t const call = {sz_stream_record_metal_(stream), STRINGZILLA_NULL, STRINGZILLA_NULL};
    sz_metal_bound_t bound;
    if (!call.record) return sz_missing_gpu_k;
    if (!engine->steps_count) return sz_missing_kernel_k;
    if (!sz_metal_resolve_(call.record, engine->memory, engine->memory_bytes, &bound))
        return sz_device_memory_mismatch_k;
    sz_size_t const resident_threads = sz_subdocuments_resident_threads_metal_(engine, &call);
    sz_size_t const walkers = sz_subdocuments_walkers_metal_(engine, resident_threads);
    sz_subdocuments_plan_metal_t const largest = sz_subdocuments_plan_metal_(engine, documents_count, documents_bytes,
                                                                             walkers, resident_threads);
    sz_subdocuments_plan_metal_t const smallest = sz_subdocuments_plan_metal_(engine, documents_count, 0, walkers,
                                                                              resident_threads);
    sz_workspace_fill_device_(workspace, largest.bytes, smallest.bytes, 0);
    return sz_success_k;
}

/** Refuses an empty engine, null verdict words and a null workspace before any dispatch; the plan
 *  refuses a short one, and the call's binding one the device cannot reach or off the alignment. */
STRINGZILLA_INLINE sz_status_t sz_subdocuments_check_metal_(sz_subdocuments_engine_t const *engine,
                                                            sz_strings_view_t const *documents,
                                                            sz_size_t *malformed_index, sz_size_t *overflow,
                                                            void *workspace) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    if (!engine->steps_count) return sz_missing_kernel_k;
    if (!malformed_index || !overflow || !workspace) return sz_unexpected_dimensions_k;
    if (documents->count && documents->layout == sz_strings_accessor_k) return sz_device_memory_mismatch_k;
    return sz_success_k;
}

STRINGZILLA_API sz_status_t sz_subdocuments_contains_metal(sz_subdocuments_engine_t const *engine,
                                                           sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                           sz_size_t *malformed_index, sz_size_t *overflow,
                                                           void *workspace, sz_size_t workspace_bytes,
                                                           sz_stream_t stream) {
    sz_status_t const status = sz_subdocuments_check_metal_(engine, documents, malformed_index, overflow, workspace);
    if (status != sz_success_k) return status;
    return sz_subdocuments_walks_metal_(engine, documents, documents->count ? contained : STRINGZILLA_NULL,
                                        STRINGZILLA_NULL, 0, STRINGZILLA_NULL, 0, STRINGZILLA_NULL, malformed_index,
                                        overflow, workspace, workspace_bytes, stream);
}

STRINGZILLA_API sz_status_t sz_subdocuments_counts_metal(sz_subdocuments_engine_t const *engine,
                                                         sz_strings_view_t const *documents, sz_size_t *counts,
                                                         sz_size_t counts_stride, sz_size_t *malformed_index,
                                                         sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_size_t counts_stride_entries;
    sz_status_t status = sz_stride_entries_(counts_stride, sizeof(sz_size_t), 1, &counts_stride_entries);
    if (status != sz_success_k) return status;
    sz_size_t const counts_entries = documents->count
                                         ? sz_size_saturating_add(
                                               sz_size_saturating_mul(documents->count - 1, counts_stride_entries), 1)
                                         : 0;
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t)) return sz_unexpected_dimensions_k;
    status = sz_subdocuments_check_metal_(engine, documents, malformed_index, overflow, workspace);
    if (status != sz_success_k) return status;
    return sz_subdocuments_walks_metal_(
        engine, documents, STRINGZILLA_NULL, documents->count ? counts : STRINGZILLA_NULL, counts_stride_entries,
        STRINGZILLA_NULL, 0, STRINGZILLA_NULL, malformed_index, overflow, workspace, workspace_bytes, stream);
}

STRINGZILLA_API sz_status_t sz_subdocuments_find_metal(sz_subdocuments_engine_t const *engine,
                                                       sz_strings_view_t const *documents, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_status_t const status = sz_subdocuments_check_metal_(engine, documents, malformed_index, overflow, workspace);
    if (status != sz_success_k) return status;
    return sz_subdocuments_walks_metal_(engine, documents, STRINGZILLA_NULL, STRINGZILLA_NULL, 0, matches,
                                        matches_capacity, matches_offsets, malformed_index, overflow, workspace,
                                        workspace_bytes, stream);
}
#endif // STRINGZILLA_FAMILY_SUBDOCUMENTS

#pragma endregion Metal

#endif // STRINGZILLA_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_METAL_
#endif // STRINGZILLA_SUBDOCUMENTS_METAL_H_
