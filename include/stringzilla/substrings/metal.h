/**
 *  @file include/stringzilla/substrings/metal.h
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Metal backend for multi-pattern search on Apple7 and newer: the vocabulary
 *      compiled on the host into one shared block, and one call per round, the CUDA tier's
 *      launches as dispatches.
 *
 *  @sa include/stringzilla/substrings/metal.metal, the kernels this embeds
 *  @sa include/stringzilla/substrings/simt.cuh, the CUDA sibling
 *
 *  The verbs keep the CUDA tier's shape, with a record of @c sz_stream_init_metal or
 *  @c sz_stream_adopt_metal as the stream. Every block the kernels read, the caller's workspace and
 *  overflow word included, must come from a Metal allocator of this library on that stream's
 *  device, and the haystacks and replacements must be tapes, as @ref sz_strings_to_tape_best writes
 *  them with that allocator, since the kernels read the tapes themselves. A round's dispatches run
 *  in order inside one command buffer. Nonempty calls wait once before checking tape extents.
 */
#ifndef STRINGZILLA_SUBSTRINGS_METAL_H_
#define STRINGZILLA_SUBSTRINGS_METAL_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_METAL_

#include "stringzilla/metal.h"             // `sz_metal_call_t`
#include "stringzilla/substrings/serial.h" // `sz_substrings_gpu_scan_tiles_max_k`, `sz_substrings_bm25_check`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_METAL

#pragma region Metal

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"

#if STRINGZILLA_FAMILY_SUBSTRINGS
/** The MSL source of the substrings kernels, compiled once per device behind the shared prelude. */
static char const sz_substrings_source_metal_[] = {
#embed "stringzilla/utf8_uncased_fold/tables.h"
    ,
#embed "stringzilla/utf8_uncased_fold/metal.metal"
    ,
#embed "stringzilla/substrings/metal.metal"
    , 0};
#endif // STRINGZILLA_FAMILY_SUBSTRINGS
#pragma clang diagnostic pop

/** Threads every threadgroup runs, as in the kernels. */
enum { sz_substrings_threads_per_group_metal_k = 256 };

/** Bits of a tally slot index: 2048 slots of a key and a count each leave room in 32 KB of
 *  threadgroup memory. */
enum { sz_substrings_tally_slot_bits_metal_k = 11 };

/** Slots one threadgroup's tally holds. */
enum { sz_substrings_tally_slots_metal_k = 1 << sz_substrings_tally_slot_bits_metal_k };

/** Slots a hashed tally probes before spilling a needle to the threadgroup's overflow row. */
enum { sz_substrings_tally_probes_metal_k = 16 };

/** Chunks one round cuts its haystacks into beyond one per haystack, per thread the walk keeps
 *  resident, as @c sz_substrings_chunks_per_thread_simt_k . */
enum { sz_substrings_chunks_per_thread_metal_k = 8 };

/** Jumps one doubling round chains, as in the kernels. */
enum { sz_substrings_round_hops_metal_k = 8 };

/** The buffers a round binds, in the order the kernels number them, the launch record after the
 *  last. A dispatch that clears or scans binds its target in the cleared or scanned slot. */
enum {
    sz_substrings_memory_buffer_metal_k,
    sz_substrings_scratch_buffer_metal_k,
    sz_substrings_haystacks_buffer_metal_k,
    sz_substrings_boundaries_buffer_metal_k,
    sz_substrings_scanned_buffer_metal_k,
    sz_substrings_cleared_buffer_metal_k,
    sz_substrings_counts_buffer_metal_k,
    sz_substrings_matches_buffer_metal_k,
    sz_substrings_replacements_buffer_metal_k,
    sz_substrings_target_buffer_metal_k,
    sz_substrings_offsets_buffer_metal_k,
    sz_substrings_lengths_buffer_metal_k,
    sz_substrings_weights_buffer_metal_k,
    sz_substrings_scores_buffer_metal_k,
    sz_substrings_haystacks_offsets_buffer_metal_k,
    sz_substrings_replacements_offsets_buffer_metal_k,
    sz_substrings_overflow_buffer_metal_k,
    sz_substrings_buffers_metal_k,
};

/** Matches the sizing walk keeps in each chunk's own slots; a busier chunk's others spill into a
 *  pool the round shares. */
enum { sz_substrings_kept_matches_metal_k = 4 };

/** One match that overflowed its chunk's inline kept slots, laid out as the kernel's struct. */
typedef struct sz_substrings_spill_metal_t {
    sz_u64_t chunk_index;
    sz_u64_t byte_offset;
    sz_u32_t slot;
    sz_u32_t needle_index;
    sz_u32_t byte_length;
    sz_u32_t padding;
} sz_substrings_spill_metal_t;

/** Every kernel of <tt>metal.metal</tt>, built at init so no round compiles one. */
static char const *const sz_substrings_kernels_metal_[] = {
    "sz_substrings_clear_metal_kernel_",
    "sz_substrings_scan_reduce_metal_kernel_",
    "sz_substrings_scan_carry_metal_kernel_",
    "sz_substrings_scan_apply_metal_kernel_",
    "sz_substrings_chunk_bytes_metal_kernel_",
    "sz_substrings_chunk_counts_metal_kernel_",
    "sz_substrings_walk_metal_kernel_",
    "sz_substrings_gather_metal_kernel_",
    "sz_substrings_link_metal_kernel_",
    "sz_substrings_double_metal_kernel_",
    "sz_substrings_compact_metal_kernel_",
    "sz_substrings_haystack_offsets_metal_kernel_",
    "sz_substrings_counts_metal_kernel_",
    "sz_substrings_store_matches_metal_kernel_",
    "sz_substrings_rewrite_offsets_metal_kernel_",
    "sz_substrings_rewrite_copy_metal_kernel_",
    "sz_substrings_bm25_metal_kernel_",
    "sz_substrings_contains_metal_kernel_",
};

/** The launch record, laid out as the kernels' record of the same name. */
typedef struct {
    sz_u64_t engine_host, scratch_host;
    sz_u64_t hot_rows, byte_to_class, base, check, fail, accepts_words, outputs, outputs_counts, outputs_offsets;
    sz_u64_t hot_count, classes_count, root, needles_count, max_source_match_bytes, overlap_policy, case_sensitivity;
    sz_u64_t found, exhausted, chunk_bytes, spilled, chunk_offsets, chunk_slots, tile_sums, kept, spills;
    sz_u64_t emitted, reported, keep_offsets, gap_offsets, jumps, doubled, overflow_rows;
    sz_u64_t slots_count, chunk_budget, chunk_floor, matches_budget, emitting;
    sz_u64_t haystacks_count, haystacks_layout, replacements_layout, counts_stride, matches_capacity, target_ceiling;
    sz_u64_t document_lengths, scores_stride, tally_hashed;
    sz_f32_t saturation, normalization, average_length, unused;
    sz_u64_t pass, scan_count, scan_elements_per_tile, scan_tiles, scan_publishes, clear_words;
} sz_substrings_arguments_metal_t;

#if STRINGZILLA_FAMILY_SUBSTRINGS

/** Threadgroups of the tier's width kernel @p name keeps resident across the device of @p call. */
STRINGZILLA_INLINE sz_size_t sz_substrings_resident_groups_metal_(sz_metal_call_t const *call, char const *name) {
    void *const pipeline = sz_metal_pipeline_(call->record, sz_substrings_source_metal_, name);
    return sz_resident_groups_metal_(call, pipeline, sz_substrings_threads_per_group_metal_k);
}

/** Overflow rows a hashed BM25 tally spills into, one per threadgroup the device of @p call keeps
 *  resident, as @c sz_substrings_bm25_rows_cuda_ counts them; none where the tally fits. */
STRINGZILLA_INLINE sz_size_t sz_substrings_bm25_rows_metal_(sz_substrings_engine_t const *engine,
                                                            sz_metal_call_t const *call) {
    if (engine->needles_count <= sz_substrings_tally_slots_metal_k) return 0;
    return sz_substrings_resident_groups_metal_(call, "sz_substrings_bm25_metal_kernel_");
}

/** Byte offsets of the workspace every round runs out of, as the CUDA tier lays it out. */
typedef struct sz_substrings_arena_metal_t {
    sz_size_t found, exhausted, chunk_bytes, spilled, chunk_offsets, haystack_offsets, chunk_slots, tile_sums, kept,
        spills;
    sz_size_t emitted, reported, keep_offsets, gap_offsets, jumps, doubled, overflow_rows, slots_count, total;
} sz_substrings_arena_metal_t;

/** Lays the workspace out for one round over @p haystacks_count texts. */
STRINGZILLA_INLINE sz_substrings_arena_metal_t sz_substrings_arena_metal_(sz_substrings_engine_t const *engine,
                                                                          sz_size_t haystacks_count,
                                                                          sz_metal_call_t const *call) {
    sz_size_t const boundaries = haystacks_count + 1, matches = engine->matches_budget;
    sz_size_t const match_bytes = matches * sizeof(sz_match_t);
    sz_bool_t const covering = (sz_bool_t)(engine->overlap_policy != sz_substrings_overlapping_k);
    sz_size_t const overflow_bytes = sz_substrings_bm25_rows_metal_(engine, call) * engine->needles_count *
                                     sizeof(sz_u32_t);
    sz_substrings_arena_metal_t arena;
    // A chunk is at least the corpus over the budget wide, so the corpus contributes at most
    // `chunk_budget` chunks and each haystack's own remainder at most one more.
    arena.slots_count = engine->chunk_budget + haystacks_count + 1;
    sz_size_t const kept_bytes =
        ((sz_substrings_kept_matches_metal_k * 3 * arena.slots_count * sizeof(sz_u32_t)) + 7u) & ~(sz_size_t)7u;
    arena.found = 0;
    arena.exhausted = arena.found + sizeof(sz_size_t);
    arena.chunk_bytes = arena.exhausted + sizeof(sz_size_t);
    arena.spilled = arena.chunk_bytes + sizeof(sz_size_t);
    arena.chunk_offsets = arena.spilled + sizeof(sz_size_t);
    arena.haystack_offsets = arena.chunk_offsets + boundaries * sizeof(sz_size_t);
    arena.chunk_slots = arena.haystack_offsets + boundaries * sizeof(sz_size_t);
    arena.tile_sums = arena.chunk_slots + arena.slots_count * sizeof(sz_size_t);
    arena.kept = arena.tile_sums + sz_substrings_gpu_scan_tiles_max_k * sizeof(sz_size_t);
    arena.spills = arena.kept + kept_bytes;
    arena.emitted = arena.spills + matches * sizeof(sz_substrings_spill_metal_t);
    arena.reported = arena.emitted + match_bytes;
    arena.keep_offsets = arena.reported + (covering ? match_bytes : 0);
    arena.gap_offsets = arena.keep_offsets + (covering ? (matches + 1) * sizeof(sz_size_t) : 0);
    arena.jumps = arena.gap_offsets + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.doubled = arena.jumps + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.overflow_rows = arena.doubled + (covering ? matches * sizeof(sz_size_t) : 0);
    arena.total = arena.overflow_rows + overflow_bytes;
    return arena;
}

/** Encodes @p pipeline over @p groups of the tier's width, with the round's @p buffers. */
STRINGZILLA_INLINE sz_status_t sz_substrings_encode_pipeline_metal_(sz_metal_call_t *call,
                                                                    sz_metal_bound_t const *buffers, void *pipeline,
                                                                    sz_substrings_arguments_metal_t const *arguments,
                                                                    sz_metal_size_t groups) {
    sz_metal_size_t const threads = {sz_substrings_threads_per_group_metal_k, 1, 1};
    return sz_metal_encode_pipeline_(call, pipeline, buffers, sz_substrings_buffers_metal_k, arguments,
                                     sizeof(*arguments), groups, threads);
}

/** Encodes kernel @p name as @ref sz_substrings_encode_pipeline_metal_ does. */
STRINGZILLA_INLINE sz_status_t sz_substrings_encode_metal_(sz_metal_call_t *call, sz_metal_bound_t const *buffers,
                                                           char const *name,
                                                           sz_substrings_arguments_metal_t const *arguments,
                                                           sz_metal_size_t groups) {
    void *const pipeline = sz_metal_pipeline_(call->record, sz_substrings_source_metal_, name);
    return sz_substrings_encode_pipeline_metal_(call, buffers, pipeline, arguments, groups);
}

/** Encodes grid-strided kernel @p name over @p items, on the threadgroups that cover them or that
 *  the device keeps resident, whichever is fewer, as @c sz_substrings_grid_for_cuda_ does. */
STRINGZILLA_INLINE sz_status_t sz_substrings_encode_strided_metal_(sz_metal_call_t *call,
                                                                   sz_metal_bound_t const *buffers, char const *name,
                                                                   sz_substrings_arguments_metal_t const *arguments,
                                                                   sz_size_t items) {
    sz_size_t const groups = sz_size_divide_round_up(items, sz_substrings_threads_per_group_metal_k);
    void *const pipeline = sz_metal_pipeline_(call->record, sz_substrings_source_metal_, name);
    sz_size_t const resident = sz_resident_groups_metal_(call, pipeline, sz_substrings_threads_per_group_metal_k);
    sz_metal_size_t const grid = {groups ? sz_min_of_two(groups, resident) : 1, 1, 1};
    return sz_substrings_encode_pipeline_metal_(call, buffers, pipeline, arguments, grid);
}

/** Zeroes @p bytes, a whole number of words, from @p begin. */
STRINGZILLA_INLINE sz_status_t sz_substrings_clear_metal_(sz_metal_call_t *call, sz_metal_bound_t *buffers,
                                                          sz_substrings_arguments_metal_t *arguments, void const *begin,
                                                          sz_size_t bytes) {
    if (!sz_metal_resolve_call_(call, begin, bytes, buffers + sz_substrings_cleared_buffer_metal_k))
        return sz_device_memory_mismatch_k;
    arguments->clear_words = bytes / 8;
    return sz_substrings_encode_strided_metal_(call, buffers, "sz_substrings_clear_metal_kernel_", arguments,
                                               bytes / 8);
}

/** Turns @p count entries at @p values into their own exclusive prefix sum, in three dispatches:
 *  each tile reduced, the tile totals carried on one threadgroup, each tile's base added back.
 *  Given @p publishes, the carry also publishes the total as the sizing walk's found matches. */
STRINGZILLA_INLINE sz_status_t sz_substrings_scan_metal_(sz_metal_call_t *call, sz_metal_bound_t *buffers,
                                                         sz_substrings_arguments_metal_t *arguments, void const *values,
                                                         sz_size_t count, sz_bool_t publishes) {
    sz_size_t const tiles = sz_min_of_two(sz_size_divide_round_up(count, sz_substrings_threads_per_group_metal_k),
                                          (sz_size_t)sz_substrings_gpu_scan_tiles_max_k);
    sz_metal_size_t const tile_groups = {tiles, 1, 1}, one = {1, 1, 1};
    sz_status_t status;
    if (!count) return sz_success_k;
    if (!sz_metal_resolve_call_(call, values, count * sizeof(sz_size_t),
                                buffers + sz_substrings_scanned_buffer_metal_k))
        return sz_device_memory_mismatch_k;
    arguments->scan_count = count, arguments->scan_tiles = tiles, arguments->scan_publishes = publishes;
    arguments->scan_elements_per_tile = sz_size_divide_round_up(count, tiles);
    status = sz_substrings_encode_metal_(call, buffers, "sz_substrings_scan_reduce_metal_kernel_", arguments,
                                         tile_groups);
    if (status == sz_success_k)
        status = sz_substrings_encode_metal_(call, buffers, "sz_substrings_scan_carry_metal_kernel_", arguments, one);
    if (status == sz_success_k)
        status = sz_substrings_encode_metal_(call, buffers, "sz_substrings_scan_apply_metal_kernel_", arguments,
                                             tile_groups);
    return status;
}

/** Bytes of the workspace a round over @p haystacks_count texts takes, refusing more haystacks
 *  than the engine's budget. */
STRINGZILLA_INLINE sz_status_t sz_substrings_workspace_metal_(sz_substrings_engine_t const *engine,
                                                              sz_size_t haystacks_count, sz_metal_call_t const *call,
                                                              sz_size_t *workspace_bytes) {
    if (haystacks_count > engine->haystacks_budget) return sz_unexpected_dimensions_k;
    *workspace_bytes = sz_substrings_arena_metal_(engine, haystacks_count, call).total;
    return sz_success_k;
}

/** Binds what every verb reads, the engine's block, the caller's @p workspace and the haystacks'
 *  tape, refusing a workspace too short for them, the first thing every verb checks. */
STRINGZILLA_INLINE sz_status_t sz_substrings_resident_metal_(sz_substrings_engine_t const *engine,
                                                             sz_metal_call_t *call, sz_strings_view_t const *haystacks,
                                                             void *workspace, sz_size_t workspace_bytes,
                                                             sz_metal_bound_t *buffers) {
    sz_size_t required_bytes;
    sz_status_t const status = sz_substrings_workspace_metal_(engine, haystacks->count, call, &required_bytes);
    if (status != sz_success_k) return status;
    if (!workspace || workspace_bytes < required_bytes) return sz_unexpected_dimensions_k;
    if (!sz_metal_resolve_call_(call, engine->memory, engine->memory_bytes,
                                buffers + sz_substrings_memory_buffer_metal_k) ||
        !sz_metal_resolve_call_(call, workspace, workspace_bytes, buffers + sz_substrings_scratch_buffer_metal_k))
        return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_metal_tape_call_(call, haystacks, buffers + sz_substrings_haystacks_buffer_metal_k,
                               buffers + sz_substrings_haystacks_offsets_buffer_metal_k);
}

/** Zeroes @p arguments and fills what every dispatch of a round reads: the blocks' host addresses
 *  and the automaton. */
STRINGZILLA_INLINE void sz_substrings_arguments_metal_(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, void *workspace,
                                                       sz_substrings_arguments_metal_t *arguments) {
    memset(arguments, 0, sizeof(*arguments));
    arguments->engine_host = (sz_u64_t)engine->memory, arguments->scratch_host = (sz_u64_t)workspace;
    arguments->hot_rows = (sz_u64_t)engine->hot_rows, arguments->byte_to_class = (sz_u64_t)engine->byte_to_class;
    arguments->base = (sz_u64_t)engine->base, arguments->check = (sz_u64_t)engine->check;
    arguments->fail = (sz_u64_t)engine->fail, arguments->accepts_words = (sz_u64_t)engine->accepts_words;
    arguments->outputs = (sz_u64_t)engine->outputs, arguments->outputs_counts = (sz_u64_t)engine->outputs_counts;
    arguments->outputs_offsets = (sz_u64_t)engine->outputs_offsets;
    arguments->hot_count = engine->hot_count, arguments->classes_count = engine->classes_count;
    arguments->root = engine->root, arguments->needles_count = engine->needles_count;
    arguments->max_source_match_bytes = engine->max_source_match_bytes;
    arguments->overlap_policy = (sz_u64_t)engine->overlap_policy;
    arguments->case_sensitivity = (sz_u64_t)engine->case_sensitivity;
    arguments->haystacks_count = haystacks->count, arguments->haystacks_layout = (sz_u64_t)haystacks->layout;
}

/**
 *  @brief Walks every chunk once and settles the cover, leaving @p arguments holding what the
 *      verbs' own dispatches read, all in the open @p call. @p arguments comes from
 *      @ref sz_substrings_arguments_metal_.
 *
 *  @param[in] emitting Whether the caller reads the matches, since an overlapping count answers
 *      from the boundaries its sizing walk already scanned. A cover always emits.
 *  @param[out] haystack_offsets Where the per-haystack boundaries land, or @c STRINGZILLA_NULL to
 *      leave them in the workspace.
 *
 *  The caller binds the overflow slot of @p buffers, where the chunk slots' scan publishes.
 */
STRINGZILLA_INLINE sz_status_t sz_substrings_walk_metal_(sz_substrings_engine_t const *engine, sz_metal_call_t *call,
                                                         sz_metal_bound_t *buffers, sz_strings_view_t const *haystacks,
                                                         sz_bool_t emitting, sz_size_t *haystack_offsets,
                                                         void *workspace, sz_substrings_arguments_metal_t *arguments) {
    sz_substrings_arena_metal_t const arena = sz_substrings_arena_metal_(engine, haystacks->count, call);
    char *const block = (char *)workspace;
    sz_bool_t const covering = (sz_bool_t)(engine->overlap_policy != sz_substrings_overlapping_k);
    sz_size_t const boundaries = haystacks->count + 1;
    sz_metal_size_t const one_group = {1, 1, 1};
    sz_status_t status;
    void const *const boundaries_start = haystack_offsets ? (void const *)haystack_offsets
                                                          : (void const *)(block + arena.haystack_offsets);
    if (!sz_metal_resolve_call_(call, boundaries_start, boundaries * sizeof(sz_size_t),
                                buffers + sz_substrings_boundaries_buffer_metal_k))
        return sz_device_memory_mismatch_k;

    arguments->found = (sz_u64_t)(block + arena.found);
    arguments->exhausted = (sz_u64_t)(block + arena.exhausted);
    arguments->chunk_bytes = (sz_u64_t)(block + arena.chunk_bytes);
    arguments->spilled = (sz_u64_t)(block + arena.spilled);
    arguments->chunk_offsets = (sz_u64_t)(block + arena.chunk_offsets);
    arguments->chunk_slots = (sz_u64_t)(block + arena.chunk_slots),
    arguments->tile_sums = (sz_u64_t)(block + arena.tile_sums);
    arguments->kept = (sz_u64_t)(block + arena.kept);
    arguments->spills = (sz_u64_t)(block + arena.spills);
    arguments->emitted = (sz_u64_t)(block + arena.emitted);
    arguments->reported = (sz_u64_t)(block + (covering ? arena.reported : arena.emitted));
    arguments->keep_offsets = covering ? (sz_u64_t)(block + arena.keep_offsets) : 0;
    arguments->gap_offsets = covering ? (sz_u64_t)(block + arena.gap_offsets) : 0;
    arguments->jumps = covering ? (sz_u64_t)(block + arena.jumps) : 0;
    arguments->doubled = covering ? (sz_u64_t)(block + arena.doubled) : 0;
    arguments->overflow_rows = (sz_u64_t)(block + arena.overflow_rows);
    arguments->slots_count = arena.slots_count, arguments->chunk_budget = engine->chunk_budget;
    arguments->chunk_floor = sz_max_of_two(4 * (sz_size_t)engine->max_source_match_bytes, (sz_size_t)1);
    arguments->matches_budget = engine->matches_budget;
    arguments->emitting = covering || emitting;

    // The head of the workspace, and under a cover every keep flag: the link marks only each
    // haystack's first kept match, the doubling only what the chain reaches, and the scan
    // reads them all.
    status = sz_substrings_clear_metal_(call, buffers, arguments, block + arena.found, arena.tile_sums - arena.found);
    if (status == sz_success_k && covering)
        status = sz_substrings_clear_metal_(call, buffers, arguments, block + arena.keep_offsets,
                                            (engine->matches_budget + 1) * sizeof(sz_size_t));

    // The chunk width and each haystack's chunk range, both device-side, so the host never
    // reads the corpus.
    if (status == sz_success_k)
        status = sz_substrings_encode_metal_(call, buffers, "sz_substrings_chunk_bytes_metal_kernel_", arguments,
                                             one_group);
    if (status == sz_success_k)
        status = sz_substrings_encode_strided_metal_(call, buffers, "sz_substrings_chunk_counts_metal_kernel_",
                                                     arguments, haystacks->count);
    if (status == sz_success_k)
        status = sz_substrings_scan_metal_(call, buffers, arguments, block + arena.chunk_offsets, boundaries,
                                           sz_false_k);

    // Single walk over the chunk budget: keeps inline matches and spills the rest when `emitting`,
    // then scans the chunk slots, publishing what fit, and gathers the matches into `emitted`
    // without a second walk.
    arguments->pass = sz_substrings_gpu_sizing_k;
    if (status == sz_success_k)
        status = sz_substrings_encode_strided_metal_(call, buffers, "sz_substrings_walk_metal_kernel_", arguments,
                                                     arena.slots_count);
    if (status == sz_success_k)
        status = sz_substrings_scan_metal_(call, buffers, arguments, block + arena.chunk_slots, arena.slots_count,
                                           sz_true_k);
    if (status == sz_success_k && arguments->emitting)
        status = sz_substrings_encode_strided_metal_(call, buffers, "sz_substrings_gather_metal_kernel_", arguments,
                                                     arena.slots_count);
    if (status == sz_success_k && covering) {
        status = sz_substrings_encode_strided_metal_(call, buffers, "sz_substrings_link_metal_kernel_", arguments,
                                                     engine->matches_budget);
        // A chain holds at most the budget's matches; each round multiplies how far a mark reaches.
        for (sz_size_t reach = 1; status == sz_success_k && reach < engine->matches_budget;
             reach *= sz_substrings_round_hops_metal_k) {
            sz_u64_t const jumps = arguments->jumps;
            status = sz_substrings_encode_strided_metal_(call, buffers, "sz_substrings_double_metal_kernel_", arguments,
                                                         engine->matches_budget);
            arguments->jumps = arguments->doubled, arguments->doubled = jumps;
        }
        if (status == sz_success_k)
            status = sz_substrings_scan_metal_(call, buffers, arguments, block + arena.keep_offsets,
                                               engine->matches_budget + 1, sz_false_k);
        if (status == sz_success_k)
            status = sz_substrings_encode_strided_metal_(call, buffers, "sz_substrings_compact_metal_kernel_",
                                                         arguments, engine->matches_budget);
    }
    if (status == sz_success_k)
        status = sz_substrings_encode_strided_metal_(call, buffers, "sz_substrings_haystack_offsets_metal_kernel_",
                                                     arguments, boundaries);
    return status;
}

/** Writes what a verb over no haystacks owes the caller, a zero @p overflow and the one boundary of
 *  @p offsets when given, in stream order. */
STRINGZILLA_INLINE sz_status_t sz_substrings_empty_metal_(sz_size_t *offsets, sz_size_t *overflow, sz_stream_t stream) {
    sz_metal_bound_t buffers[sz_substrings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_substrings_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_status_t status = sz_device_enter_metal_(stream, &call);
    memset(&arguments, 0, sizeof(arguments));
    if (status == sz_success_k && offsets)
        status = sz_substrings_clear_metal_(&call, buffers, &arguments, offsets, sizeof(sz_size_t));
    if (status == sz_success_k)
        status = sz_substrings_clear_metal_(&call, buffers, &arguments, overflow, sizeof(sz_size_t));
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_substrings_engine_init_metal(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream) {
    sz_stream_metal_t_ *const record = sz_stream_record_metal_(stream);
    sz_substrings_engine_t built;
    sz_allocator_t unified;
    sz_metal_bound_t bound;
    if (!record) return sz_missing_gpu_k;
    sz_status_t status = sz_stream_synchronize_metal_(stream);
    if (status != sz_success_k) return status;
    if (allocator) unified = *allocator;
    else sz_allocator_init_unified_metal_(&unified);
    if (!matches_budget) matches_budget = (sz_size_t)sz_substrings_gpu_matches_budget_default_k;
    if (!haystacks_budget) haystacks_budget = (sz_size_t)sz_substrings_gpu_haystacks_budget_default_k;
    memset(&built, 0, sizeof(built));
    status = sz_substrings_engine_compile_(needles, case_sensitivity, overlap_policy, hot_states, matches_budget,
                                           sz_cap_metal_k, &unified, stream, &built);
    if (status != sz_success_k) return status;
    built.haystacks_budget = haystacks_budget;

    if (!sz_metal_resolve_(record, built.memory, built.memory_bytes, &bound)) status = sz_device_memory_mismatch_k;
    // Building every pipeline here keeps the compiles out of the rounds.
    for (sz_size_t index = 0; status == sz_success_k &&
                              index != sizeof(sz_substrings_kernels_metal_) / sizeof(sz_substrings_kernels_metal_[0]);
         ++index)
        if (!sz_metal_pipeline_(record, sz_substrings_source_metal_, sz_substrings_kernels_metal_[index]))
            status = sz_device_code_mismatch_k;
    if (status == sz_success_k) {
        sz_metal_call_t const device = {record, STRINGZILLA_NULL, STRINGZILLA_NULL};
        built.chunk_budget = sz_substrings_resident_groups_metal_(&device, "sz_substrings_walk_metal_kernel_") *
                             sz_substrings_threads_per_group_metal_k * sz_substrings_chunks_per_thread_metal_k;
        *engine = built;
    }
    else sz_substrings_engine_free_(&built, stream);
    return status;
}

STRINGZILLA_API sz_status_t sz_substrings_workspace_metal(sz_substrings_engine_t const *engine,
                                                          sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                          sz_workspace_t *workspace, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_call_t const call = {sz_stream_record_metal_(stream), STRINGZILLA_NULL, STRINGZILLA_NULL};
    sz_metal_bound_t bound;
    sz_size_t bytes;
    sz_unused_(haystacks_bytes);
    if (!call.record) return sz_missing_gpu_k;
    if (!sz_metal_resolve_(call.record, engine->memory, engine->memory_bytes, &bound))
        return sz_device_memory_mismatch_k;
    sz_status_t const status = sz_substrings_workspace_metal_(engine, haystacks_count, &call, &bytes);
    if (status == sz_success_k) sz_workspace_fill_device_(workspace, bytes, bytes, 0);
    return status;
}

STRINGZILLA_API sz_status_t sz_substrings_contains_metal(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                         void *workspace, sz_size_t workspace_bytes,
                                                         sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_substrings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_substrings_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_status_t status;
    if (!sz_stream_record_metal_(stream)) return sz_missing_gpu_k;
    if (!haystacks->count) return sz_success_k;
    status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_substrings_resident_metal_(engine, &call, haystacks, workspace, workspace_bytes, buffers);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    // The bitmap takes the counts' slot, the per-haystack output this verb writes in their place;
    // with no overflow word of its own, the scan publishes into the exhausted word twice.
    if (!sz_metal_resolve_call_(&call, contained, sz_size_divide_round_up(haystacks->count, 8),
                                buffers + sz_substrings_counts_buffer_metal_k) ||
        !sz_metal_resolve_call_(&call, (char *)workspace + sz_substrings_arena_metal_(engine, 0, &call).exhausted,
                                sizeof(sz_size_t), buffers + sz_substrings_overflow_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);

    sz_substrings_arguments_metal_(engine, haystacks, workspace, &arguments);
    status = sz_substrings_walk_metal_(engine, &call, buffers, haystacks, sz_false_k, STRINGZILLA_NULL, workspace,
                                       &arguments);
    if (status == sz_success_k)
        status = sz_substrings_encode_strided_metal_(&call, buffers, "sz_substrings_contains_metal_kernel_", &arguments,
                                                     haystacks->count);
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_substrings_counts_metal(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                       sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_substrings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_substrings_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_status_t status;
    sz_size_t counts_stride_entries;
    sz_status_t const strided = sz_substrings_stride_check_(counts_stride, sizeof(sz_size_t), &counts_stride_entries);
    if (strided != sz_success_k) return strided;
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!haystacks->count) return sz_substrings_empty_metal_(STRINGZILLA_NULL, overflow, stream);
    status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_substrings_resident_metal_(engine, &call, haystacks, workspace, workspace_bytes, buffers);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    sz_size_t const counts_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, counts_stride_entries), 1);
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t))
        return sz_metal_commit_(&call, sz_unexpected_dimensions_k);
    if (!sz_metal_resolve_call_(&call, counts, counts_entries * sizeof(sz_size_t),
                                buffers + sz_substrings_counts_buffer_metal_k) ||
        !sz_metal_resolve_call_(&call, overflow, sizeof(sz_size_t), buffers + sz_substrings_overflow_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);

    sz_substrings_arguments_metal_(engine, haystacks, workspace, &arguments);
    status = sz_substrings_walk_metal_(engine, &call, buffers, haystacks, sz_false_k, STRINGZILLA_NULL, workspace,
                                       &arguments);
    arguments.counts_stride = counts_stride_entries;
    if (status == sz_success_k)
        status = sz_substrings_encode_strided_metal_(&call, buffers, "sz_substrings_counts_metal_kernel_", &arguments,
                                                     haystacks->count);
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_substrings_find_metal(sz_substrings_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                     sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                     sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                     sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_substrings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_substrings_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_status_t status;
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!haystacks->count) return sz_substrings_empty_metal_(matches_offsets, overflow, stream);
    status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_substrings_resident_metal_(engine, &call, haystacks, workspace, workspace_bytes, buffers);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    if (!sz_metal_resolve_call_(&call, overflow, sizeof(sz_size_t), buffers + sz_substrings_overflow_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    if (matches_capacity &&
        !sz_metal_resolve_call_(&call, matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t)),
                                buffers + sz_substrings_matches_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);

    // The boundaries land straight in the caller's array, whose total the store then reads.
    sz_substrings_arguments_metal_(engine, haystacks, workspace, &arguments);
    status = sz_substrings_walk_metal_(engine, &call, buffers, haystacks, sz_true_k, matches_offsets, workspace,
                                       &arguments);
    arguments.matches_capacity = matches_capacity;
    if (status == sz_success_k)
        status = sz_substrings_encode_strided_metal_(&call, buffers, "sz_substrings_store_matches_metal_kernel_",
                                                     &arguments, matches_capacity);
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_substrings_replace_metal(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks,
                                                        sz_strings_view_t const *replacements, sz_ptr_t target,
                                                        sz_size_t target_capacity, sz_size_t *offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_substrings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_size_t const boundaries = haystacks->count + 1;
    sz_substrings_arguments_metal_t arguments;
    sz_metal_size_t copy_groups = {1, 1, 1};
    sz_metal_call_t call;
    sz_status_t status;
    // A substitution over matches that share bytes is not a function, so there is no
    // cover to apply.
    if (engine->overlap_policy == sz_substrings_overlapping_k) return sz_status_unknown_k;
    if (replacements->count != engine->needles_count) return sz_unexpected_dimensions_k;
    if (!overflow) return sz_unexpected_dimensions_k;
    if (!haystacks->count) return sz_substrings_empty_metal_(offsets, overflow, stream);
    status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_substrings_resident_metal_(engine, &call, haystacks, workspace, workspace_bytes, buffers);
    if (status == sz_success_k)
        status = sz_metal_tape_call_(&call, replacements, buffers + sz_substrings_replacements_buffer_metal_k,
                                     buffers + sz_substrings_replacements_offsets_buffer_metal_k);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    if (!sz_metal_resolve_call_(&call, offsets, boundaries * sizeof(sz_size_t),
                                buffers + sz_substrings_offsets_buffer_metal_k) ||
        !sz_metal_resolve_call_(&call, overflow, sizeof(sz_size_t), buffers + sz_substrings_overflow_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    if (target_capacity &&
        !sz_metal_resolve_call_(&call, target, target_capacity, buffers + sz_substrings_target_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);

    sz_substrings_arguments_metal_(engine, haystacks, workspace, &arguments);
    status = sz_substrings_walk_metal_(engine, &call, buffers, haystacks, sz_true_k, STRINGZILLA_NULL, workspace,
                                       &arguments);
    arguments.target_ceiling = target_capacity, arguments.replacements_layout = (sz_u64_t)replacements->layout;
    // One threadgroup per haystack, so the drift scan a rewrite needs stays inside
    // one threadgroup's carry.
    if (status == sz_success_k) {
        void *const rewrite = sz_metal_pipeline_(call.record, sz_substrings_source_metal_,
                                                 "sz_substrings_rewrite_offsets_metal_kernel_");
        sz_metal_size_t const haystack_groups = {
            sz_min_of_two(haystacks->count,
                          sz_resident_groups_metal_(&call, rewrite, sz_substrings_threads_per_group_metal_k)),
            1, 1};
        status = sz_substrings_encode_pipeline_metal_(&call, buffers, rewrite, &arguments, haystack_groups);
    }
    if (status == sz_success_k)
        status = sz_substrings_scan_metal_(&call, buffers, &arguments, offsets, boundaries, sz_false_k);
    // The copy's grid comes from the caller's own capacity, the last host number a rewrite needs.
    if (status == sz_success_k) {
        void *const copy = sz_metal_pipeline_(call.record, sz_substrings_source_metal_,
                                              "sz_substrings_rewrite_copy_metal_kernel_");
        copy_groups.width = sz_min_of_two(
            sz_max_of_two(sz_size_divide_round_up(target_capacity, sz_substrings_gpu_rewrite_tile_bytes_k),
                          (sz_size_t)1),
            sz_resident_groups_metal_(&call, copy, sz_substrings_threads_per_group_metal_k));
        status = sz_substrings_encode_pipeline_metal_(&call, buffers, copy, &arguments, copy_groups);
    }
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_metal(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_substrings_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_bool_t const hashed = (sz_bool_t)(engine->needles_count > sz_substrings_tally_slots_metal_k);
    sz_substrings_arguments_metal_t arguments;
    sz_metal_size_t groups = {1, 1, 1};
    sz_metal_call_t call;
    sz_status_t status = sz_substrings_bm25_check(parameters, needle_weights);
    if (status != sz_success_k) return status;
    sz_size_t scores_stride_entries;
    sz_status_t const strided = sz_substrings_stride_check_(scores_stride, sizeof(sz_f32_t), &scores_stride_entries);
    if (strided != sz_success_k) return strided;
    if (!sz_stream_record_metal_(stream)) return sz_missing_gpu_k;
    if (!haystacks->count) return sz_success_k;
    status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_substrings_resident_metal_(engine, &call, haystacks, workspace, workspace_bytes, buffers);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    sz_size_t const scores_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, scores_stride_entries), 1);
    if (scores_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_f32_t))
        return sz_metal_commit_(&call, sz_unexpected_dimensions_k);
    if (!sz_metal_resolve_call_(&call, scores, scores_entries * sizeof(sz_f32_t),
                                buffers + sz_substrings_scores_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    if (!sz_metal_resolve_call_(&call, needle_weights, engine->needles_count * sizeof(sz_f32_t),
                                buffers + sz_substrings_weights_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    if (document_lengths && !sz_metal_resolve_call_(&call, document_lengths, haystacks->count * sizeof(sz_f32_t),
                                                    buffers + sz_substrings_lengths_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);

    sz_substrings_arena_metal_t const arena = sz_substrings_arena_metal_(engine, haystacks->count, &call);
    sz_substrings_arguments_metal_(engine, haystacks, workspace, &arguments);
    arguments.overflow_rows = (sz_u64_t)((char *)workspace + arena.overflow_rows);
    arguments.document_lengths = (sz_u64_t)document_lengths;
    arguments.scores_stride = scores_stride_entries, arguments.tally_hashed = hashed;
    arguments.saturation = parameters->term_frequency_saturation;
    arguments.normalization = parameters->length_normalization;
    arguments.average_length = parameters->average_document_length;

    // A hashed tally spills into one row per threadgroup, which it reads before it writes.
    if (hashed)
        status = sz_substrings_clear_metal_(&call, buffers, &arguments, (char *)workspace + arena.overflow_rows,
                                            arena.total - arena.overflow_rows);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    void *const bm25 = sz_metal_pipeline_(call.record, sz_substrings_source_metal_, "sz_substrings_bm25_metal_kernel_");
    groups.width = sz_min_of_two(haystacks->count,
                                 sz_resident_groups_metal_(&call, bm25, sz_substrings_threads_per_group_metal_k));
    status = sz_substrings_encode_pipeline_metal_(&call, buffers, bm25, &arguments, groups);
    return sz_metal_commit_(&call, status);
}
#endif // STRINGZILLA_FAMILY_SUBSTRINGS

#pragma endregion Metal

#endif // STRINGZILLA_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_METAL_
#endif // STRINGZILLA_SUBSTRINGS_METAL_H_
