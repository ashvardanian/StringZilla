/**
 *  @file include/stringzilla/regex/metal.h
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief Metal backend for regular expressions on Apple7 and newer: the vocabulary compiled on
 *      the host into one shared block, and one command buffer per call, the CUDA tier's
 *      launches as dispatches.
 *
 *  @sa include/stringzilla/regex/metal.metal, the kernels this embeds
 *  @sa include/stringzilla/regex/cuda.cuh, the CUDA host side this mirrors helper for helper
 *
 *  The verbs keep the CUDA tier's shape, with a record of @c sz_stream_init_metal or
 *  @c sz_stream_adopt_metal as the stream. Every block the kernels read, the engine, the workspace,
 *  the overflow word, the outputs and the tapes, must come from a Metal allocator of this library
 *  on that stream's device, and haystacks and replacements must be tapes, as
 *  @ref sz_strings_to_tape_best writes them with that allocator.
 *
 *  Nonempty calls wait once before checking tape extents. Each call encodes into one command buffer
 *  out of the caller's workspace, whose size sets the segments it holds, and commits it. The device
 *  writes the call's plan, the slots its tape spans, which each kernel settles from, retiring where
 *  the corpus is past the capacity, which the overflow word then reports, or where a PikeVM end
 *  pass has nothing waiting or its window no leader walks into. Candidates past the engine's
 *  matches budget and refused walks add to the overflow word too, in stream order.
 *
 *  The helpers mirror the CUDA tier's one for one, but where noted here. The call is the device
 *  scope, so the init and the verbs have no separate scoped forms, and the call with the buffers it
 *  binds takes the place of the stream and the entry points, the haystacks being among the buffers
 *  rather than an argument of the helpers that only launch. The launch record plays the round's
 *  part and also carries the engine's arrays and scalars by host address, so the round's init fills
 *  them. A segment spans at most the threads the device keeps resident, as chunks, and a
 *  grid-strided dispatch the threadgroups it keeps resident, which the device-sized dispatches read
 *  from the launch record.
 *  Every dispatch carries the staged rows' threadgroup memory, so a launch takes no shared size. A
 *  compute encoder runs no memset, so a clear kernel zeroes words, and a call without haystacks
 *  writes its overflow word with the plan kernel. A scan reduces its tiles, carries their totals on
 *  one threadgroup and applies them, three dispatches with no tile states to clear, and the
 *  captures' scan, chunks and merge dispatch indirectly over the groups the plan of captures
 *  writes, in place of a gate. The gate kernel runs on every PikeVM end pass, the first included,
 *  and writes the threadgroups the pass's dispatches then read indirectly, so a pass with nothing
 *  waiting dispatches none; on every window past a pass's first it writes those of the window's
 *  chunks and composition alike, in place of a gate word.
 *
 *  A contains call on a byte-exact engine without lookarounds runs no rounds: each haystack's
 *  start-finding walk stops at its first match, a SIMD group's lanes walking the short haystacks
 *  alone and each long one together, and the overflow word is zero, as no workspace bounds it.
 */
#ifndef STRINGZILLA_REGEX_METAL_H_
#define STRINGZILLA_REGEX_METAL_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_METAL_

#include "stringzilla/metal.h"        // `sz_metal_call_t`
#include "stringzilla/regex/serial.h" // `sz_regex_look_lookaround_k`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_METAL

#pragma region Metal

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"

#if STRINGZILLA_FAMILY_REGEX
/** The MSL source of the regex kernels, compiled once per device behind the shared prelude. */
static char const sz_regex_source_metal_[] = {
#embed "stringzilla/utf8_uncased_fold/tables.h"
    ,
#embed "stringzilla/utf8_uncased_fold/metal.metal"
    ,
#embed "stringzilla/regex/metal.metal"
    , 0};
#endif // STRINGZILLA_FAMILY_REGEX
#pragma clang diagnostic pop

/** Threads every threadgroup runs, as in the kernels. */
enum { sz_regex_threads_per_group_metal_k = 256 };

/** States a priming set holds, as in the kernels. */
enum { sz_regex_priming_states_metal_k = 16 };

/** Slots between the checkpoints end walks leave, as in the kernels. */
enum { sz_regex_checkpoint_slots_metal_k = 16 };

/** Words at the checkpoints' head holding the indirect dispatches of a captures window, ahead of
 *  the parked states, as in the kernels: the scan's three, the chunks' and the merge's. */
enum { sz_regex_captures_dispatches_metal_k = 8 };

/** Slots one chunk spans, one word of start bits. */
enum { sz_regex_chunk_slots_metal_k = 64 };

/** Workspace bytes per slot of a segment that PikeVMs and position sets share out,
 *  one share per thread. */
enum { sz_regex_walk_slot_bytes_metal_k = 16 };

/** Cells of a transition table a walk reads from threadgroup memory,
 *  past which it reads device memory. */
enum { sz_regex_staged_cells_metal_k = 4096 };

/** States a body's DFA flow tells apart at most, as in the kernels. */
enum { sz_regex_body_states_metal_k = 256 };

/** Hops one round of pointer doubling follows, as in the kernels. */
enum { sz_regex_round_hops_metal_k = 8 };

/** Tiles a scan reduces, one threadgroup each. */
enum { sz_regex_scan_tiles_metal_k = 1024 };

/** Bytes of threadgroup memory the class map and the first column of each block of lookarounds take
 *  ahead of the staged rows, as in the kernels. */
enum { sz_regex_staged_bytes_metal_k = 256 + ((sz_size_t)1 << sz_regex_columned_lookarounds_k) * sizeof(sz_u32_t) };

/** The round's counters the host clears, as the kernels number them: captures or PikeVM end walks
 *  running on past the window, and PikeVM end walks parked, the last of all. */
typedef enum sz_regex_counter_metal_t {
    sz_regex_captures_paused_counter_metal_k = 6,
    sz_regex_ends_pike_parked_counter_metal_k = 7,
} sz_regex_counter_metal_t;

/** The plan's words: the PikeVM end walks the last pass left waiting, which gate the next, then the
 *  threadgroups of the pass's dispatches, as the gate kernel writes them, three 32-bit words each:
 *  the end walks, the interning, the chunks, the composition, the settling, and the two clears. */
enum {
    sz_regex_plan_waiting_metal_k = 0,
    sz_regex_plan_dispatches_metal_k = 1,
    sz_regex_plan_words_metal_k = 12,
};

/** The pass's dispatches the gate kernel sizes, as the kernels number them. */
typedef enum sz_regex_pass_dispatch_metal_t {
    sz_regex_pass_ends_metal_k = 0,
    sz_regex_pass_intern_metal_k = 1,
    sz_regex_pass_chunks_metal_k = 2,
    sz_regex_pass_compose_metal_k = 3,
    sz_regex_pass_settle_metal_k = 4,
    sz_regex_pass_owners_metal_k = 5,
    sz_regex_pass_counters_metal_k = 6,
} sz_regex_pass_dispatch_metal_t;

/** Bytes of one segment's extent, as the kernels lay it out: the corpus's slots, where the segment
 *  ends, its chunks and its rounds of pointer doubling. */
enum { sz_regex_extent_bytes_metal_k = 4 * sizeof(sz_u64_t) };

/** The buffers a call binds, as the kernels number them, the launch record after the last. */
enum {
    sz_regex_memory_buffer_metal_k,
    sz_regex_scratch_buffer_metal_k,
    sz_regex_haystacks_buffer_metal_k,
    sz_regex_haystacks_offsets_buffer_metal_k,
    sz_regex_matches_buffer_metal_k,
    sz_regex_matches_offsets_buffer_metal_k,
    sz_regex_counts_buffer_metal_k,
    sz_regex_replacements_buffer_metal_k,
    sz_regex_replacements_offsets_buffer_metal_k,
    sz_regex_target_buffer_metal_k,
    sz_regex_overflow_buffer_metal_k,
    sz_regex_buffers_metal_k,
};

/** What a call writes, which the kernels read to tell its outputs apart. */
typedef enum sz_regex_verb_metal_t {

    /** Matches and their boundaries, into the matches and their offsets. */
    sz_regex_finding_metal_k = 0,

    /** Each haystack's count, into the counts. */
    sz_regex_counting_metal_k = 1,

    /** The rewritten haystacks and their boundaries, into the target and the matches' offsets. */
    sz_regex_replacing_metal_k = 2,

    /** Rows of groups and their boundaries, into the matches and their offsets. */
    sz_regex_extracting_metal_k = 3,

    /** A bit per haystack holding a match, into the contains bitmap in the counts' place. */
    sz_regex_containing_metal_k = 4,
} sz_regex_verb_metal_t;

/** Every kernel of <tt>metal.metal</tt>, built at init so no call compiles one. */
static char const *const sz_regex_kernels_metal_[] = {
    "sz_regex_clear_metal_kernel_",
    "sz_regex_scan_reduce_metal_kernel_",
    "sz_regex_scan_carry_metal_kernel_",
    "sz_regex_scan_apply_metal_kernel_",
    "sz_regex_plan_metal_kernel_",
    "sz_regex_budget_metal_kernel_",
    "sz_regex_gate_metal_kernel_",
    "sz_regex_bound_metal_kernel_",
    "sz_regex_flow_pieces_metal_kernel_",
    "sz_regex_affine_metal_kernel_",
    "sz_regex_affine_double_metal_kernel_",
    "sz_regex_looks_metal_kernel_",
    "sz_regex_singles_metal_kernel_",
    "sz_regex_prime_metal_kernel_",
    "sz_regex_prime_pieces_metal_kernel_",
    "sz_regex_compose_metal_kernel_",
    "sz_regex_compose_double_metal_kernel_",
    "sz_regex_mark_metal_kernel_",
    "sz_regex_mark_prefixes_metal_kernel_",
    "sz_regex_mark_folded_metal_kernel_",
    "sz_regex_mark_positions_metal_kernel_",
    "sz_regex_mark_positions_folded_metal_kernel_",
    "sz_regex_list_metal_kernel_",
    "sz_regex_ends_metal_kernel_",
    "sz_regex_ends_pike_metal_kernel_",
    "sz_regex_ends_pike_intern_metal_kernel_",
    "sz_regex_ends_pike_reach_metal_kernel_",
    "sz_regex_ends_pike_chunks_metal_kernel_",
    "sz_regex_ends_pike_compose_metal_kernel_",
    "sz_regex_ends_pike_settle_metal_kernel_",
    "sz_regex_links_metal_kernel_",
    "sz_regex_continue_metal_kernel_",
    "sz_regex_links_double_metal_kernel_",
    "sz_regex_retry_folded_metal_kernel_",
    "sz_regex_retry_resume_metal_kernel_",
    "sz_regex_retry_settle_metal_kernel_",
    "sz_regex_captures_plan_metal_kernel_",
    "sz_regex_captures_chunks_metal_kernel_",
    "sz_regex_captures_merge_metal_kernel_",
    "sz_regex_chain_metal_kernel_",
    "sz_regex_double_metal_kernel_",
    "sz_regex_sweep_metal_kernel_",
    "sz_regex_carry_metal_kernel_",
    "sz_regex_counts_edges_metal_kernel_",
    "sz_regex_counts_metal_kernel_",
    "sz_regex_expand_metal_kernel_",
    "sz_regex_drift_metal_kernel_",
    "sz_regex_rewrite_metal_kernel_",
    "sz_regex_firsts_metal_kernel_",
    "sz_regex_rows_metal_kernel_",
    "sz_regex_contained_clear_metal_kernel_",
    "sz_regex_contains_metal_kernel_",
};

/** The walk a dispatch's set kernels run, as the kernels number them: the position automaton right
 *  to left, or one level's lookbehind pass left to right or lookahead pass right to left. */
typedef enum sz_regex_flow_metal_t {
    sz_regex_flow_positions_metal_k = 0,
    sz_regex_flow_behind_metal_k = 1,
    sz_regex_flow_ahead_metal_k = 2,
} sz_regex_flow_metal_t;

/** The launch record, laid out as the kernels' record of the same name: the engine's arrays and
 *  scalars, the workspace's arrays by host address, and what the round's kernels read. */
typedef struct {
    sz_u64_t engine_host, scratch_host;
    sz_u64_t byte_to_class, reverse_rows, forward_rows, forward_patterns;
    sz_u64_t nfa_states, nfa_links, patterns_starts, patterns_groups, names, names_offsets, lookarounds;
    sz_u64_t positions_reach, positions_shifts, positions_groups, positions_all, positions_initial;
    sz_u64_t positions_ascii, positions_ranges;
    sz_u64_t reverse_images, forward_images, entries, edges, extents, plan, gate, carry, counters, flags, tile_sums;
    sz_u64_t chunk_offsets, chunk_kept, chunk_sums, chunk_covers, chunk_haystacks;
    sz_u64_t frontiers, compositions, compositions_next, handoffs, handoff_edges, undecided, affines, affines_next;
    sz_u64_t looks, starts, checkpoints;
    sz_u64_t slots, results, links, links_next, links_list, nexts, exits, exits_next, keep, walks;
    sz_u64_t haystacks_count, haystacks_layout, replacements_layout;
    sz_u64_t matches_capacity, target_capacity, counts_stride, contained_skew, pattern_index, verb;
    sz_u64_t segment, segment_begin, segment_slots, segments, candidates, chunk_width, chunk_shift, step, rounds;
    sz_u64_t storing;
    sz_u64_t walks_count, walk_bytes, walk_sets, pike_slots, scan_count, scan_tiles, target, clear_words;
    sz_u64_t looks_begin, looks_end, looks_mask, set_words, bodies_begin, bodies_count;
    sz_u64_t retries_capacity, resident_groups;
    sz_u64_t captures_chunks, captures_entries, captures_window;
    sz_u64_t ends_pike_pass, ends_pike_records, ends_pike_leaders, ends_pike_span;
    sz_u64_t prefixes, looks_bytes, body_rows;
    sz_u64_t body_reach[sz_regex_body_states_metal_k / 64];
    sz_u32_t forward_starts[4], reverse_starts[4];
    sz_u32_t forward_accepts_begin, reverse_accepts_begin, classes_count, case_sensitivity;
    sz_u32_t forward_cells, reverse_cells, staged_cells, nfa_states_count;
    sz_u32_t nfa_links_count, nfa_start, positions_words, positions_shifts_count;
    sz_u32_t positions_groups_count, positions_ranges_count, patterns_count, lookarounds_count;
    sz_u32_t flow, members, negated, stride;
    sz_u32_t body, body_states, body_start, body_accepts;
} sz_regex_arguments_metal_t;

/** Bytes of a chunk's uncollapsed priming set and its exits, as the kernels lay them out. */
enum { sz_regex_frontier_bytes_metal_k = (1 + 2 * sz_regex_priming_states_metal_k) * sizeof(sz_u32_t) };

/** Bytes of a chunk's composition, as the kernels lay it out. */
enum { sz_regex_composition_bytes_metal_k = 2 * sizeof(sz_u32_t) + sz_regex_priming_states_metal_k };

/** Undecided elements a chunk's edge set holds, as in the kernels. */
enum { sz_regex_undecided_metal_k = 64 };

/** Bytes of a chunk's undecided elements and of its affine map of them,
 *  as the kernels lay them out. */
enum {
    sz_regex_undecided_bytes_metal_k = (1 + sz_regex_undecided_metal_k) * sizeof(sz_u32_t),
    sz_regex_affine_bytes_metal_k = 2 * sizeof(sz_u32_t) + (1 + sz_regex_undecided_metal_k) * sizeof(sz_u64_t),
};

/** Bytes of the carry between segments, as the kernels lay it out, the edges of a contains call's
 *  bitmap in its last word. */
enum { sz_regex_carry_bytes_metal_k = 9 * sizeof(sz_u64_t) };

/** Bytes of a folded retry parked for a SIMD group, as the kernels lay it out. */
enum { sz_regex_retry_bytes_metal_k = 4 * sizeof(sz_u64_t) };

/** Bytes of a candidate's result or link, and of a checkpoint, as the kernels lay them out. */
enum { sz_regex_result_bytes_metal_k = 16, sz_regex_checkpoint_bytes_metal_k = 16 };

/** Rounds up to a multiple of 16 bytes, which every array of the workspace starts at. */
STRINGZILLA_INLINE sz_size_t sz_regex_aligned_metal_(sz_size_t bytes) { return (bytes + 15) / 16 * 16; }

/** Cells of a row of either DFA, as @c sz_regex_stride_ counts them,
 *  or one block for a vocabulary with neither. */
STRINGZILLA_INLINE sz_size_t sz_regex_stride_metal_(sz_regex_engine_t const *engine) {
    if (!engine->forward_rows && !engine->reverse_rows) return engine->classes_count + 1;
    return sz_regex_stride_(engine->classes_count, engine->lookarounds_count);
}

/** Rounds of pointer doubling a chain across @p chunks chunks takes, an even count, which leaves
 *  the compositions in their first buffer. */
STRINGZILLA_INLINE sz_size_t sz_regex_rounds_count_metal_(sz_size_t chunks) {
    sz_size_t rounds = 0;
    for (sz_size_t reach = 1; reach <= chunks; reach *= sz_regex_round_hops_metal_k) ++rounds;
    return rounds + rounds % 2;
}

/** Bytes one PikeVM keeping @p slots_count capture slots takes of the walks,
 *  as the kernels carve it. */
STRINGZILLA_INLINE sz_size_t sz_regex_pike_bytes_metal_(sz_regex_engine_t const *engine, sz_size_t slots_count) {
    sz_size_t const states = engine->nfa_states_count, entered = engine->nfa_links_count + 1;
    return sz_regex_aligned_metal_(((states + entered + 2) * slots_count + 2 * (states + entered)) * sizeof(sz_u64_t) +
                                   (2 * states + entered) * sizeof(sz_u32_t));
}

/** Levels of nested lookarounds, each a pass behind and a pass ahead over the levels below;
 *  zero without any. */
STRINGZILLA_INLINE sz_u32_t sz_regex_levels_metal_(sz_regex_engine_t const *engine) {
    sz_u32_t levels = 0;
    for (sz_u32_t index = 0; index != engine->lookarounds_count; ++index)
        levels = sz_max_of_two(levels, engine->lookarounds[index].level);
    return levels;
}

/** Words of a lookaround pass's set: a bit per body state,
 *  then a bit per lookaround still to record. */
STRINGZILLA_INLINE sz_size_t sz_regex_looks_words_metal_(sz_regex_engine_t const *engine) {
    if (!engine->lookarounds_count) return 0;
    return ((sz_size_t)engine->nfa_states_count - engine->bodies_begin + engine->lookarounds_count + 63) / 64;
}

/** The look bits of the lookarounds of @p level whose bodies look behind when @p behind, else
 *  ahead, and in @p negated those of them that are negated. */
STRINGZILLA_INLINE sz_u32_t sz_regex_members_metal_(sz_regex_engine_t const *engine, sz_u32_t level, sz_bool_t behind,
                                                    sz_u32_t *negated) {
    sz_u32_t members = 0;
    *negated = 0;
    for (sz_u32_t index = 0; index != engine->lookarounds_count; ++index) {
        sz_regex_lookaround_t const lookaround = engine->lookarounds[index];
        if (lookaround.level != level || (sz_bool_t)(lookaround.kind >= sz_regex_lookbehind_k) != behind) continue;
        members |= (sz_u32_t)sz_regex_look_lookaround_k << index;
        if (lookaround.kind & 1) *negated |= (sz_u32_t)sz_regex_look_lookaround_k << index;
    }
    return members;
}

/** The look bits of the lookarounds the byte beside a position decides, which the singles kernel
 *  writes before any pass and no pass walks. */
STRINGZILLA_INLINE sz_u32_t sz_regex_singles_metal_(sz_regex_engine_t const *engine) {
    return engine->looks_bytes ? engine->looks_bytes[0] : 0;
}

/**
 *  @brief The states the body DFA of lookaround @p index holds over bytes, from its start on, as
 *      @c sz_regex_body_reach_simt_ finds them.
 *  @param[out] reach A bit per such state, or null.
 *  @return One past the highest, or zero where flows step the NFA instead.
 */
STRINGZILLA_INLINE sz_u32_t sz_regex_body_reach_metal_(sz_regex_engine_t const *engine, sz_u32_t index,
                                                       sz_u64_t *reach) {
    sz_regex_body_t const *const body = engine->bodies ? engine->bodies + index : STRINGZILLA_NULL;
    sz_u32_t const columns = engine->classes_count + 1;
    sz_u64_t reached[sz_regex_body_states_metal_k / 64] = {0};
    sz_u32_t stack[sz_regex_body_states_metal_k];
    sz_u32_t top = 0, highest = 0;
    if (!body || !body->rows || engine->case_sensitivity != sz_cased_k) return 0;
    stack[top++] = body->start / columns,
    reached[body->start / columns / 64] |= (sz_u64_t)1 << (body->start / columns % 64);
    // The edge column ends a walk, so the states past it are never stepped on.
    while (top) {
        sz_u32_t const state = stack[--top];
        highest = sz_max_of_two(highest, state);
        for (sz_u32_t column = 0; column + 1 != columns; ++column) {
            sz_u32_t const next = body->rows[state * columns + column] / columns;
            if (next >= sz_regex_body_states_metal_k) return 0;
            if (reached[next / 64] >> (next % 64) & 1) continue;
            reached[next / 64] |= (sz_u64_t)1 << (next % 64), stack[top++] = next;
        }
    }
    for (sz_u32_t word = 0; reach && word != sz_regex_body_states_metal_k / 64; ++word) reach[word] = reached[word];
    return highest + 1;
}

/** The look bits of the lookarounds whose bodies flows step as DFAs. */
STRINGZILLA_INLINE sz_u32_t sz_regex_body_dfas_metal_(sz_regex_engine_t const *engine) {
    sz_u32_t dfas = 0;
    for (sz_u32_t index = 0; index != engine->lookarounds_count; ++index)
        if (sz_regex_body_reach_metal_(engine, index, STRINGZILLA_NULL))
            dfas |= (sz_u32_t)sz_regex_look_lookaround_k << index;
    return dfas;
}

/** The geometry of a call's workspace, its first byte, and the byte offsets of everything in it:
 *  the arrays every segment reuses first, then each segment's own block of arrays it keeps. */
typedef struct sz_regex_arena_metal_t {
    sz_ptr_t block;
    sz_size_t chunks, segments, segment_slots, candidates, pike_slots, pike_bytes, positions_bytes, passes_bytes;
    sz_size_t set_words;
    sz_size_t edges, extents, carry, plan, counters, flags, tile_sums;
    sz_size_t handoffs, handoff_edges, undecided, affines, affines_next, looks, looks_mask;
    sz_size_t slots, results, links, links_next, links_list, nexts, exits, exits_next, keep, walks;
    sz_size_t segment_blocks, segment_bytes;
    sz_size_t entries, chunk_offsets, chunk_kept, chunk_sums, chunk_covers, chunk_haystacks;
    sz_size_t frontiers, compositions, compositions_next, starts, checkpoints, checkpoints_bytes, total;
} sz_regex_arena_metal_t;

/**
 *  @brief Lays the workspace of @p engine out for @p segments segments of @p chunks chunks each.
 *
 *  The arrays every segment reuses come first: the edges and extents, one per segment, the sets
 *  handed across them per flow: positions, then each level behind and ahead, then each body a DFA
 *  walks, the lookaround table over the whole corpus, the arrays of a segment's candidates, as many
 *  as the engine's matches budget or the segment's slots, whichever is fewer, and the walks, which
 *  hold one PikeVM, two position sets, or a PikeVM and two lookaround sets per thread of a
 *  dispatch, at least a threadgroup's worth. Each segment's own block follows, holding the entries,
 *  the per-chunk arrays, the frontiers and compositions priming leaves, the start bits and the
 *  checkpoints the end walks leave.
 */
STRINGZILLA_INLINE sz_regex_arena_metal_t sz_regex_arena_metal_(sz_regex_engine_t const *engine, sz_size_t chunks,
                                                                sz_size_t segments) {
    sz_size_t const slots = chunks * sz_regex_chunk_slots_metal_k, looks_words = sz_regex_looks_words_metal_(engine);
    sz_size_t const capacity = segments * slots, candidates = sz_min_of_two(engine->matches_budget, slots);
    sz_u32_t const dfas = sz_regex_body_dfas_metal_(engine);
    sz_size_t set_words = sz_max_of_two((sz_size_t)engine->positions_words, looks_words), sets, flows, index;
    sz_regex_arena_metal_t arena;
    for (index = 0; index != engine->lookarounds_count; ++index)
        if (dfas & (sz_u32_t)sz_regex_look_lookaround_k << index)
            set_words = sz_max_of_two(
                set_words,
                (sz_size_t)(sz_regex_body_reach_metal_(engine, (sz_u32_t)index, STRINGZILLA_NULL) + 63) / 64);
    sets = set_words ? chunks : 0;
    flows = 1 + 2 * (sz_size_t)sz_regex_levels_metal_(engine) + (sz_size_t)sz_u32_popcount(dfas);
    arena.block = STRINGZILLA_NULL, arena.chunks = chunks, arena.segments = segments;
    arena.segment_slots = slots, arena.candidates = candidates, arena.set_words = set_words;
    // The window spans a power of two past the corpus, whose chunk grids the PikeVM walks divide.
    for (arena.looks_mask = 1; arena.looks_mask <= capacity; arena.looks_mask = arena.looks_mask * 2 + 1) {}
    arena.pike_slots = 2 * (sz_size_t)engine->groups_most + 2;
    arena.pike_bytes = sz_regex_pike_bytes_metal_(engine, arena.pike_slots);
    arena.positions_bytes = sz_regex_aligned_metal_(2 * (sz_size_t)engine->positions_words * sizeof(sz_u64_t));
    arena.passes_bytes = looks_words ? arena.pike_bytes + 2 * looks_words * sizeof(sz_u64_t) : 0;
    arena.edges = 0;
    arena.extents = arena.edges + sz_regex_aligned_metal_((segments + 1) * sizeof(sz_u32_t));
    arena.carry = arena.extents + sz_regex_aligned_metal_(segments * sz_regex_extent_bytes_metal_k);
    arena.plan = arena.carry + sz_regex_aligned_metal_(sz_regex_carry_bytes_metal_k);
    arena.counters = arena.plan + sz_regex_aligned_metal_(sz_regex_plan_words_metal_k * sizeof(sz_u64_t));
    arena.flags = arena.counters +
                  sz_regex_aligned_metal_((sz_regex_ends_pike_parked_counter_metal_k + 1) * sizeof(sz_u32_t));
    arena.tile_sums = arena.flags +
                      sz_regex_aligned_metal_((sz_regex_rounds_count_metal_(chunks) + 2) * sizeof(sz_u32_t));
    arena.handoffs = arena.tile_sums + sz_regex_scan_tiles_metal_k * sizeof(sz_u64_t);
    arena.handoff_edges = arena.handoffs + sets * set_words * sizeof(sz_u64_t);
    arena.undecided = arena.handoff_edges +
                      sz_regex_aligned_metal_(set_words ? (segments + 1) * flows * set_words * sizeof(sz_u64_t) : 0);
    arena.affines = arena.undecided + sz_regex_aligned_metal_(sets * sz_regex_undecided_bytes_metal_k);
    arena.affines_next = arena.affines + sets * sz_regex_affine_bytes_metal_k;
    arena.looks = arena.affines_next + sets * sz_regex_affine_bytes_metal_k;
    arena.slots = arena.looks + sz_regex_aligned_metal_(engine->lookarounds_count ? capacity * sizeof(sz_u32_t) : 0);
    arena.results = arena.slots + sz_regex_aligned_metal_(candidates * sizeof(sz_u32_t));
    arena.links = arena.results + candidates * sz_regex_result_bytes_metal_k;
    arena.links_next = arena.links + candidates * sz_regex_result_bytes_metal_k;
    // The chain's arrays live in the links' second buffer, dead once links settle into the first.
    arena.nexts = arena.links_next;
    arena.exits = arena.nexts + sz_regex_aligned_metal_(candidates * sizeof(sz_u32_t));
    arena.exits_next = arena.exits + sz_regex_aligned_metal_(candidates * sizeof(sz_u32_t));
    arena.keep = arena.exits_next + sz_regex_aligned_metal_(candidates * sizeof(sz_u32_t));
    arena.links_list = arena.links_next + sz_max_of_two((candidates + 1) * sz_regex_result_bytes_metal_k,
                                                        4 * sz_regex_aligned_metal_(candidates * sizeof(sz_u32_t)));
    arena.walks = arena.links_list + sz_regex_aligned_metal_(candidates * sizeof(sz_u32_t));
    arena.segment_blocks = arena.walks +
                           sz_max_of_two(slots * sz_regex_walk_slot_bytes_metal_k,
                                         sz_regex_threads_per_group_metal_k *
                                             sz_max_of_two(sz_max_of_two(arena.pike_bytes, arena.positions_bytes),
                                                           arena.passes_bytes));
    // Offsets within each segment's own block.
    arena.entries = 0;
    arena.chunk_offsets = arena.entries + sz_regex_aligned_metal_(chunks * sizeof(sz_u32_t));
    arena.chunk_kept = arena.chunk_offsets + sz_regex_aligned_metal_((chunks + 1) * sizeof(sz_u64_t));
    arena.chunk_sums = arena.chunk_kept + sz_regex_aligned_metal_((chunks + 1) * sizeof(sz_u64_t));
    arena.chunk_covers = arena.chunk_sums + sz_regex_aligned_metal_((chunks + 1) * sizeof(sz_u64_t));
    arena.chunk_haystacks = arena.chunk_covers + sz_regex_aligned_metal_((chunks + 1) * sizeof(sz_u64_t));
    arena.frontiers = arena.chunk_haystacks + sz_regex_aligned_metal_(chunks * sizeof(sz_u64_t));
    arena.compositions = arena.frontiers + sz_regex_aligned_metal_(chunks * sz_regex_frontier_bytes_metal_k);
    arena.compositions_next = arena.compositions + sz_regex_aligned_metal_(chunks * sz_regex_composition_bytes_metal_k);
    arena.starts = arena.compositions_next + sz_regex_aligned_metal_(chunks * sz_regex_composition_bytes_metal_k);
    arena.checkpoints = arena.starts + slots / 8;
    arena.checkpoints_bytes = (slots / sz_regex_checkpoint_slots_metal_k + 1) * sz_regex_checkpoint_bytes_metal_k;
    arena.segment_bytes = sz_regex_aligned_metal_(arena.checkpoints + arena.checkpoints_bytes);
    arena.total = arena.segment_blocks + segments * arena.segment_bytes;
    return arena;
}

/** The column images of @p engine 's start-finding automaton, then its end-finding one's, at the
 *  end of its block. */
STRINGZILLA_INLINE sz_u32_t *sz_regex_images_metal_(sz_regex_engine_t const *engine) {
    sz_size_t const images_bytes = sz_regex_images_bytes_(sz_regex_stride_metal_(engine),
                                                          1 + sz_regex_priming_states_metal_k);
    return (sz_u32_t *)((sz_ptr_t)engine->memory + engine->memory_bytes - 2 * images_bytes);
}

/** Writes each column's image into @p images: the distinct live states any state of @p rows steps
 *  to on it, or one more than a priming set holds when they do not fit; an edge column of any
 *  block has none. */
STRINGZILLA_INLINE void sz_regex_column_images_metal_(sz_regex_engine_t const *engine, sz_u32_t const *rows,
                                                      sz_size_t states_count, sz_u32_t *images) {
    sz_size_t const stride = sz_regex_stride_metal_(engine);
    for (sz_size_t column = 0; column != stride; ++column) {
        sz_u32_t *const states = images + stride + column * sz_regex_priming_states_metal_k;
        sz_u32_t count = 0;
        if (column % (engine->classes_count + 1) != engine->classes_count)
            for (sz_size_t state = 1; state != states_count && count <= sz_regex_priming_states_metal_k; ++state) {
                sz_u32_t const next = rows[state * stride + column];
                sz_u32_t index = 0;
                while (index != count && states[index] != next) ++index;
                if (!next || index != count) continue;
                if (count < sz_regex_priming_states_metal_k) states[count] = next;
                ++count;
            }
        images[column] = count;
    }
}

/** Writes each column's image of both automata into the end of @p engine 's block, which the host
 *  builder left room for, so no call writes them. */
STRINGZILLA_INLINE void sz_regex_images_write_metal_(sz_regex_engine_t const *engine) {
    sz_size_t const images_words =
        sz_regex_images_bytes_(sz_regex_stride_metal_(engine), 1 + sz_regex_priming_states_metal_k) / sizeof(sz_u32_t);
    sz_u32_t *const images = sz_regex_images_metal_(engine);
    if (engine->reverse_rows)
        sz_regex_column_images_metal_(engine, engine->reverse_rows, engine->reverse_states_count, images);
    if (engine->forward_rows)
        sz_regex_column_images_metal_(engine, engine->forward_rows, engine->forward_states_count,
                                      images + images_words);
}

/** Threadgroups that give each of the @p walks threads of a dispatch its own share of the walks. */
STRINGZILLA_INLINE sz_metal_size_t sz_regex_walks_grid_metal_(sz_size_t walks) {
    sz_metal_size_t const grid = {sz_size_divide_round_up(walks, sz_regex_threads_per_group_metal_k), 1, 1};
    return grid;
}

#if STRINGZILLA_FAMILY_REGEX

/** Launches @p pipeline over @p blocks threadgroups of the tier's width into @p call, with
 *  @p buffers and room for the walks' staged class map, blocks and rows. */
STRINGZILLA_INLINE sz_status_t sz_regex_launch_pipeline_metal_(void *pipeline, sz_metal_size_t blocks,
                                                               sz_regex_arguments_metal_t const *arguments,
                                                               sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_metal_size_t const threads = {sz_regex_threads_per_group_metal_k, 1, 1};
    sz_metal_threadgroup_memory_(
        call->encoder, sz_regex_staged_bytes_metal_k + sz_size_divide_round_up(arguments->staged_cells, 4) * 16, 0);
    return sz_metal_encode_pipeline_(call, pipeline, buffers, sz_regex_buffers_metal_k, arguments, sizeof(*arguments),
                                     blocks, threads);
}

/** Launches kernel @p kernel as @ref sz_regex_launch_pipeline_metal_ does. */
STRINGZILLA_INLINE sz_status_t sz_regex_launch_metal_(char const *kernel, sz_metal_size_t blocks,
                                                      sz_regex_arguments_metal_t const *arguments,
                                                      sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    void *const pipeline = sz_metal_pipeline_(call->record, sz_regex_source_metal_, kernel);
    return sz_regex_launch_pipeline_metal_(pipeline, blocks, arguments, buffers, call);
}

/** Chunks a segment spans on the device of @p call, its resident threads: the most a power of two
 *  holds, as @c sz_regex_segment_chunks_simt_ rounds them. */
STRINGZILLA_INLINE sz_size_t sz_regex_resident_chunks_metal_(sz_metal_call_t const *call) {
    void *const pipeline = sz_metal_pipeline_(call->record, sz_regex_source_metal_,
                                              "sz_regex_ends_pike_chunks_metal_kernel_");
    sz_size_t const groups = sz_resident_groups_metal_(call, pipeline, sz_regex_threads_per_group_metal_k);
    return (sz_size_t)1 << sz_size_log2i_nonzero(groups * sz_regex_threads_per_group_metal_k);
}

/** The workspace layout of @p engine spanning @p slots_count slots: one segment of the fewest
 *  chunks, a power of two and a threadgroup's worth at least, that hold them, up to the resident
 *  chunks, and as many segments of those as it takes past that. */
STRINGZILLA_INLINE sz_regex_arena_metal_t sz_regex_arena_sized_metal_(sz_regex_engine_t const *engine,
                                                                      sz_size_t slots_count,
                                                                      sz_metal_call_t const *call) {
    sz_size_t const resident = sz_regex_resident_chunks_metal_(call);
    sz_size_t chunks = sz_regex_threads_per_group_metal_k;
    while (chunks < resident && chunks * sz_regex_chunk_slots_metal_k < slots_count) chunks *= 2;
    return sz_regex_arena_metal_(
        engine, chunks,
        sz_max_of_two(sz_size_divide_round_up(slots_count, chunks * sz_regex_chunk_slots_metal_k), (sz_size_t)1));
}

/** The workspace layout of @p engine that @p workspace_bytes hold: the widest segment, a power of
 *  two of chunks up to the resident chunks, then the most segments, at most as many as a segment
 *  has chunks; none where a threadgroup's worth of chunks does not fit. */
STRINGZILLA_INLINE sz_regex_arena_metal_t sz_regex_arena_fit_metal_(sz_regex_engine_t const *engine,
                                                                    sz_size_t workspace_bytes,
                                                                    sz_metal_call_t const *call) {
    sz_size_t const resident = sz_regex_resident_chunks_metal_(call);
    sz_size_t chunks = sz_regex_threads_per_group_metal_k, segments = 1;
    sz_regex_arena_metal_t arena = sz_regex_arena_metal_(engine, chunks, 1);
    if (arena.total > workspace_bytes) {
        arena.chunks = 0;
        return arena;
    }
    while (chunks < resident && sz_regex_arena_metal_(engine, chunks * 2, 1).total <= workspace_bytes) chunks *= 2;
    arena = sz_regex_arena_metal_(engine, chunks, 1);
    if (chunks == resident) segments = sz_min_of_two(1 + (workspace_bytes - arena.total) / arena.segment_bytes, chunks);
    while (segments > 1 && sz_regex_arena_metal_(engine, chunks, segments).total > workspace_bytes) --segments;
    return sz_regex_arena_metal_(engine, chunks, segments);
}

/** Launches grid-strided kernel @p kernel over @p items, on the threadgroups that cover them or
 *  that the device keeps resident, whichever is fewer, as @c sz_regex_grid_cuda_ sizes a grid. */
STRINGZILLA_INLINE sz_status_t sz_regex_launch_strided_metal_(char const *kernel, sz_size_t items,
                                                              sz_regex_arguments_metal_t const *arguments,
                                                              sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_size_t const groups = sz_size_divide_round_up(items, sz_regex_threads_per_group_metal_k);
    void *const pipeline = sz_metal_pipeline_(call->record, sz_regex_source_metal_, kernel);
    sz_size_t const resident = sz_resident_groups_metal_(call, pipeline, sz_regex_threads_per_group_metal_k);
    sz_metal_size_t const grid = {groups ? sz_min_of_two(groups, resident) : 1, 1, 1};
    return sz_regex_launch_pipeline_metal_(pipeline, grid, arguments, buffers, call);
}

/** Launches kernel @p kernel over the threadgroups three words of the workspace at @p dispatch
 *  hold, which a kernel wrote earlier in the call, none when they are zero. */
STRINGZILLA_INLINE sz_status_t sz_regex_launch_indirect_metal_(char const *kernel, sz_u64_t dispatch,
                                                               sz_regex_arguments_metal_t const *arguments,
                                                               sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_metal_size_t const threads = {sz_regex_threads_per_group_metal_k, 1, 1};
    sz_metal_bound_t const *const workspace = buffers + sz_regex_scratch_buffer_metal_k;
    void *const pipeline = sz_metal_pipeline_(call->record, sz_regex_source_metal_, kernel);
    if (!pipeline || !call->encoder) return sz_device_code_mismatch_k;
    sz_metal_threadgroup_memory_(
        call->encoder, sz_regex_staged_bytes_metal_k + sz_size_divide_round_up(arguments->staged_cells, 4) * 16, 0);
    for (sz_size_t index = 0; index != sz_regex_buffers_metal_k; ++index)
        ((void (*)(void *, SEL, void *, sz_size_t, sz_size_t))objc_msgSend)(
            call->encoder, sel_registerName("setBuffer:offset:atIndex:"), buffers[index].buffer, buffers[index].offset,
            index);
    ((void (*)(void *, SEL, void const *, sz_size_t, sz_size_t))objc_msgSend)(
        call->encoder, sel_registerName("setBytes:length:atIndex:"), arguments, sizeof(*arguments),
        (sz_size_t)sz_regex_buffers_metal_k);
    ((void (*)(void *, SEL, void *))objc_msgSend)(call->encoder, sel_registerName("setComputePipelineState:"),
                                                  pipeline);
    ((void (*)(void *, SEL, void *, sz_size_t, sz_metal_size_t))objc_msgSend)(
        call->encoder,
        sel_registerName("dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:"),
        workspace->buffer, workspace->offset + (sz_size_t)(dispatch - arguments->scratch_host), threads);
    return sz_success_k;
}

/** Launches single-thread kernel @p kernel, the shape the carry, the gate and the budget take. */
STRINGZILLA_INLINE sz_status_t sz_regex_launch_one_metal_(char const *kernel,
                                                          sz_regex_arguments_metal_t const *arguments,
                                                          sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_metal_size_t const one = {1, 1, 1};
    return sz_metal_encode_(call, sz_regex_source_metal_, kernel, buffers, sz_regex_buffers_metal_k, arguments,
                            sizeof(*arguments), one, one);
}

/** Zeroes the @p bytes of the workspace at host address @p address, a whole number of words, where
 *  CUDA's @c sz_fill_cuda_ runs a memset. */
STRINGZILLA_INLINE sz_status_t sz_regex_clear_metal_(sz_regex_arguments_metal_t *arguments, sz_u64_t address,
                                                     sz_size_t bytes, sz_metal_bound_t const *buffers,
                                                     sz_metal_call_t *call) {
    arguments->target = address, arguments->clear_words = bytes / sizeof(sz_u64_t);
    return sz_regex_launch_strided_metal_("sz_regex_clear_metal_kernel_", bytes / sizeof(sz_u64_t), arguments, buffers,
                                          call);
}

/** Turns @p count 64-bit values of the workspace at host address @p values into their exclusive
 *  prefix sum: each tile reduced, the tile totals carried on one threadgroup, and each tile's base
 *  added back to it. */
STRINGZILLA_INLINE sz_status_t sz_regex_scan_metal_(sz_regex_arguments_metal_t *arguments, sz_u64_t values,
                                                    sz_size_t count, sz_metal_bound_t const *buffers,
                                                    sz_metal_call_t *call) {
    sz_size_t const tiles = sz_min_of_two(sz_size_divide_round_up(count, sz_regex_threads_per_group_metal_k),
                                          (sz_size_t)sz_regex_scan_tiles_metal_k);
    sz_metal_size_t const tile_groups = {tiles, 1, 1}, one = {1, 1, 1};
    sz_status_t status;
    arguments->target = values, arguments->scan_tiles = tiles, arguments->scan_count = count;
    status = sz_regex_launch_metal_("sz_regex_scan_reduce_metal_kernel_", tile_groups, arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_metal_("sz_regex_scan_carry_metal_kernel_", one, arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_metal_("sz_regex_scan_apply_metal_kernel_", tile_groups, arguments, buffers, call);
    return status;
}

/**
 *  @brief Launches one flow of sets over the segment @p arguments points at.
 *
 *  It launches the bounds of what each chunk hands on, the walks that settle the wide ones, their
 *  affine maps and the doubling that answers them, then, when @p recording, the walk that records
 *  where the lookarounds of the pass hold.
 *
 *  @param[in] level The pass's level, for a lookaround pass.
 *  @param[in] body The lookaround whose body's DFA the flow steps, or none for the pass's NFA over
 *      the members no table fills and no DFA steps.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_flow_metal_(sz_regex_engine_t const *engine,
                                                    sz_regex_arguments_metal_t *arguments,
                                                    sz_regex_arena_metal_t const *arena, sz_regex_flow_metal_t flow,
                                                    sz_u32_t level, sz_u32_t body, sz_bool_t recording,
                                                    sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_bool_t const positions = (sz_bool_t)(flow == sz_regex_flow_positions_metal_k);
    sz_bool_t const dfa = (sz_bool_t)(body != sz_regex_none_k);
    sz_u32_t const dfas = sz_regex_body_dfas_metal_(engine);
    sz_size_t set = positions ? 0 : 2 * level - (flow == sz_regex_flow_behind_metal_k);
    sz_metal_size_t walks_grid;
    sz_status_t status;
    sz_size_t step;
    arguments->flow = flow, arguments->negated = 0, arguments->body = body, arguments->body_states = 0;
    arguments->members = positions
                             ? 0
                             : sz_regex_members_metal_(engine, level, (sz_bool_t)(flow == sz_regex_flow_behind_metal_k),
                                                       &arguments->negated);
    if (dfa) {
        arguments->members = (sz_u32_t)sz_regex_look_lookaround_k << body;
        arguments->body_states = sz_regex_body_reach_metal_(engine, body, arguments->body_reach);
        arguments->body_rows = (sz_u64_t)engine->bodies[body].rows;
        arguments->body_start = engine->bodies[body].start,
        arguments->body_accepts = engine->bodies[body].accepts_begin;
        set = 1 + 2 * (sz_size_t)sz_regex_levels_metal_(engine) +
              (sz_size_t)sz_u32_popcount(dfas & (arguments->members - 1));
    }
    else arguments->members &= ~dfas & ~sz_regex_singles_metal_(engine);
    arguments->negated &= arguments->members;
    arguments->handoff_edges = (sz_u64_t)arena->block + arena->handoff_edges +
                               set * (arena->segments + 1) * arena->set_words * sizeof(sz_u64_t);
    // A body's DFA steps no PikeVM, so its shares hold two sets alone.
    arguments->walk_bytes = positions ? arena->positions_bytes
                            : dfa     ? 2 * arena->set_words * sizeof(sz_u64_t)
                                      : arena->passes_bytes;
    arguments->walk_sets = positions || dfa ? 0 : arena->pike_bytes;
    arguments->walks_count = sz_min_of_two((arena->segment_blocks - arena->walks) / arguments->walk_bytes,
                                           arena->chunks);
    walks_grid = sz_regex_walks_grid_metal_(arguments->walks_count);
    status = sz_regex_launch_metal_("sz_regex_bound_metal_kernel_", walks_grid, arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_metal_("sz_regex_flow_pieces_metal_kernel_", walks_grid, arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_metal_("sz_regex_affine_metal_kernel_", walks_grid, arguments, buffers, call);
    for (step = 0; status == sz_success_k && step != arguments->rounds; ++step) {
        arguments->step = step;
        status = sz_regex_launch_strided_metal_("sz_regex_affine_double_metal_kernel_", arena->chunks, arguments,
                                                buffers, call);
    }
    if (status == sz_success_k && recording)
        status = sz_regex_launch_metal_("sz_regex_looks_metal_kernel_", walks_grid, arguments, buffers, call);
    return status;
}

/** Launches one level's lookbehind or lookahead pass over the segment @p arguments points at: the
 *  NFA flow over the members no table fills and no DFA steps, then a flow per body DFA. */
STRINGZILLA_INLINE sz_status_t sz_regex_passes_metal_(sz_regex_engine_t const *engine,
                                                      sz_regex_arguments_metal_t *arguments,
                                                      sz_regex_arena_metal_t const *arena, sz_u32_t level,
                                                      sz_bool_t behind, sz_bool_t recording,
                                                      sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_regex_flow_metal_t const flow = behind ? sz_regex_flow_behind_metal_k : sz_regex_flow_ahead_metal_k;
    sz_u32_t negated, members = sz_regex_members_metal_(engine, level, behind, &negated), index;
    sz_u32_t const dfas = members & sz_regex_body_dfas_metal_(engine);
    sz_status_t status = sz_success_k;
    if (members & ~dfas & ~sz_regex_singles_metal_(engine))
        status = sz_regex_flow_metal_(engine, arguments, arena, flow, level, sz_regex_none_k, recording, buffers, call);
    for (index = 0; status == sz_success_k && index != engine->lookarounds_count; ++index)
        if (dfas & (sz_u32_t)sz_regex_look_lookaround_k << index)
            status = sz_regex_flow_metal_(engine, arguments, arena, flow, level, index, recording, buffers, call);
    return status;
}

/** Fills the segment @p arguments points at of the lookaround table with every level's passes up
 *  to @p levels, each level over the ones below it, handed the sets kept at either edge of it. */
STRINGZILLA_INLINE sz_status_t sz_regex_looks_metal_(sz_regex_engine_t const *engine,
                                                     sz_regex_arguments_metal_t *arguments,
                                                     sz_regex_arena_metal_t const *arena, sz_u32_t levels,
                                                     sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_u32_t level;
    sz_status_t status;
    // The one-byte lookarounds fill the table outright, which the passes then add to.
    if (sz_regex_singles_metal_(engine))
        status = sz_regex_launch_strided_metal_("sz_regex_singles_metal_kernel_", arena->chunks, arguments, buffers,
                                                call);
    else
        status = sz_regex_clear_metal_(arguments, arguments->looks + arguments->segment_begin * sizeof(sz_u32_t),
                                       arena->segment_slots * sizeof(sz_u32_t), buffers, call);
    for (level = 1; status == sz_success_k && level <= levels; ++level) {
        status = sz_regex_passes_metal_(engine, arguments, arena, level, sz_true_k, sz_true_k, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_passes_metal_(engine, arguments, arena, level, sz_false_k, sz_true_k, buffers, call);
    }
    return status;
}

/** Primes the start-finding walk over the segment @p arguments points at, a DFA by its frontiers
 *  and positions by their flow, either one keeping what the segment's first chunk is handed for
 *  the segment before it. */
STRINGZILLA_INLINE sz_status_t sz_regex_prime_segment_metal_(sz_regex_engine_t const *engine,
                                                             sz_regex_arguments_metal_t *arguments,
                                                             sz_regex_arena_metal_t const *arena,
                                                             sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_status_t status;
    sz_size_t step;
    if (!engine->reverse_rows)
        return sz_regex_flow_metal_(engine, arguments, arena, sz_regex_flow_positions_metal_k, 0, sz_regex_none_k,
                                    sz_false_k, buffers, call);
    status = sz_regex_launch_strided_metal_("sz_regex_prime_metal_kernel_", arena->chunks, arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_strided_metal_("sz_regex_prime_pieces_metal_kernel_", arena->chunks, arguments,
                                                buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_strided_metal_("sz_regex_compose_metal_kernel_", arena->chunks, arguments, buffers,
                                                call);
    for (step = 0; status == sz_success_k && step != arguments->rounds; ++step) {
        arguments->step = step;
        status = sz_regex_launch_strided_metal_("sz_regex_compose_double_metal_kernel_", arena->chunks, arguments,
                                                buffers, call);
    }
    return status;
}

/** Launches the folded retries over the segment @p arguments points at, settling every candidate
 *  whose first rune found no match, the SIMD groups that walk on the ones outliving their thread,
 *  and their settling, as @c sz_regex_retries_cuda_ does. */
STRINGZILLA_INLINE sz_status_t sz_regex_retries_metal_(sz_regex_engine_t const *engine,
                                                       sz_regex_arguments_metal_t *arguments,
                                                       sz_regex_arena_metal_t const *arena,
                                                       sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_status_t status;
    sz_unused_(engine);
    arguments->retries_capacity = (arena->links_list - arena->links_next) / sz_regex_retry_bytes_metal_k;
    status = sz_regex_launch_strided_metal_("sz_regex_retry_folded_metal_kernel_", arena->segment_slots, arguments,
                                            buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_strided_metal_("sz_regex_retry_resume_metal_kernel_", arena->chunks, arguments,
                                                buffers, call);
    if (status != sz_success_k) return status;
    return sz_regex_launch_strided_metal_("sz_regex_retry_settle_metal_kernel_", arena->chunks, arguments, buffers,
                                          call);
}

/**
 *  @brief Launches the captures of the corpus, as @c sz_regex_captures_cuda_ does: every long kept
 *      match's groups, walked in chunks from each NFA state a chunk may enter in, then composed in
 *      order and parked in the checkpoints.
 *
 *  Each chunk and entry takes a PikeVM and a record of the walk region, and each long match a
 *  parked state of the segment's checkpoints, so the chunk count follows from the smaller of the
 *  two. Chunks span twice the window over the chunk count, the window holding the corpus from the
 *  segment's start on, as the kernels find it. The plan of captures writes the groups of the scan,
 *  the chunks and the merge at the checkpoints' head, and leaves them empty where no match is long
 *  enough to walk in captures.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_captures_metal_(sz_regex_engine_t const *engine,
                                                        sz_regex_arguments_metal_t *arguments,
                                                        sz_regex_arena_metal_t const *arena,
                                                        sz_metal_bound_t const *buffers, sz_metal_call_t *call) {
    sz_size_t const pike_slots = arena->pike_slots;
    sz_size_t const entries = arguments->captures_entries;
    sz_size_t const record_bytes = (4 + pike_slots + entries * (1 + pike_slots)) * sizeof(sz_u64_t);
    sz_size_t const parked_bytes = (6 + pike_slots + 2 * entries * (1 + pike_slots)) * sizeof(sz_u64_t);
    sz_size_t const chunks = sz_min_of_two(
        (arena->segment_blocks - arena->walks) / (entries * (arena->pike_bytes + record_bytes)),
        (arena->checkpoints_bytes - (sz_regex_captures_dispatches_metal_k + 2) * sizeof(sz_u64_t)) / parked_bytes);
    sz_u64_t const dispatches = arguments->checkpoints;
    sz_status_t status;
    arguments->captures_chunks = chunks > 1 ? chunks : 0;
    arguments->captures_window = 0, arguments->walk_bytes = arena->pike_bytes;
    // The chunks, the merge and the parked states start closed.
    status = sz_regex_clear_metal_(arguments, dispatches, (sz_regex_captures_dispatches_metal_k + 2) * sizeof(sz_u64_t),
                                   buffers, call);
    arguments->target = arguments->exits, arguments->scan_count = arena->candidates;
    arguments->scan_tiles = sz_min_of_two(
        sz_size_divide_round_up(arena->candidates, sz_regex_threads_per_group_metal_k),
        (sz_size_t)sz_regex_scan_tiles_metal_k);
    if (status == sz_success_k)
        status = sz_regex_launch_strided_metal_("sz_regex_captures_plan_metal_kernel_", arena->chunks, arguments,
                                                buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_indirect_metal_("sz_regex_scan_reduce_metal_kernel_", dispatches, arguments, buffers,
                                                 call);
    if (status == sz_success_k)
        status = sz_regex_launch_indirect_metal_("sz_regex_scan_carry_metal_kernel_", dispatches + 3 * sizeof(sz_u32_t),
                                                 arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_indirect_metal_("sz_regex_scan_apply_metal_kernel_", dispatches + 6 * sizeof(sz_u32_t),
                                                 arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_indirect_metal_("sz_regex_captures_chunks_metal_kernel_",
                                                 dispatches + 9 * sizeof(sz_u32_t), arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_launch_indirect_metal_("sz_regex_captures_merge_metal_kernel_",
                                                 dispatches + 12 * sizeof(sz_u32_t), arguments, buffers, call);
    sz_unused_(engine);
    return status;
}

/**
 *  @brief Launches the PikeVM end walks of the corpus for an engine without forward rows, walking
 *      on as leaders the ones that outlive a chunk's width, as the CUDA tier's slides do.
 *
 *  Each pass walks the candidates not yet settled, the first pass all of them. A walk past a
 *  chunk's width parks at the next edge of the window's chunk grid, and the parked ones sharing an
 *  edge and an ordered list of threads share one leader. The window's chunks then walk from each
 *  state the leaders reach and the leaders compose over them, the window sliding a span of two
 *  segments at a time while a leader walks on past it, as far as the workspace reaches, and each
 *  parked candidate settles; one left out waits for the next pass. Every pass takes at least as
 *  many records as fit both the records and the leaders a step of a rune further, so the passes a
 *  corpus can need are bounded, and a pass the last left nothing waiting for retires on the device.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_ends_pike_slides_metal_(sz_regex_engine_t const *engine,
                                                                sz_regex_arguments_metal_t *arguments,
                                                                sz_regex_arena_metal_t const *arena,
                                                                sz_size_t pike_walks, sz_metal_bound_t const *buffers,
                                                                sz_metal_call_t *call) {
    sz_size_t const span = 2 * arena->segment_slots;
    sz_size_t const windows = sz_size_divide_round_up(arena->segments - arguments->segment, 2);
    sz_size_t const entries = arguments->captures_entries, region = arena->links_list - arena->links_next;
    sz_size_t const reach_bytes = (2 + (engine->nfa_states_count + 63) / 64) * sizeof(sz_u64_t);
    sz_size_t const records = (region / 2 - reach_bytes) / ((7 + entries) * sizeof(sz_u64_t));
    sz_size_t const leaders = (region / 2 - sizeof(sz_u64_t)) /
                              ((6 + 2 * entries) * sizeof(sz_u64_t) + sizeof(sz_u32_t));
    sz_size_t const fitting = (arena->segment_blocks - arena->walks) /
                              (entries * (arena->pike_bytes + (4 + entries) * sizeof(sz_u64_t)));
    // A power of two of chunks divides the window, a power of two of slots, so its edges end it.
    sz_size_t const chunks = fitting ? (sz_size_t)1 << sz_size_log2i_nonzero(sz_min_of_two(fitting, span)) : 1;
    // A folded unit's walks step up to three runes, each a pass at most once its record settles.
    sz_size_t const runes = engine->case_sensitivity != sz_cased_k ? 3 : 1;
    sz_size_t const passes = runes *
                                 sz_size_divide_round_up(arena->candidates,
                                                         sz_max_of_two(sz_min_of_two(records, leaders), (sz_size_t)1)) +
                             1;
    sz_u64_t const owners = arguments->links_next + reach_bytes + records * (7 + entries) * sizeof(sz_u64_t);
    sz_u64_t const waiting = arguments->plan + sz_regex_plan_waiting_metal_k * sizeof(sz_u64_t);
    sz_u64_t const counters = arguments->counters + sz_regex_captures_paused_counter_metal_k * sizeof(sz_u32_t);
    sz_u64_t const dispatches = arguments->plan + sz_regex_plan_dispatches_metal_k * sizeof(sz_u64_t);
    sz_size_t const dispatch_bytes = 3 * sizeof(sz_u32_t);
    sz_size_t pass, window;
    sz_status_t status = sz_success_k;
    arguments->captures_chunks = chunks;
    arguments->ends_pike_records = records, arguments->ends_pike_leaders = leaders, arguments->ends_pike_span = span;
    for (pass = 0; status == sz_success_k && pass != passes; ++pass) {
        arguments->ends_pike_pass = pass, arguments->captures_window = 0;
        arguments->walks_count = pike_walks, arguments->walk_bytes = arena->pike_bytes;
        status = sz_regex_launch_one_metal_("sz_regex_gate_metal_kernel_", arguments, buffers, call);
        if (pass) arguments->gate = waiting;
        arguments->target = owners, arguments->clear_words = sz_size_divide_round_up(leaders, 2);
        if (status == sz_success_k)
            status = sz_regex_launch_indirect_metal_("sz_regex_clear_metal_kernel_",
                                                     dispatches + sz_regex_pass_owners_metal_k * dispatch_bytes,
                                                     arguments, buffers, call);
        arguments->target = counters, arguments->clear_words = 1;
        if (status == sz_success_k)
            status = sz_regex_launch_indirect_metal_("sz_regex_clear_metal_kernel_",
                                                     dispatches + sz_regex_pass_counters_metal_k * dispatch_bytes,
                                                     arguments, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_launch_indirect_metal_("sz_regex_ends_pike_metal_kernel_",
                                                     dispatches + sz_regex_pass_ends_metal_k * dispatch_bytes,
                                                     arguments, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_launch_indirect_metal_("sz_regex_ends_pike_intern_metal_kernel_",
                                                     dispatches + sz_regex_pass_intern_metal_k * dispatch_bytes,
                                                     arguments, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_launch_one_metal_("sz_regex_ends_pike_reach_metal_kernel_", arguments, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_launch_indirect_metal_("sz_regex_ends_pike_chunks_metal_kernel_",
                                                     dispatches + sz_regex_pass_chunks_metal_k * dispatch_bytes,
                                                     arguments, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_launch_indirect_metal_("sz_regex_ends_pike_compose_metal_kernel_",
                                                     dispatches + sz_regex_pass_compose_metal_k * dispatch_bytes,
                                                     arguments, buffers, call);
        for (window = 1; status == sz_success_k && window != windows; ++window) {
            arguments->captures_window = window;
            status = sz_regex_launch_one_metal_("sz_regex_gate_metal_kernel_", arguments, buffers, call);
            if (status == sz_success_k)
                status = sz_regex_launch_indirect_metal_("sz_regex_ends_pike_chunks_metal_kernel_",
                                                         dispatches + sz_regex_pass_chunks_metal_k * dispatch_bytes,
                                                         arguments, buffers, call);
            if (status == sz_success_k)
                status = sz_regex_launch_indirect_metal_("sz_regex_ends_pike_compose_metal_kernel_",
                                                         dispatches + sz_regex_pass_compose_metal_k * dispatch_bytes,
                                                         arguments, buffers, call);
        }
        arguments->captures_window = 0;
        arguments->target = counters, arguments->clear_words = 1;
        if (status == sz_success_k)
            status = sz_regex_launch_indirect_metal_("sz_regex_clear_metal_kernel_",
                                                     dispatches + sz_regex_pass_counters_metal_k * dispatch_bytes,
                                                     arguments, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_launch_indirect_metal_("sz_regex_ends_pike_settle_metal_kernel_",
                                                     dispatches + sz_regex_pass_settle_metal_k * dispatch_bytes,
                                                     arguments, buffers, call);
    }
    arguments->gate = 0;
    if (status == sz_success_k)
        status = sz_regex_clear_metal_(arguments, counters, 2 * sizeof(sz_u32_t), buffers, call);
    arguments->walks_count = pike_walks, arguments->walk_bytes = arena->pike_bytes;
    return status;
}

/** Points @p arguments at segment @p segment of the workspace @p arena lays out: its slots, the
 *  extent the plan kernel settles them to, and its own block of arrays. */
STRINGZILLA_INLINE void sz_regex_segment_metal_(sz_regex_arguments_metal_t *arguments,
                                                sz_regex_arena_metal_t const *arena, sz_size_t segment) {
    sz_u64_t const own = (sz_u64_t)arena->block + arena->segment_blocks + segment * arena->segment_bytes;
    arguments->segment = segment, arguments->segment_begin = segment * arena->segment_slots;
    arguments->rounds = sz_regex_rounds_count_metal_(arena->chunks);
    arguments->entries = own + arena->entries;
    arguments->chunk_offsets = own + arena->chunk_offsets;
    arguments->chunk_kept = own + arena->chunk_kept;
    arguments->chunk_sums = own + arena->chunk_sums;
    arguments->chunk_covers = own + arena->chunk_covers;
    arguments->chunk_haystacks = own + arena->chunk_haystacks;
    arguments->frontiers = own + arena->frontiers;
    arguments->compositions = own + arena->compositions;
    arguments->compositions_next = own + arena->compositions_next;
    arguments->starts = own + arena->starts;
    arguments->checkpoints = own + arena->checkpoints;
}

/** Sweeps level @p level's lookbehind passes over the segments left to right when @p behind, else
 *  its lookahead passes right to left, each over the lower levels' table, handing their sets on. */
STRINGZILLA_INLINE sz_status_t sz_regex_handoffs_metal_(sz_regex_engine_t const *engine,
                                                        sz_regex_arguments_metal_t *arguments,
                                                        sz_regex_arena_metal_t const *arena, sz_u32_t level,
                                                        sz_bool_t behind, sz_metal_bound_t const *buffers,
                                                        sz_metal_call_t *call) {
    sz_u32_t negated;
    sz_size_t step;
    sz_status_t status = sz_success_k;
    if (!(sz_regex_members_metal_(engine, level, behind, &negated) & ~sz_regex_singles_metal_(engine))) return status;
    for (step = 0; status == sz_success_k && step != arena->segments; ++step) {
        sz_regex_segment_metal_(arguments, arena, behind ? step : arena->segments - 1 - step);
        status = sz_regex_looks_metal_(engine, arguments, arena, level - 1, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_passes_metal_(engine, arguments, arena, level, behind, sz_false_k, buffers, call);
    }
    return status;
}

/**
 *  @brief Launches the whole call into @p call over the segments @p workspace holds: the device
 *      writes each segment's extent, and the segments past the corpus retire there.
 *
 *  The lookaround passes hand sets across segments over lower levels' tables, so they sweep first,
 *  lookbehinds left to right and lookaheads right to left, then fill the table over the whole
 *  corpus, which is the window every walk reads. A start-finding walk primes each chunk from the
 *  one right of it, so the segments past the first prime right to left once, leaving each
 *  segment's edge for the one before it. Then each segment marks, walks, chains and stores what
 *  @p arguments asks, left to right, its carry handing the next where its straddling haystack
 *  resumes. End walks without links take one candidate per thread, listed first.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_rounds_metal_(sz_regex_engine_t const *engine,
                                                      sz_regex_arguments_metal_t *arguments, void *workspace,
                                                      sz_size_t workspace_bytes, sz_metal_bound_t const *buffers,
                                                      sz_metal_call_t *call) {
    sz_u64_t const block = (sz_u64_t)workspace;
    sz_regex_arena_metal_t arena = sz_regex_arena_fit_metal_(engine, workspace_bytes, call);
    sz_size_t const segments = arena.segments;
    sz_bool_t const folded = (sz_bool_t)(engine->case_sensitivity != sz_cased_k);
    sz_u32_t const levels = sz_regex_levels_metal_(engine);
    sz_size_t const walks_bytes = arena.segment_blocks - arena.walks;
    sz_size_t const pike_walks = sz_min_of_two(walks_bytes / arena.pike_bytes, arena.chunks);
    sz_size_t const positions_walks = arena.positions_bytes
                                          ? sz_min_of_two(walks_bytes / arena.positions_bytes, arena.chunks)
                                          : arena.chunks;
    sz_bool_t const replacing = (sz_bool_t)(arguments->verb == sz_regex_replacing_metal_k);
    sz_bool_t const extracting = (sz_bool_t)(arguments->verb == sz_regex_extracting_metal_k);
    sz_size_t segment, step;
    sz_u32_t level;
    sz_status_t status;
    arena.block = (sz_ptr_t)workspace;

    arguments->scratch_host = block;
    arguments->plan = block + arena.plan, arguments->gate = 0;
    arguments->edges = block + arena.edges, arguments->extents = block + arena.extents;
    arguments->carry = block + arena.carry;
    arguments->counters = block + arena.counters, arguments->flags = block + arena.flags;
    arguments->tile_sums = block + arena.tile_sums;
    arguments->handoffs = block + arena.handoffs;
    arguments->undecided = block + arena.undecided;
    arguments->affines = block + arena.affines, arguments->affines_next = block + arena.affines_next;
    arguments->looks = block + arena.looks, arguments->looks_mask = arena.looks_mask;
    arguments->looks_begin = 0, arguments->looks_end = arena.looks_mask + 1, arguments->set_words = arena.set_words;
    arguments->slots = block + arena.slots, arguments->links_list = block + arena.links_list;
    arguments->nexts = block + arena.nexts, arguments->exits = block + arena.exits;
    arguments->exits_next = block + arena.exits_next, arguments->keep = block + arena.keep;
    arguments->results = block + arena.results;
    arguments->links = block + arena.links, arguments->links_next = block + arena.links_next;
    arguments->walks = block + arena.walks, arguments->pike_slots = arena.pike_slots;
    // The host fills every size from the capacity, which each kernel settles from the plan.
    arguments->segment_slots = arena.segment_slots, arguments->segments = segments;
    arguments->candidates = arena.candidates;
    arguments->chunk_width = sz_regex_chunk_slots_metal_k;
    arguments->chunk_shift = sz_size_log2i_nonzero(sz_regex_chunk_slots_metal_k);
    // One figure for every grid the device sizes, as CUDA has one covering for each grid it sizes.
    void *const pike = sz_metal_pipeline_(call->record, sz_regex_source_metal_,
                                          "sz_regex_ends_pike_chunks_metal_kernel_");
    arguments->resident_groups = sz_resident_groups_metal_(call, pike, sz_regex_threads_per_group_metal_k);
    arguments->step = 0, arguments->storing = 0;
    sz_regex_segment_metal_(arguments, &arena, 0);

    // The extents come first; the plan and the carry start clear.
    status = sz_regex_clear_metal_(arguments, arguments->plan, sz_regex_plan_words_metal_k * sizeof(sz_u64_t), buffers,
                                   call);
    if (status == sz_success_k)
        status = sz_regex_launch_strided_metal_("sz_regex_plan_metal_kernel_", segments, arguments, buffers, call);
    if (status == sz_success_k)
        status = sz_regex_clear_metal_(arguments, arguments->carry, sz_regex_carry_bytes_metal_k, buffers, call);

    // Each level's passes hand sets across segments over lower levels' tables, so they sweep first.
    for (level = 1; status == sz_success_k && segments > 1 && level <= levels; ++level) {
        status = sz_regex_handoffs_metal_(engine, arguments, &arena, level, sz_true_k, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_handoffs_metal_(engine, arguments, &arena, level, sz_false_k, buffers, call);
    }
    for (segment = 0; status == sz_success_k && levels && segment != segments; ++segment) {
        sz_regex_segment_metal_(arguments, &arena, segment);
        status = sz_regex_looks_metal_(engine, arguments, &arena, levels, buffers, call);
    }
    // Priming reads each segment's right neighbour, so the segments past the first prime right to
    // left; literal prefixes mark candidates without priming.
    for (segment = segments; status == sz_success_k && !engine->prefixes && segment-- > 1;) {
        sz_regex_segment_metal_(arguments, &arena, segment);
        status = sz_regex_prime_segment_metal_(engine, arguments, &arena, buffers, call);
    }

    for (segment = 0; status == sz_success_k && segment != segments; ++segment) {
        sz_regex_segment_metal_(arguments, &arena, segment);
        // A DFA's entries stay in each segment's own block, while positions hand their sets through
        // arrays every segment reuses, so they prime again.
        if (!engine->prefixes && (segment == 0 || !engine->reverse_rows))
            status = sz_regex_prime_segment_metal_(engine, arguments, &arena, buffers, call);

        // The links' counters and doubling flags, the two things a segment reads before writing.
        if (status == sz_success_k)
            status = sz_regex_clear_metal_(arguments, arguments->counters, arena.tile_sums - arena.counters, buffers,
                                           call);
        if (status == sz_success_k && !engine->reverse_rows) {
            arguments->walks_count = positions_walks, arguments->walk_bytes = arena.positions_bytes;
            status = sz_regex_launch_metal_(
                folded ? "sz_regex_mark_positions_folded_metal_kernel_" : "sz_regex_mark_positions_metal_kernel_",
                sz_regex_walks_grid_metal_(positions_walks), arguments, buffers, call);
        }
        else if (status == sz_success_k && engine->prefixes)
            status = sz_regex_launch_strided_metal_("sz_regex_mark_prefixes_metal_kernel_", arena.chunks, arguments,
                                                    buffers, call);
        else if (status == sz_success_k)
            status = sz_regex_launch_strided_metal_(
                folded ? "sz_regex_mark_folded_metal_kernel_" : "sz_regex_mark_metal_kernel_", arena.chunks, arguments,
                buffers, call);
        if (status == sz_success_k)
            status = sz_regex_scan_metal_(arguments, arguments->chunk_offsets, arena.chunks + 1, buffers, call);
        // Candidates past the budget overflow, retiring this segment and every later one.
        if (status == sz_success_k)
            status = sz_regex_launch_one_metal_("sz_regex_budget_metal_kernel_", arguments, buffers, call);
        if (status == sz_success_k && !engine->forward_rows) {
            arguments->walks_count = pike_walks, arguments->walk_bytes = arena.pike_bytes;
            status = sz_regex_launch_strided_metal_("sz_regex_list_metal_kernel_", arena.chunks, arguments, buffers,
                                                    call);
            if (status == sz_success_k)
                status = sz_regex_ends_pike_slides_metal_(engine, arguments, &arena, pike_walks, buffers, call);
        }
        else if (status == sz_success_k) {
            status = sz_regex_launch_strided_metal_("sz_regex_ends_metal_kernel_", arena.chunks, arguments, buffers,
                                                    call);
            if (status == sz_success_k)
                status = sz_regex_launch_strided_metal_("sz_regex_links_metal_kernel_", arena.chunks, arguments,
                                                        buffers, call);
            if (status == sz_success_k)
                status = sz_regex_launch_strided_metal_("sz_regex_continue_metal_kernel_", arena.chunks, arguments,
                                                        buffers, call);
        }
        for (step = 0; status == sz_success_k && engine->forward_rows && step != arguments->rounds; ++step) {
            arguments->step = step;
            status = sz_regex_launch_strided_metal_("sz_regex_links_double_metal_kernel_", arena.chunks, arguments,
                                                    buffers, call);
        }
        if (status == sz_success_k && engine->forward_rows && folded)
            status = sz_regex_retries_metal_(engine, arguments, &arena, buffers, call);
        if (status == sz_success_k)
            status = sz_regex_launch_strided_metal_("sz_regex_chain_metal_kernel_", arena.chunks, arguments, buffers,
                                                    call);
        for (step = 0; status == sz_success_k && step != arguments->rounds; ++step) {
            arguments->step = step;
            status = sz_regex_launch_strided_metal_("sz_regex_double_metal_kernel_", arena.candidates, arguments,
                                                    buffers, call);
        }
        arguments->storing = 0;
        if (status == sz_success_k)
            status = sz_regex_launch_strided_metal_("sz_regex_sweep_metal_kernel_", arena.chunks, arguments, buffers,
                                                    call);
        if (status == sz_success_k)
            status = sz_regex_scan_metal_(arguments, arguments->chunk_kept, arena.chunks + 1, buffers, call);
        if (status == sz_success_k && (replacing || extracting))
            status = sz_regex_captures_metal_(engine, arguments, &arena, buffers, call);

        // A rewrite or an extraction runs on the walks between the counting sweep and the storing
        // one, which moves the carry's last match on.
        arguments->walks_count = pike_walks, arguments->walk_bytes = arena.pike_bytes;
        if (status == sz_success_k && replacing) {
            sz_metal_size_t const walks_grid = sz_regex_walks_grid_metal_(pike_walks);
            status = sz_regex_launch_metal_("sz_regex_expand_metal_kernel_", walks_grid, arguments, buffers, call);
            if (status == sz_success_k)
                status = sz_regex_clear_metal_(arguments, arguments->chunk_covers,
                                               (arena.chunks + 1) * sizeof(sz_u64_t), buffers, call);
            if (status == sz_success_k)
                status = sz_regex_launch_strided_metal_("sz_regex_drift_metal_kernel_", arena.chunks, arguments,
                                                        buffers, call);
            if (status == sz_success_k)
                status = sz_regex_scan_metal_(arguments, arguments->chunk_sums, arena.chunks + 1, buffers, call);
            if (status == sz_success_k)
                status = sz_regex_launch_metal_("sz_regex_rewrite_metal_kernel_", walks_grid, arguments, buffers, call);
        }
        if (status == sz_success_k && extracting) {
            sz_metal_size_t const walks_grid = sz_regex_walks_grid_metal_(pike_walks);
            status = sz_regex_scan_metal_(arguments, arguments->chunk_sums, arena.chunks + 1, buffers, call);
            if (status == sz_success_k)
                status = sz_regex_launch_metal_("sz_regex_firsts_metal_kernel_", walks_grid, arguments, buffers, call);
            if (status == sz_success_k)
                status = sz_regex_scan_metal_(arguments, arguments->chunk_covers, arena.chunks + 1, buffers, call);
            if (status == sz_success_k)
                status = sz_regex_launch_metal_("sz_regex_rows_metal_kernel_", walks_grid, arguments, buffers, call);
        }
        arguments->storing = 1;
        if (status == sz_success_k)
            status = sz_regex_launch_strided_metal_("sz_regex_sweep_metal_kernel_", arena.chunks, arguments, buffers,
                                                    call);
        if (status == sz_success_k)
            status = sz_regex_launch_one_metal_("sz_regex_carry_metal_kernel_", arguments, buffers, call);
    }
    return status;
}

/** Whether the engine and the haystacks the device verbs read are ones a kernel can address, each
 *  then bound into @p buffers. */
STRINGZILLA_INLINE sz_bool_t sz_regex_resident_metal_(sz_regex_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_metal_bound_t *buffers,
                                                      sz_metal_call_t *call) {
    return (sz_bool_t)(sz_metal_resolve_call_(call, engine->memory, engine->memory_bytes,
                                              buffers + sz_regex_memory_buffer_metal_k) &&
                       sz_metal_tape_call_(call, haystacks, buffers + sz_regex_haystacks_buffer_metal_k,
                                           buffers + sz_regex_haystacks_offsets_buffer_metal_k) == sz_success_k);
}

/** Bytes of the workspace every verb of @p engine takes for @p haystacks_count haystacks spanning
 *  @p haystacks_bytes bytes together: fastest with a slot per byte and per haystack, smallest with
 *  a slot per haystack, past which the slots the bytes need count in the overflow word. */
STRINGZILLA_INLINE sz_status_t sz_regex_workspace_metal_(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                         sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                         sz_stream_t stream) {
    sz_size_t const slots_count = haystacks_bytes + haystacks_count;
    sz_metal_call_t call = {STRINGZILLA_NULL, STRINGZILLA_NULL, STRINGZILLA_NULL};
    sz_metal_bound_t bound;
    if (!engine->memory) return sz_missing_kernel_k;
    call.record = sz_stream_record_metal_(stream);
    if (!call.record) return sz_missing_gpu_k;
    if (!sz_metal_resolve_(call.record, engine->memory, engine->memory_bytes, &bound))
        return sz_device_memory_mismatch_k;
    if (slots_count < haystacks_bytes) return sz_unexpected_dimensions_k;
    sz_workspace_fill_device_(workspace, sz_regex_arena_sized_metal_(engine, slots_count, &call).total,
                              sz_regex_arena_sized_metal_(engine, haystacks_count, &call).total, 0);
    return sz_success_k;
}

/** Refuses, before any launch, a null @p overflow, or a @p workspace null, misaligned or too short
 *  for a slot per haystack, and either of them where the device cannot reach it, else binds both
 *  into their @p buffers. */
STRINGZILLA_INLINE sz_status_t sz_regex_workspace_check_metal_(sz_regex_engine_t const *engine,
                                                               sz_strings_view_t const *haystacks, sz_size_t *overflow,
                                                               void *workspace, sz_size_t workspace_bytes,
                                                               sz_metal_bound_t *buffers, sz_metal_call_t *call) {
    if (!engine->memory) return sz_missing_kernel_k;
    sz_regex_arena_metal_t arena;
    if (!overflow || !workspace) return sz_unexpected_dimensions_k;
    arena = sz_regex_arena_fit_metal_(engine, workspace_bytes, call);
    if (arena.chunks * arena.segments * sz_regex_chunk_slots_metal_k < haystacks->count)
        return sz_unexpected_dimensions_k;
    if (!sz_metal_resolve_call_(call, overflow, sizeof(sz_size_t), buffers + sz_regex_overflow_buffer_metal_k) ||
        !sz_metal_resolve_call_(call, workspace, workspace_bytes, buffers + sz_regex_scratch_buffer_metal_k))
        return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_success_k;
}
#endif // STRINGZILLA_FAMILY_REGEX

/** Points every buffer a call leaves unbound at the workspace, which the kernels naming it never
 *  touch. */
STRINGZILLA_INLINE void sz_regex_bind_unused_metal_(sz_metal_bound_t *buffers) {
    sz_size_t index;
    for (index = 0; index != sz_regex_buffers_metal_k; ++index)
        if (!buffers[index].buffer) buffers[index] = buffers[sz_regex_scratch_buffer_metal_k];
}

/** Clears a round's outputs, which each verb then sets for itself, and fills what every launch of a
 *  call reads of @p engine, @p haystacks and the @p verb it serves. */
STRINGZILLA_INLINE void sz_regex_round_init_metal_(sz_regex_arguments_metal_t *arguments,
                                                   sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_regex_verb_metal_t verb) {
    sz_size_t const images_words =
        sz_regex_images_bytes_(sz_regex_stride_metal_(engine), 1 + sz_regex_priming_states_metal_k) / sizeof(sz_u32_t);
    sz_u32_t const *const images = sz_regex_images_metal_(engine);
    sz_size_t kind;
    memset(arguments, 0, sizeof(*arguments));
    arguments->pattern_index = STRINGZILLA_SIZE_MAX, arguments->verb = (sz_u64_t)verb;
    arguments->haystacks_count = haystacks->count, arguments->haystacks_layout = (sz_u64_t)haystacks->layout;
    arguments->engine_host = (sz_u64_t)engine->memory;
    arguments->byte_to_class = (sz_u64_t)engine->byte_to_class;
    arguments->reverse_rows = (sz_u64_t)engine->reverse_rows, arguments->forward_rows = (sz_u64_t)engine->forward_rows;
    arguments->forward_patterns = (sz_u64_t)engine->forward_patterns;
    arguments->nfa_states = (sz_u64_t)engine->nfa_states, arguments->nfa_links = (sz_u64_t)engine->nfa_links;
    arguments->patterns_starts = (sz_u64_t)engine->patterns_starts;
    arguments->patterns_groups = (sz_u64_t)engine->patterns_groups;
    arguments->names = (sz_u64_t)engine->groups_names.data.u32_tape.data;
    arguments->names_offsets = (sz_u64_t)engine->groups_names.data.u32_tape.offsets;
    arguments->lookarounds = (sz_u64_t)engine->lookarounds;
    arguments->prefixes = (sz_u64_t)engine->prefixes, arguments->looks_bytes = (sz_u64_t)engine->looks_bytes;
    arguments->body = sz_regex_none_k;
    arguments->positions_reach = (sz_u64_t)engine->positions_reach;
    arguments->positions_shifts = (sz_u64_t)engine->positions_shifts;
    arguments->positions_groups = (sz_u64_t)engine->positions_groups;
    arguments->positions_all = (sz_u64_t)engine->positions_all;
    arguments->positions_initial = (sz_u64_t)engine->positions_initial;
    arguments->positions_ascii = (sz_u64_t)engine->positions_ascii;
    arguments->positions_ranges = (sz_u64_t)engine->positions_ranges;
    arguments->reverse_images = (sz_u64_t)images, arguments->forward_images = (sz_u64_t)(images + images_words);
    arguments->bodies_begin = engine->bodies_begin;
    arguments->captures_entries = verb == sz_regex_replacing_metal_k || verb == sz_regex_extracting_metal_k ||
                                          !engine->forward_rows
                                      ? engine->captures_entries
                                      : 0;
    arguments->bodies_count = engine->nfa_states_count - arguments->bodies_begin;
    for (kind = 0; kind != 4; ++kind)
        arguments->forward_starts[kind] = engine->forward_starts[kind],
        arguments->reverse_starts[kind] = engine->reverse_starts[kind];
    arguments->forward_accepts_begin = engine->forward_accepts_begin;
    arguments->reverse_accepts_begin = engine->reverse_accepts_begin;
    arguments->classes_count = engine->classes_count, arguments->case_sensitivity = engine->case_sensitivity;
    arguments->stride = (sz_u32_t)sz_regex_stride_metal_(engine);
    arguments->forward_cells = engine->forward_states_count * arguments->stride;
    arguments->reverse_cells = engine->reverse_states_count * arguments->stride;
    arguments->staged_cells = (sz_u32_t)sz_min_of_two(sz_max_of_two(arguments->forward_cells, arguments->reverse_cells),
                                                      (sz_u32_t)sz_regex_staged_cells_metal_k);
    arguments->nfa_states_count = engine->nfa_states_count, arguments->nfa_links_count = engine->nfa_links_count;
    arguments->nfa_start = engine->nfa_start, arguments->positions_words = engine->positions_words;
    arguments->positions_shifts_count = engine->positions_shifts_count;
    arguments->positions_groups_count = engine->positions_groups_count;
    arguments->positions_ranges_count = engine->positions_ranges_count;
    arguments->patterns_count = engine->patterns_count, arguments->lookarounds_count = engine->lookarounds_count;
}

#if STRINGZILLA_FAMILY_REGEX

/** Writes the overflow word of a call without haystacks, zero, with the plan kernel, binding the
 *  workspace where nothing else is bound. */
STRINGZILLA_INLINE sz_status_t sz_regex_empty_metal_(sz_regex_arguments_metal_t const *arguments,
                                                     sz_metal_bound_t *buffers, sz_metal_call_t *call) {
    sz_regex_bind_unused_metal_(buffers);
    return sz_regex_launch_one_metal_("sz_regex_plan_metal_kernel_", arguments, buffers, call);
}

STRINGZILLA_API sz_status_t sz_regex_engine_init_metal(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                       sz_case_sensitivity_t case_sensitivity,
                                                       sz_size_t *malformed_index, sz_size_t matches_budget,
                                                       sz_allocator_t *allocator, sz_stream_t stream) {
    sz_stream_metal_t_ *const record = sz_stream_record_metal_(stream);
    sz_regex_engine_t built;
    sz_allocator_t unified;
    sz_metal_bound_t bound;
    sz_size_t index;
    if (!record) return sz_missing_gpu_k;
    sz_status_t status = sz_stream_synchronize_metal_(stream);
    if (status != sz_success_k) return status;
    if (allocator) unified = *allocator;
    else sz_allocator_init_unified_metal_(&unified);
    memset(&built, 0, sizeof(built));
    status = sz_regex_engine_compile_(&built, patterns, case_sensitivity, malformed_index, sz_cap_metal_k, &unified,
                                      sz_regex_reverse_budget_k, sz_regex_forward_budget_k,
                                      1 + sz_regex_priming_states_metal_k,
                                      matches_budget ? matches_budget : sz_regex_gpu_matches_budget_default_k, stream);
    if (status != sz_success_k) return status;
    // The host builder writes the block in place, so one outside the registry cannot serve.
    if (!sz_metal_resolve_(record, built.memory, built.memory_bytes, &bound)) {
        sz_regex_engine_free_(&built, stream);
        return sz_device_memory_mismatch_k;
    }
    sz_regex_images_write_metal_(&built);
    // Building every pipeline here keeps the compiles out of the calls.
    for (index = 0;
         status == sz_success_k && index != sizeof(sz_regex_kernels_metal_) / sizeof(sz_regex_kernels_metal_[0]);
         ++index)
        if (!sz_metal_pipeline_(record, sz_regex_source_metal_, sz_regex_kernels_metal_[index]))
            status = sz_device_code_mismatch_k;
    if (status == sz_success_k) *engine = built;
    else sz_regex_engine_free_(&built, stream);
    return status;
}

STRINGZILLA_API sz_status_t sz_regex_workspace_metal(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                     sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                     sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    return sz_regex_workspace_metal_(engine, haystacks_count, haystacks_bytes, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_regex_contains_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_regex_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_size_t const bytes = sz_size_divide_round_up(haystacks->count, 8);
    sz_regex_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_status_t status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_regex_workspace_check_metal_(engine, haystacks, overflow, workspace, workspace_bytes, buffers,
                                                 &call);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    sz_regex_round_init_metal_(&arguments, engine, haystacks, sz_regex_containing_metal_k);
    if (!haystacks->count) return sz_metal_commit_(&call, sz_regex_empty_metal_(&arguments, buffers, &call));
    // The bitmap takes the counts' slot, the per-haystack output this verb writes in their place.
    if (haystacks->layout == sz_strings_accessor_k || !sz_regex_resident_metal_(engine, haystacks, buffers, &call) ||
        !sz_metal_resolve_call_(&call, contained, bytes, buffers + sz_regex_counts_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    sz_regex_bind_unused_metal_(buffers);
    arguments.contained_skew = (sz_u64_t)((sz_size_t)contained % 4);
    // A byte-exact engine without lookarounds answers from the start-finding walk alone, each
    // haystack's walk stopping at its first match; any other runs the rounds, as the counts do.
    if (engine->case_sensitivity == sz_cased_k && !engine->lookarounds_count && engine->reverse_rows)
        status = sz_regex_launch_strided_metal_("sz_regex_contains_metal_kernel_",
                                                sz_size_divide_round_up(haystacks->count, 32) * 32, &arguments, buffers,
                                                &call);
    else {
        // The storing sweep only sets bits, so the bitmap starts clear, its tail bits included.
        status = sz_regex_launch_strided_metal_("sz_regex_contained_clear_metal_kernel_", bytes, &arguments, buffers,
                                                &call);
        if (status == sz_success_k)
            status = sz_regex_rounds_metal_(engine, &arguments, workspace, workspace_bytes, buffers, &call);
    }
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_regex_counts_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_regex_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_regex_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_size_t counts_stride_entries;
    sz_status_t status = sz_stride_entries_(counts_stride, sizeof(sz_size_t), 1, &counts_stride_entries);
    if (status != sz_success_k) return status;
    status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_regex_workspace_check_metal_(engine, haystacks, overflow, workspace, workspace_bytes, buffers,
                                                 &call);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    sz_regex_round_init_metal_(&arguments, engine, haystacks, sz_regex_counting_metal_k);
    if (!haystacks->count) return sz_metal_commit_(&call, sz_regex_empty_metal_(&arguments, buffers, &call));
    sz_size_t const counts_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, counts_stride_entries), 1);
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t))
        return sz_metal_commit_(&call, sz_unexpected_dimensions_k);
    if (haystacks->layout == sz_strings_accessor_k || !sz_regex_resident_metal_(engine, haystacks, buffers, &call) ||
        !sz_metal_resolve_call_(&call, counts, counts_entries * sizeof(sz_size_t),
                                buffers + sz_regex_counts_buffer_metal_k))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    sz_regex_bind_unused_metal_(buffers);
    arguments.counts_stride = counts_stride_entries;
    status = sz_regex_rounds_metal_(engine, &arguments, workspace, workspace_bytes, buffers, &call);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    // The sweeps left running totals, which two launches of one grid difference,
    // the results being dead by now.
    void *const edges = sz_metal_pipeline_(call.record, sz_regex_source_metal_, "sz_regex_counts_edges_metal_kernel_");
    sz_metal_size_t const grid = {
        sz_min_of_two(sz_size_divide_round_up(haystacks->count, sz_regex_threads_per_group_metal_k),
                      sz_resident_groups_metal_(&call, edges, sz_regex_threads_per_group_metal_k)),
        1, 1};
    status = sz_regex_launch_pipeline_metal_(edges, grid, &arguments, buffers, &call);
    if (status == sz_success_k)
        status = sz_regex_launch_metal_("sz_regex_counts_metal_kernel_", grid, &arguments, buffers, &call);
    return sz_metal_commit_(&call, status);
}

STRINGZILLA_API sz_status_t sz_regex_find_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                sz_match_t *matches, sz_size_t matches_capacity,
                                                sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_regex_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_regex_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_status_t status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_regex_workspace_check_metal_(engine, haystacks, overflow, workspace, workspace_bytes, buffers,
                                                 &call);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    sz_regex_round_init_metal_(&arguments, engine, haystacks, sz_regex_finding_metal_k);
    if (!haystacks->count) return sz_metal_commit_(&call, sz_regex_empty_metal_(&arguments, buffers, &call));
    if (haystacks->layout == sz_strings_accessor_k || !sz_regex_resident_metal_(engine, haystacks, buffers, &call) ||
        !sz_metal_resolve_call_(&call, matches_offsets,
                                sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t)),
                                buffers + sz_regex_matches_offsets_buffer_metal_k) ||
        (matches_capacity &&
         !sz_metal_resolve_call_(&call, matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t)),
                                 buffers + sz_regex_matches_buffer_metal_k)))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    sz_regex_bind_unused_metal_(buffers);
    arguments.matches_capacity = matches_capacity;
    return sz_metal_commit_(&call,
                            sz_regex_rounds_metal_(engine, &arguments, workspace, workspace_bytes, buffers, &call));
}

STRINGZILLA_API sz_status_t sz_regex_replace_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_strings_view_t const *replacements, sz_ptr_t target,
                                                   sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                   void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_regex_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_regex_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_status_t status;
    if (!engine->memory) return sz_missing_kernel_k;
    if (replacements->count != engine->patterns_count) return sz_unexpected_dimensions_k;
    status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_regex_workspace_check_metal_(engine, haystacks, overflow, workspace, workspace_bytes, buffers,
                                                 &call);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    sz_regex_round_init_metal_(&arguments, engine, haystacks, sz_regex_replacing_metal_k);
    if (!haystacks->count) return sz_metal_commit_(&call, sz_regex_empty_metal_(&arguments, buffers, &call));
    if (haystacks->layout == sz_strings_accessor_k || replacements->layout == sz_strings_accessor_k ||
        !sz_regex_resident_metal_(engine, haystacks, buffers, &call) ||
        sz_metal_tape_call_(&call, replacements, buffers + sz_regex_replacements_buffer_metal_k,
                            buffers + sz_regex_replacements_offsets_buffer_metal_k) != sz_success_k ||
        !sz_metal_resolve_call_(&call, offsets,
                                sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t)),
                                buffers + sz_regex_matches_offsets_buffer_metal_k) ||
        (target_capacity &&
         !sz_metal_resolve_call_(&call, target, target_capacity, buffers + sz_regex_target_buffer_metal_k)))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    sz_regex_bind_unused_metal_(buffers);
    arguments.target_capacity = target_capacity, arguments.replacements_layout = (sz_u64_t)replacements->layout;
    return sz_metal_commit_(&call,
                            sz_regex_rounds_metal_(engine, &arguments, workspace, workspace_bytes, buffers, &call));
}

STRINGZILLA_API sz_status_t sz_regex_extract_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_size_t pattern_index, sz_match_t *groups,
                                                   sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                   sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                   sz_stream_t stream) {
    if (engine->capability != sz_cap_metal_k) return sz_device_code_mismatch_k;
    sz_metal_bound_t buffers[sz_regex_buffers_metal_k] = {{STRINGZILLA_NULL, 0}};
    sz_regex_arguments_metal_t arguments;
    sz_metal_call_t call;
    sz_status_t status;
    if (!engine->memory) return sz_missing_kernel_k;
    if (pattern_index >= engine->patterns_count) return sz_unexpected_dimensions_k;
    status = sz_device_enter_tape_metal_(stream, haystacks->count, &call);
    if (status == sz_success_k)
        status = sz_regex_workspace_check_metal_(engine, haystacks, overflow, workspace, workspace_bytes, buffers,
                                                 &call);
    if (status != sz_success_k) return sz_metal_commit_(&call, status);
    sz_regex_round_init_metal_(&arguments, engine, haystacks, sz_regex_extracting_metal_k);
    if (!haystacks->count) return sz_metal_commit_(&call, sz_regex_empty_metal_(&arguments, buffers, &call));
    if (haystacks->layout == sz_strings_accessor_k || !sz_regex_resident_metal_(engine, haystacks, buffers, &call) ||
        !sz_metal_resolve_call_(&call, groups_offsets,
                                sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t)),
                                buffers + sz_regex_matches_offsets_buffer_metal_k) ||
        (groups_capacity &&
         !sz_metal_resolve_call_(&call, groups, sz_size_saturating_mul(groups_capacity, sizeof(sz_match_t)),
                                 buffers + sz_regex_matches_buffer_metal_k)))
        return sz_metal_commit_(&call, sz_device_memory_mismatch_k);
    sz_regex_bind_unused_metal_(buffers);
    arguments.pattern_index = pattern_index, arguments.matches_capacity = groups_capacity;
    return sz_metal_commit_(&call,
                            sz_regex_rounds_metal_(engine, &arguments, workspace, workspace_bytes, buffers, &call));
}
#endif // STRINGZILLA_FAMILY_REGEX

#pragma endregion Metal

#endif // STRINGZILLA_TARGET_METAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_METAL_
#endif // STRINGZILLA_REGEX_METAL_H_
