/**
 *  @file include/stringzilla/regex/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief ROCm host side of regular expressions: the workspace a call runs out of, the launches
 *      that prime, mark, walk, settle and store, and the @c _rocm exports, over the kernels of
 *      <tt>regex/simt.cuh</tt>.
 *
 *  No verb allocates, joins, reads back or writes the engine: a call runs out of the caller's
 *  workspace, whose size sets the segments it holds, each a power of two of chunks. The host fills
 *  every size from that capacity and the device writes the call's plan, the slots its tape spans,
 *  which each kernel settles from, retiring where the corpus is past the capacity, which the
 *  overflow word then reports, or where a PikeVM end pass has nothing waiting or its window no
 *  leader walks into. The lookaround passes sweep the segments first, then priming, marking,
 *  walking, the chain and the sweeps run over each segment in turn.
 *
 *  @sa include/stringzilla/regex/simt.cuh
 *  @sa include/stringzilla/regex/cuda.cuh, which this mirrors launch for launch
 */
#ifndef STRINGZILLA_REGEX_ROCM_CUH_
#define STRINGZILLA_REGEX_ROCM_CUH_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_ROCM_

#include "stringzilla/rocm.cuh"          // `sz_fill_rocm_`
#include "stringzilla/regex/kernels.cuh" // `sz_regex_scan_tile_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_ROCM

#pragma region Host Plumbing

/** Blocks per compute unit a grid-strided launch covers the device with. */
enum { sz_regex_blocks_per_multiprocessor_rocm_k = 8 };

#if STRINGZILLA_FAMILY_REGEX
/** @ref sz_regex_scan_tile_simt_ over ROCm's 32-lane halves of wavefronts in 32 bits, for the
 *  starts per chunk, of which a step of a tile holds at most 64 per value. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_scan_bounded_rocm_kernel_(sz_size_t *values, sz_size_t count, sz_size_t elements_per_tile,
                                       sz_size_t *chain, sz_u64_t *states, sz_u64_t *stale, sz_u32_t const *gate) {
    sz_regex_scan_tile_simt_(values, count, elements_per_tile, chain, states, stale, gate, sz_block_scan_bounded_rocm_,
                             sz_block_sum_rocm_, sz_chain_tile_simt_, sz_chain_look_back_rocm_);
}

/** @ref sz_regex_scan_tile_simt_ over ROCm's 32-lane halves of wavefronts. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_scan_rocm_kernel_(sz_size_t *values, sz_size_t count, sz_size_t elements_per_tile, sz_size_t *chain,
                               sz_u64_t *states, sz_u64_t *stale, sz_u32_t const *gate) {
    sz_regex_scan_tile_simt_(values, count, elements_per_tile, chain, states, stale, gate, sz_block_scan_rocm_,
                             sz_block_sum_rocm_, sz_chain_tile_simt_, sz_chain_look_back_rocm_);
}

/** The 32-lane walk of the links that outlived their first thread, with ROCm's cross-lane steps,
 *  each 64-wide wavefront running two side by side. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_continue_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_continue_simt_(&engine, haystacks, &round, sz_false_k, sz_shuffle_down_rocm_, sz_lanes_broadcast_rocm_,
                            sz_lanes_any_rocm_);
}

/** The 32-lane walk of the folded links that outlived their first thread, with ROCm's cross-lane
 *  steps, each 64-wide wavefront running two side by side. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_continue_folded_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                          sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_continue_simt_(&engine, haystacks, &round, sz_true_k, sz_shuffle_down_rocm_, sz_lanes_broadcast_rocm_,
                            sz_lanes_any_rocm_);
}

/** @ref sz_regex_bound_simt_ over the pass's NFA or positions. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_bound_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_bound_simt_(&engine, haystacks, &round, sz_false_k);
}

/** @ref sz_regex_bound_simt_ over a body's DFA. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_bound_dfa_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                    sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_bound_simt_(&engine, haystacks, &round, sz_true_k);
}

/** @ref sz_regex_bound_pieces_simt_ over the pass's NFA or positions. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_bound_pieces_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                       sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_bound_pieces_simt_(&engine, haystacks, &round, sz_false_k);
}

/** @ref sz_regex_bound_pieces_simt_ over a body's DFA. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_bound_pieces_dfa_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                           sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_bound_pieces_simt_(&engine, haystacks, &round, sz_true_k);
}

/** @ref sz_regex_affine_simt_ over the pass's NFA or positions. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_affine_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_affine_simt_(&engine, haystacks, &round, sz_false_k);
}

/** @ref sz_regex_affine_simt_ over a body's DFA. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_affine_dfa_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                     sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_affine_simt_(&engine, haystacks, &round, sz_true_k);
}

/** @ref sz_regex_affine_double_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_affine_double_rocm_kernel_(sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round) || round.step >= round.extent->rounds) return;
    sz_regex_affine_double_simt_(round);
}

/** @ref sz_regex_looks_simt_ over the pass's NFA or positions. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_looks_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_looks_simt_(&engine, haystacks, &round, sz_false_k);
}

/** @ref sz_regex_looks_simt_ over a body's DFA. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_looks_dfa_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                    sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_looks_simt_(&engine, haystacks, &round, sz_true_k);
}

/** @ref sz_regex_fill_singles_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_singles_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_fill_singles_simt_(engine, haystacks, round);
}

/** @ref sz_regex_prime_chunks_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_prime_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_prime_chunks_simt_(engine, haystacks, round);
}

/** @ref sz_regex_prime_pieces_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_prime_pieces_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                       sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_prime_pieces_simt_(engine, haystacks, round);
}

/** @ref sz_regex_compose_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_compose_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_compose_simt_(engine, haystacks, round);
}

/** @ref sz_regex_compose_double_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_compose_double_rocm_kernel_(sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round) || round.step >= round.extent->rounds) return;
    sz_regex_compose_double_simt_(round);
}

/** @ref sz_regex_mark_prefixes_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_mark_prefixes_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                        sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_mark_prefixes_simt_(engine, haystacks, round);
}

/** @ref sz_regex_mark_folded_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_mark_folded_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                      sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_mark_folded_simt_(engine, haystacks, round);
}

/** @ref sz_regex_mark_positions_simt_ over bytes. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_mark_positions_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                         sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_mark_positions_simt_(&engine, haystacks, &round, sz_false_k);
}

/** @ref sz_regex_mark_positions_simt_ over folded runes. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_mark_positions_folded_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                                sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_mark_positions_simt_(&engine, haystacks, &round, sz_true_k);
}

/** @ref sz_regex_list_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_list_rocm_kernel_(sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_list_simt_(round);
}

/** @ref sz_regex_ends_pike_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_ends_pike_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                    sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_ends_pike_simt_(engine, haystacks, round);
}

/** @ref sz_regex_ends_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_ends_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_ends_simt_(engine, haystacks, round);
}

/** @ref sz_regex_links_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_links_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_links_simt_(engine, haystacks, round);
}

/** @ref sz_regex_links_double_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_links_double_rocm_kernel_(sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round) || round.step >= round.extent->rounds) return;
    sz_regex_links_double_simt_(round);
}

/** @ref sz_regex_retry_folded_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_retry_folded_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                       sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_retry_folded_simt_(engine, haystacks, round);
}

/** The wavefront walk of the folded retries that outlived their thread, with ROCm's cross-lane
 *  steps. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_retry_resume_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                       sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_retry_resume_simt_(&engine, haystacks, &round, sz_shuffle_down_rocm_, sz_lanes_broadcast_rocm_,
                                sz_lanes_any_rocm_);
}

/** @ref sz_regex_retry_settle_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_retry_settle_rocm_kernel_(sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_retry_settle_simt_(round);
}

/** @ref sz_regex_plan_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_plan_rocm_kernel_(sz_strings_view_t haystacks, sz_regex_extent_simt_t *extents, sz_size_t segment_slots,
                               sz_size_t segments, sz_size_t *overflow) {
    sz_regex_plan_simt_(haystacks, extents, segment_slots, segments, overflow);
}

/** @ref sz_regex_gate_simt_ , on one thread. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_gate_rocm_kernel_(sz_regex_round_simt_t round) {
    if (blockIdx.x == 0 && threadIdx.x == 0) sz_regex_gate_simt_(round);
}

/** @ref sz_regex_budget_simt_ , on one thread. */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_budget_rocm_kernel_(sz_regex_round_simt_t round, sz_regex_extent_simt_t *extents, sz_size_t segments,
                                 sz_size_t candidates) {
    if (blockIdx.x == 0 && threadIdx.x == 0) sz_regex_budget_simt_(round, extents, segments, candidates);
}

/** @ref sz_regex_captures_plan_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_captures_plan_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                        sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_captures_plan_simt_(engine, haystacks, round);
}

/** @ref sz_regex_captures_chunks_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_captures_chunks_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                          sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_captures_chunks_simt_(engine, haystacks, round);
}

/** @ref sz_regex_captures_merge_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_captures_merge_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                         sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_captures_merge_simt_(engine, haystacks, round);
}

/** @ref sz_regex_ends_pike_intern_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_ends_pike_intern_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                           sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_ends_pike_intern_simt_(engine, haystacks, round);
}

/** @ref sz_regex_ends_pike_reach_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_ends_pike_reach_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                          sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_ends_pike_reach_simt_(engine, haystacks, round);
}

/** @ref sz_regex_ends_pike_chunks_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_ends_pike_chunks_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                           sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_ends_pike_chunks_simt_(engine, haystacks, round);
}

/** @ref sz_regex_ends_pike_compose_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_ends_pike_compose_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                            sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_ends_pike_compose_simt_(engine, haystacks, round);
}

/** @ref sz_regex_ends_pike_settle_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_ends_pike_settle_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks,
                                           sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_ends_pike_settle_simt_(engine, haystacks, round);
}

/** @ref sz_regex_chain_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_chain_rocm_kernel_(sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_chain_simt_(haystacks, round);
}

/** @ref sz_regex_double_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_double_rocm_kernel_(sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round) || round.step >= round.extent->rounds) return;
    sz_regex_double_simt_(round);
}

/** @ref sz_regex_sweep_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_sweep_rocm_kernel_(sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_sweep_simt_(haystacks, round);
}

/** @ref sz_regex_carry_simt_ . */
static __global__ void __launch_bounds__(sz_regex_carry_threads_per_block_simt_k)
    sz_regex_carry_rocm_kernel_(sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_carry_simt_(haystacks, round);
}

/** @ref sz_regex_counts_edges_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_counts_edges_rocm_kernel_(sz_size_t const *counts, sz_size_t counts_stride, sz_size_t count,
                                       sz_size_t *edges) {
    sz_regex_counts_edges_simt_(counts, counts_stride, count, edges);
}

/** @ref sz_regex_counts_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_counts_rocm_kernel_(sz_size_t *counts, sz_size_t counts_stride, sz_size_t count, sz_size_t const *edges) {
    sz_regex_counts_simt_(counts, counts_stride, count, edges);
}

/** @ref sz_regex_expand_kept_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_expand_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_expand_kept_simt_(engine, haystacks, round);
}

/** @ref sz_regex_drift_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_drift_rocm_kernel_(sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_drift_simt_(round);
}

/** @ref sz_regex_rewrite_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_rewrite_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_rewrite_simt_(engine, haystacks, round);
}

/** @ref sz_regex_firsts_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_firsts_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_firsts_simt_(engine, haystacks, round);
}

/** @ref sz_regex_rows_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_rows_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_rows_simt_(engine, haystacks, round);
}

/** @ref sz_regex_mark_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_mark_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_mark_simt_(engine, haystacks, round);
}
#endif // STRINGZILLA_FAMILY_REGEX

/** The geometry of a call's workspace, its first byte, and the byte offsets of everything in it:
 *  the arrays every segment reuses first, then each segment's own block of arrays it keeps. */
typedef struct sz_regex_arena_rocm_t {
    sz_ptr_t block;
    sz_size_t chunks, segments, segment_slots, candidates, pike_slots, pike_bytes, positions_bytes, passes_bytes;
    sz_size_t set_words;
    sz_size_t edges, extents, carry, plan, counters, flags, scan_chain, scan_states;
    sz_size_t handoffs, handoff_edges, undecided, affines, affines_next, looks, looks_mask;
    sz_size_t slots, results, links, links_next, links_list, nexts, exits, exits_next, keep, walks;
    sz_size_t segment_blocks, segment_bytes;
    sz_size_t entries, chunk_offsets, chunk_kept, chunk_sums, chunk_covers, chunk_haystacks;
    sz_size_t frontiers, compositions, compositions_next, starts, checkpoints, checkpoints_bytes, total;
} sz_regex_arena_rocm_t;

/** Rounds up to a multiple of 16 bytes, which every array of the workspace starts at. */
STRINGZILLA_INLINE sz_size_t sz_regex_aligned_rocm_(sz_size_t bytes) { return (bytes + 15) / 16 * 16; }

/**
 *  @brief Lays the workspace of @p engine out for @p segments segments of @p chunks chunks each.
 *
 *  The arrays every segment reuses come first: the edges and extents, one per segment, the sets
 *  handed across them per flow: positions, then each level behind and ahead, then each body a DFA
 *  walks, the lookaround table over the whole corpus, the arrays of a segment's candidates, as many
 *  as the engine's matches budget or the segment's slots, whichever is fewer, and the walks, which
 *  hold one PikeVM, two position sets, or a PikeVM and two lookaround sets per thread of a launch,
 *  at least a block's worth. Each segment's own block follows: the entries, the per-chunk arrays,
 *  the frontiers and compositions priming leaves, the start bits and the checkpoints.
 */
STRINGZILLA_INLINE sz_regex_arena_rocm_t sz_regex_arena_rocm_(sz_regex_engine_t const *engine, sz_size_t chunks,
                                                              sz_size_t segments) {
    sz_size_t const slots = chunks * sz_regex_chunk_slots_simt_k, looks_words = sz_regex_looks_words_simt_(engine);
    sz_size_t const capacity = segments * slots, candidates = sz_min_of_two(engine->matches_budget, slots);
    sz_u32_t const dfas = sz_regex_body_dfas_simt_(engine);
    sz_size_t set_words = sz_max_of_two((sz_size_t)engine->positions_words, looks_words), sets, flows, index;
    sz_regex_arena_rocm_t arena;
    for (index = 0; index != engine->lookarounds_count; ++index)
        if (dfas & (sz_u32_t)sz_regex_look_lookaround_k << index)
            set_words = sz_max_of_two(
                set_words, (sz_size_t)(sz_regex_body_reach_simt_(engine, (sz_u32_t)index, STRINGZILLA_NULL) + 63) / 64);
    sets = set_words ? chunks : 0;
    flows = 1 + 2 * (sz_size_t)sz_regex_levels_simt_(engine) + (sz_size_t)sz_u32_popcount(dfas);
    arena.block = STRINGZILLA_NULL, arena.chunks = chunks, arena.segments = segments;
    arena.segment_slots = slots, arena.candidates = candidates, arena.set_words = set_words;
    // The window spans a power of two past the corpus, whose chunk grids the PikeVM walks divide.
    for (arena.looks_mask = 1; arena.looks_mask <= capacity; arena.looks_mask = arena.looks_mask * 2 + 1) {}
    arena.pike_slots = 2 * (sz_size_t)engine->groups_most + 2;
    arena.pike_bytes = sz_regex_pike_bytes_simt_(engine, arena.pike_slots);
    arena.positions_bytes = sz_regex_aligned_rocm_(2 * (sz_size_t)engine->positions_words * sizeof(sz_u64_t));
    arena.passes_bytes = looks_words ? arena.pike_bytes + 2 * looks_words * sizeof(sz_u64_t) : 0;
    arena.edges = 0;
    arena.extents = arena.edges + sz_regex_aligned_rocm_((segments + 1) * sizeof(sz_u32_t));
    arena.carry = arena.extents + sz_regex_aligned_rocm_(segments * sizeof(sz_regex_extent_simt_t));
    arena.plan = arena.carry + sz_regex_aligned_rocm_(sizeof(sz_regex_carry_simt_t));
    arena.counters = arena.plan + sz_regex_aligned_rocm_(sz_regex_plan_words_simt_k * sizeof(sz_size_t));
    arena.flags = arena.counters +
                  sz_regex_aligned_rocm_((sz_regex_ends_pike_parked_counter_simt_k + 1) * sizeof(sz_u32_t));
    arena.scan_chain = arena.flags +
                       sz_regex_aligned_rocm_((sz_regex_rounds_count_simt_(chunks) + 2) * sizeof(sz_u32_t));
    arena.scan_states = arena.scan_chain + 2 * sizeof(sz_u64_t);
    arena.handoffs = arena.scan_states + 2 * sz_chain_tiles_max_k * sizeof(sz_u64_t);
    arena.handoff_edges = arena.handoffs + sets * set_words * sizeof(sz_u64_t);
    arena.undecided = arena.handoff_edges +
                      sz_regex_aligned_rocm_(set_words ? (segments + 1) * flows * set_words * sizeof(sz_u64_t) : 0);
    arena.affines = arena.undecided + sz_regex_aligned_rocm_(sets * sizeof(sz_regex_undecided_simt_t));
    arena.affines_next = arena.affines + sets * sizeof(sz_regex_affine_simt_t);
    arena.looks = arena.affines_next + sets * sizeof(sz_regex_affine_simt_t);
    arena.slots = arena.looks + sz_regex_aligned_rocm_(engine->lookarounds_count ? capacity * sizeof(sz_u32_t) : 0);
    arena.results = arena.slots + sz_regex_aligned_rocm_(candidates * sizeof(sz_u32_t));
    arena.links = arena.results + candidates * sizeof(sz_regex_result_simt_t);
    arena.links_next = arena.links + candidates * sizeof(sz_regex_result_simt_t);
    // The chain's arrays live in the links' second buffer, dead once links settle into the first.
    arena.nexts = arena.links_next;
    arena.exits = arena.nexts + sz_regex_aligned_rocm_(candidates * sizeof(sz_u32_t));
    arena.exits_next = arena.exits + sz_regex_aligned_rocm_(candidates * sizeof(sz_u32_t));
    arena.keep = arena.exits_next + sz_regex_aligned_rocm_(candidates * sizeof(sz_u32_t));
    arena.links_list = arena.links_next + sz_max_of_two((candidates + 1) * sizeof(sz_regex_result_simt_t),
                                                        4 * sz_regex_aligned_rocm_(candidates * sizeof(sz_u32_t)));
    arena.walks = arena.links_list + sz_regex_aligned_rocm_(candidates * sizeof(sz_u32_t));
    arena.segment_blocks = arena.walks +
                           sz_max_of_two(slots * sz_regex_walk_slot_bytes_simt_k,
                                         sz_regex_threads_per_block_simt_k *
                                             sz_max_of_two(sz_max_of_two(arena.pike_bytes, arena.positions_bytes),
                                                           arena.passes_bytes));
    // Offsets within each segment's own block.
    arena.entries = 0;
    arena.chunk_offsets = arena.entries + sz_regex_aligned_rocm_(chunks * sizeof(sz_u32_t));
    arena.chunk_kept = arena.chunk_offsets + sz_regex_aligned_rocm_((chunks + 1) * sizeof(sz_size_t));
    arena.chunk_sums = arena.chunk_kept + sz_regex_aligned_rocm_((chunks + 1) * sizeof(sz_size_t));
    arena.chunk_covers = arena.chunk_sums + sz_regex_aligned_rocm_((chunks + 1) * sizeof(sz_size_t));
    arena.chunk_haystacks = arena.chunk_covers + sz_regex_aligned_rocm_((chunks + 1) * sizeof(sz_size_t));
    arena.frontiers = arena.chunk_haystacks + sz_regex_aligned_rocm_(chunks * sizeof(sz_size_t));
    arena.compositions = arena.frontiers + sz_regex_aligned_rocm_(chunks * sizeof(sz_regex_frontier_simt_t));
    arena.compositions_next = arena.compositions + sz_regex_aligned_rocm_(chunks * sizeof(sz_regex_composition_simt_t));
    arena.starts = arena.compositions_next + sz_regex_aligned_rocm_(chunks * sizeof(sz_regex_composition_simt_t));
    arena.checkpoints = arena.starts + slots / 8;
    arena.checkpoints_bytes = (slots / sz_regex_checkpoint_slots_simt_k + 1) * sizeof(sz_regex_checkpoint_simt_t);
    arena.segment_bytes = sz_regex_aligned_rocm_(arena.checkpoints + arena.checkpoints_bytes);
    arena.total = arena.segment_blocks + segments * arena.segment_bytes;
    return arena;
}

/** Chunks a segment spans on the current device, its resident threads. */
STRINGZILLA_INLINE sz_size_t sz_regex_resident_chunks_rocm_(void) {
    return sz_regex_segment_chunks_simt_(sz_device_multiprocessors_rocm_() *
                                         sz_device_threads_per_multiprocessor_rocm_());
}

/** The workspace layout of @p engine spanning @p slots_count slots: one segment of the fewest
 *  chunks, a power of two and a block's worth at least, that hold them, up to the device's resident
 *  threads, and as many segments of those as it takes past that. */
STRINGZILLA_INLINE sz_regex_arena_rocm_t sz_regex_arena_sized_rocm_(sz_regex_engine_t const *engine,
                                                                    sz_size_t slots_count) {
    sz_size_t const resident = sz_regex_resident_chunks_rocm_();
    sz_size_t chunks = sz_regex_threads_per_block_simt_k;
    while (chunks < resident && chunks * sz_regex_chunk_slots_simt_k < slots_count) chunks *= 2;
    return sz_regex_arena_rocm_(
        engine, chunks,
        sz_max_of_two(sz_size_divide_round_up(slots_count, chunks * sz_regex_chunk_slots_simt_k), (sz_size_t)1));
}

/** The workspace layout of @p engine that @p workspace_bytes hold: the widest segment, a power of
 *  two of chunks up to the device's resident threads, then the most segments, at most as many as a
 *  segment has chunks; none where a block's worth of chunks does not fit. */
STRINGZILLA_INLINE sz_regex_arena_rocm_t sz_regex_arena_fit_rocm_(sz_regex_engine_t const *engine,
                                                                  sz_size_t workspace_bytes) {
    sz_size_t const resident = sz_regex_resident_chunks_rocm_();
    sz_size_t chunks = sz_regex_threads_per_block_simt_k, segments = 1;
    sz_regex_arena_rocm_t arena = sz_regex_arena_rocm_(engine, chunks, 1);
    if (arena.total > workspace_bytes) {
        arena.chunks = 0;
        return arena;
    }
    while (chunks < resident && sz_regex_arena_rocm_(engine, chunks * 2, 1).total <= workspace_bytes) chunks *= 2;
    arena = sz_regex_arena_rocm_(engine, chunks, 1);
    if (chunks == resident) segments = sz_min_of_two(1 + (workspace_bytes - arena.total) / arena.segment_bytes, chunks);
    while (segments > 1 && sz_regex_arena_rocm_(engine, chunks, segments).total > workspace_bytes) --segments;
    return sz_regex_arena_rocm_(engine, chunks, segments);
}

/** The column images of @p engine 's start-finding automaton, then its end-finding one's, at the
 *  end of its block. */
STRINGZILLA_INLINE sz_u32_t *sz_regex_images_rocm_(sz_regex_engine_t const *engine) {
    sz_size_t const stride = sz_regex_stride_(engine->classes_count, engine->lookarounds_count);
    sz_size_t const images_bytes = sz_regex_images_bytes_(stride, 1 + sz_regex_priming_states_simt_k);
    return (sz_u32_t *)((sz_ptr_t)engine->memory + engine->memory_bytes - 2 * images_bytes);
}

/** Writes each column's image of both automata into the end of @p engine 's block, which the host
 *  builder left room for, so no call writes them. */
STRINGZILLA_INLINE void sz_regex_images_write_rocm_(sz_regex_engine_t const *engine) {
    sz_size_t const stride = sz_regex_stride_(engine->classes_count, engine->lookarounds_count);
    sz_size_t const images_words = sz_regex_images_bytes_(stride, 1 + sz_regex_priming_states_simt_k) /
                                   sizeof(sz_u32_t);
    sz_u32_t *const images = sz_regex_images_rocm_(engine);
    sz_size_t column;
    for (column = 0; engine->reverse_rows && column != stride; ++column)
        sz_regex_column_image_simt_(engine, engine->reverse_rows, engine->reverse_states_count, column, images);
    for (column = 0; engine->forward_rows && column != stride; ++column)
        sz_regex_column_image_simt_(engine, engine->forward_rows, engine->forward_states_count, column,
                                    images + images_words);
}

/** Grid for a grid-strided kernel over @p items, covering the device without exceeding the work. */
STRINGZILLA_INLINE unsigned sz_regex_grid_rocm_(sz_size_t items) {
    sz_size_t blocks = sz_size_divide_round_up(items, sz_regex_threads_per_block_simt_k);
    sz_size_t const covering = sz_max_of_two(sz_device_multiprocessors_rocm_(), (sz_size_t)1) *
                               sz_regex_blocks_per_multiprocessor_rocm_k;
    if (blocks == 0) blocks = 1;
    return (unsigned)sz_min_of_two(blocks, covering);
}

/** Launches @p kernel over @p blocks blocks of the tier's fixed block size, on @p stream. */
STRINGZILLA_INLINE sz_status_t sz_regex_launch_rocm_(void const *kernel, unsigned blocks, void **arguments,
                                                     sz_size_t shared_bytes, sz_stream_t stream) {
    dim3 grid, block;
    grid.x = blocks, grid.y = 1, grid.z = 1;
    block.x = sz_regex_threads_per_block_simt_k, block.y = 1, block.z = 1;
    return sz_launch_rocm_(kernel, grid, block, arguments, shared_bytes, stream);
}

/** Turns @p count values at @p values into their exclusive prefix sum in one launch of @p kernel,
 *  each scan of @p round reading the tile states the last one cleared and clearing the others. */
STRINGZILLA_INLINE sz_status_t sz_regex_scan_rocm_(sz_regex_round_simt_t *round, sz_size_t *values, sz_size_t count,
                                                   sz_u32_t const *gate, void const *kernel, sz_stream_t stream) {
    sz_size_t const tiles = sz_min_of_two(sz_size_divide_round_up(count, sz_regex_threads_per_block_simt_k),
                                          (sz_size_t)sz_chain_tiles_max_k);
    sz_size_t elements_per_tile = sz_size_divide_round_up(count, tiles);
    sz_u64_t *states = round->scan_states + (round->scans % 2) * sz_chain_tiles_max_k;
    sz_u64_t *stale = round->scan_states + (++round->scans % 2) * sz_chain_tiles_max_k;
    void *arguments[7];
    arguments[0] = &values, arguments[1] = &count, arguments[2] = &elements_per_tile, arguments[3] = &round->scan_chain;
    arguments[4] = &states, arguments[5] = &stale, arguments[6] = &gate;
    return sz_regex_launch_rocm_(kernel, (unsigned)tiles, arguments, 0, stream);
}

#if STRINGZILLA_FAMILY_REGEX
/**
 *  @brief Launches one flow of sets over the segment @p round points at.
 *
 *  It launches the bounds of what each chunk hands on, the walks that settle the wide ones, their
 *  affine maps and the doubling that answers them, then, when @p recording, the walk that records
 *  where the lookarounds of the pass hold.
 *
 *  @param[in] level The pass's level, for a lookaround pass.
 *  @param[in] body The lookaround whose body's DFA the flow steps, or none for the pass's NFA over
 *      the members no table fills and no DFA steps.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_flow_rocm_(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_regex_round_simt_t *round, sz_regex_arena_rocm_t const *arena,
                                                   sz_regex_flow_simt_t flow, sz_u32_t level, sz_u32_t body,
                                                   sz_bool_t recording, sz_stream_t stream) {
    sz_bool_t const positions = (sz_bool_t)(flow == sz_regex_flow_positions_simt_k);
    sz_bool_t const dfa = (sz_bool_t)(body != sz_regex_none_simt_k);
    sz_u32_t const dfas = sz_regex_body_dfas_simt_(engine);
    // A body's DFA steps rows staged as the automata's are.
    sz_size_t const shared_bytes = dfa ? sz_regex_staged_bytes_simt_(engine, round->staged_cells) : 0;
    sz_size_t set = positions ? 0 : 2 * level - (flow == sz_regex_flow_behind_simt_k);
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    void *walk_arguments[3], *round_arguments[1];
    sz_status_t status;
    sz_size_t step;
    unsigned walks_grid;
    round->flow = flow, round->negated = 0, round->body = body, round->body_states = 0;
    round->members = positions ? 0
                               : sz_regex_members_simt_(engine, level, (sz_bool_t)(flow == sz_regex_flow_behind_simt_k),
                                                        &round->negated);
    if (dfa) {
        round->members = (sz_u32_t)sz_regex_look_lookaround_k << body;
        round->body_states = sz_regex_body_reach_simt_(engine, body, round->body_reach);
        set = 1 + 2 * (sz_size_t)sz_regex_levels_simt_(engine) +
              (sz_size_t)sz_u32_popcount(dfas & (round->members - 1));
    }
    else round->members &= ~dfas & ~sz_regex_singles_simt_(engine);
    round->negated &= round->members;
    round->handoff_edges = (sz_u64_t *)(arena->block + arena->handoff_edges) +
                           set * (arena->segments + 1) * arena->set_words;
    // A body's DFA holds its sets in registers and steps no PikeVM, so its shares hold two sets.
    round->walk_bytes = positions ? arena->positions_bytes
                        : dfa     ? 2 * arena->set_words * sizeof(sz_u64_t)
                                  : arena->passes_bytes;
    round->walk_sets = positions || dfa ? 0 : arena->pike_bytes;
    round->walks_count = sz_min_of_two((arena->segment_blocks - arena->walks) / round->walk_bytes, arena->chunks);
    walks_grid = (unsigned)sz_size_divide_round_up(round->walks_count, sz_regex_threads_per_block_simt_k);
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round_arguments[0] = round;
    status = sz_regex_launch_rocm_(
        dfa ? (void const *)sz_regex_bound_dfa_rocm_kernel_ : (void const *)sz_regex_bound_rocm_kernel_, walks_grid,
        walk_arguments, shared_bytes, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_(dfa ? (void const *)sz_regex_bound_pieces_dfa_rocm_kernel_
                                           : (void const *)sz_regex_bound_pieces_rocm_kernel_,
                                       walks_grid, walk_arguments, shared_bytes, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_(
            dfa ? (void const *)sz_regex_affine_dfa_rocm_kernel_ : (void const *)sz_regex_affine_rocm_kernel_,
            walks_grid, walk_arguments, shared_bytes, stream);
    for (step = 0; status == sz_success_k && step != round->rounds; ++step) {
        round->step = step;
        status = sz_regex_launch_rocm_((void const *)sz_regex_affine_double_rocm_kernel_,
                                       sz_regex_grid_rocm_(arena->chunks), round_arguments, 0, stream);
    }
    if (status == sz_success_k && recording)
        status = sz_regex_launch_rocm_(
            dfa ? (void const *)sz_regex_looks_dfa_rocm_kernel_ : (void const *)sz_regex_looks_rocm_kernel_, walks_grid,
            walk_arguments, shared_bytes, stream);
    return status;
}

/** Launches one level's lookbehind or lookahead pass over the segment @p round points at: the NFA
 *  flow over the members no table fills and no DFA steps, then a flow per body DFA. */
STRINGZILLA_INLINE sz_status_t sz_regex_passes_rocm_(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                     sz_regex_arena_rocm_t const *arena, sz_u32_t level,
                                                     sz_bool_t behind, sz_bool_t recording, sz_stream_t stream) {
    sz_regex_flow_simt_t const flow = behind ? sz_regex_flow_behind_simt_k : sz_regex_flow_ahead_simt_k;
    sz_u32_t negated, members = sz_regex_members_simt_(engine, level, behind, &negated), index;
    sz_u32_t const dfas = members & sz_regex_body_dfas_simt_(engine);
    sz_status_t status = sz_success_k;
    if (members & ~dfas & ~sz_regex_singles_simt_(engine))
        status = sz_regex_flow_rocm_(engine, haystacks, round, arena, flow, level, sz_regex_none_simt_k, recording,
                                     stream);
    for (index = 0; status == sz_success_k && index != engine->lookarounds_count; ++index)
        if (dfas & (sz_u32_t)sz_regex_look_lookaround_k << index)
            status = sz_regex_flow_rocm_(engine, haystacks, round, arena, flow, level, index, recording, stream);
    return status;
}

/** Fills the segment @p round points at of the lookaround table with every level's passes up to
 *  @p levels, each level over the ones below it and handed the sets kept at the segment's edges. */
STRINGZILLA_INLINE sz_status_t sz_regex_looks_rocm_(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_regex_round_simt_t *round, sz_regex_arena_rocm_t const *arena,
                                                    sz_u32_t levels, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    void *arguments[3];
    sz_u32_t level;
    sz_status_t status;
    arguments[0] = &launched_engine, arguments[1] = &launched_haystacks, arguments[2] = round;
    // The one-byte lookarounds fill the table outright, which the passes then add to.
    if (sz_regex_singles_simt_(engine))
        status = sz_regex_launch_rocm_((void const *)sz_regex_singles_rocm_kernel_,
                                       sz_regex_grid_rocm_(arena->segment_slots), arguments, 0, stream);
    else
        status = sz_fill_rocm_(round->looks.table + round->segment_begin, arena->segment_slots * sizeof(sz_u32_t), 0,
                               stream);
    for (level = 1; status == sz_success_k && level <= levels; ++level) {
        status = sz_regex_passes_rocm_(engine, haystacks, round, arena, level, sz_true_k, sz_true_k, stream);
        if (status == sz_success_k)
            status = sz_regex_passes_rocm_(engine, haystacks, round, arena, level, sz_false_k, sz_true_k, stream);
    }
    return status;
}

/** Primes the start-finding walk over the segment @p round points at: a DFA by its frontiers,
 *  positions by their flow; either keeps what the segment's first chunk is handed for the
 *  segment before it. */
STRINGZILLA_INLINE sz_status_t sz_regex_prime_segment_rocm_(sz_regex_engine_t const *engine,
                                                            sz_strings_view_t const *haystacks,
                                                            sz_regex_round_simt_t *round,
                                                            sz_regex_arena_rocm_t const *arena, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_size_t const shared_bytes = sz_regex_staged_bytes_simt_(engine, round->staged_cells);
    unsigned const grid = sz_regex_grid_rocm_(arena->chunks);
    void *walk_arguments[3], *round_arguments[1];
    sz_status_t status;
    sz_size_t step;
    if (!engine->reverse_rows)
        return sz_regex_flow_rocm_(engine, haystacks, round, arena, sz_regex_flow_positions_simt_k, 0,
                                   sz_regex_none_simt_k, sz_false_k, stream);
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round_arguments[0] = round;
    status = sz_regex_launch_rocm_((void const *)sz_regex_prime_rocm_kernel_, grid, walk_arguments, shared_bytes,
                                   stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_((void const *)sz_regex_prime_pieces_rocm_kernel_, grid, walk_arguments,
                                       shared_bytes, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_((void const *)sz_regex_compose_rocm_kernel_, grid, walk_arguments, shared_bytes,
                                       stream);
    for (step = 0; status == sz_success_k && step != round->rounds; ++step) {
        round->step = step;
        status = sz_regex_launch_rocm_((void const *)sz_regex_compose_double_rocm_kernel_, grid, round_arguments, 0,
                                       stream);
    }
    return status;
}

/** Launches the folded retries over the segment @p round points at, settling every candidate whose
 *  first rune found no match, the warps that walk on the ones outliving their thread, and their
 *  settling, as @c sz_regex_retries_metal_ does. */
STRINGZILLA_INLINE sz_status_t sz_regex_retries_rocm_(sz_regex_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                      sz_regex_arena_rocm_t const *arena, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    void *walk_arguments[3], *round_arguments[1];
    sz_size_t const shared_bytes = sz_regex_staged_bytes_simt_(engine, round->staged_cells);
    sz_status_t status;
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round_arguments[0] = round;
    round->retries_capacity = (arena->links_list - arena->links_next) / sizeof(sz_regex_retry_simt_t);
    status = sz_regex_launch_rocm_((void const *)sz_regex_retry_folded_rocm_kernel_,
                                   sz_regex_grid_rocm_(arena->segment_slots), walk_arguments, shared_bytes, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_((void const *)sz_regex_retry_resume_rocm_kernel_,
                                       sz_regex_grid_rocm_(arena->chunks), walk_arguments, shared_bytes, stream);
    if (status != sz_success_k) return status;
    return sz_regex_launch_rocm_((void const *)sz_regex_retry_settle_rocm_kernel_, sz_regex_grid_rocm_(arena->chunks),
                                 round_arguments, 0, stream);
}

/**
 *  @brief Launches the captures of the corpus, as @c sz_regex_captures_metal_ encodes them: every
 *      long kept match's groups, walked in chunks from each NFA state a chunk may enter in, then
 *      composed in order and parked in the checkpoints.
 *
 *  Each chunk and entry takes a PikeVM and a record of the walk region, and each long match a
 *  parked state of the segment's checkpoints, so the chunk count follows from the smaller of the
 *  two. Chunks span twice the window over the chunk count, the window holding the corpus from the
 *  segment's start on, as the kernels find it.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_captures_rocm_(sz_regex_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                       sz_regex_arena_rocm_t const *arena, sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_size_t const pike_slots = arena->pike_slots;
    sz_size_t const entries = round->captures_entries;
    sz_size_t const record_bytes = (4 + pike_slots + entries * (1 + pike_slots)) * sizeof(sz_size_t);
    sz_size_t const parked_bytes = (6 + pike_slots + 2 * entries * (1 + pike_slots)) * sizeof(sz_size_t);
    sz_size_t const chunks = sz_min_of_two(
        (arena->segment_blocks - arena->walks) / (entries * (arena->pike_bytes + record_bytes)),
        (arena->checkpoints_bytes - (sz_regex_captures_dispatches_simt_k + 2) * sizeof(sz_size_t)) / parked_bytes);
    void *walk_arguments[3];
    sz_status_t status;
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round->captures_chunks = chunks > 1 ? chunks : 0;
    round->captures_window = 0, round->walk_bytes = arena->pike_bytes;
    // The chunks, the merge and the parked states start closed.
    status = sz_fill_rocm_(round->checkpoints, (sz_regex_captures_dispatches_simt_k + 2) * sizeof(sz_size_t), 0,
                           stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_((void const *)sz_regex_captures_plan_rocm_kernel_,
                                       sz_regex_grid_rocm_(arena->chunks), walk_arguments, 0, stream);
    if (status == sz_success_k)
        status = sz_regex_scan_rocm_(round, round->drifts, arena->candidates, (sz_u32_t const *)round->checkpoints,
                                     (void const *)sz_regex_scan_rocm_kernel_, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_((void const *)sz_regex_captures_chunks_rocm_kernel_,
                                       sz_regex_grid_rocm_(round->captures_chunks * entries), walk_arguments, 0,
                                       stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_((void const *)sz_regex_captures_merge_rocm_kernel_,
                                       sz_regex_grid_rocm_(arena->candidates), walk_arguments, 0, stream);
    return status;
}

/**
 *  @brief Launches the PikeVM end walks of the corpus for an engine without forward rows, walking
 *      on as leaders the ones that outlive a chunk's width, which the Metal tier encodes alike.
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
STRINGZILLA_INLINE sz_status_t sz_regex_ends_pike_slides_rocm_(sz_regex_engine_t const *engine,
                                                               sz_strings_view_t const *haystacks,
                                                               sz_regex_round_simt_t *round,
                                                               sz_regex_arena_rocm_t const *arena, sz_size_t pike_walks,
                                                               sz_stream_t stream) {
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_size_t const span = 2 * arena->segment_slots;
    sz_size_t const windows = sz_size_divide_round_up(arena->segments - round->segment, 2);
    sz_size_t const entries = round->captures_entries, region = arena->links_list - arena->links_next;
    sz_size_t const reach_bytes = (2 + (engine->nfa_states_count + 63) / 64) * sizeof(sz_size_t);
    sz_size_t const records = (region / 2 - reach_bytes) / ((7 + entries) * sizeof(sz_size_t));
    sz_size_t const leaders = (region / 2 - sizeof(sz_size_t)) /
                              ((6 + 2 * entries) * sizeof(sz_size_t) + sizeof(sz_u32_t));
    sz_size_t const fitting = (arena->segment_blocks - arena->walks) /
                              (entries * (arena->pike_bytes + (4 + entries) * sizeof(sz_size_t)));
    // A power of two of chunks divides the window, a power of two of slots, so its edges end it.
    sz_size_t const chunks = fitting ? (sz_size_t)1 << sz_size_log2i_nonzero(sz_min_of_two(fitting, span)) : 1;
    // A folded unit's walks step up to three runes, each a pass at most once its record settles.
    sz_size_t const runes = engine->case_sensitivity != sz_cased_k ? 3 : 1;
    sz_size_t const passes = runes *
                                 sz_size_divide_round_up(arena->candidates,
                                                         sz_max_of_two(sz_min_of_two(records, leaders), (sz_size_t)1)) +
                             1;
    sz_u32_t *const owners = (sz_u32_t *)((char *)round->links_next + reach_bytes +
                                          records * (7 + entries) * sizeof(sz_size_t));
    sz_size_t *const waiting = round->plan + sz_regex_plan_waiting_simt_k;
    sz_size_t *const sliding = round->plan + sz_regex_plan_sliding_simt_k;
    void *walk_arguments[3], *round_arguments[1];
    sz_size_t pass, window;
    sz_status_t status = sz_success_k;
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    round_arguments[0] = round;
    round->captures_chunks = chunks;
    round->ends_pike_records = records, round->ends_pike_leaders = leaders, round->ends_pike_span = span;
    for (pass = 0; status == sz_success_k && pass != passes; ++pass) {
        round->ends_pike_pass = pass, round->captures_window = 0;
        round->walks_count = pike_walks, round->walk_bytes = arena->pike_bytes;
        if (pass) {
            status = sz_regex_launch_rocm_((void const *)sz_regex_gate_rocm_kernel_, 1, round_arguments, 0, stream);
            round->gate = waiting;
        }
        if (status == sz_success_k) status = sz_fill_rocm_(owners, leaders * sizeof(sz_u32_t), 0, stream);
        if (status == sz_success_k)
            status = sz_fill_rocm_(round->counters + sz_regex_captures_paused_counter_simt_k, 2 * sizeof(sz_u32_t), 0,
                                   stream);
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_(
                (void const *)sz_regex_ends_pike_rocm_kernel_,
                (unsigned)sz_size_divide_round_up(pike_walks, sz_regex_threads_per_block_simt_k), walk_arguments, 0,
                stream);
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_ends_pike_intern_rocm_kernel_,
                                           sz_regex_grid_rocm_(records), walk_arguments, 0, stream);
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_ends_pike_reach_rocm_kernel_, 1, walk_arguments, 0,
                                           stream);
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_ends_pike_chunks_rocm_kernel_,
                                           sz_regex_grid_rocm_(chunks * entries), walk_arguments, 0, stream);
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_ends_pike_compose_rocm_kernel_,
                                           sz_regex_grid_rocm_(leaders), walk_arguments, 0, stream);
        for (window = 1; status == sz_success_k && window != windows; ++window) {
            round->captures_window = window;
            status = sz_regex_launch_rocm_((void const *)sz_regex_gate_rocm_kernel_, 1, round_arguments, 0, stream);
            round->gate = sliding;
            if (status == sz_success_k)
                status = sz_regex_launch_rocm_((void const *)sz_regex_ends_pike_chunks_rocm_kernel_,
                                               sz_regex_grid_rocm_(chunks * entries), walk_arguments, 0, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_rocm_((void const *)sz_regex_ends_pike_compose_rocm_kernel_,
                                               sz_regex_grid_rocm_(leaders), walk_arguments, 0, stream);
        }
        round->captures_window = 0, round->gate = pass ? waiting : STRINGZILLA_NULL;
        if (status == sz_success_k)
            status = sz_fill_rocm_(round->counters + sz_regex_captures_paused_counter_simt_k, 2 * sizeof(sz_u32_t), 0,
                                   stream);
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_ends_pike_settle_rocm_kernel_,
                                           sz_regex_grid_rocm_(records), walk_arguments, 0, stream);
    }
    round->gate = STRINGZILLA_NULL;
    if (status == sz_success_k)
        status = sz_fill_rocm_(round->counters + sz_regex_captures_paused_counter_simt_k, 2 * sizeof(sz_u32_t), 0,
                               stream);
    round->walks_count = pike_walks, round->walk_bytes = arena->pike_bytes;
    return status;
}

/** Points @p round at segment @p segment of the workspace @p arena lays out: its slots, the extent
 *  the plan kernel settles them to, and its own block of arrays. */
STRINGZILLA_INLINE void sz_regex_segment_rocm_(sz_regex_round_simt_t *round, sz_regex_arena_rocm_t const *arena,
                                               sz_size_t segment) {
    sz_ptr_t const own = arena->block + arena->segment_blocks + segment * arena->segment_bytes;
    round->segment = segment, round->segment_begin = segment * arena->segment_slots;
    round->extent = (sz_regex_extent_simt_t const *)(arena->block + arena->extents) + segment;
    round->rounds = sz_regex_rounds_count_simt_(arena->chunks);
    round->entries = (sz_u32_t *)(own + arena->entries);
    round->chunk_offsets = (sz_size_t *)(own + arena->chunk_offsets);
    round->chunk_kept = (sz_size_t *)(own + arena->chunk_kept);
    round->chunk_sums = (sz_size_t *)(own + arena->chunk_sums);
    round->chunk_covers = (sz_size_t *)(own + arena->chunk_covers);
    round->chunk_haystacks = (sz_size_t *)(own + arena->chunk_haystacks);
    round->frontiers = (sz_regex_frontier_simt_t *)(own + arena->frontiers);
    round->compositions = (sz_regex_composition_simt_t *)(own + arena->compositions);
    round->compositions_next = (sz_regex_composition_simt_t *)(own + arena->compositions_next);
    round->starts = (sz_u64_t *)(own + arena->starts);
    round->checkpoints = (sz_regex_checkpoint_simt_t *)(own + arena->checkpoints);
}

/** Sweeps level @p level's lookbehind passes over the segments left to right when @p behind, else
 *  its lookahead passes right to left, each over the lower levels' table, handing their sets on. */
STRINGZILLA_INLINE sz_status_t sz_regex_handoffs_rocm_(sz_regex_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                       sz_regex_arena_rocm_t const *arena, sz_u32_t level,
                                                       sz_bool_t behind, sz_stream_t stream) {
    sz_u32_t negated;
    sz_size_t step;
    sz_status_t status = sz_success_k;
    if (!(sz_regex_members_simt_(engine, level, behind, &negated) & ~sz_regex_singles_simt_(engine))) return status;
    for (step = 0; status == sz_success_k && step != arena->segments; ++step) {
        sz_regex_segment_rocm_(round, arena, behind ? step : arena->segments - 1 - step);
        status = sz_regex_looks_rocm_(engine, haystacks, round, arena, level - 1, stream);
        if (status == sz_success_k)
            status = sz_regex_passes_rocm_(engine, haystacks, round, arena, level, behind, sz_false_k, stream);
    }
    return status;
}

/**
 *  @brief Launches the whole call on @p stream over the segments @p workspace holds: the device
 *      writes each segment's extent, and the segments past the corpus retire there.
 *
 *  The lookaround passes hand sets across segments over lower levels' tables, so they sweep first,
 *  lookbehinds left to right and lookaheads right to left, then fill the table over the whole
 *  corpus, which is the window every walk reads. A start-finding walk primes each chunk from the
 *  one right of it, so the segments past the first prime right to left once, leaving each
 *  segment's edge for the one before it. Then each segment marks, walks, chains and stores what
 *  @p round asks, left to right, its carry handing the next where its straddling haystack resumes.
 *  End walks without links take one candidate per thread, listed first.
 */
STRINGZILLA_INLINE sz_status_t sz_regex_rounds_rocm_(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_ptr_t const block = (sz_ptr_t)workspace;
    sz_regex_arena_rocm_t arena = sz_regex_arena_fit_rocm_(engine, workspace_bytes);
    sz_size_t const slots = arena.segment_slots, segments = arena.segments;
    sz_bool_t const folded = (sz_bool_t)(engine->case_sensitivity != sz_cased_k);
    sz_u32_t const levels = sz_regex_levels_simt_(engine);
    sz_size_t const walks_bytes = arena.segment_blocks - arena.walks;
    sz_size_t const pike_walks = sz_min_of_two(walks_bytes / arena.pike_bytes, arena.chunks);
    sz_size_t const positions_walks = arena.positions_bytes
                                          ? sz_min_of_two(walks_bytes / arena.positions_bytes, arena.chunks)
                                          : arena.chunks;
    sz_size_t const stride = sz_regex_stride_(engine->classes_count, engine->lookarounds_count);
    sz_regex_engine_t launched_engine = sz_regex_engine_on_device_(engine);
    sz_u32_t const *const images = sz_regex_images_rocm_(&launched_engine);
    sz_strings_view_t launched_haystacks = *haystacks;
    sz_size_t segment, step, shared_bytes, segment_slots = slots, segments_count = segments;
    sz_size_t *overflow = round->overflow;
    sz_regex_extent_simt_t *extents = (sz_regex_extent_simt_t *)(block + arena.extents);
    void *round_arguments[1], *walk_arguments[3], *chain_arguments[2], *plan_arguments[5], *budget_arguments[4];
    sz_size_t candidates = arena.candidates;
    unsigned const grid = sz_regex_grid_rocm_(arena.chunks);
    sz_u32_t level, lookaround;
    sz_status_t status;
    arena.block = block;

    round->reverse_images = images;
    round->forward_images = images +
                            sz_regex_images_bytes_(stride, 1 + sz_regex_priming_states_simt_k) / sizeof(sz_u32_t);
    round->plan = (sz_size_t *)(block + arena.plan), round->gate = STRINGZILLA_NULL;
    round->edges = (sz_u32_t *)(block + arena.edges);
    round->carry = (sz_regex_carry_simt_t *)(block + arena.carry);
    round->counters = (sz_u32_t *)(block + arena.counters), round->flags = (sz_u32_t *)(block + arena.flags);
    round->scan_chain = (sz_size_t *)(block + arena.scan_chain);
    round->scan_states = (sz_u64_t *)(block + arena.scan_states), round->scans = 0;
    round->handoffs = (sz_u64_t *)(block + arena.handoffs);
    round->undecided = (sz_regex_undecided_simt_t *)(block + arena.undecided);
    round->affines = (sz_regex_affine_simt_t *)(block + arena.affines);
    round->affines_next = (sz_regex_affine_simt_t *)(block + arena.affines_next);
    round->looks.table = engine->lookarounds_count ? (sz_u32_t *)(block + arena.looks) : STRINGZILLA_NULL;
    round->looks.refused = round->counters + sz_regex_refused_counter_simt_k, round->looks.mask = arena.looks_mask;
    round->looks.begin = 0, round->looks.end = arena.looks_mask + 1, round->set_words = arena.set_words;
    round->body = sz_regex_none_simt_k;
    round->bodies_begin = engine->bodies_begin;
    round->captures_entries = round->offsets || round->rows_offsets || !engine->forward_rows ? engine->captures_entries
                                                                                             : 0;
    round->bodies_count = engine->nfa_states_count - round->bodies_begin;
    round->slots = (sz_u32_t *)(block + arena.slots), round->links_list = (sz_u32_t *)(block + arena.links_list);
    round->nexts = (sz_u32_t *)(block + arena.nexts), round->exits = (sz_u32_t *)(block + arena.exits);
    round->exits_next = (sz_u32_t *)(block + arena.exits_next), round->keep = (sz_u32_t *)(block + arena.keep);
    // Kept flags reuse the links' list, and drifts the exits, both dead once the chain is doubled.
    round->kept = round->links_list, round->drifts = (sz_size_t *)round->exits;
    round->results = (sz_regex_result_simt_t *)(block + arena.results);
    round->links = (sz_regex_result_simt_t *)(block + arena.links);
    round->links_next = (sz_regex_result_simt_t *)(block + arena.links_next);
    round->walks = (sz_u8_t *)(block + arena.walks), round->pike_slots = arena.pike_slots;
    // The host fills every size from the capacity, which each kernel settles from the plan.
    round->chunk_shift = sz_size_log2i_nonzero(sz_regex_chunk_slots_simt_k);
    round->step = 0, round->storing = 0;
    round->forward_cells = engine->forward_states_count * (sz_u32_t)stride;
    round->reverse_cells = engine->reverse_states_count * (sz_u32_t)stride;
    round->staged_cells = sz_max_of_two(round->forward_cells, round->reverse_cells);
    for (lookaround = 0; lookaround != engine->lookarounds_count; ++lookaround)
        round->staged_cells = sz_max_of_two(
            round->staged_cells,
            sz_regex_body_reach_simt_(engine, lookaround, STRINGZILLA_NULL) * (engine->classes_count + 1));
    round->staged_cells = sz_min_of_two(round->staged_cells, (sz_u32_t)sz_regex_staged_cells_simt_k);
    shared_bytes = sz_regex_staged_bytes_simt_(engine, round->staged_cells);
    walk_arguments[0] = &launched_engine, walk_arguments[1] = &launched_haystacks, walk_arguments[2] = round;
    chain_arguments[0] = &launched_haystacks, chain_arguments[1] = round;
    round_arguments[0] = round;
    plan_arguments[0] = &launched_haystacks, plan_arguments[1] = &extents, plan_arguments[2] = &segment_slots;
    plan_arguments[3] = &segments_count, plan_arguments[4] = &overflow;
    budget_arguments[0] = round, budget_arguments[1] = &extents, budget_arguments[2] = &segments_count;
    budget_arguments[3] = &candidates;
    sz_regex_segment_rocm_(round, &arena, 0);

    // The extents come first; the plan and the carry, the ticket counter and both buffers of tile
    // states start clear.
    status = sz_fill_rocm_(round->plan, sz_regex_plan_words_simt_k * sizeof(sz_size_t), 0, stream);
    if (status == sz_success_k)
        status = sz_regex_launch_rocm_((void const *)sz_regex_plan_rocm_kernel_, sz_regex_grid_rocm_(segments),
                                       plan_arguments, 0, stream);
    if (status == sz_success_k) status = sz_fill_rocm_(round->carry, sizeof(sz_regex_carry_simt_t), 0, stream);
    if (status == sz_success_k) status = sz_fill_rocm_(round->scan_chain, arena.handoffs - arena.scan_chain, 0, stream);

    // Each level's passes hand sets across segments over lower levels' tables, so they sweep first.
    for (level = 1; status == sz_success_k && segments > 1 && level <= levels; ++level) {
        status = sz_regex_handoffs_rocm_(engine, haystacks, round, &arena, level, sz_true_k, stream);
        if (status == sz_success_k)
            status = sz_regex_handoffs_rocm_(engine, haystacks, round, &arena, level, sz_false_k, stream);
    }
    for (segment = 0; status == sz_success_k && levels && segment != segments; ++segment) {
        sz_regex_segment_rocm_(round, &arena, segment);
        status = sz_regex_looks_rocm_(engine, haystacks, round, &arena, levels, stream);
    }
    // Priming reads each segment's right neighbour, so the segments past the first prime right to
    // left; literal prefixes mark candidates without priming.
    for (segment = segments; status == sz_success_k && !engine->prefixes && segment-- > 1;) {
        sz_regex_segment_rocm_(round, &arena, segment);
        status = sz_regex_prime_segment_rocm_(engine, haystacks, round, &arena, stream);
    }

    for (segment = 0; status == sz_success_k && segment != segments; ++segment) {
        sz_size_t *chunk_offsets, *chunk_kept, *chunk_sums, *chunk_covers;
        sz_regex_segment_rocm_(round, &arena, segment);
        chunk_offsets = round->chunk_offsets, chunk_kept = round->chunk_kept;
        chunk_sums = round->chunk_sums, chunk_covers = round->chunk_covers;
        // A DFA's entries stay in each segment's own block, while positions hand their sets through
        // arrays every segment reuses, so they prime again.
        if (!engine->prefixes && (segment == 0 || !engine->reverse_rows))
            status = sz_regex_prime_segment_rocm_(engine, haystacks, round, &arena, stream);

        // The links' counters and doubling flags, the two things a segment reads before writing.
        if (status == sz_success_k)
            status = sz_fill_rocm_(round->counters, arena.scan_chain - arena.counters, 0, stream);
        if (status == sz_success_k && !engine->reverse_rows) {
            round->walks_count = positions_walks, round->walk_bytes = arena.positions_bytes;
            status = sz_regex_launch_rocm_(
                folded ? (void const *)sz_regex_mark_positions_folded_rocm_kernel_
                       : (void const *)sz_regex_mark_positions_rocm_kernel_,
                (unsigned)sz_size_divide_round_up(positions_walks, sz_regex_threads_per_block_simt_k), walk_arguments,
                0, stream);
        }
        else if (status == sz_success_k && engine->prefixes)
            status = sz_regex_launch_rocm_((void const *)sz_regex_mark_prefixes_rocm_kernel_, grid, walk_arguments, 0,
                                           stream);
        else if (status == sz_success_k)
            status = sz_regex_launch_rocm_(
                folded ? (void const *)sz_regex_mark_folded_rocm_kernel_ : (void const *)sz_regex_mark_rocm_kernel_,
                grid, walk_arguments, shared_bytes + (folded ? 0 : sz_regex_staged_text_bytes_simt_k), stream);
        if (status == sz_success_k)
            status = sz_regex_scan_rocm_(round, chunk_offsets, arena.chunks + 1, STRINGZILLA_NULL,
                                         (void const *)sz_regex_scan_bounded_rocm_kernel_, stream);
        // Candidates past the budget overflow, retiring this segment and every later one.
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_budget_rocm_kernel_, 1, budget_arguments, 0, stream);
        if (status == sz_success_k && !engine->forward_rows) {
            round->walks_count = pike_walks, round->walk_bytes = arena.pike_bytes;
            status = sz_regex_launch_rocm_((void const *)sz_regex_list_rocm_kernel_, grid, round_arguments, 0, stream);
            if (status == sz_success_k)
                status = sz_regex_ends_pike_slides_rocm_(engine, haystacks, round, &arena, pike_walks, stream);
        }
        else if (status == sz_success_k) {
            status = sz_regex_launch_rocm_((void const *)sz_regex_ends_rocm_kernel_, grid, walk_arguments, shared_bytes,
                                           stream);
            if (status == sz_success_k)
                status = sz_regex_launch_rocm_((void const *)sz_regex_links_rocm_kernel_, grid, walk_arguments,
                                               shared_bytes, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_rocm_(folded ? (void const *)sz_regex_continue_folded_rocm_kernel_
                                                      : (void const *)sz_regex_continue_rocm_kernel_,
                                               grid, walk_arguments, shared_bytes, stream);
        }
        for (step = 0; status == sz_success_k && engine->forward_rows && step != round->rounds; ++step) {
            round->step = step;
            status = sz_regex_launch_rocm_((void const *)sz_regex_links_double_rocm_kernel_, grid, round_arguments, 0,
                                           stream);
        }
        if (status == sz_success_k && engine->forward_rows && folded)
            status = sz_regex_retries_rocm_(engine, haystacks, round, &arena, stream);
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_chain_rocm_kernel_, grid, chain_arguments, 0, stream);
        for (step = 0; status == sz_success_k && step != round->rounds; ++step) {
            round->step = step;
            status = sz_regex_launch_rocm_((void const *)sz_regex_double_rocm_kernel_,
                                           sz_regex_grid_rocm_(arena.candidates), round_arguments, 0, stream);
        }
        round->storing = 0;
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_sweep_rocm_kernel_, grid, chain_arguments, 0, stream);
        if (status == sz_success_k)
            status = sz_regex_scan_rocm_(round, chunk_kept, arena.chunks + 1, STRINGZILLA_NULL,
                                         (void const *)sz_regex_scan_rocm_kernel_, stream);
        if (status == sz_success_k && (round->offsets || round->rows_offsets))
            status = sz_regex_captures_rocm_(engine, haystacks, round, &arena, stream);

        // A rewrite or an extraction runs on the walks between the counting sweep and the storing
        // one, which moves the carry's last match on.
        round->walks_count = pike_walks, round->walk_bytes = arena.pike_bytes;
        if (status == sz_success_k && round->offsets) {
            unsigned const walks_grid = (unsigned)sz_size_divide_round_up(pike_walks,
                                                                          sz_regex_threads_per_block_simt_k);
            status = sz_regex_launch_rocm_((void const *)sz_regex_expand_rocm_kernel_, walks_grid, walk_arguments,
                                           sz_regex_staged_bytes_simt_k, stream);
            if (status == sz_success_k)
                status = sz_fill_rocm_(chunk_covers, (arena.chunks + 1) * sizeof(sz_size_t), 0, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_rocm_((void const *)sz_regex_drift_rocm_kernel_, grid, round_arguments, 0,
                                               stream);
            if (status == sz_success_k)
                status = sz_regex_scan_rocm_(round, chunk_sums, arena.chunks + 1, STRINGZILLA_NULL,
                                             (void const *)sz_regex_scan_rocm_kernel_, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_rocm_((void const *)sz_regex_rewrite_rocm_kernel_, walks_grid, walk_arguments,
                                               sz_regex_staged_bytes_simt_k, stream);
        }
        if (status == sz_success_k && round->rows_offsets) {
            unsigned const walks_grid = (unsigned)sz_size_divide_round_up(pike_walks,
                                                                          sz_regex_threads_per_block_simt_k);
            status = sz_regex_scan_rocm_(round, chunk_sums, arena.chunks + 1, STRINGZILLA_NULL,
                                         (void const *)sz_regex_scan_rocm_kernel_, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_rocm_((void const *)sz_regex_firsts_rocm_kernel_, walks_grid, walk_arguments,
                                               sz_regex_staged_bytes_simt_k, stream);
            if (status == sz_success_k)
                status = sz_regex_scan_rocm_(round, chunk_covers, arena.chunks + 1, STRINGZILLA_NULL,
                                             (void const *)sz_regex_scan_rocm_kernel_, stream);
            if (status == sz_success_k)
                status = sz_regex_launch_rocm_((void const *)sz_regex_rows_rocm_kernel_, walks_grid, walk_arguments,
                                               sz_regex_staged_bytes_simt_k, stream);
        }
        round->storing = 1;
        if (status == sz_success_k)
            status = sz_regex_launch_rocm_((void const *)sz_regex_sweep_rocm_kernel_, grid, chain_arguments, 0, stream);
        if (status == sz_success_k) {
            dim3 one, carry_block;
            one.x = 1, one.y = 1, one.z = 1;
            carry_block.x = sz_regex_carry_threads_per_block_simt_k, carry_block.y = 1, carry_block.z = 1;
            status = sz_launch_rocm_((void const *)sz_regex_carry_rocm_kernel_, one, carry_block, chain_arguments, 0,
                                     stream);
        }
    }
    return status;
}

#endif // STRINGZILLA_FAMILY_REGEX

/** Whether the engine and the haystacks the device verbs read are ones a kernel can address. */
STRINGZILLA_INLINE sz_bool_t sz_regex_resident_rocm_(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks) {
    return (sz_bool_t)(sz_memory_accessible_rocm_(engine->memory_device, engine->memory_bytes) &&
                       sz_strings_accessible_rocm_(haystacks));
}

/** Bytes of the workspace every verb of @p engine takes for @p haystacks_count haystacks spanning
 *  @p haystacks_bytes bytes together: fastest with a slot per byte and per haystack, smallest with
 *  a slot per haystack, past which the slots the bytes need count in the overflow word. */
STRINGZILLA_INLINE sz_status_t sz_regex_workspace_rocm_(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                        sz_size_t haystacks_bytes, sz_workspace_t *workspace) {
    sz_size_t const slots_count = haystacks_bytes + haystacks_count;
    if (!engine->memory) return sz_missing_kernel_k;
    if (!sz_memory_accessible_rocm_(engine->memory_device, engine->memory_bytes)) return sz_device_memory_mismatch_k;
    if (slots_count < haystacks_bytes) return sz_unexpected_dimensions_k;
    sz_workspace_fill_device_(workspace, sz_regex_arena_sized_rocm_(engine, slots_count).total,
                              sz_regex_arena_sized_rocm_(engine, haystacks_count).total, 0);
    return sz_success_k;
}

/** Refuses, before any launch, a null @p overflow, or a @p workspace null, misaligned or too short
 *  for a slot per haystack, and either of them where the device cannot reach it. */
STRINGZILLA_INLINE sz_status_t sz_regex_workspace_check_rocm_(sz_regex_engine_t const *engine,
                                                              sz_strings_view_t const *haystacks, sz_size_t *overflow,
                                                              void *workspace, sz_size_t workspace_bytes) {
    if (!engine->memory) return sz_missing_kernel_k;
    sz_regex_arena_rocm_t arena;
    if (!overflow || !workspace) return sz_unexpected_dimensions_k;
    arena = sz_regex_arena_fit_rocm_(engine, workspace_bytes);
    if (arena.chunks * arena.segments * sz_regex_chunk_slots_simt_k < haystacks->count)
        return sz_unexpected_dimensions_k;
    if (!sz_memory_accessible_rocm_(overflow, sizeof(sz_size_t)) ||
        !sz_memory_accessible_rocm_(workspace, workspace_bytes))
        return sz_device_memory_mismatch_k;
    if ((sz_size_t)workspace % sz_default_alignment_k) return sz_misaligned_k;
    return sz_success_k;
}

#pragma endregion Host Plumbing

#pragma region Construction

/** Compiles @p patterns on the caller's current device, as @ref sz_regex_engine_init_rocm does. */
STRINGZILLA_INLINE sz_status_t sz_regex_engine_init_scoped_rocm_(sz_regex_engine_t *engine,
                                                                 sz_strings_view_t const *patterns,
                                                                 sz_case_sensitivity_t case_sensitivity,
                                                                 sz_size_t *malformed_index, sz_size_t matches_budget,
                                                                 sz_allocator_t *allocator, sz_stream_t stream) {
    sz_regex_engine_t built;
    sz_allocator_t host;
    sz_status_t status;
    memset(&built, 0, sizeof(built));
    if (!sz_device_multiprocessors_rocm_()) return sz_missing_gpu_k;
    if (allocator) host = *allocator;
    else if ((status = sz_allocator_init_heap(&host)) != sz_success_k) return status;
    status = sz_regex_engine_compile_(&built, patterns, case_sensitivity, malformed_index, sz_cap_rocm_k, &host,
                                      sz_regex_reverse_budget_k, sz_regex_forward_budget_k,
                                      1 + sz_regex_priming_states_simt_k,
                                      matches_budget ? matches_budget : sz_regex_gpu_matches_budget_default_k, stream);
    if (status != sz_success_k) return status;
    sz_regex_images_write_rocm_(&built);
    status = sz_engine_mirror_rocm_(built.memory, built.memory_bytes, &built.memory_device, stream);
    if (status == sz_success_k && built.bodies) {
        // The bodies hold pointers to their rows, so the device copy gets its own moved ones.
        sz_regex_body_t bodies[sz_regex_lookarounds_limit_k];
        status = sz_copy_rocm_((void *)sz_regex_engine_on_device_(&built).bodies, bodies,
                               sz_regex_bodies_on_device_(&built, bodies), stream);
        // The moved bodies live on this frame and a refusal frees the block the mirror reads.
        sz_status_t const joined = sz_stream_synchronize_rocm_(stream);
        if (status == sz_success_k) status = joined;
        if (status != sz_success_k)
            sz_free_device_rocm_(built.memory_device, built.memory_bytes, STRINGZILLA_NULL, stream);
    }
    if (status != sz_success_k) sz_regex_engine_free_(&built, stream);
    else *engine = built;
    return status;
}

#pragma endregion Construction

#pragma region Verbs

/** Clears a round's outputs, which each verb then sets for itself, and points it at @p overflow. */
STRINGZILLA_INLINE void sz_regex_round_init_rocm_(sz_regex_round_simt_t *round, sz_size_t *overflow) {
    memset(round, 0, sizeof(*round));
    round->pattern_index = STRINGZILLA_SIZE_MAX, round->overflow = overflow;
}

#if STRINGZILLA_FAMILY_REGEX
STRINGZILLA_INLINE sz_status_t sz_regex_contains_scoped_rocm_(sz_regex_engine_t const *engine,
                                                              sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                              sz_size_t *overflow, void *workspace,
                                                              sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_status_t status = sz_regex_workspace_check_rocm_(engine, haystacks, overflow, workspace, workspace_bytes);
    if (status != sz_success_k) return status;
    if (!haystacks->count) return sz_fill_rocm_(overflow, sizeof(sz_size_t), 0, stream);
    if (haystacks->layout == sz_strings_accessor_k || !sz_regex_resident_rocm_(engine, haystacks) ||
        !sz_memory_accessible_rocm_(contained, sz_size_divide_round_up(haystacks->count, 8)))
        return sz_device_memory_mismatch_k;
    // The storing sweep only ever sets bits, so the bitmap starts clear, its tail bits included.
    status = sz_fill_rocm_(contained, sz_size_divide_round_up(haystacks->count, 8), 0, stream);
    if (status != sz_success_k) return status;
    sz_regex_round_init_rocm_(&round, overflow);
    round.contained = contained;
    return sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, stream);
}

STRINGZILLA_INLINE sz_status_t sz_regex_counts_scoped_rocm_(sz_regex_engine_t const *engine,
                                                            sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                            sz_size_t counts_stride, sz_size_t *overflow,
                                                            void *workspace, sz_size_t workspace_bytes,
                                                            sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_size_t haystacks_count = haystacks->count, *edges;
    unsigned grid;
    void *arguments[4];
    sz_status_t status;
    sz_size_t counts_stride_entries;
    sz_status_t const strided = sz_stride_entries_(counts_stride, sizeof(sz_size_t), 1, &counts_stride_entries);
    if (strided != sz_success_k) return strided;
    status = sz_regex_workspace_check_rocm_(engine, haystacks, overflow, workspace, workspace_bytes);
    if (status != sz_success_k) return status;
    if (!haystacks->count) return sz_fill_rocm_(overflow, sizeof(sz_size_t), 0, stream);
    sz_size_t const counts_entries = sz_size_saturating_add(
        sz_size_saturating_mul(haystacks->count - 1, counts_stride_entries), 1);
    if (counts_entries > STRINGZILLA_SIZE_MAX / sizeof(sz_size_t)) return sz_unexpected_dimensions_k;
    if (haystacks->layout == sz_strings_accessor_k || !sz_regex_resident_rocm_(engine, haystacks) ||
        !sz_memory_accessible_rocm_(counts, counts_entries * sizeof(sz_size_t)))
        return sz_device_memory_mismatch_k;
    sz_regex_round_init_rocm_(&round, overflow);
    round.counts = counts, round.counts_stride = counts_stride_entries;
    status = sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, stream);
    if (status != sz_success_k) return status;
    // The sweeps left running totals, which two launches of one grid difference,
    // the results being dead by now.
    grid = sz_regex_grid_rocm_(haystacks_count), edges = (sz_size_t *)round.results;
    arguments[0] = &counts, arguments[1] = &counts_stride_entries;
    arguments[2] = &haystacks_count, arguments[3] = &edges;
    status = sz_regex_launch_rocm_((void const *)sz_regex_counts_edges_rocm_kernel_, grid, arguments, 0, stream);
    if (status != sz_success_k) return status;
    return sz_regex_launch_rocm_((void const *)sz_regex_counts_rocm_kernel_, grid, arguments, 0, stream);
}

STRINGZILLA_INLINE sz_status_t sz_regex_find_scoped_rocm_(sz_regex_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                          sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                          sz_size_t *overflow, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_status_t status = sz_regex_workspace_check_rocm_(engine, haystacks, overflow, workspace, workspace_bytes);
    if (status != sz_success_k) return status;
    if (!haystacks->count) return sz_fill_rocm_(overflow, sizeof(sz_size_t), 0, stream);
    if (haystacks->layout == sz_strings_accessor_k || !sz_regex_resident_rocm_(engine, haystacks) ||
        !sz_memory_accessible_rocm_(
            matches_offsets, sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))) ||
        (matches_capacity &&
         !sz_memory_accessible_rocm_(matches, sz_size_saturating_mul(matches_capacity, sizeof(sz_match_t)))))
        return sz_device_memory_mismatch_k;
    sz_regex_round_init_rocm_(&round, overflow);
    round.matches = matches, round.matches_capacity = matches_capacity, round.matches_offsets = matches_offsets;
    return sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, stream);
}

STRINGZILLA_INLINE sz_status_t sz_regex_replace_scoped_rocm_(sz_regex_engine_t const *engine,
                                                             sz_strings_view_t const *haystacks,
                                                             sz_strings_view_t const *replacements, sz_ptr_t target,
                                                             sz_size_t target_capacity, sz_size_t *offsets,
                                                             sz_size_t *overflow, void *workspace,
                                                             sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_status_t status;
    if (!engine->memory) return sz_missing_kernel_k;
    if (replacements->count != engine->patterns_count) return sz_unexpected_dimensions_k;
    status = sz_regex_workspace_check_rocm_(engine, haystacks, overflow, workspace, workspace_bytes);
    if (status != sz_success_k) return status;
    if (!haystacks->count) return sz_fill_rocm_(overflow, sizeof(sz_size_t), 0, stream);
    if (haystacks->layout == sz_strings_accessor_k || replacements->layout == sz_strings_accessor_k ||
        !sz_regex_resident_rocm_(engine, haystacks) || !sz_strings_accessible_rocm_(replacements) ||
        !sz_memory_accessible_rocm_(
            offsets, sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))) ||
        (target_capacity && !sz_memory_accessible_rocm_(target, target_capacity)))
        return sz_device_memory_mismatch_k;
    sz_regex_round_init_rocm_(&round, overflow);
    round.replacements = *replacements, round.target = target, round.target_capacity = target_capacity;
    round.offsets = offsets;
    return sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, stream);
}

STRINGZILLA_INLINE sz_status_t sz_regex_extract_scoped_rocm_(sz_regex_engine_t const *engine,
                                                             sz_strings_view_t const *haystacks,
                                                             sz_size_t pattern_index, sz_match_t *groups,
                                                             sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                             sz_size_t *overflow, void *workspace,
                                                             sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_status_t status;
    if (!engine->memory) return sz_missing_kernel_k;
    if (pattern_index >= engine->patterns_count) return sz_unexpected_dimensions_k;
    status = sz_regex_workspace_check_rocm_(engine, haystacks, overflow, workspace, workspace_bytes);
    if (status != sz_success_k) return status;
    if (!haystacks->count) return sz_fill_rocm_(overflow, sizeof(sz_size_t), 0, stream);
    if (haystacks->layout == sz_strings_accessor_k || !sz_regex_resident_rocm_(engine, haystacks) ||
        !sz_memory_accessible_rocm_(
            groups_offsets, sz_size_saturating_mul(sz_size_saturating_add(haystacks->count, 1), sizeof(sz_size_t))) ||
        (groups_capacity &&
         !sz_memory_accessible_rocm_(groups, sz_size_saturating_mul(groups_capacity, sizeof(sz_match_t)))))
        return sz_device_memory_mismatch_k;
    sz_regex_round_init_rocm_(&round, overflow);
    round.pattern_index = pattern_index, round.rows = groups, round.rows_capacity = groups_capacity;
    round.rows_offsets = groups_offsets;
    return sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, stream);
}
#endif // STRINGZILLA_FAMILY_REGEX

#pragma endregion Verbs

/*  Each export makes the stream's device current around its helper, and restores the caller's. */

#if STRINGZILLA_FAMILY_REGEX
STRINGZILLA_API sz_status_t sz_regex_engine_init_rocm(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                      sz_case_sensitivity_t case_sensitivity,
                                                      sz_size_t *malformed_index, sz_size_t matches_budget,
                                                      sz_allocator_t *allocator, sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_engine_init_scoped_rocm_(engine, patterns, case_sensitivity, malformed_index, matches_budget,
                                               allocator, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_regex_workspace_rocm(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                    sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                    sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_workspace_rocm_(engine, haystacks_count, haystacks_bytes, workspace);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_regex_contains_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_contains_scoped_rocm_(engine, haystacks, contained, overflow, workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_regex_counts_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                 sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                 void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_counts_scoped_rocm_(engine, haystacks, counts, counts_stride, overflow, workspace,
                                          workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_regex_find_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                               sz_match_t *matches, sz_size_t matches_capacity,
                                               sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                               sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_find_scoped_rocm_(engine, haystacks, matches, matches_capacity, matches_offsets, overflow,
                                        workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_regex_replace_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_strings_view_t const *replacements, sz_ptr_t target,
                                                  sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_replace_scoped_rocm_(engine, haystacks, replacements, target, target_capacity, offsets, overflow,
                                           workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_regex_extract_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_size_t pattern_index, sz_match_t *groups,
                                                  sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                  sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                  sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_extract_scoped_rocm_(engine, haystacks, pattern_index, groups, groups_capacity, groups_offsets,
                                           overflow, workspace, workspace_bytes, stream);
    sz_device_leave_rocm_(caller);
    return status;
}
#endif // STRINGZILLA_FAMILY_REGEX

#endif // STRINGZILLA_TARGET_ROCM

#if defined(__cplusplus)
} // extern "C"
#endif
#endif // STRINGZILLA_ARCH_ROCM_
#endif // STRINGZILLA_REGEX_ROCM_CUH_
