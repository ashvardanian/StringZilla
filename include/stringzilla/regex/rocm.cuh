/**
 *  @file include/stringzilla/regex/rocm.cuh
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief ROCm host side of regular expressions: the steps and figures of the device that the
 *      launches of <tt>regex/kernels.cuh</tt> take, the kernels, and the @c _rocm exports.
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

#pragma region Host Plumbing

/** Chunks a segment spans on the current device, its resident threads. */
STRINGZILLA_INLINE sz_size_t sz_regex_resident_chunks_rocm_(void) {
    return sz_regex_segment_chunks_simt_(sz_device_multiprocessors_rocm_() *
                                         sz_device_threads_per_multiprocessor_rocm_());
}

/** @ref sz_regex_rounds_simt_ on the current device. */
STRINGZILLA_INLINE sz_status_t sz_regex_rounds_rocm_(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_regex_round_simt_t *round,
                                                     void *workspace, sz_size_t workspace_bytes,
                                                     sz_regex_entry_points_simt_t const *entry_points,
                                                     sz_stream_t stream) {
    return sz_regex_rounds_simt_(engine, haystacks, round, workspace, workspace_bytes, entry_points,
                                 sz_device_multiprocessors_rocm_(), sz_regex_resident_chunks_rocm_(), sz_fill_rocm_,
                                 sz_launch_rocm_, sz_launch_rocm_, stream);
}

#pragma endregion Host Plumbing

#pragma region Construction

/** Compiles @p patterns on the caller's current device, as @ref sz_regex_engine_init_rocm does. */
STRINGZILLA_INLINE sz_status_t sz_regex_engine_init_scoped_rocm_(sz_regex_engine_t *engine,
                                                                 sz_strings_view_t const *patterns,
                                                                 sz_case_sensitivity_t case_sensitivity,
                                                                 sz_size_t *malformed_index, sz_size_t matches_budget,
                                                                 sz_regex_entry_points_simt_t const *entry_points,
                                                                 sz_allocator_t *allocator, sz_stream_t stream) {
    sz_regex_engine_t built;
    sz_status_t status = sz_regex_engine_prepare_simt_(&built, patterns, case_sensitivity, malformed_index,
                                                       matches_budget, entry_points, allocator, stream);
    if (status != sz_success_k) return status;
    status = sz_engine_mirror_rocm_(&built.tables, stream);
    if (status == sz_success_k && built.bodies) {
        // The bodies hold pointers to their rows, so the device copy gets its own moved ones.
        sz_regex_body_t bodies[sz_regex_lookarounds_limit_k];
        status = sz_copy_rocm_((void *)sz_regex_engine_on_device_(&built).bodies, bodies,
                               sz_regex_bodies_on_device_(&built, bodies), stream);
        // The moved bodies live on this frame and a refusal frees the block the mirror reads.
        sz_status_t const joined = sz_stream_synchronize_rocm_(stream);
        if (status == sz_success_k) status = joined;
        if (status != sz_success_k)
            sz_free_device_rocm_(built.tables.device, built.tables.bytes, STRINGZILLA_NULL, stream);
    }
    if (status != sz_success_k) sz_regex_engine_free_(&built, stream);
    else *engine = built;
    return status;
}

#pragma endregion Construction

#pragma region Verbs

STRINGZILLA_INLINE sz_status_t sz_regex_contains_scoped_rocm_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_u1x8_t *contained, sz_size_t *overflow,
    void *workspace, sz_size_t workspace_bytes, sz_regex_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_status_t status = sz_regex_contains_prepare_simt_(
        engine, haystacks, contained, overflow, workspace, workspace_bytes, sz_regex_resident_chunks_rocm_(),
        sz_memory_accessible_rocm_, sz_strings_accessible_rocm_, &round);
    // The storing sweep only ever sets bits, so the bitmap starts clear, its tail bits included.
    if (status == sz_success_k && haystacks->count)
        status = sz_fill_rocm_(contained, sz_size_divide_round_up(haystacks->count, 8), 0, stream);
    if (status != sz_success_k) return status;
    return sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, entry_points, stream);
}

STRINGZILLA_INLINE sz_status_t sz_regex_counts_scoped_rocm_(sz_regex_engine_t const *engine,
                                                            sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                            sz_size_t counts_stride, sz_size_t *overflow,
                                                            void *workspace, sz_size_t workspace_bytes,
                                                            sz_regex_entry_points_simt_t const *entry_points,
                                                            sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_size_t haystacks_count = haystacks->count, *edges;
    sz_status_t status = sz_regex_counts_prepare_simt_(engine, haystacks, counts, counts_stride, overflow, workspace,
                                                       workspace_bytes, sz_regex_resident_chunks_rocm_(),
                                                       sz_memory_accessible_rocm_, sz_strings_accessible_rocm_, &round);
    if (status != sz_success_k) return status;
    status = sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, entry_points, stream);
    if (status != sz_success_k || !haystacks_count) return status;
    // The sweeps left running totals, which two launches of one grid difference,
    // the results being dead by now.
    edges = (sz_size_t *)round.results;
    void *arguments[] = {&counts, &round.counts_stride, &haystacks_count, &edges};
    unsigned const grid = sz_regex_grid_simt_(haystacks_count, sz_device_multiprocessors_rocm_());
    status = sz_regex_launch_simt_(entry_points->counts_edges, grid, arguments, 0, sz_launch_rocm_, stream);
    if (status != sz_success_k) return status;
    return sz_regex_launch_simt_(entry_points->counts, grid, arguments, 0, sz_launch_rocm_, stream);
}

STRINGZILLA_INLINE sz_status_t sz_regex_search_scoped_rocm_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_match_t *matches,
    sz_size_t matches_capacity, sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_regex_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_status_t const status = sz_regex_search_prepare_simt_(
        engine, haystacks, matches, matches_capacity, matches_offsets, overflow, workspace, workspace_bytes,
        sz_regex_resident_chunks_rocm_(), sz_memory_accessible_rocm_, sz_strings_accessible_rocm_, &round);
    if (status != sz_success_k) return status;
    return sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, entry_points, stream);
}

STRINGZILLA_INLINE sz_status_t sz_regex_replace_scoped_rocm_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_strings_view_t const *replacements,
    sz_ptr_t target, sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_regex_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_status_t const status = sz_regex_replace_prepare_simt_(
        engine, haystacks, replacements, target, target_capacity, offsets, overflow, workspace, workspace_bytes,
        sz_regex_resident_chunks_rocm_(), sz_memory_accessible_rocm_, sz_strings_accessible_rocm_, &round);
    if (status != sz_success_k) return status;
    return sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, entry_points, stream);
}

STRINGZILLA_INLINE sz_status_t sz_regex_extract_scoped_rocm_(
    sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks, sz_size_t pattern_index, sz_match_t *groups,
    sz_size_t groups_capacity, sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
    sz_size_t workspace_bytes, sz_regex_entry_points_simt_t const *entry_points, sz_stream_t stream) {
    sz_regex_round_simt_t round;
    sz_status_t const status = sz_regex_extract_prepare_simt_(
        engine, haystacks, pattern_index, groups, groups_capacity, groups_offsets, overflow, workspace, workspace_bytes,
        sz_regex_resident_chunks_rocm_(), sz_memory_accessible_rocm_, sz_strings_accessible_rocm_, &round);
    if (status != sz_success_k) return status;
    return sz_regex_rounds_rocm_(engine, haystacks, &round, workspace, workspace_bytes, entry_points, stream);
}

#pragma endregion Verbs

/*  Each export makes the stream's device current around its helper, and restores the caller's. */
#if STRINGZILLA_TARGET_ROCM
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

/** @ref sz_regex_whole_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_whole_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_whole_simt_(engine, haystacks, round);
}

/** @ref sz_regex_tighten_simt_ . */
static __global__ void __launch_bounds__(sz_regex_threads_per_block_simt_k)
    sz_regex_tighten_rocm_kernel_(sz_regex_engine_t engine, sz_strings_view_t haystacks, sz_regex_round_simt_t round) {
    if (!sz_regex_round_live_simt_(&round)) return;
    sz_regex_tighten_simt_(engine, haystacks, round);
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

/** The ROCm tier's entry points, staging text through registers. */
static sz_regex_entry_points_simt_t const sz_regex_entry_points_rocm_ = {
    (void const *)sz_regex_mark_rocm_kernel_,
    (void const *)sz_regex_scan_rocm_kernel_,
    (void const *)sz_regex_scan_bounded_rocm_kernel_,
    (void const *)sz_regex_plan_rocm_kernel_,
    (void const *)sz_regex_gate_rocm_kernel_,
    (void const *)sz_regex_budget_rocm_kernel_,
    (void const *)sz_regex_bound_rocm_kernel_,
    (void const *)sz_regex_bound_dfa_rocm_kernel_,
    (void const *)sz_regex_bound_pieces_rocm_kernel_,
    (void const *)sz_regex_bound_pieces_dfa_rocm_kernel_,
    (void const *)sz_regex_affine_rocm_kernel_,
    (void const *)sz_regex_affine_dfa_rocm_kernel_,
    (void const *)sz_regex_affine_double_rocm_kernel_,
    (void const *)sz_regex_looks_rocm_kernel_,
    (void const *)sz_regex_looks_dfa_rocm_kernel_,
    (void const *)sz_regex_singles_rocm_kernel_,
    (void const *)sz_regex_prime_rocm_kernel_,
    (void const *)sz_regex_prime_pieces_rocm_kernel_,
    (void const *)sz_regex_compose_rocm_kernel_,
    (void const *)sz_regex_compose_double_rocm_kernel_,
    (void const *)sz_regex_mark_prefixes_rocm_kernel_,
    (void const *)sz_regex_mark_folded_rocm_kernel_,
    (void const *)sz_regex_mark_positions_rocm_kernel_,
    (void const *)sz_regex_mark_positions_folded_rocm_kernel_,
    (void const *)sz_regex_list_rocm_kernel_,
    (void const *)sz_regex_ends_pike_rocm_kernel_,
    (void const *)sz_regex_ends_rocm_kernel_,
    (void const *)sz_regex_links_rocm_kernel_,
    (void const *)sz_regex_continue_rocm_kernel_,
    (void const *)sz_regex_continue_folded_rocm_kernel_,
    (void const *)sz_regex_links_double_rocm_kernel_,
    (void const *)sz_regex_retry_folded_rocm_kernel_,
    (void const *)sz_regex_retry_resume_rocm_kernel_,
    (void const *)sz_regex_retry_settle_rocm_kernel_,
    (void const *)sz_regex_whole_rocm_kernel_,
    (void const *)sz_regex_tighten_rocm_kernel_,
    (void const *)sz_regex_captures_plan_rocm_kernel_,
    (void const *)sz_regex_captures_chunks_rocm_kernel_,
    (void const *)sz_regex_captures_merge_rocm_kernel_,
    (void const *)sz_regex_ends_pike_intern_rocm_kernel_,
    (void const *)sz_regex_ends_pike_reach_rocm_kernel_,
    (void const *)sz_regex_ends_pike_chunks_rocm_kernel_,
    (void const *)sz_regex_ends_pike_compose_rocm_kernel_,
    (void const *)sz_regex_ends_pike_settle_rocm_kernel_,
    (void const *)sz_regex_chain_rocm_kernel_,
    (void const *)sz_regex_double_rocm_kernel_,
    (void const *)sz_regex_sweep_rocm_kernel_,
    (void const *)sz_regex_carry_rocm_kernel_,
    (void const *)sz_regex_counts_edges_rocm_kernel_,
    (void const *)sz_regex_counts_rocm_kernel_,
    (void const *)sz_regex_expand_rocm_kernel_,
    (void const *)sz_regex_drift_rocm_kernel_,
    (void const *)sz_regex_rewrite_rocm_kernel_,
    (void const *)sz_regex_firsts_rocm_kernel_,
    (void const *)sz_regex_rows_rocm_kernel_,
    1,
    sz_cap_rocm_k,
};

STRINGZILLA_API sz_status_t sz_regex_engine_init_rocm(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                      sz_case_sensitivity_t case_sensitivity, sz_size_t matches_budget,
                                                      sz_size_t *malformed_index, sz_allocator_t *allocator,
                                                      sz_stream_t stream) {
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_engine_init_scoped_rocm_(engine, patterns, case_sensitivity, malformed_index, matches_budget,
                                               &sz_regex_entry_points_rocm_, allocator, stream);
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
    status = sz_regex_workspace_simt_(engine, haystacks_count, haystacks_bytes, workspace,
                                      sz_regex_resident_chunks_rocm_(), sz_memory_accessible_rocm_);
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
    status = sz_regex_contains_scoped_rocm_(engine, haystacks, contained, overflow, workspace, workspace_bytes,
                                            &sz_regex_entry_points_rocm_, stream);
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
                                          workspace_bytes, &sz_regex_entry_points_rocm_, stream);
    sz_device_leave_rocm_(caller);
    return status;
}

STRINGZILLA_API sz_status_t sz_regex_search_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                 sz_match_t *matches, sz_size_t matches_capacity,
                                                 sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                 sz_size_t workspace_bytes, sz_stream_t stream) {
    if (engine->capability != sz_cap_rocm_k) return sz_device_code_mismatch_k;
    int caller = 0;
    sz_status_t status = sz_device_enter_rocm_(stream, &caller);
    if (status != sz_success_k) return status;
    status = sz_regex_search_scoped_rocm_(engine, haystacks, matches, matches_capacity, matches_offsets, overflow,
                                          workspace, workspace_bytes, &sz_regex_entry_points_rocm_, stream);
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
                                           workspace, workspace_bytes, &sz_regex_entry_points_rocm_, stream);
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
                                           overflow, workspace, workspace_bytes, &sz_regex_entry_points_rocm_, stream);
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
