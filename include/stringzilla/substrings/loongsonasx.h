/**
 *  @file include/stringzilla/substrings/loongsonasx.h
 *  @author Ash Vardanian
 *  @date October 8, 2026
 *  @brief LoongArch LASX backend for multi-pattern search: root skips via the LASX byte-set search.
 *
 *  The transition stays scalar: a data-dependent chase has no vector form that beats eight scalar
 *  chains. This tier replaces the text-side stages around it, through @ref sz_substrings_walks_t,
 *  and inherits every other stage from the serial one.
 *
 *  @sa c/stringzilla/substrings.h
 */
#ifndef STRINGZILLA_SUBSTRINGS_LOONGSONASX_H_
#define STRINGZILLA_SUBSTRINGS_LOONGSONASX_H_

#include "stringzilla/types.h" // `sz_size_t`

#if STRINGZILLA_ARCH_LOONGARCH64_
#if STRINGZILLA_ARCH_LOONGARCH64_LOONGSONASX_

#include "stringzilla/find/loongsonasx.h" // `sz_find_byteset_loongsonasx_`
#include "stringzilla/substrings/serial.h" // `sz_substrings_walks_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

#pragma region LASX

STRINGZILLA_INLINE sz_size_t sz_substrings_count_bytes_loongsonasx_(sz_substrings_engine_t const *engine,
                                                                    sz_cptr_t haystack, sz_size_t length) {
    if (sz_substrings_skipping_pays_(engine, haystack, length))
        return sz_substrings_count_skipping_(engine, haystack, length, &sz_find_byteset_loongsonasx_);
    return sz_substrings_count_bytes_serial_(engine, haystack, length);
}

/** Overlapping count of one haystack, skipping from the root wherever live bytes are sparse. */
STRINGZILLA_INLINE sz_size_t sz_substrings_count_bytes_loongsonasx(sz_substrings_engine_t const *engine,
                                                                   sz_cptr_t haystack, sz_size_t length) {
    return sz_substrings_count_bytes_loongsonasx_(engine, haystack, length);
}

STRINGZILLA_INLINE void sz_substrings_search_bytes_loongsonasx_(sz_substrings_engine_t const *engine,
                                                                sz_cptr_t haystack, sz_size_t length,
                                                                sz_substrings_report_order_t order,
                                                                sz_substrings_reporter_t reporter, void *context) {
    // One chain reports in ascending end order, which satisfies either order a consumer asks for.
    if (sz_substrings_skipping_pays_(engine, haystack, length))
        sz_substrings_search_skipping_(engine, haystack, length, reporter, context, &sz_find_byteset_loongsonasx_);
    else sz_substrings_search_bytes_serial_(engine, haystack, length, order, reporter, context);
}

/** Overlapping reports of one haystack, skipping from the root wherever live bytes are sparse. */
STRINGZILLA_INLINE void sz_substrings_search_bytes_loongsonasx(sz_substrings_engine_t const *engine, sz_cptr_t haystack,
                                                               sz_size_t length, sz_substrings_report_order_t order,
                                                               sz_substrings_reporter_t reporter, void *context) {
    sz_substrings_search_bytes_loongsonasx_(engine, haystack, length, order, reporter, context);
}

/** The LASX stages. */
STRINGZILLA_INLINE sz_substrings_walks_t sz_substrings_walks_loongsonasx_(void) {
    sz_substrings_walks_t walks;
    walks.count_bytes = &sz_substrings_count_bytes_loongsonasx_;
    walks.search_bytes = &sz_substrings_search_bytes_loongsonasx_;
    return walks;
}

#if STRINGZILLA_TARGET_LOONGSONASX
#if STRINGZILLA_FAMILY_SUBSTRINGS

STRINGZILLA_API sz_status_t sz_substrings_engine_init_loongsonasx(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream) {
    sz_unused_(haystacks_budget);
    return sz_substrings_engine_init_cpu_(engine, needles, case_sensitivity, overlap_policy, hot_states, matches_budget,
                                          sz_cap_loongsonasx_k, allocator, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_workspace_loongsonasx(sz_substrings_engine_t const *engine,
                                                                sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                                sz_workspace_t *workspace, sz_stream_t stream) {
    sz_unused_(haystacks_count), sz_unused_(haystacks_bytes);
    return sz_substrings_workspace_cpu_(engine, sz_cap_loongsonasx_k, workspace, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_contains_loongsonasx(sz_substrings_engine_t const *engine,
                                                               sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                               void *workspace, sz_size_t workspace_bytes,
                                                               sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (engine->capability != sz_cap_loongsonasx_k) return sz_device_code_mismatch_k;
    sz_substrings_walks_t const walks = sz_substrings_walks_loongsonasx_();
    return sz_substrings_contains_with_(engine, &walks, haystacks, contained, workspace, workspace_bytes);
}

STRINGZILLA_API sz_status_t sz_substrings_counts_loongsonasx(sz_substrings_engine_t const *engine,
                                                             sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                             sz_size_t counts_stride, sz_size_t *overflow,
                                                             void *workspace, sz_size_t workspace_bytes,
                                                             sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (engine->capability != sz_cap_loongsonasx_k) return sz_device_code_mismatch_k;
    sz_substrings_walks_t const walks = sz_substrings_walks_loongsonasx_();
    return sz_substrings_counts_with_(engine, &walks, haystacks, counts, counts_stride, overflow, workspace,
                                      workspace_bytes);
}

STRINGZILLA_API sz_status_t sz_substrings_search_loongsonasx(sz_substrings_engine_t const *engine,
                                                             sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                             sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                             sz_size_t *overflow, void *workspace,
                                                             sz_size_t workspace_bytes, sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (engine->capability != sz_cap_loongsonasx_k) return sz_device_code_mismatch_k;
    sz_substrings_walks_t const walks = sz_substrings_walks_loongsonasx_();
    return sz_substrings_search_with_(engine, &walks, haystacks, matches, matches_capacity, matches_offsets, overflow,
                                      workspace, workspace_bytes);
}

STRINGZILLA_API sz_status_t sz_substrings_replace_loongsonasx(sz_substrings_engine_t const *engine,
                                                              sz_strings_view_t const *haystacks,
                                                              sz_strings_view_t const *replacements, sz_ptr_t target,
                                                              sz_size_t target_capacity, sz_size_t *offsets,
                                                              sz_size_t *overflow, void *workspace,
                                                              sz_size_t workspace_bytes, sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (engine->capability != sz_cap_loongsonasx_k) return sz_device_code_mismatch_k;
    sz_substrings_walks_t const walks = sz_substrings_walks_loongsonasx_();
    return sz_substrings_replace_with_(engine, &walks, haystacks, replacements, target, target_capacity, offsets,
                                       overflow, workspace, workspace_bytes);
}

STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_loongsonasx(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    if (stream) return sz_device_memory_mismatch_k;
    if (engine->capability != sz_cap_loongsonasx_k) return sz_device_code_mismatch_k;
    sz_substrings_walks_t const walks = sz_substrings_walks_loongsonasx_();
    return sz_substrings_bm25_scores_with_(engine, &walks, haystacks, document_lengths, parameters, needle_weights,
                                           scores, scores_stride, workspace, workspace_bytes);
}

#pragma endregion LASX
#endif // STRINGZILLA_FAMILY_SUBSTRINGS

#endif // STRINGZILLA_TARGET_LOONGSONASX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_LOONGARCH64_LOONGSONASX_
#endif // STRINGZILLA_ARCH_LOONGARCH64_

#endif // STRINGZILLA_SUBSTRINGS_LOONGSONASX_H_
