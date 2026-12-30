/**
 *  @file src/parallel.h
 *  @author Ash Vardanian
 *  @date September 30, 2026
 *  @brief Tile-parallel execution for StringZilla language bindings.
 *
 *  Compiled into the Python and Node extensions, never into the libraries.
 *  Each platform's own pool runs the tiles, so no binding ships a @c libomp.
 */
#ifndef STRINGZILLA_PARALLEL_H_
#define STRINGZILLA_PARALLEL_H_

#include "stringzilla/levenshtein.h"  // `sz_levenshtein_engine_t`
#include "stringzilla/ngrams.h"       // `sz_ngrams_engine_t`
#include "stringzilla/regex.h"        // `sz_regex_engine_t`
#include "stringzilla/subdocuments.h" // `sz_subdocuments_engine_t`
#include "stringzilla/substrings.h"   // `sz_substrings_engine_t`

#ifdef __cplusplus
extern "C" {
#endif

/**
 *  @brief Work for one tile. Must be reentrant and confine writes to its own tile.
 *  @param[in] tile_index Zero-based index below the @c tile_count passed to the scheduler.
 *  @param[in] worker_index Zero-based index of the worker running the tile, held by no other
 *      worker of the same call, so it can pick per-worker scratch. It is below @c tile_count and
 *      the @c threads passed to the scheduler, or @c sz_parallel_concurrency when that is 0.
 *  @param[in] context Caller-owned state, shared unsynchronized across all tiles.
 *  @return @c sz_success_k, or a failure that stops every worker from claiming more tiles.
 */
typedef sz_status_t (*sz_tile_body_t)(sz_size_t tile_index, sz_size_t worker_index, void *context);

/** Logical processors this process's affinity mask allows, or 1 when undetectable. */
sz_size_t sz_parallel_concurrency(void);

/**
 *  @brief Run @p tile_count independent tiles, at most @p threads of them at a time.
 *
 *  Tiles are claimed from a shared counter, giving the dynamic scheduling uneven workloads need.
 *  @p threads of 0 means every processor in this process's affinity mask, and 1 runs the tiles
 *  inline on the calling thread with no pool involved. Returns once every worker stopped, after
 *  the first failure or when no tile is left. Bodies that never touch Python objects let the
 *  caller release the GIL around the call.
 *
 *  @return @c sz_success_k, or the first failure any tile returned.
 */
sz_status_t sz_parallel_for_tiles(sz_size_t tile_count, sz_size_t threads, sz_tile_body_t body, void *context);

/**
 *  @brief First item of tile @p tile_index, a multiple of @p granule or @p count past the last.
 *
 *  Every @p threads tiles cover half of what is left, so tiles start long and end short, and each
 *  start follows from its index alone. A tile ends where the next one starts, and @p threads times
 *  the bit width of @p count tiles cover every item; a body returns success for the empty ones.
 *  @p threads and @p granule must be positive.
 */
sz_size_t sz_parallel_tile_start(sz_size_t tile_index, sz_size_t threads, sz_size_t count, sz_size_t granule);

/** Where a batch verb runs: on a GPU stream, or on CPU threads when @c handle is null. */
typedef struct sz_stream_or_threads_t {
    sz_stream_t handle;

    /** The most threads a CPU call runs on, at least one. */
    sz_size_t threads;
} sz_stream_or_threads_t;

/*  Each is the verb it is named after, with its arguments in the same order, on every thread of
 *  `stream`. One thread, one string or a GPU stream makes it that verb's plain call. More split
 *  the strings, each worker on its own slot of `workspace`, which the matching `_workspace` sizes.
 *  Outputs are the same for any count, but a split batch ignores `order`, and the verbs that pack
 *  their rows walk the strings twice to fill them. */
#pragma region Batch Verbs

/** @copydoc sz_levenshtein_distances_workspace */
sz_status_t sz_parallel_levenshtein_distances_workspace(sz_levenshtein_engine_t const *engine,
                                                        sz_size_t candidates_count, sz_size_t candidates_bytes,
                                                        sz_workspace_t *workspace, sz_stream_or_threads_t stream);

/** @copydoc sz_ngrams_overlaps_workspace */
sz_status_t sz_parallel_ngrams_overlaps_workspace(sz_ngrams_engine_t const *engine, sz_size_t candidates_count,
                                                  sz_size_t candidates_bytes, sz_workspace_t *workspace,
                                                  sz_stream_or_threads_t stream);

/** @copydoc sz_ngrams_sketches_workspace */
sz_status_t sz_parallel_ngrams_sketches_workspace(sz_ngrams_engine_t const *engine, sz_size_t texts_count,
                                                  sz_size_t texts_bytes, sz_size_t slots, sz_workspace_t *workspace,
                                                  sz_stream_or_threads_t stream);

/** @copydoc sz_substrings_workspace */
sz_status_t sz_parallel_substrings_workspace(sz_substrings_engine_t const *engine, sz_size_t haystacks_count,
                                             sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                             sz_stream_or_threads_t stream);

/** @copydoc sz_regex_workspace */
sz_status_t sz_parallel_regex_workspace(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                        sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                        sz_stream_or_threads_t stream);

/** @copydoc sz_subdocuments_workspace */
sz_status_t sz_parallel_subdocuments_workspace(sz_subdocuments_engine_t const *engine, sz_size_t documents_count,
                                               sz_size_t documents_bytes, sz_workspace_t *workspace,
                                               sz_stream_or_threads_t stream);

/** @copydoc sz_levenshtein_distances */
sz_status_t sz_parallel_levenshtein_distances(sz_levenshtein_engine_t const *engine,
                                              sz_strings_view_t const *candidates, sz_size_t const *symbol_counts,
                                              sz_size_t const *order, sz_size_t bound, sz_size_t *distances,
                                              sz_size_t distances_stride, void *workspace, sz_size_t workspace_bytes,
                                              sz_stream_or_threads_t stream);

/** @copydoc sz_ngrams_overlaps */
sz_status_t sz_parallel_ngrams_overlaps(sz_ngrams_engine_t const *engine, sz_strings_view_t const *candidates,
                                        sz_f32_t radius, sz_f32_t *shares, sz_size_t shares_query_stride,
                                        sz_size_t shares_candidate_stride, void *workspace, sz_size_t workspace_bytes,
                                        sz_stream_or_threads_t stream);

/** @copydoc sz_ngrams_sketches */
sz_status_t sz_parallel_ngrams_sketches(sz_ngrams_engine_t const *engine, sz_strings_view_t const *texts,
                                        sz_size_t slots, sz_u8_t *sketches, sz_size_t sketches_stride, void *workspace,
                                        sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

/** @copydoc sz_substrings_contains */
sz_status_t sz_parallel_substrings_contains(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                            sz_u1x8_t *contained, void *workspace, sz_size_t workspace_bytes,
                                            sz_stream_or_threads_t stream);

/** @copydoc sz_substrings_counts */
sz_status_t sz_parallel_substrings_counts(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                          sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                          void *workspace, sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

/** @copydoc sz_substrings_search */
sz_status_t sz_parallel_substrings_search(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                          sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                          sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                          sz_stream_or_threads_t stream);

/** @copydoc sz_substrings_replace */
sz_status_t sz_parallel_substrings_replace(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                           sz_strings_view_t const *replacements, sz_ptr_t target,
                                           sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                           void *workspace, sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

/** @copydoc sz_substrings_bm25_scores */
sz_status_t sz_parallel_substrings_bm25_scores(sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks,
                                               sz_f32_t const *document_lengths, sz_substrings_bm25_t const *parameters,
                                               sz_f32_t const *needle_weights, sz_f32_t *scores,
                                               sz_size_t scores_stride, void *workspace, sz_size_t workspace_bytes,
                                               sz_stream_or_threads_t stream);

/** @copydoc sz_regex_contains */
sz_status_t sz_parallel_regex_contains(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                       sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                       sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

/** @copydoc sz_regex_counts */
sz_status_t sz_parallel_regex_counts(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                     sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                     sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

/** @copydoc sz_regex_search */
sz_status_t sz_parallel_regex_search(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                     sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                     sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                     sz_stream_or_threads_t stream);

/** @copydoc sz_regex_replace */
sz_status_t sz_parallel_regex_replace(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                      sz_strings_view_t const *replacements, sz_ptr_t target, sz_size_t target_capacity,
                                      sz_size_t *offsets, sz_size_t *overflow, void *workspace,
                                      sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

/** @copydoc sz_regex_extract */
sz_status_t sz_parallel_regex_extract(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                      sz_size_t pattern_index, sz_match_t *groups, sz_size_t groups_capacity,
                                      sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
                                      sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

/** @copydoc sz_subdocuments_contains */
sz_status_t sz_parallel_subdocuments_contains(sz_subdocuments_engine_t const *engine,
                                              sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                              sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
                                              sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

/** @copydoc sz_subdocuments_counts */
sz_status_t sz_parallel_subdocuments_counts(sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents,
                                            sz_size_t *counts, sz_size_t counts_stride, sz_size_t *malformed_index,
                                            sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                            sz_stream_or_threads_t stream);

/** @copydoc sz_subdocuments_search */
sz_status_t sz_parallel_subdocuments_search(sz_subdocuments_engine_t const *engine, sz_strings_view_t const *documents,
                                            sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                            sz_size_t *malformed_index, sz_size_t *overflow, void *workspace,
                                            sz_size_t workspace_bytes, sz_stream_or_threads_t stream);

#pragma endregion Batch Verbs

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_PARALLEL_H_
