/**
 *  @file c/stringzilla/substrings.h
 *  @author Ash Vardanian
 *  @date August 8, 2026
 *  @brief Multi-pattern substring search: one compiled Aho-Corasick engine over many haystacks.
 *
 *  A vocabulary of needles compiles once into a byte-level automaton, and every haystack then
 *  streams through it in a single pass, whatever the needle count. The automaton is two-tiered: a
 *  dense goto-completed hot table for the states text keeps returning to, and a double array for
 *  the rest, because a trie's visit counts are skewed however large the vocabulary grows.
 *
 *  Case folding lives in the stream, not the automaton. A needle is folded once at insertion and
 *  inserted byte for byte, and an uncased haystack is folded as the walk consumes it, so both sides
 *  meet in one canonical byte stream and the trie stays a tree with single-valued failure links.
 *
 *  @section substrings_contract Match Contract
 *
 *  An uncased match is an occurrence of the folded needle in the folded haystack, between whole
 *  folded runes, and its span is whole haystack letters: 't' is found in 'ﬆ' (U+FB06, EF AC 86) as
 *  all three bytes. The tightest span wins, so a match containing a smaller one of the same needle
 *  is dropped: "ss" is found in "sß" as the 'ß' alone. A malformed byte is one opaque token, equal
 *  only to the same malformed byte, in needles and haystacks alike.
 *
 *  Only @ref sz_substrings_replace skips partial matches: it rewrites a letter only when all of it
 *  matched, and then once, so replacing 't' leaves 'ﬆ' unchanged and replacing 's' rewrites 'ß'
 *  once. All backends report the same matches.
 *
 *  @section substrings_api Public API
 *
 *  - @ref sz_substrings_engine_init → compiles a vocabulary for the best capability of a mask, on
 *    the host or where one device's kernels reach it;
 *  - @ref sz_substrings_workspace → the scratch bytes any round of the verbs below needs;
 *  - @ref sz_substrings_contains → which haystacks hold any match, one bit each;
 *  - @ref sz_substrings_counts → how many matches each haystack holds;
 *  - @ref sz_substrings_search → every match, located by haystack, needle and byte span;
 *  - @ref sz_substrings_replace → the haystacks rewritten with one replacement per needle;
 *  - @ref sz_substrings_bm25_scores → one BM25 score per haystack, the vocabulary being the query;
 *  - @ref sz_substrings_find_kernel → the kernel any of them would run, for a caller that keeps it.
 *
 *  Each verb runs the kernel of the capability its engine was compiled for, on the host or enqueued
 *  on a stream of that engine's device, in a workspace the caller owns. No verb writes the engine,
 *  so any number of host threads or device streams may run rounds of one engine at once, each with
 *  its own workspace. The engine and its types live in @c types.h, its step in
 *  @c substrings/serial.h. CPUs walk one haystack's bytes at a time, byte-exact ones several slices
 *  of it at once; GPUs walk chunks of the haystacks, one per thread, each primed by as many bytes
 *  before it as the longest match spans, and thin a leftmost cover after the walk.
 *
 *  Offsets inside a chunk are 32-bit, so a chunk spans less than 2 GiB, and at least four times
 *  the longest match. A device refuses with @c sz_overflow_risk_k what would need wider chunks: a
 *  vocabulary when its engine is compiled, and a text, never one below 4 TiB, when its workspace
 *  is sized for its bytes.
 *
 *  The engine is a plain struct of flat arrays over one owned block, so a caller driving its own
 *  loops binds @ref sz_substrings_step and walks it directly, and a device backend passes it to a
 *  kernel by value. An engine compiled by @c sz_substrings_engine_init_serial into a
 *  device-readable allocator is a valid argument to every @c _simt_ walk, by value or rebased onto
 *  a device block.
 */
#ifndef STRINGZILLA_SUBSTRINGS_H_
#define STRINGZILLA_SUBSTRINGS_H_

#include "stringzilla/types.h"        // `sz_size_t`
#include "stringzilla/capabilities.h" // `sz_kernel_kind_t`, `sz_kernel_punned_t`
#include "stringzilla/memory.h"       // `sz_engine_release_device_`

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Core API

/**
 *  @brief Compiles @p needles for the best capability of @p capabilities that has an init kernel.
 *
 *  @param[out] engine Left untouched unless the call succeeds.
 *  @param[in] needles The vocabulary; an empty needle is refused rather than skipped, as it would
 *      match at every position and dropping it would shift every later needle's reported index.
 *      Read on the host.
 *  @param[in] case_sensitivity Whether both sides are folded before they meet, or compared as is.
 *  @param[in] overlap_policy The cover every round runs, as the workspace is sized for it alone.
 *  @param[in] hot_states States to keep in the dense hot rows, or
 *      @ref STRINGZILLA_SUBSTRINGS_HOT_STATES_AUTO to fill a fixed byte budget, which holds more
 *      states the fewer classes the vocabulary spells.
 *  @param[in] matches_budget Matches one round may emit before any cover, read by a device tier
 *      only, which sizes the workspace by it; a host tier walks straight into the caller's output
 *      and ignores it. Zero asks for a tier-chosen default.
 *  @param[in] haystacks_budget Haystacks one round may carry, read by a device tier only, zero
 *      asking for its default. A round or a workspace sized for more is refused with
 *      @c sz_unexpected_dimensions_k.
 *  @param[in] allocator Where the host block comes from, or @c STRINGZILLA_NULL for the heap, or
 *      Metal shared memory; on CUDA and ROCm kernels read a copy queued into device memory.
 *      Stored by value, so @ref sz_substrings_engine_free needs none.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu or
 *      @c sz_capabilities_enabled_cuda report; its group picks the CPU or a GPU vendor.
 *  @param[in] stream Null on the CPU. On a GPU, the stream to queue on, also naming the device:
 *      a record of @c sz_stream_init_cuda, @c sz_stream_adopt_cuda or their twins, required.
 *
 *  @note May join @p stream.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k No capability of the mask has an init.
 *  - @c sz_overflow_risk_k The vocabulary exceeds a 32-bit state ID, or a device's chunks.
 *  - @c sz_unexpected_dimensions_k The vocabulary or one of its needles was empty.
 *  - @c sz_device_memory_mismatch_k On a device, a block or a @p stream it cannot use.
 */
STRINGZILLA_API sz_status_t sz_substrings_engine_init(sz_substrings_engine_t *engine, sz_strings_view_t const *needles,
                                                      sz_case_sensitivity_t case_sensitivity,
                                                      sz_substrings_overlap_policy_t overlap_policy,
                                                      sz_size_t hot_states, sz_size_t matches_budget,
                                                      sz_size_t haystacks_budget, sz_allocator_t *allocator,
                                                      sz_capability_t capabilities, sz_stream_t stream);

/** Returns the engine's block to the allocator that built it, once the work queued on @p stream is
 *  done with it, emptying @p engine. Join every other stream using it first. */
STRINGZILLA_API void sz_substrings_engine_free(sz_substrings_engine_t *engine, sz_stream_t stream);

/**
 *  @brief The workspace every verb of @p engine takes for up to @p haystacks_count haystacks of
 *      @p haystacks_bytes bytes together, from those sizes alone.
 *
 *  One size serves every verb, so one workspace runs any sequence of rounds, one at a time.
 *
 *  @param[in] engine The compiled vocabulary, which the workspace is sized for.
 *  @param[in] haystacks_count The most haystacks one round will carry.
 *  @param[in] haystacks_bytes The most bytes they will span together, the last offset of a tape;
 *      no size depends on it today, but a device refuses more than its chunks hold.
 *  @param[out] workspace The bytes to pass, its fastest and smallest sizes alike.
 *  @param[in] stream Null on the CPU, or the GPU stream naming the device, which is never joined.
 *
 *  @note Reads no text and never joins.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k On a device, more haystacks than the engine's budget.
 *  - @c sz_overflow_risk_k On a device, more bytes than its chunks hold.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A stream on the CPU, or on a device one or an engine the device
 *    of @p stream cannot use.
 */
STRINGZILLA_API sz_status_t sz_substrings_workspace(sz_substrings_engine_t const *engine, sz_size_t haystacks_count,
                                                    sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                    sz_stream_t stream);

/**
 *  @brief Marks which haystacks hold at least one match of any needle, stopping each walk at its
 *      first match, the lightest verb of the engine.
 *
 *  @param[in] engine A compiled vocabulary; a match under any overlap policy is a match.
 *  @param[in] haystacks The texts to search; their bytes are read in place and never copied.
 *  @param[out] contained One bit per haystack, eight to a byte, the lowest bit first: set when that
 *      haystack matches, with the bits past the last haystack written as zero.
 *  @param[in] workspace As @ref sz_substrings_counts takes it.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream As @ref sz_substrings_counts takes it.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k A null or short @p workspace, or on a device, more haystacks
 *    than its budget.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A device got an argument or a @p stream that it has no
 *    way to use.
 */
STRINGZILLA_API sz_status_t sz_substrings_contains(sz_substrings_engine_t const *engine,
                                                   sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                   void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);

/**
 *  @brief Counts the matches of every needle in every haystack, one count per haystack.
 *
 *  Every verb runs the kernel of the capability @p engine was compiled for. A device one enqueues
 *  on @p stream and returns, so the caller joins @p stream before reading any output, @p overflow
 *  included, or reusing @p workspace. A device round keeps at most the engine's @c matches_budget
 *  matches before any cover thins them; a round that finds more writes how many more to
 *  @p overflow, and then its counts are undefined. A host round has no such budget.
 *
 *  @param[in] engine A compiled vocabulary, whose @c overlap_policy decides whether matches sharing
 *      bytes are all counted or thinned to a leftmost run.
 *  @param[in] haystacks The texts to search; their bytes are read in place and never copied. Any
 *      layout on the CPU, and on a device a tape it reaches, as every verb takes its haystacks.
 *  @param[out] counts The per-haystack counts, haystack h starting @c h * @p counts_stride bytes
 *      past @p counts.
 *  @param[in] counts_stride Bytes from one haystack's count to the next, a nonzero multiple of
 *      @c sizeof(sz_size_t), so a strided call can write one column of a feature matrix of
 *      @b [haystacks, vocabularies] counts.
 *  @param[out] overflow Matches the walk found past the engine's match budget, before any cover,
 *      and zero when every match fit it; written in stream order, device-reachable on a device.
 *  @param[in] workspace Scratch of at least @c device.smallest_bytes on @c sz_default_alignment_k,
 *      sized by @ref sz_substrings_workspace; host on the CPU and device-reachable on a device,
 *      untouched until the round is done.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream Null on the CPU. On a GPU, the stream to queue on, which also names the device
 *      the round runs on, required: a null stream names the CPU.
 *
 *  @note Scratch comes from @p workspace. Metal may allocate host memory for queue bookkeeping, and
 *      waits for earlier work on @p stream to check that each tape ends inside its block; CUDA and
 *      ROCm never join.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k @p counts_stride is zero or not a whole number of entries, a
 *    null @p overflow, a null or short @p workspace, or more haystacks than a device engine's
 *    budget, all before any launch.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A device got an argument or a @p stream it cannot use.
 *  - @c sz_bad_alloc_k Metal could not allocate host memory for queue bookkeeping.
 */
STRINGZILLA_API sz_status_t sz_substrings_counts(sz_substrings_engine_t const *engine,
                                                 sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                 sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                 sz_size_t workspace_bytes, sz_stream_t stream);

/**
 *  @brief Reports every match of every needle in every haystack.
 *
 *  @param[in] engine A compiled vocabulary.
 *  @param[in] haystacks The texts to search; their bytes are read in place and never copied.
 *  @param[out] matches Room for @p matches_capacity matches, ascending by haystack, of which the
 *      first that many are written; @c STRINGZILLA_NULL together with a zero capacity makes the
 *      call a pure size query.
 *  @param[in] matches_capacity Entries @p matches holds.
 *  @param[out] matches_offsets One boundary per haystack into @p matches plus one, the last being
 *      the total after the cover, whether or not the matches fit, which sizes the next call;
 *      undefined when @p overflow is not zero.
 *  @param[out] overflow As @ref sz_substrings_counts takes it.
 *  @param[in] workspace As @ref sz_substrings_counts takes it.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream As @ref sz_substrings_counts takes it.
 *
 *  A capacity too small is not an error, so a sizing call and a filling call need no walk between.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k As @ref sz_substrings_counts names them, but for the stride.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A device got an unaddressable argument.
 */
STRINGZILLA_API sz_status_t sz_substrings_search(sz_substrings_engine_t const *engine,
                                                 sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                 sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                 sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                 sz_stream_t stream);

/**
 *  @brief Rewrites every haystack, substituting one replacement per needle, into one @p target.
 *
 *  @param[in] engine A vocabulary compiled under a leftmost policy;
 *      @ref sz_substrings_overlapping_k is refused, since a substitution over matches that share
 *      bytes is not a function.
 *  @param[in] haystacks The texts to rewrite; their bytes are read in place and never copied. Under
 *      @ref sz_uncased_k a letter the needle matches only in part stays as it is.
 *  @param[in] replacements One replacement per needle, indexed by needle; an empty one deletes.
 *  @param[out] target Room for @p target_capacity bytes, or @c STRINGZILLA_NULL with zero capacity
 *      to size only.
 *  @param[in] target_capacity Bytes @p target holds; only the first that many are written.
 *  @param[out] offsets One rewritten boundary per haystack plus one, the last being the total,
 *      whether or not the target held the result, which sizes the next call; undefined when
 *      @p overflow is not zero.
 *  @param[out] overflow As @ref sz_substrings_counts takes it.
 *  @param[in] workspace As @ref sz_substrings_counts takes it.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream As @ref sz_substrings_counts takes it.
 *
 *  A target too small is not an error: it receives the rewrite's first @p target_capacity bytes.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k @p replacements lacks one entry per needle, or as
 *    @ref sz_substrings_counts names them, but for the stride.
 *  - @c sz_status_unknown_k The policy leaves no cover.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k An argument no device kernel can address.
 */
STRINGZILLA_API sz_status_t sz_substrings_replace(sz_substrings_engine_t const *engine,
                                                  sz_strings_view_t const *haystacks,
                                                  sz_strings_view_t const *replacements, sz_ptr_t target,
                                                  sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);

/**
 *  @brief Scores every haystack against the vocabulary as one BM25 query, one score per haystack.
 *
 *  The vocabulary is the query: @p needle_weights holds each needle's IDF or boost. Term
 *  frequencies are raw overlapping counts, since a leftmost cover would suppress genuine
 *  occurrences of a needle nested in another, so the engine's own policy does not apply here. A CPU
 *  backend sums in ascending needle order and a GPU backend in fixed-point integers, so each is
 *  bit-stable across its own runs, and the two agree.
 *
 *  @param[in] engine A compiled vocabulary.
 *  @param[in] haystacks The documents to score; their bytes are read in place and never copied.
 *  @param[in] document_lengths One length per haystack to normalize by, in the unit of
 *      @c average_document_length, or @c STRINGZILLA_NULL to use each haystack's byte length.
 *  @param[in] parameters BM25's continuous parameters.
 *  @param[in] needle_weights One weight per needle of the engine.
 *  @param[out] scores The per-haystack scores, haystack h starting @c h * @p scores_stride bytes
 *      past @p scores.
 *  @param[in] scores_stride Bytes from one haystack's score to the next, a nonzero multiple of
 *      @c sizeof(sz_f32_t), so a strided call can write one column of a feature matrix of
 *      @b [haystacks, vocabularies] scores.
 *  @param[in] workspace As @ref sz_substrings_counts takes it.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream As @ref sz_substrings_counts takes it.
 *
 *  The arguments are invalid when @p needle_weights is @c STRINGZILLA_NULL, @p scores_stride is
 *  zero or not a whole number of entries, @c length_normalization is positive while
 *  @c average_document_length is not, or @p workspace is null or short.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k Invalid arguments, as above, or on a device, more haystacks than
 *    its budget.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k An argument or a workspace a device cannot address.
 */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);

/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_serial(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_serial(sz_substrings_engine_t const *engine,
                                                           sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                           sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_serial(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                          void *workspace, sz_size_t workspace_bytes,
                                                          sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_serial(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                        sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_serial(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                        sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_serial(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks,
                                                         sz_strings_view_t const *replacements, sz_ptr_t target,
                                                         sz_size_t target_capacity, sz_size_t *offsets,
                                                         sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_serial(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_haswell(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_haswell(sz_substrings_engine_t const *engine,
                                                            sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                            sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_haswell(sz_substrings_engine_t const *engine,
                                                           sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                           void *workspace, sz_size_t workspace_bytes,
                                                           sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_haswell(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                         sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_haswell(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                         sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                         sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_haswell(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks,
                                                          sz_strings_view_t const *replacements, sz_ptr_t target,
                                                          sz_size_t target_capacity, sz_size_t *offsets,
                                                          sz_size_t *overflow, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_haswell(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_icelake(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_icelake(sz_substrings_engine_t const *engine,
                                                            sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                            sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_icelake(sz_substrings_engine_t const *engine,
                                                           sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                           void *workspace, sz_size_t workspace_bytes,
                                                           sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_icelake(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                         sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_icelake(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                         sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                         sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_icelake(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks,
                                                          sz_strings_view_t const *replacements, sz_ptr_t target,
                                                          sz_size_t target_capacity, sz_size_t *offsets,
                                                          sz_size_t *overflow, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_icelake(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_neon(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_neon(sz_substrings_engine_t const *engine,
                                                         sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                         sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_neon(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                        void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_neon(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                      sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_neon(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_neon(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks,
                                                       sz_strings_view_t const *replacements, sz_ptr_t target,
                                                       sz_size_t target_capacity, sz_size_t *offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_neon(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE2
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_sve2(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_sve2(sz_substrings_engine_t const *engine,
                                                         sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                         sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_sve2(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                        void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_sve2(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                      sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_sve2(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_sve2(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks,
                                                       sz_strings_view_t const *replacements, sz_ptr_t target,
                                                       sz_size_t target_capacity, sz_size_t *offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_sve2(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_rvv(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_rvv(sz_substrings_engine_t const *engine, sz_size_t haystacks_count,
                                                        sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                        sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_rvv(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                       void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_rvv(sz_substrings_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                     sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_rvv(sz_substrings_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                     sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                     sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                     sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_rvv(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks,
                                                      sz_strings_view_t const *replacements, sz_ptr_t target,
                                                      sz_size_t target_capacity, sz_size_t *offsets,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_rvv(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_v128(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_v128(sz_substrings_engine_t const *engine,
                                                         sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                         sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_v128(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                        void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_v128(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                      sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_v128(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_v128(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks,
                                                       sz_strings_view_t const *replacements, sz_ptr_t target,
                                                       sz_size_t target_capacity, sz_size_t *offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_v128(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_loongsonasx(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_loongsonasx(sz_substrings_engine_t const *engine,
                                                                sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                                sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_loongsonasx(sz_substrings_engine_t const *engine,
                                                               sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                               void *workspace, sz_size_t workspace_bytes,
                                                               sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_loongsonasx(sz_substrings_engine_t const *engine,
                                                             sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                             sz_size_t counts_stride, sz_size_t *overflow,
                                                             void *workspace, sz_size_t workspace_bytes,
                                                             sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_loongsonasx(sz_substrings_engine_t const *engine,
                                                             sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                             sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                             sz_size_t *overflow, void *workspace,
                                                             sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_loongsonasx(sz_substrings_engine_t const *engine,
                                                              sz_strings_view_t const *haystacks,
                                                              sz_strings_view_t const *replacements, sz_ptr_t target,
                                                              sz_size_t target_capacity, sz_size_t *offsets,
                                                              sz_size_t *overflow, void *workspace,
                                                              sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_loongsonasx(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_powervsx(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_powervsx(sz_substrings_engine_t const *engine,
                                                             sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                             sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_powervsx(sz_substrings_engine_t const *engine,
                                                            sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                            void *workspace, sz_size_t workspace_bytes,
                                                            sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_powervsx(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                          sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_powervsx(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                          sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                          sz_size_t *overflow, void *workspace,
                                                          sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_powervsx(sz_substrings_engine_t const *engine,
                                                           sz_strings_view_t const *haystacks,
                                                           sz_strings_view_t const *replacements, sz_ptr_t target,
                                                           sz_size_t target_capacity, sz_size_t *offsets,
                                                           sz_size_t *overflow, void *workspace,
                                                           sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_powervsx(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_cuda(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_cuda(sz_substrings_engine_t const *engine,
                                                         sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                         sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_cuda(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                        void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_cuda(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                      sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_cuda(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_cuda(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks,
                                                       sz_strings_view_t const *replacements, sz_ptr_t target,
                                                       sz_size_t target_capacity, sz_size_t *offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_cuda(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_AMPERE
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_ampere(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_ampere(sz_substrings_engine_t const *engine,
                                                           sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                           sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_ampere(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                          void *workspace, sz_size_t workspace_bytes,
                                                          sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_ampere(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                        sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_ampere(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                        sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_ampere(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks,
                                                         sz_strings_view_t const *replacements, sz_ptr_t target,
                                                         sz_size_t target_capacity, sz_size_t *offsets,
                                                         sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_ampere(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_HOPPER
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_hopper(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_hopper(sz_substrings_engine_t const *engine,
                                                           sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                           sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_hopper(sz_substrings_engine_t const *engine,
                                                          sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                          void *workspace, sz_size_t workspace_bytes,
                                                          sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_hopper(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                        sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_hopper(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                        sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_hopper(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks,
                                                         sz_strings_view_t const *replacements, sz_ptr_t target,
                                                         sz_size_t target_capacity, sz_size_t *offsets,
                                                         sz_size_t *overflow, void *workspace,
                                                         sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_hopper(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_rocm(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_rocm(sz_substrings_engine_t const *engine,
                                                         sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                         sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_rocm(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                        void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_rocm(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                      sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_rocm(sz_substrings_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_rocm(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks,
                                                       sz_strings_view_t const *replacements, sz_ptr_t target,
                                                       sz_size_t target_capacity, sz_size_t *offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_rocm(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CDNA3
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_cdna3(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_cdna3(sz_substrings_engine_t const *engine,
                                                          sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                          sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_cdna3(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                         void *workspace, sz_size_t workspace_bytes,
                                                         sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_cdna3(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                       sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_cdna3(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_cdna3(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks,
                                                        sz_strings_view_t const *replacements, sz_ptr_t target,
                                                        sz_size_t target_capacity, sz_size_t *offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_cdna3(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CDNA4
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_cdna4(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_cdna4(sz_substrings_engine_t const *engine,
                                                          sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                          sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_cdna4(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                         void *workspace, sz_size_t workspace_bytes,
                                                         sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_cdna4(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                       sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_cdna4(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_cdna4(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks,
                                                        sz_strings_view_t const *replacements, sz_ptr_t target,
                                                        sz_size_t target_capacity, sz_size_t *offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_cdna4(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CDNA5
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_cdna5(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_cdna5(sz_substrings_engine_t const *engine,
                                                          sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                          sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_cdna5(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                         void *workspace, sz_size_t workspace_bytes,
                                                         sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_cdna5(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                       sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_cdna5(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_cdna5(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks,
                                                        sz_strings_view_t const *replacements, sz_ptr_t target,
                                                        sz_size_t target_capacity, sz_size_t *offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_cdna5(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL
/** @copydoc sz_substrings_engine_init */
STRINGZILLA_API sz_status_t sz_substrings_engine_init_metal(
    sz_substrings_engine_t *engine, sz_strings_view_t const *needles, sz_case_sensitivity_t case_sensitivity,
    sz_substrings_overlap_policy_t overlap_policy, sz_size_t hot_states, sz_size_t matches_budget,
    sz_size_t haystacks_budget, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_substrings_workspace */
STRINGZILLA_API sz_status_t sz_substrings_workspace_metal(sz_substrings_engine_t const *engine,
                                                          sz_size_t haystacks_count, sz_size_t haystacks_bytes,
                                                          sz_workspace_t *workspace, sz_stream_t stream);
/** @copydoc sz_substrings_contains */
STRINGZILLA_API sz_status_t sz_substrings_contains_metal(sz_substrings_engine_t const *engine,
                                                         sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                         void *workspace, sz_size_t workspace_bytes,
                                                         sz_stream_t stream);
/** @copydoc sz_substrings_counts */
STRINGZILLA_API sz_status_t sz_substrings_counts_metal(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                       sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                       sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_substrings_search */
STRINGZILLA_API sz_status_t sz_substrings_search_metal(sz_substrings_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_substrings_replace */
STRINGZILLA_API sz_status_t sz_substrings_replace_metal(sz_substrings_engine_t const *engine,
                                                        sz_strings_view_t const *haystacks,
                                                        sz_strings_view_t const *replacements, sz_ptr_t target,
                                                        sz_size_t target_capacity, sz_size_t *offsets,
                                                        sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                        sz_stream_t stream);
/** @copydoc sz_substrings_bm25_scores */
STRINGZILLA_API sz_status_t sz_substrings_bm25_scores_metal(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
#endif

/**
 *  @brief Finds the substrings kernel of @p kind, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when none of @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k
 *  - @c sz_missing_library_k Header-only.
 */
STRINGZILLA_API sz_status_t sz_substrings_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                      sz_kernel_punned_t *kernel, sz_capability_t *capability);

#pragma endregion Core API

#if STRINGZILLA_HEADER_ONLY
#include "stringzilla/substrings/serial.h"      // `sz_substrings_engine_free_`
#include "stringzilla/substrings/haswell.h"     // `sz_substrings_engine_init_haswell`
#include "stringzilla/substrings/icelake.h"     // `sz_substrings_engine_init_icelake`
#include "stringzilla/substrings/neon.h"        // `sz_substrings_engine_init_neon`
#include "stringzilla/substrings/sve2.h"        // `sz_substrings_engine_init_sve2`
#include "stringzilla/substrings/rvv.h"         // `sz_substrings_engine_init_rvv`
#include "stringzilla/substrings/v128.h"        // `sz_substrings_engine_init_v128`
#include "stringzilla/substrings/loongsonasx.h" // `sz_substrings_engine_init_loongsonasx`
#include "stringzilla/substrings/powervsx.h"    // `sz_substrings_engine_init_powervsx`
#include "stringzilla/substrings/cuda.cuh"      // `sz_substrings_engine_init_cuda`
#include "stringzilla/substrings/hopper.cuh"    // `sz_substrings_engine_init_hopper`
#include "stringzilla/substrings/rocm.cuh"      // `sz_substrings_engine_init_rocm`
#include "stringzilla/substrings/metal.h"       // `sz_substrings_engine_init_metal`
#endif                                          // STRINGZILLA_HEADER_ONLY

#if STRINGZILLA_HEADER_ONLY

STRINGZILLA_API sz_status_t sz_substrings_engine_init(sz_substrings_engine_t *engine, sz_strings_view_t const *needles,
                                                      sz_case_sensitivity_t case_sensitivity,
                                                      sz_substrings_overlap_policy_t overlap_policy,
                                                      sz_size_t hot_states, sz_size_t matches_budget,
                                                      sz_size_t haystacks_budget, sz_allocator_t *allocator,
                                                      sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(needles), sz_unused_(case_sensitivity), sz_unused_(overlap_policy),
        sz_unused_(hot_states), sz_unused_(matches_budget), sz_unused_(haystacks_budget), sz_unused_(capabilities),
        sz_unused_(allocator), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API void sz_substrings_engine_free(sz_substrings_engine_t *engine, sz_stream_t stream) {
    sz_engine_release_device_(&engine->tables, engine->capability, stream);
    sz_substrings_engine_free_(engine, stream);
}

STRINGZILLA_API sz_status_t sz_substrings_workspace(sz_substrings_engine_t const *engine, sz_size_t haystacks_count,
                                                    sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                    sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks_count), sz_unused_(haystacks_bytes), sz_unused_(workspace),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_substrings_contains(sz_substrings_engine_t const *engine,
                                                   sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                   void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(contained), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_substrings_counts(sz_substrings_engine_t const *engine,
                                                 sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                 sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                 sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(counts), sz_unused_(counts_stride), sz_unused_(overflow),
        sz_unused_(workspace), sz_unused_(workspace_bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_substrings_search(sz_substrings_engine_t const *engine,
                                                 sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                 sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                 sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                 sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(matches), sz_unused_(matches_capacity),
        sz_unused_(matches_offsets), sz_unused_(overflow), sz_unused_(workspace), sz_unused_(workspace_bytes),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_substrings_replace(sz_substrings_engine_t const *engine,
                                                  sz_strings_view_t const *haystacks,
                                                  sz_strings_view_t const *replacements, sz_ptr_t target,
                                                  sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(replacements), sz_unused_(target),
        sz_unused_(target_capacity), sz_unused_(offsets), sz_unused_(overflow), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_substrings_bm25_scores(
    sz_substrings_engine_t const *engine, sz_strings_view_t const *haystacks, sz_f32_t const *document_lengths,
    sz_substrings_bm25_t const *parameters, sz_f32_t const *needle_weights, sz_f32_t *scores, sz_size_t scores_stride,
    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(document_lengths), sz_unused_(parameters),
        sz_unused_(needle_weights), sz_unused_(scores), sz_unused_(scores_stride), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_substrings_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                      sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_unused_(kind), sz_unused_(capabilities);
    *kernel = STRINGZILLA_NULL, *capability = 0;
    return sz_missing_library_k;
}

#endif // STRINGZILLA_HEADER_ONLY

#ifdef __cplusplus
}
#endif // __cplusplus
#endif // STRINGZILLA_SUBSTRINGS_H_
