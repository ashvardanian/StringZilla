/**
 *  @file c/stringzilla/subdocuments.h
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief Path queries: one compiled engine pulling what many paths select out of many documents.
 *
 *  A vocabulary of paths compiles once into steps, one per segment, and every document is then
 *  walked once, whatever the path count, advancing every path together as a bitset of live steps.
 *  The walk never builds a tree. In JSON it classifies each 64-byte block into masks of structural
 *  bytes, visits only those inside containers a live step can enter, and steps over every other
 *  container by counting its brackets a block at a time. In XML, whose lexing needs no state
 *  across blocks, it searches for the one byte its lexer needs next, <tt>&lt;</tt> in character data, and
 *  reads only the tags.
 *
 *  GPUs walk one JSON document per group of lanes and one XML document per thread. A batch
 *  dominated by a few large JSON documents has those cut into chunks over the whole device, unless
 *  a path holds a filter.
 *
 *  A match is the subdocument's exact bytes in its document: in JSON a string with its quotes, a
 *  number or literal without the blank space around it, or an object or array through its closing
 *  bracket; in XML an element from <tt>&lt;</tt> through its end tag, an attribute's value without its
 *  quotes, or a text node's character data and CDATA sections. A caller reads it in place or hands
 *  it to another parser.
 *
 *  @section subdocuments_api Public API
 *
 *  - @ref sz_subdocuments_engine_init → compiles a path vocabulary for a mask's best capability;
 *  - @ref sz_subdocuments_contains → which documents hold any such node, one bit each;
 *  - @ref sz_subdocuments_counts → how many nodes each document holds that some path selects;
 *  - @ref sz_subdocuments_find → every such node, located by document, by path and by byte span;
 *  - @ref sz_subdocuments_find_kernel → the kernel any of them would run, for a caller to keep.
 *
 *  Each verb runs the kernel of the capability its engine was compiled for. The engine lives in
 *  @c types.h. An engine compiled by @c sz_subdocuments_engine_init_serial into a device-readable
 *  allocator is a valid argument to every @c _simt_ walk, by value or rebased onto a device block,
 *  while its filters' patterns fit the regex forward DFA's state budget.
 */
#ifndef STRINGZILLA_SUBDOCUMENTS_H_
#define STRINGZILLA_SUBDOCUMENTS_H_

#include "stringzilla/types.h"        // `sz_size_t`
#include "stringzilla/capabilities.h" // `sz_kernel_kind_t`, `sz_kernel_punned_t`

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Core API

/**
 *  @brief Compiles @p paths for the best capability of @p capabilities that has an init kernel.
 *
 *  JSON paths follow RFC 9535: the root <tt>$</tt>, child segments <tt>.name</tt> and <tt>.*</tt>, and bracketed unions
 *  of names <tt>'name'</tt> or <tt>"name"</tt>, wildcards <tt>*</tt>, indices @c n, slices <tt>begin:end:step</tt> and filters
 *  <tt>?expression</tt>, the same after a descendant <tt>..</tt>, with blank space where the RFC allows it.
 *  Negative indices and bounds count from the array's end, and a negative step walks backward,
 *  though matches still come in document order. Filters hold comparisons, existence tests of
 *  relative queries, <tt>&&</tt>, <tt>||</tt>, <tt>!</tt> and parentheses, and the functions <tt>length()</tt>, <tt>count()</tt>,
 *  <tt>value()</tt>, <tt>match()</tt> and <tt>search()</tt>, whose I-Regexp patterns compile into one regex engine owned
 *  by this one. Each path compiles into one step per segment, numbered path after path, each
 *  filter's queries taking steps of their own. A path may also be a bare filter <tt>?expression</tt>,
 *  which tests the document's root as <tt>$[?expression]</tt> tests an array's elements.
 *
 *  XML paths follow XPath 1.0 along forward axes: absolute paths of <tt>/</tt> and <tt>//</tt> steps, each a name
 *  test, <tt>*</tt>, <tt>\@name</tt>, <tt>\@*</tt> or <tt>text()</tt> with an optional position <tt>[n]</tt>, which counts the siblings
 *  passing the same test. Name tests compare QNames as the document spells them, prefix included,
 *  and namespace declarations are no attributes. No blank space is allowed.
 *
 *  @param[out] engine Left untouched unless the call succeeds.
 *  @param[in] paths The vocabulary, one path per string, read on the host.
 *  @param[in] format The grammar of the documents every verb of this engine reads.
 *  @param[in] options How JSON walks read what RFC 8259 leaves open, or
 *      @c sz_subdocuments_options_none_k for the default.
 *  @param[out] malformed_index The first path to break the grammar or leave the subset, on failure.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] allocator Where both blocks come from, or @c STRINGZILLA_NULL for
 *      @ref sz_allocator_init_unified_best of @p capabilities. Stored by value, so
 *      @ref sz_subdocuments_engine_free needs none and cannot get the wrong one. Scratch grows to
 *      the widest call seen, so a warm engine allocates nothing.
 *  @param[in] stream Null on the CPU. On a GPU, the stream to queue on, which also names the
 *      device; null for the default.
 *
 *  What no walk evaluates is an absolute query inside a filter, a comparison with no literal,
 *  <tt>length()</tt> or <tt>count()</tt> on either side, a pattern other than a string literal or one the regex
 *  family refuses, and in XML a reverse axis or a predicate other than a position.
 *
 *  @par Statuses:
 *  - @c sz_invalid_syntax_k Anything outside the grammar, and what no walk evaluates, as above.
 *  - @c sz_missing_library_k <tt>match()</tt> or <tt>search()</tt> in a header-only build, whose regex dispatch
 *    links no library.
 *  - @c sz_missing_kernel_k No capability of the mask has an init, a @p format no kernel reads
 *    yet, or on a GPU non-zero @p options or a bare filter, which @p malformed_index then names.
 *  - @c sz_unexpected_dimensions_k An empty vocabulary.
 *  - @c sz_overflow_risk_k Past 32-bit step or name offsets.
 *  - @c sz_device_code_mismatch_k On a device, filter patterns whose DFA outgrows its state budget.
 *  - @c sz_device_memory_mismatch_k On a device, an @p allocator or a @p stream it cannot use.
 */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *paths, sz_subdocuments_format_t format,
                                                        sz_subdocuments_options_t options, sz_size_t *malformed_index,
                                                        sz_capability_t capabilities, sz_allocator_t *allocator,
                                                        sz_stream_t stream);

/** Returns both of the engine's blocks to the allocator that built them, once the work queued on
 *  @p stream is done with them, emptying @p engine. */
STRINGZILLA_API void sz_subdocuments_engine_free(sz_subdocuments_engine_t *engine, sz_stream_t stream);

/**
 *  @brief Marks which documents hold at least one node some path selects, stopping each walk at its
 *      first match, the lightest verb of the engine.
 *
 *  A walk validates nothing past the match it stops at, so a document malformed only after its
 *  first match is marked rather than refused. Device walks run whole, as the counts' do, so on a
 *  device that document fails the call.
 *
 *  @param[in] engine Compiled paths, serving one call at a time.
 *  @param[in] documents One document per string; their bytes are read in place and never copied.
 *  @param[out] contained One bit per document, eight to a byte, the lowest bit first: set when that
 *      document matches, with the bits past the last document written as zero.
 *  @param[out] malformed_index The first malformed document, on failure.
 *  @param[in] stream Null on the CPU. On a GPU, the stream to queue on, which also names the
 *      device; null for the default.
 *
 *  @par Statuses:
 *  - @c sz_invalid_syntax_k A malformed document, as @ref sz_subdocuments_counts defines it,
 *    leaving @p contained unspecified.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A @p stream the engine's capability cannot use, or on a device,
 *    an argument it cannot address, a documents accessor included.
 */
STRINGZILLA_API sz_status_t sz_subdocuments_contains(sz_subdocuments_engine_t *engine,
                                                     sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                     sz_size_t *malformed_index, sz_stream_t stream);

/**
 *  @brief Counts the nodes of every document that some path selects, one count per document.
 *
 *  A node several paths select counts once per path, as @ref sz_subdocuments_find reports it.
 *
 *  @param[in] engine Compiled paths; the walk grows the engine's depth stack, so one engine serves
 *      one call at a time.
 *  @param[in] documents One document per string; their bytes are read in place and never copied.
 *  @param[out] counts The per-document counts, document d starting @c d * @p counts_stride bytes
 *      past @p counts.
 *  @param[in] counts_stride Bytes from one document's count to the next, a nonzero multiple of
 *      @c sizeof(sz_size_t).
 *  @param[out] malformed_index The first malformed document, on failure.
 *  @param[in] stream Null on the CPU. On a GPU, the stream to queue on, which also names the
 *      device; null for the default.
 *
 *  A document is malformed with unbalanced brackets or tags, an unterminated string, attribute
 *  value, comment or CDATA section, a <tt>/</tt> outside the strings of JSON, broken structure where the
 *  walk reads it, or an XML DOCTYPE with an internal subset, and leaves the counts unspecified. A
 *  container or element no live step can enter is skipped by counting its nesting, so nothing else
 *  it holds is validated.
 *
 *  @note On a device, every verb joins @p stream once its counting walks end, to learn of malformed
 *      documents, and leaves the walks that store matches running.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k @p counts_stride is zero or not a whole number of entries.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_invalid_syntax_k A malformed document.
 *  - @c sz_device_memory_mismatch_k A @p stream the engine's capability cannot use, or on a device,
 *    an argument it cannot address, a documents accessor included.
 */
STRINGZILLA_API sz_status_t sz_subdocuments_counts(sz_subdocuments_engine_t *engine, sz_strings_view_t const *documents,
                                                   sz_size_t *counts, sz_size_t counts_stride,
                                                   sz_size_t *malformed_index, sz_stream_t stream);

/**
 *  @brief Reports every node of every document that some path selects.
 *
 *  Matches come by document, then by start offset, then by path, so a container comes before the
 *  nodes inside it, and a node is reported once per path that selects it, however many of the
 *  path's selectors or descendant routes reach it. Each match spans the node's exact bytes: in JSON
 *  a string with its quotes, a number, @c true, @c false or @c null without the blank space around
 *  it, or an object or array through its closing bracket; in XML an element through its end tag, an
 *  attribute's value without its quotes, or a text node, whose CDATA sections stay as written.
 *
 *  @param[in] engine Compiled paths, serving one call at a time.
 *  @param[in] documents One document per string; their bytes are read in place and never copied.
 *  @param[out] matches Room for @p matches_capacity matches; @c STRINGZILLA_NULL together with a
 *      zero capacity makes the call a pure size query.
 *  @param[in] matches_capacity Entries @p matches holds.
 *  @param[out] matches_offsets One boundary per document into the matches plus one, the last being
 *      the total; filled whether or not the matches fit, which is what sizes the next call.
 *  @param[out] malformed_index The first malformed document, on failure.
 *  @param[in] stream Null on the CPU. On a GPU, the stream to queue on, which also names the
 *      device; null for the default.
 *
 *  @par Statuses:
 *  - @c sz_invalid_syntax_k A malformed document, as @ref sz_subdocuments_counts defines it,
 *    leaving the outputs unspecified.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A @p stream the engine's capability cannot use, or on a device,
 *    an argument it cannot address, a documents accessor included.
 */
STRINGZILLA_API sz_status_t sz_subdocuments_find(sz_subdocuments_engine_t *engine, sz_strings_view_t const *documents,
                                                 sz_match_t *matches, sz_size_t matches_capacity,
                                                 sz_size_t *matches_offsets, sz_size_t *malformed_index,
                                                 sz_stream_t stream);

/**
 *  @brief Compiles @p paths for the serial kernels, with the grammar
 *      @ref sz_subdocuments_engine_init lists.
 *  @param[out] engine Left untouched unless the call succeeds.
 *  @param[in] paths The vocabulary, one path per string, read on the host.
 *  @param[in] format The grammar of the documents every verb of this engine reads.
 *  @param[in] options How JSON walks read what RFC 8259 leaves open, or
 *      @c sz_subdocuments_options_none_k for the default.
 *  @param[out] malformed_index The first path to break the grammar or leave the subset, on failure.
 *  @param[in] allocator Where both blocks come from, or @c STRINGZILLA_NULL for
 *      @c sz_allocator_init_unified_serial. Stored by value, so
 *      @ref sz_subdocuments_engine_free needs none and cannot get the wrong one. Scratch grows to
 *      the widest call seen, so a warm engine allocates nothing.
 *  @param[in] stream Null on the CPU.
 *
 *  @par Statuses:
 *  - @c sz_invalid_syntax_k Anything outside the grammar or what no walk evaluates.
 *  - @c sz_missing_library_k <tt>match()</tt> or <tt>search()</tt> in a header-only build.
 *  - @c sz_missing_kernel_k A @p format no kernel reads yet.
 *  - @c sz_unexpected_dimensions_k An empty vocabulary.
 *  - @c sz_overflow_risk_k Past 32-bit step or name offsets.
 */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_serial(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_serial(sz_subdocuments_engine_t *engine,
                                                            sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                            sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_serial(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_size_t *counts,
                                                          sz_size_t counts_stride, sz_size_t *malformed_index,
                                                          sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_serial(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *documents, sz_match_t *matches,
                                                        sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                        sz_size_t *malformed_index, sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_haswell(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_haswell(sz_subdocuments_engine_t *engine,
                                                             sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                             sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_haswell(sz_subdocuments_engine_t *engine,
                                                           sz_strings_view_t const *documents, sz_size_t *counts,
                                                           sz_size_t counts_stride, sz_size_t *malformed_index,
                                                           sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_haswell(sz_subdocuments_engine_t *engine,
                                                         sz_strings_view_t const *documents, sz_match_t *matches,
                                                         sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                         sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_icelake(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_icelake(sz_subdocuments_engine_t *engine,
                                                             sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                             sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_icelake(sz_subdocuments_engine_t *engine,
                                                           sz_strings_view_t const *documents, sz_size_t *counts,
                                                           sz_size_t counts_stride, sz_size_t *malformed_index,
                                                           sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_icelake(sz_subdocuments_engine_t *engine,
                                                         sz_strings_view_t const *documents, sz_match_t *matches,
                                                         sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                         sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_neon(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_neon(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                          sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_neon(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *documents, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *malformed_index,
                                                        sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_neon(sz_subdocuments_engine_t *engine,
                                                      sz_strings_view_t const *documents, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_SVE2
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_sve2(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_sve2(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                          sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_sve2(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *documents, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *malformed_index,
                                                        sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_sve2(sz_subdocuments_engine_t *engine,
                                                      sz_strings_view_t const *documents, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_RVV
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_rvv(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_rvv(sz_subdocuments_engine_t *engine,
                                                         sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                         sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_rvv(sz_subdocuments_engine_t *engine,
                                                       sz_strings_view_t const *documents, sz_size_t *counts,
                                                       sz_size_t counts_stride, sz_size_t *malformed_index,
                                                       sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_rvv(sz_subdocuments_engine_t *engine,
                                                     sz_strings_view_t const *documents, sz_match_t *matches,
                                                     sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                     sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_V128
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_v128(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_v128(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                          sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_v128(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *documents, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *malformed_index,
                                                        sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_v128(sz_subdocuments_engine_t *engine,
                                                      sz_strings_view_t const *documents, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_LOONGSONASX
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_loongsonasx(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_loongsonasx(sz_subdocuments_engine_t *engine,
                                                                 sz_strings_view_t const *documents,
                                                                 sz_u1x8_t *contained, sz_size_t *malformed_index,
                                                                 sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_loongsonasx(sz_subdocuments_engine_t *engine,
                                                               sz_strings_view_t const *documents, sz_size_t *counts,
                                                               sz_size_t counts_stride, sz_size_t *malformed_index,
                                                               sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_loongsonasx(sz_subdocuments_engine_t *engine,
                                                             sz_strings_view_t const *documents, sz_match_t *matches,
                                                             sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                             sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_powervsx(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_powervsx(sz_subdocuments_engine_t *engine,
                                                              sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                              sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_powervsx(sz_subdocuments_engine_t *engine,
                                                            sz_strings_view_t const *documents, sz_size_t *counts,
                                                            sz_size_t counts_stride, sz_size_t *malformed_index,
                                                            sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_powervsx(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_match_t *matches,
                                                          sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                          sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_cuda(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_cuda(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                          sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_cuda(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *documents, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *malformed_index,
                                                        sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_cuda(sz_subdocuments_engine_t *engine,
                                                      sz_strings_view_t const *documents, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_AMPERE
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_ampere(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_ampere(sz_subdocuments_engine_t *engine,
                                                            sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                            sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_ampere(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_size_t *counts,
                                                          sz_size_t counts_stride, sz_size_t *malformed_index,
                                                          sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_ampere(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *documents, sz_match_t *matches,
                                                        sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                        sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_HOPPER
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_hopper(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_hopper(sz_subdocuments_engine_t *engine,
                                                            sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                            sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_hopper(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_size_t *counts,
                                                          sz_size_t counts_stride, sz_size_t *malformed_index,
                                                          sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_hopper(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *documents, sz_match_t *matches,
                                                        sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                        sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_rocm(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_rocm(sz_subdocuments_engine_t *engine,
                                                          sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                          sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_rocm(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *documents, sz_size_t *counts,
                                                        sz_size_t counts_stride, sz_size_t *malformed_index,
                                                        sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_rocm(sz_subdocuments_engine_t *engine,
                                                      sz_strings_view_t const *documents, sz_match_t *matches,
                                                      sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                      sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CDNA3
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_cdna3(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_cdna3(sz_subdocuments_engine_t *engine,
                                                           sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                           sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_cdna3(sz_subdocuments_engine_t *engine,
                                                         sz_strings_view_t const *documents, sz_size_t *counts,
                                                         sz_size_t counts_stride, sz_size_t *malformed_index,
                                                         sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_cdna3(sz_subdocuments_engine_t *engine,
                                                       sz_strings_view_t const *documents, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CDNA4
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_cdna4(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_cdna4(sz_subdocuments_engine_t *engine,
                                                           sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                           sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_cdna4(sz_subdocuments_engine_t *engine,
                                                         sz_strings_view_t const *documents, sz_size_t *counts,
                                                         sz_size_t counts_stride, sz_size_t *malformed_index,
                                                         sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_cdna4(sz_subdocuments_engine_t *engine,
                                                       sz_strings_view_t const *documents, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CDNA5
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_cdna5(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_cdna5(sz_subdocuments_engine_t *engine,
                                                           sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                           sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_cdna5(sz_subdocuments_engine_t *engine,
                                                         sz_strings_view_t const *documents, sz_size_t *counts,
                                                         sz_size_t counts_stride, sz_size_t *malformed_index,
                                                         sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_cdna5(sz_subdocuments_engine_t *engine,
                                                       sz_strings_view_t const *documents, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *malformed_index, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL
/** @copydoc sz_subdocuments_engine_init */
STRINGZILLA_API sz_status_t sz_subdocuments_engine_init_metal(
    sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths, sz_subdocuments_format_t format,
    sz_subdocuments_options_t options, sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_subdocuments_contains */
STRINGZILLA_API sz_status_t sz_subdocuments_contains_metal(sz_subdocuments_engine_t *engine,
                                                           sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                           sz_size_t *malformed_index, sz_stream_t stream);
/** @copydoc sz_subdocuments_counts */
STRINGZILLA_API sz_status_t sz_subdocuments_counts_metal(sz_subdocuments_engine_t *engine,
                                                         sz_strings_view_t const *documents, sz_size_t *counts,
                                                         sz_size_t counts_stride, sz_size_t *malformed_index,
                                                         sz_stream_t stream);
/** @copydoc sz_subdocuments_find */
STRINGZILLA_API sz_status_t sz_subdocuments_find_metal(sz_subdocuments_engine_t *engine,
                                                       sz_strings_view_t const *documents, sz_match_t *matches,
                                                       sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                       sz_size_t *malformed_index, sz_stream_t stream);
#endif

/**
 *  @brief Finds the subdocuments kernel of @p kind, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when none of @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k
 *  - @c sz_missing_library_k Header-only.
 */
STRINGZILLA_API sz_status_t sz_subdocuments_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                        sz_kernel_punned_t *kernel, sz_capability_t *capability);

#pragma endregion Core API

#if STRINGZILLA_HEADER_ONLY
#include "stringzilla/subdocuments/serial.h"      // `sz_subdocuments_engine_free_`
#include "stringzilla/subdocuments/haswell.h"     // `sz_subdocuments_engine_init_haswell`
#include "stringzilla/subdocuments/icelake.h"     // `sz_subdocuments_engine_init_icelake`
#include "stringzilla/subdocuments/neon.h"        // `sz_subdocuments_engine_init_neon`
#include "stringzilla/subdocuments/sve2.h"        // `sz_subdocuments_engine_init_sve2`
#include "stringzilla/subdocuments/rvv.h"         // `sz_subdocuments_engine_init_rvv`
#include "stringzilla/subdocuments/v128.h"        // `sz_subdocuments_engine_init_v128`
#include "stringzilla/subdocuments/loongsonasx.h" // `sz_subdocuments_engine_init_loongsonasx`
#include "stringzilla/subdocuments/powervsx.h"    // `sz_subdocuments_engine_init_powervsx`
#include "stringzilla/subdocuments/cuda.cuh"      // `sz_subdocuments_engine_init_cuda`
#include "stringzilla/subdocuments/rocm.cuh"      // `sz_subdocuments_engine_init_rocm`
#include "stringzilla/subdocuments/metal.h"       // `sz_subdocuments_engine_init_metal`
#endif // STRINGZILLA_HEADER_ONLY

#if STRINGZILLA_HEADER_ONLY

STRINGZILLA_API sz_status_t sz_subdocuments_engine_init(sz_subdocuments_engine_t *engine,
                                                        sz_strings_view_t const *paths, sz_subdocuments_format_t format,
                                                        sz_subdocuments_options_t options, sz_size_t *malformed_index,
                                                        sz_capability_t capabilities, sz_allocator_t *allocator,
                                                        sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(paths), sz_unused_(format), sz_unused_(options), sz_unused_(malformed_index),
        sz_unused_(capabilities), sz_unused_(allocator), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API void sz_subdocuments_engine_free(sz_subdocuments_engine_t *engine, sz_stream_t stream) {
    sz_subdocuments_engine_free_(engine, stream);
}

STRINGZILLA_API sz_status_t sz_subdocuments_contains(sz_subdocuments_engine_t *engine,
                                                     sz_strings_view_t const *documents, sz_u1x8_t *contained,
                                                     sz_size_t *malformed_index, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(documents), sz_unused_(contained), sz_unused_(malformed_index), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_subdocuments_counts(sz_subdocuments_engine_t *engine, sz_strings_view_t const *documents,
                                                   sz_size_t *counts, sz_size_t counts_stride,
                                                   sz_size_t *malformed_index, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(documents), sz_unused_(counts), sz_unused_(counts_stride),
        sz_unused_(malformed_index), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_subdocuments_find(sz_subdocuments_engine_t *engine, sz_strings_view_t const *documents,
                                                 sz_match_t *matches, sz_size_t matches_capacity,
                                                 sz_size_t *matches_offsets, sz_size_t *malformed_index,
                                                 sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(documents), sz_unused_(matches), sz_unused_(matches_capacity),
        sz_unused_(matches_offsets), sz_unused_(malformed_index), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_subdocuments_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                        sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_unused_(kind), sz_unused_(capabilities);
    *kernel = STRINGZILLA_NULL, *capability = 0;
    return sz_missing_library_k;
}

#endif // STRINGZILLA_HEADER_ONLY

#ifdef __cplusplus
}
#endif // __cplusplus
#endif // STRINGZILLA_SUBDOCUMENTS_H_
