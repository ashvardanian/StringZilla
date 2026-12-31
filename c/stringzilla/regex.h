/**
 *  @file c/stringzilla/regex.h
 *  @author Ash Vardanian
 *  @date October 13, 2026
 *  @brief Multi-pattern regular expressions: one compiled pair of automata over many haystacks.
 *
 *  A vocabulary of RE2-syntax patterns compiles once into two DFAs over one byte-class map, and
 *  every haystack then streams through them whatever the pattern count. Matches are leftmost-first
 *  across the union of patterns, ties going to the lower pattern index, which is what Rust's
 *  @c regex, RE2, Python's @c re and Arrow report.
 *
 *  The start-finding automaton walks a window right to left and marks every position a match can
 *  start at; the end-finding one walks forward from one marked start until it dies. A search takes
 *  the first marked start at or past its cursor, walks to its end, and moves the cursor there, so
 *  the bytes it walks are the window once plus each match and its lookahead. A window that does not
 *  end the haystack needs its entry state: a cased DFA walk on CPUs guesses it from the bytes right
 *  of its edge and settles the guess against the window right of it once both are walked; other
 *  walks prime it, every state walking the bytes right of the edge together until one remains.
 *
 *  Bounded gaps like <tt>.{0,40}</tt> can push either DFA past its fixed budget of states. The
 *  start-finding one then gives way to a bit-parallel automaton whose step grows with the pattern's
 *  character classes, and the end-finding one to a PikeVM whose step grows with the live states.
 *  GPUs cut the haystacks into chunks, one per thread, and settle what crosses a chunk's edge by
 *  pointer doubling, so one long haystack fills them too.
 *
 *  @section regex_api Public API
 *
 *  - @ref sz_regex_engine_init → compiles a vocabulary for the best capability of a mask;
 *  - @ref sz_regex_workspace → the scratch bytes any verb below needs, from sizes alone;
 *  - @ref sz_regex_contains → which haystacks hold any match, one bit each;
 *  - @ref sz_regex_counts → how many matches each haystack holds;
 *  - @ref sz_regex_search → every match, located by haystack, pattern and byte span;
 *  - @ref sz_regex_replace → the haystacks rewritten with a replacement per pattern, naming groups;
 *  - @ref sz_regex_extract → the groups of each haystack's first match of one pattern, as matches;
 *  - @ref sz_regex_find_kernel → the kernel any of them would run, for a caller that keeps it.
 *
 *  Every verb reads a const engine, so threads and streams share one, each with a workspace of its
 *  own, and split a batch between haystacks, never within one, as a match can cross any cut. A
 *  device verb only enqueues, but on Metal it first waits once to check nonempty tape extents.
 *
 *  @section regex_syntax Syntax
 *
 *  Patterns are RE2's: UTF-8 literals, escaped metacharacters, <tt>\\n \\t \\r \\f \\v \\a</tt>, <tt>\\xHH</tt> and
 *  <tt>\\x{H…}</tt> naming codepoints, <tt>.</tt> for any codepoint but a line feed, bracketed classes with
 *  ranges, negation and ASCII POSIX names, the ASCII Perl classes <tt>\\d \\D \\w \\W</tt>, the Unicode
 *  White_Space classes <tt>\\s \\S</tt>, the anchors <tt>^ $ \\A \\z</tt>, the ASCII word boundaries <tt>\\b \\B</tt>,
 *  plain, non-capturing and named groups, <tt>|</tt>, greedy and lazy <tt>* + ? {n} {n,} {n,m}</tt>, and the
 *  flags <tt>(?i)</tt>, <tt>(?s)</tt>, <tt>(?m)</tt> and <tt>(?U)</tt>, set for the rest of a group or scoped as <tt>(?i:…)</tt>.
 *  Plain and named groups capture, numbered from one per pattern by their opening parenthesis, as
 *  @ref sz_regex_engine_t::patterns_groups records.
 *
 *  Unicode properties, as Unicode 17.0.0 assigns them, are <tt>\\p{…}</tt> and <tt>\\P{…}</tt> outside and inside
 *  classes, or <tt>\\pL</tt> by one letter: every general category by its short name, major like @c L or
 *  minor like @c Lu, @c LC, @c White_Space, and the scripts @c Han, @c Hiragana, @c Katakana and
 *  @c Hangul. Classes nest, and <tt>&&</tt> intersects the items around it as @c regex-syntax reads it, so
 *  <tt>[\\p{L}&&[^\\p{Han}]]</tt> holds the letters outside the Han script. Under <tt>(?i)</tt>, a cased engine
 *  matches every codepoint folding as a pattern's does, the long @c s for @c s and the Kelvin sign
 *  for @c k, and folds a negated class before it complements and an operand before it intersects.
 *
 *  Beyond RE2, the lookaheads <tt>(?=…)</tt> and <tt>(?!…)</tt> and the lookbehinds <tt>(?&lt;=…)</tt> and <tt>(?&lt;!…)</tt> test
 *  whether their body matches from or up to a position, whatever its width, and nest freely; a body
 *  holds no capturing group, and a vocabulary holds at most 26 of them. Up to six, nested ones
 *  included, become columns of both DFAs; a vocabulary of more walks slower automata instead.
 *
 *  Refused with @c sz_invalid_syntax_k: backreferences, a capturing group inside a lookaround or
 *  more lookarounds than that, other property names, <tt>(?-i)</tt> in an @c sz_uncased_k engine,
 *  possessive and atomic forms, <tt>\\Z</tt>, <tt>\\G</tt>, <tt>\\C</tt>, <tt>\\Q</tt>, malformed UTF-8, unbalanced groups, more
 *  than a thousand nested counted repetitions, and the forms RE2 and @c regex-syntax read apart: a
 *  brace that opens no counted repetition, a quantifier on a quantifier, an empty operand of <tt>&&</tt>,
 *  and the @c -- and <tt>~~</tt> operators.
 *
 *  @section regex_uncased Case Folding
 *
 *  An @c sz_uncased_k engine folds its patterns once and every haystack as it walks, with the
 *  full <tt>CaseFolding.txt</tt> folding @c substrings uses, so @c ß matches @c ss and the Kelvin sign
 *  matches @c k. A class holds the folds of its members, a member folding to several codepoints
 *  joining as an alternative after it, so <tt>[ß]</tt> matches @c ss; a negated class, <tt>.</tt> among them,
 *  complements the single-codepoint folds of its members, so it matches one folded codepoint.
 *  Anchors, <tt>\\b</tt> and lookarounds are judged on the folded text, lookarounds only between whole
 *  codepoints, as none holds inside the folds of one.
 *
 *  Which match is taken is settled on the folded text, and its span is whole haystack letters: one
 *  starting or ending inside the folds of a codepoint snaps outward to all of it, the search
 *  resuming past it, and an empty match is never reported there. The tightest span wins, so a match
 *  starts at the latest place where the same pattern matches the same folded text ending in the
 *  same letter: <tt>ss</tt> is found in "sßx" as the @c ß alone, while <tt>s+</tt> takes both letters of "ßß".
 *  @b sz_regex_replace() rewrites a letter only when the pattern matched all of it, and then once.
 *
 *  An engine compiled by @c sz_regex_engine_init_serial into a device-readable allocator is a valid
 *  argument to every @c _simt_ walk, by value or rebased onto a device block.
 */
#ifndef STRINGZILLA_REGEX_H_
#define STRINGZILLA_REGEX_H_

#include "stringzilla/types.h"        // `sz_size_t`
#include "stringzilla/capabilities.h" // `sz_kernel_kind_t`, `sz_kernel_punned_t`
#include "stringzilla/memory.h"       // `sz_engine_release_device_`

#ifdef __cplusplus
extern "C" {
#endif

#pragma region Core API

/**
 *  @brief Compiles @p patterns for the best capability of @p capabilities that has an init kernel.
 *
 *  @param[out] engine Left untouched unless the call succeeds.
 *  @param[in] patterns The vocabulary, read on the host; a pattern's index is the @c needle_index
 *      its matches report, and the lower index wins between patterns matching at one position.
 *  @param[in] case_sensitivity Whether patterns match bytes as written, or both sides are folded
 *      first, as the section on case folding describes.
 *  @param[in] matches_budget Candidate starts a segment of a device call may mark, or zero for a
 *      default; a host tier ignores it.
 *  @param[out] malformed_index Where the index of the first refused pattern is written, only when
 *      the call returns @c sz_invalid_syntax_k; may be @c STRINGZILLA_NULL.
 *  @param[in] allocator Where the host block comes from, or @c STRINGZILLA_NULL for the heap, or
 *      Metal shared memory; on CUDA and ROCm kernels read a copy queued into device memory.
 *      Stored by value, so @ref sz_regex_engine_free needs none.
 *  @param[in] capabilities One device's capabilities, like @c sz_capabilities_enabled_cpu reports.
 *  @param[in] stream Null on the CPU, or the device stream the call is enqueued on.
 *
 *  A device tier sizes the workspace by the matches budget, and a segment marking more candidate
 *  starts than it holds reports the rest in the verbs' overflow word.
 *
 *  @par Statuses:
 *  - @c sz_invalid_syntax_k An empty vocabulary or a pattern outside the syntax above.
 *  - @c sz_missing_kernel_k No capability of the mask has an init.
 *  - @c sz_overflow_risk_k An NFA exceeds a 32-bit state id, or @p patterns holds 2^28 or more.
 *  - @c sz_device_memory_mismatch_k A @p stream or @p allocator its capability cannot use.
 */
STRINGZILLA_API sz_status_t sz_regex_engine_init(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                 sz_case_sensitivity_t case_sensitivity, sz_size_t matches_budget,
                                                 sz_size_t *malformed_index, sz_allocator_t *allocator,
                                                 sz_capability_t capabilities, sz_stream_t stream);

/** Returns the engine's block to the allocator that built it, once the work queued on @p stream is
 *  done with it, emptying @p engine. Join every other stream using it first. */
STRINGZILLA_API void sz_regex_engine_free(sz_regex_engine_t *engine, sz_stream_t stream);

/**
 *  @brief The workspace every verb of @p engine takes for up to @p haystacks_count haystacks of
 *      @p haystacks_bytes bytes together, from those sizes alone.
 *
 *  One workspace serves every verb, one call at a time. A CPU reuses it for each haystack.
 *  A GPU counts one input position per byte and one more at the end of each haystack. The fastest
 *  size budgets for all positions and the smallest for the ends alone. Capture slots hold the start
 *  and end of each group separately.
 *
 *  A GPU segment holds one chunk of 64 positions per thread, up to the device's resident threads.
 *  Both sizes stop growing when the segment count reaches the chunks per segment. On 188 SMs that
 *  covers 2^42 positions. Matching refuses more haystacks regardless of workspace size. Extra space
 *  can cost empty launches, some 45 us per extra segment of 2^24 positions on 188 SMs.
 *
 *  @param[in] engine The compiled vocabulary, which the workspace is sized for.
 *  @param[in] haystacks_count The most haystacks one call will carry.
 *  @param[in] haystacks_bytes The most bytes they will span together, the last offset of a tape;
 *      a CPU sizes its walk for one haystack this long.
 *  @param[out] workspace The fastest and smallest sizes in @c device, equal on the CPU.
 *  @param[in] stream Null on the CPU, or the GPU stream naming the device, which is never joined.
 *
 *  @note Reads no text and never joins.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k The workspace size or the device position count overflows.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A stream on the CPU, or on a device one or an engine the device
 *    of @p stream cannot use.
 */
STRINGZILLA_API sz_status_t sz_regex_workspace(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                               sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                               sz_stream_t stream);

/**
 *  @brief Marks which haystacks hold at least one match of any pattern, stopping each walk at its
 *      first match, the lightest verb of the engine.
 *
 *  Device rounds walk every byte at once, as the counts' do, and keep only which haystacks matched.
 *  On Metal, a byte-exact engine without lookarounds runs no rounds, and each haystack's walk stops
 *  at its first match instead, unless a pattern matches empty in some places only, like <tt>\\B</tt>.
 *
 *  @param[in] engine A compiled vocabulary.
 *  @param[in] haystacks The texts to search, in any layout; their bytes are read in place.
 *  @param[out] contained One bit per haystack, eight to a byte, the lowest bit first: set when that
 *      haystack matches, with the bits past the last haystack written as zero.
 *  @param[out] overflow As @ref sz_regex_counts takes it.
 *  @param[in] workspace As @ref sz_regex_counts takes it.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream Null on the CPU, or the device stream the call is enqueued on.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k A null @p overflow, or a null or short @p workspace.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A @p stream the engine's capability cannot use, or on a device,
 *    an argument it cannot address, a haystacks accessor included.
 */
STRINGZILLA_API sz_status_t sz_regex_contains(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                              sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                              sz_size_t workspace_bytes, sz_stream_t stream);

/**
 *  @brief Counts the vocabulary's leftmost-first matches in every haystack, one count per haystack.
 *
 *  Every verb runs the kernel of the capability @p engine was compiled for. A device one enqueues
 *  on @p stream and returns, so the caller joins @p stream before reading any output, @p overflow
 *  included, or reusing @p workspace. A device call whose input exceeds the positions its workspace
 *  spans, or whose segment marks more candidate starts than the engine's matches budget, writes how
 *  many to @p overflow, leaving its outputs undefined: grow the workspace or the matches budget.
 *
 *  @param[in] engine A compiled vocabulary.
 *  @param[in] haystacks The texts to search, in any layout; their bytes are read in place.
 *      Malformed UTF-8 is searched as is: no class or literal matches a malformed byte.
 *  @param[out] counts The per-haystack counts, haystack h starting @c h * @p counts_stride bytes
 *      past @p counts.
 *  @param[in] counts_stride Bytes from one haystack's count to the next, a nonzero multiple of
 *      @c sizeof(sz_size_t), so a strided call can write one column of a feature matrix of
 *      @b [haystacks, vocabularies] counts.
 *  @param[out] overflow Zero when the call ran whole; written in stream order, device-reachable on
 *      a device, and always zero on the CPU.
 *  @param[in] workspace Scratch of at least @c device.smallest_bytes on @c sz_default_alignment_k,
 *      sized by @ref sz_regex_workspace; host memory on the CPU and device-reachable on a device,
 *      untouched until the call is done.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream Null on the CPU, or the device stream the call is enqueued on.
 *
 *  @note Scratch comes from @p workspace. Metal may allocate host memory for queue bookkeeping, and
 *      waits for earlier work on @p stream to check that each tape ends inside its block; CUDA and
 *      ROCm never join.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k @p counts_stride is zero or not a whole number of entries, a
 *    null @p overflow, or a null or short @p workspace, all before any launch.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A @p stream the engine's capability cannot use, or on a device,
 *    an argument it cannot address, a haystacks accessor included.
 *  - @c sz_bad_alloc_k Metal could not allocate host memory for queue bookkeeping.
 */
STRINGZILLA_API sz_status_t sz_regex_counts(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                            sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                            void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);

/**
 *  @brief Reports every leftmost-first match of the vocabulary in every haystack.
 *
 *  Within a haystack, matches share no bytes and come in ascending order of start; an empty match
 *  is never reported where the previous match ended, as Rust's @c find_iter does, nor before a
 *  UTF-8 continuation byte, so none splits a codepoint.
 *
 *  @param[in] engine A compiled vocabulary.
 *  @param[in] haystacks The texts to search; their bytes are read in place and never copied.
 *  @param[out] matches Room for @p matches_capacity matches, ascending by haystack, then by start;
 *      @c STRINGZILLA_NULL together with a zero capacity makes the call a pure size query.
 *  @param[in] matches_capacity Entries @p matches holds; only the first that many are written.
 *  @param[out] matches_offsets One boundary per haystack into the full list of matches plus one,
 *      the last being the total; true whether or not the matches fit, which sizes the next call.
 *  @param[out] overflow As @ref sz_regex_counts takes it.
 *  @param[in] workspace As @ref sz_regex_counts takes it.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream Null on the CPU, or the device stream the call is enqueued on.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k A null @p overflow, or a null or short @p workspace.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A @p stream the engine's capability cannot use, or on a device,
 *    an argument it cannot address, a haystacks accessor included.
 */
STRINGZILLA_API sz_status_t sz_regex_search(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                            sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                            sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                            sz_stream_t stream);

/**
 *  @brief Rewrites every haystack, substituting each match with its pattern's replacement,
 *      into one @p target.
 *
 *  A replacement is copied as written, except that <tt>$$</tt> stands for one dollar and <tt>$N</tt>, <tt>${N}</tt> and
 *  <tt>${name}</tt> for the text of that group of the match's pattern, <tt>$0</tt> being the whole match; a group
 *  that took no part in the match or does not exist is empty, and a dollar starting no reference
 *  stands for itself, so <tt>$1a</tt> is group one followed by @c a. Groups are read only for the matches
 *  whose replacement names them, by a PikeVM over each such match's own span.
 *
 *  An @c sz_uncased_k engine rewrites a letter only when the pattern matched all of it, and then
 *  once. A match counts when it covers whole letters, or when it lies inside one letter, from its
 *  start on, and the same pattern goes on matching through the rest of that letter. So <tt>.</tt> rewrites
 *  "aß" twice, <tt>s</tt> rewrites @c ß once, and <tt>t</tt> leaves the ligature @c ﬆ unchanged, where the other
 *  verbs still report it. The match is chosen first, as @ref sz_regex_search chooses it, so where
 *  it is refused no other pattern takes its place: <tt>sss</tt> then <tt>ss</tt> rewrite only the second letter
 *  of "ßß", as <tt>sss|ss</tt> would.
 *
 *  @param[in] engine A compiled vocabulary.
 *  @param[in] haystacks The texts to rewrite; their bytes are read in place and never copied.
 *  @param[in] replacements One replacement per pattern, indexed by pattern; an empty one deletes.
 *  @param[out] target Room for @p target_capacity bytes, or @c STRINGZILLA_NULL with zero capacity
 *      to size only.
 *  @param[in] target_capacity Bytes @p target holds; only the first that many are written.
 *  @param[out] offsets One rewritten boundary per haystack plus one, the last being the total;
 *      true whether or not the target held the result, which sizes the next call.
 *  @param[out] overflow As @ref sz_regex_counts takes it.
 *  @param[in] workspace As @ref sz_regex_counts takes it.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream Null on the CPU, or the device stream the call is enqueued on.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k @p replacements lacks one entry per pattern, a null @p overflow,
 *    or a null or short @p workspace.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A @p stream the engine's capability cannot use, or on a device,
 *    an argument it cannot address, a haystacks accessor included.
 */
STRINGZILLA_API sz_status_t sz_regex_replace(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                             sz_strings_view_t const *replacements, sz_ptr_t target,
                                             sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                             void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);

/**
 *  @brief Locates the groups of each haystack's first match of @p pattern_index, as Pandas
 *      <tt>str.extract</tt> reads them.
 *
 *  A haystack with such a match gets one row for the whole match, @c needle_index zero, then one
 *  row per group that took part, @c needle_index naming the group; a haystack without one gets no
 *  rows, so a group that took no part is told apart from an empty one. The first match of a pattern
 *  is the first the vocabulary reports with that @c needle_index.
 *
 *  @param[in] engine A compiled vocabulary.
 *  @param[in] haystacks The texts to search; their bytes are read in place and never copied.
 *  @param[in] pattern_index The pattern whose groups to locate.
 *  @param[out] groups Room for @p groups_capacity rows, or @c STRINGZILLA_NULL with zero capacity
 *      to size only.
 *  @param[in] groups_capacity Rows @p groups holds; only the first that many are written.
 *  @param[out] groups_offsets One boundary per haystack plus one, the last being the total;
 *      true whether or not @p groups held them, which sizes the next call.
 *  @param[out] overflow As @ref sz_regex_counts takes it.
 *  @param[in] workspace As @ref sz_regex_counts takes it.
 *  @param[in] workspace_bytes Bytes of @p workspace.
 *  @param[in] stream Null on the CPU, or the device stream the call is enqueued on.
 *
 *  @par Statuses:
 *  - @c sz_unexpected_dimensions_k @p pattern_index is past the vocabulary, a null @p overflow, or
 *    a null or short @p workspace.
 *  - @c sz_misaligned_k A @p workspace off @c sz_default_alignment_k.
 *  - @c sz_missing_kernel_k An empty engine.
 *  - @c sz_device_code_mismatch_k One tier's own export given an engine another tier built.
 *  - @c sz_device_memory_mismatch_k A @p stream the engine's capability cannot use, or on a device,
 *    an argument it cannot address, a haystacks accessor included.
 */
STRINGZILLA_API sz_status_t sz_regex_extract(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                             sz_size_t pattern_index, sz_match_t *groups, sz_size_t groups_capacity,
                                             sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
                                             sz_size_t workspace_bytes, sz_stream_t stream);

/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_serial(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                        sz_case_sensitivity_t case_sensitivity,
                                                        sz_size_t matches_budget, sz_size_t *malformed_index,
                                                        sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_serial(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                      sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_serial(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                     sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                     sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_serial(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                   void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_serial(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_match_t *matches, sz_size_t matches_capacity,
                                                   sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_serial(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_strings_view_t const *replacements, sz_ptr_t target,
                                                    sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_serial(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_size_t pattern_index, sz_match_t *groups,
                                                    sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                    sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                    sz_stream_t stream);

#if STRINGZILLA_TARGET_HASWELL
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_haswell(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                         sz_case_sensitivity_t case_sensitivity,
                                                         sz_size_t matches_budget, sz_size_t *malformed_index,
                                                         sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_haswell(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                       sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                       sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_haswell(sz_regex_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_haswell(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_haswell(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_match_t *matches, sz_size_t matches_capacity,
                                                    sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_haswell(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks,
                                                     sz_strings_view_t const *replacements, sz_ptr_t target,
                                                     sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_haswell(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_size_t pattern_index,
                                                     sz_match_t *groups, sz_size_t groups_capacity,
                                                     sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ICELAKE
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_icelake(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                         sz_case_sensitivity_t case_sensitivity,
                                                         sz_size_t matches_budget, sz_size_t *malformed_index,
                                                         sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_icelake(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                       sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                       sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_icelake(sz_regex_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_icelake(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_icelake(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_match_t *matches, sz_size_t matches_capacity,
                                                    sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_icelake(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks,
                                                     sz_strings_view_t const *replacements, sz_ptr_t target,
                                                     sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                     void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_icelake(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_size_t pattern_index,
                                                     sz_match_t *groups, sz_size_t groups_capacity,
                                                     sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_NEON
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_neon(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                      sz_case_sensitivity_t case_sensitivity, sz_size_t matches_budget,
                                                      sz_size_t *malformed_index, sz_allocator_t *allocator,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_neon(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                    sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                    sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_neon(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_neon(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                 sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                 void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_neon(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                 sz_match_t *matches, sz_size_t matches_capacity,
                                                 sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                 sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_neon(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_strings_view_t const *replacements, sz_ptr_t target,
                                                  sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_neon(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_size_t pattern_index, sz_match_t *groups,
                                                  sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                  sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                  sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_POWERVSX
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_powervsx(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                          sz_case_sensitivity_t case_sensitivity,
                                                          sz_size_t matches_budget, sz_size_t *malformed_index,
                                                          sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_powervsx(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                        sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                        sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_powervsx(sz_regex_engine_t const *engine,
                                                       sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                       sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                       sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_powervsx(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_size_t *counts,
                                                     sz_size_t counts_stride, sz_size_t *overflow, void *workspace,
                                                     sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_powervsx(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_match_t *matches,
                                                     sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                                     sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                     sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_powervsx(sz_regex_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks,
                                                      sz_strings_view_t const *replacements, sz_ptr_t target,
                                                      sz_size_t target_capacity, sz_size_t *offsets,
                                                      sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_powervsx(sz_regex_engine_t const *engine,
                                                      sz_strings_view_t const *haystacks, sz_size_t pattern_index,
                                                      sz_match_t *groups, sz_size_t groups_capacity,
                                                      sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
                                                      sz_size_t workspace_bytes, sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_CUDA
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_cuda(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                      sz_case_sensitivity_t case_sensitivity, sz_size_t matches_budget,
                                                      sz_size_t *malformed_index, sz_allocator_t *allocator,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_cuda(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                    sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                    sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_cuda(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_cuda(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                 sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                 void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_cuda(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                 sz_match_t *matches, sz_size_t matches_capacity,
                                                 sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                 sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_cuda(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_strings_view_t const *replacements, sz_ptr_t target,
                                                  sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_cuda(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_size_t pattern_index, sz_match_t *groups,
                                                  sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                  sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                  sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_AMPERE
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_ampere(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                        sz_case_sensitivity_t case_sensitivity,
                                                        sz_size_t matches_budget, sz_size_t *malformed_index,
                                                        sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_ampere(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                      sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_ampere(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                     sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                     sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_ampere(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                   void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_ampere(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_match_t *matches, sz_size_t matches_capacity,
                                                   sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_ampere(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_strings_view_t const *replacements, sz_ptr_t target,
                                                    sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_ampere(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_size_t pattern_index, sz_match_t *groups,
                                                    sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                    sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                    sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_HOPPER
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_hopper(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                        sz_case_sensitivity_t case_sensitivity,
                                                        sz_size_t matches_budget, sz_size_t *malformed_index,
                                                        sz_allocator_t *allocator, sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_hopper(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                      sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_hopper(sz_regex_engine_t const *engine,
                                                     sz_strings_view_t const *haystacks, sz_u1x8_t *contained,
                                                     sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                     sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_hopper(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                   void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_hopper(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_match_t *matches, sz_size_t matches_capacity,
                                                   sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_hopper(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_strings_view_t const *replacements, sz_ptr_t target,
                                                    sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                    void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_hopper(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_size_t pattern_index, sz_match_t *groups,
                                                    sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                    sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                    sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_ROCM
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_rocm(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                      sz_case_sensitivity_t case_sensitivity, sz_size_t matches_budget,
                                                      sz_size_t *malformed_index, sz_allocator_t *allocator,
                                                      sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_rocm(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                    sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                    sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                                   sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                 sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                 void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                 sz_match_t *matches, sz_size_t matches_capacity,
                                                 sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                 sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_strings_view_t const *replacements, sz_ptr_t target,
                                                  sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_rocm(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_size_t pattern_index, sz_match_t *groups,
                                                  sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                  sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                  sz_stream_t stream);
#endif

#if STRINGZILLA_TARGET_METAL
/** @copydoc sz_regex_engine_init */
STRINGZILLA_API sz_status_t sz_regex_engine_init_metal(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                       sz_case_sensitivity_t case_sensitivity, sz_size_t matches_budget,
                                                       sz_size_t *malformed_index, sz_allocator_t *allocator,
                                                       sz_stream_t stream);
/** @copydoc sz_regex_workspace */
STRINGZILLA_API sz_status_t sz_regex_workspace_metal(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                                     sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                                     sz_stream_t stream);
/** @copydoc sz_regex_contains */
STRINGZILLA_API sz_status_t sz_regex_contains_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                    sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                                    sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_counts */
STRINGZILLA_API sz_status_t sz_regex_counts_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                                  void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_search */
STRINGZILLA_API sz_status_t sz_regex_search_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                  sz_match_t *matches, sz_size_t matches_capacity,
                                                  sz_size_t *matches_offsets, sz_size_t *overflow, void *workspace,
                                                  sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_replace */
STRINGZILLA_API sz_status_t sz_regex_replace_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_strings_view_t const *replacements, sz_ptr_t target,
                                                   sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                                   void *workspace, sz_size_t workspace_bytes, sz_stream_t stream);
/** @copydoc sz_regex_extract */
STRINGZILLA_API sz_status_t sz_regex_extract_metal(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                                   sz_size_t pattern_index, sz_match_t *groups,
                                                   sz_size_t groups_capacity, sz_size_t *groups_offsets,
                                                   sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                                   sz_stream_t stream);
#endif

/**
 *  @brief Finds the regex kernel of @p kind, from the best of @p capabilities.
 *  @param[in] kind The verb whose kernel to find.
 *  @param[in] capabilities The mask to pick the best capability from.
 *  @param[out] kernel The kernel, or null when none of @p capabilities has it.
 *  @param[out] capability The capability the kernel belongs to, or zero.
 *
 *  @par Statuses:
 *  - @c sz_missing_kernel_k
 *  - @c sz_missing_library_k Header-only.
 */
STRINGZILLA_API sz_status_t sz_regex_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                 sz_kernel_punned_t *kernel, sz_capability_t *capability);

#pragma endregion Core API

#if STRINGZILLA_HEADER_ONLY
#include "stringzilla/regex/serial.h"   // `sz_regex_engine_free_`
#include "stringzilla/regex/haswell.h"  // `sz_regex_engine_init_haswell`
#include "stringzilla/regex/icelake.h"  // `sz_regex_engine_init_icelake`
#include "stringzilla/regex/neon.h"     // `sz_regex_engine_init_neon`
#include "stringzilla/regex/powervsx.h" // `sz_regex_engine_init_powervsx`
#include "stringzilla/regex/cuda.cuh"   // `sz_regex_engine_init_cuda`
#include "stringzilla/regex/rocm.cuh"   // `sz_regex_engine_init_rocm`
#include "stringzilla/regex/metal.h"    // `sz_regex_engine_init_metal`
#endif                                  // STRINGZILLA_HEADER_ONLY

#if STRINGZILLA_HEADER_ONLY

STRINGZILLA_API sz_status_t sz_regex_engine_init(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                                 sz_case_sensitivity_t case_sensitivity, sz_size_t matches_budget,
                                                 sz_size_t *malformed_index, sz_allocator_t *allocator,
                                                 sz_capability_t capabilities, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(patterns), sz_unused_(case_sensitivity), sz_unused_(malformed_index),
        sz_unused_(matches_budget), sz_unused_(capabilities), sz_unused_(allocator), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API void sz_regex_engine_free(sz_regex_engine_t *engine, sz_stream_t stream) {
    sz_engine_release_device_(&engine->tables, engine->capability, stream);
    sz_regex_engine_free_(engine, stream);
}

STRINGZILLA_API sz_status_t sz_regex_workspace(sz_regex_engine_t const *engine, sz_size_t haystacks_count,
                                               sz_size_t haystacks_bytes, sz_workspace_t *workspace,
                                               sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks_count), sz_unused_(haystacks_bytes), sz_unused_(workspace),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_regex_contains(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                              sz_u1x8_t *contained, sz_size_t *overflow, void *workspace,
                                              sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(contained), sz_unused_(overflow), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_regex_counts(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                            sz_size_t *counts, sz_size_t counts_stride, sz_size_t *overflow,
                                            void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(counts), sz_unused_(counts_stride), sz_unused_(overflow),
        sz_unused_(workspace), sz_unused_(workspace_bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_regex_search(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                            sz_match_t *matches, sz_size_t matches_capacity, sz_size_t *matches_offsets,
                                            sz_size_t *overflow, void *workspace, sz_size_t workspace_bytes,
                                            sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(matches), sz_unused_(matches_capacity),
        sz_unused_(matches_offsets), sz_unused_(overflow), sz_unused_(workspace), sz_unused_(workspace_bytes),
        sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_regex_replace(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                             sz_strings_view_t const *replacements, sz_ptr_t target,
                                             sz_size_t target_capacity, sz_size_t *offsets, sz_size_t *overflow,
                                             void *workspace, sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(replacements), sz_unused_(target),
        sz_unused_(target_capacity), sz_unused_(offsets), sz_unused_(overflow), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_regex_extract(sz_regex_engine_t const *engine, sz_strings_view_t const *haystacks,
                                             sz_size_t pattern_index, sz_match_t *groups, sz_size_t groups_capacity,
                                             sz_size_t *groups_offsets, sz_size_t *overflow, void *workspace,
                                             sz_size_t workspace_bytes, sz_stream_t stream) {
    sz_unused_(engine), sz_unused_(haystacks), sz_unused_(pattern_index), sz_unused_(groups),
        sz_unused_(groups_capacity), sz_unused_(groups_offsets), sz_unused_(overflow), sz_unused_(workspace),
        sz_unused_(workspace_bytes), sz_unused_(stream);
    return sz_missing_library_k;
}

STRINGZILLA_API sz_status_t sz_regex_find_kernel(sz_kernel_kind_t kind, sz_capability_t capabilities,
                                                 sz_kernel_punned_t *kernel, sz_capability_t *capability) {
    sz_unused_(kind), sz_unused_(capabilities);
    *kernel = STRINGZILLA_NULL, *capability = 0;
    return sz_missing_library_k;
}

#endif // STRINGZILLA_HEADER_ONLY

#ifdef __cplusplus
}
#endif // __cplusplus
#endif // STRINGZILLA_REGEX_H_
