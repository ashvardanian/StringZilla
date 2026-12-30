/**
 *  @file cpp/stringzilla/stringzilla.hpp
 *  @author Ash Vardanian
 *  @date December 19, 2023
 *  @brief StringZilla SDK for C++23 and newer, improving over the performance of
 *      @c std::string_view and @c std::string, mostly for substring search.
 *
 *  Every header stands alone, and this one includes them all. The containers, which call no kernel
 *  and need no library, live in <tt>include/stringzilla/</tt>:
 *
 *  - <tt>types.hpp</tt> - @c status_t, @c expected, @c heap_allocator and @c vector.
 *  - <tt>memory.hpp</tt> - @c policy_allocator, over the blocks of any C policy.
 *  - <tt>sets.hpp</tt> - @c byteset_t, @c look_up_table_t and the character sets.
 *  - <tt>string.hpp</tt> - @c string_view_t, @c string_span_t and the owning @c string.
 *  - <tt>strings.hpp</tt> - @c strings_view_t and the owned @c strings column.
 *
 *  The verbs, which link the library and mirror the C families, live in <tt>cpp/stringzilla/</tt>:
 *
 *  - <tt>devices.hpp</tt> - @c stream of the CPU or a GPU vendor, like @c cuda_stream_t, @c memory_copy,
 *    and the GPU allocators, like @c cuda_device_allocator and @c hip_pinned_allocator.
 *  - <tt>compare.hpp</tt> - @c starts_with, @c ends_with, @c remove_prefix and @c remove_suffix.
 *  - <tt>find.hpp</tt> - @c find, @c rfind, the byte-set searches, and the ranges of matches and splits.
 *  - <tt>hash.hpp</tt> - @c hash, @c bytesum, @c fill_random, @c hash_t and @c std::hash.
 *  - <tt>strings_verbs.hpp</tt> - @c strings_to_tape, @c strings_join, @c strings_lookup,
 *    @c strings_split and the other column verbs.
 *  - <tt>utf8_runes.hpp</tt>, <tt>utf8_tokens.hpp</tt>, <tt>utf8_wordbreaks.hpp</tt>, <tt>utf8_graphemes.hpp</tt>,
 *    <tt>utf8_sentences.hpp</tt>, <tt>utf8_linebreaks.hpp</tt>, <tt>utf8_normalize.hpp</tt>, <tt>utf8_uncased.hpp</tt> -
 *    the UTF-8 counts, ranges, normalization and case-insensitive verbs.
 *  - <tt>sort.hpp</tt> - @c sort_order and @c sort_uncased_order.
 *  - <tt>intersect.hpp</tt> - @c intersect.
 *  - <tt>levenshtein.hpp</tt> - @c levenshtein_engine, edit distances of query batches.
 *  - <tt>ngrams.hpp</tt> - @c ngrams_engine, N-gram overlaps and MinHash sketches.
 *  - <tt>substrings.hpp</tt> - @c substrings_engine, multi-pattern substring search.
 *  - <tt>subdocuments.hpp</tt> - @c subdocuments_engine, JSON and XML path queries.
 *  - <tt>regex.hpp</tt> - @c regex_engine, multi-pattern regular expressions.
 *
 *  @see Compile Health: https://artificial-mind.net/projects/compile-health/
 *  @see StringZilla: https://github.com/ashvardanian/StringZilla/blob/main/README.md
 *  @see C++ Standard String: https://en.cppreference.com/w/cpp/header/string
 */
#ifndef STRINGZILLA_HPP_
#define STRINGZILLA_HPP_

#if defined(STRINGZILLA_HEADER_ONLY) && STRINGZILLA_HEADER_ONLY
#error "The StringZilla C++ SDK links the library; link stringzilla::cpp, not stringzilla::header"
#endif

#include "stringzilla/types.hpp"   // `byte_t`
#include "stringzilla/memory.hpp"  // `policy_allocator`
#include "stringzilla/sets.hpp"    // `carray`
#include "stringzilla/string.hpp"  // `string`, `string_slice`
#include "stringzilla/strings.hpp" // `strings`

#include "stringzilla/devices.hpp"         // `stream`, `cuda_stream_t`
#include "stringzilla/compare.hpp"         // `starts_with`, `ends_with`
#include "stringzilla/find.hpp"            // `find`, `rfind`
#include "stringzilla/hash.hpp"            // `hash`, `bytesum`
#include "stringzilla/strings_verbs.hpp"   // `hash_strings`, `strings_join`
#include "stringzilla/utf8_runes.hpp"      // `utf8_count`, `utf8_runes_view`
#include "stringzilla/utf8_tokens.hpp"     // `utf8_newlines`, `utf8_whitespaces`
#include "stringzilla/utf8_wordbreaks.hpp" // `utf8_wordbreaks`
#include "stringzilla/utf8_graphemes.hpp"  // `utf8_graphemes`
#include "stringzilla/utf8_sentences.hpp"  // `utf8_sentences`
#include "stringzilla/utf8_linebreaks.hpp" // `utf8_linebreaks`
#include "stringzilla/utf8_normalize.hpp"  // `utf8_normalize`
#include "stringzilla/utf8_uncased.hpp"    // `utf8_uncased_search`, `utf8_uncased_order`
#include "stringzilla/sort.hpp"            // `sort_order`
#include "stringzilla/intersect.hpp"       // `intersect`
#include "stringzilla/levenshtein.hpp"     // `levenshtein_engine_t`
#include "stringzilla/ngrams.hpp"          // `ngrams_engine_t`
#include "stringzilla/substrings.hpp"      // `substrings_engine_t`
#include "stringzilla/subdocuments.hpp"    // `subdocuments_engine_t`
#include "stringzilla/regex.hpp"           // `regex_engine_t`

#endif // STRINGZILLA_HPP_
