/**
 *  @file bench/cross.hpp
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Kernel-level benchmarks, shared by the family files and the per-architecture cross files.
 *
 *  Each family's adapters take their kernel by pointer and wrap it into the harness's callables.
 *  The family files run them over the dispatch points, and each `cross_<arch>.cpp` over its
 *  architecture's kernels by name, one section per capability, stress-tested against the serial
 *  kernel of the same operation and logged relative to it, which `cross_serial.cpp` times first.
 *
 *  CPU paths use direct kernels so header-only benchmarks need no compiled dispatch library.
 */
#pragma once
#ifndef STRINGZILLA_BENCH_CROSS_HPP_
#define STRINGZILLA_BENCH_CROSS_HPP_

#include <cstdint> // `std::uintptr_t`
#include <cstring> // `std::memcpy`

#include <array>         // `std::array`
#include <deque>         // `std::deque`
#include <functional>    // `std::less`
#include <map>           // `std::map`
#include <numeric>       // `std::iota`
#include <optional>      // `std::optional`
#include <stdexcept>     // `std::runtime_error`
#include <string>        // `std::string`
#include <string_view>   // `std::string_view`
#include <unordered_map> // `std::unordered_map`
#include <unordered_set> // `std::unordered_set`
#include <variant>       // `std::variant`
#include <vector>        // `std::vector`

#include <fmt/format.h> // `fmt::format`

#include "stringzilla/regex.h"        // `sz_regex_engine_t`
#include "stringzilla/subdocuments.h" // `sz_subdocuments_engine_t`

#include "harness.hpp"    // `corpus_t`
#include "substrings.cuh" // `substrings_dictionary_t`, `substrings_counts_from_sz`

namespace ashvardanian::stringzilla::bench {

#pragma region Cross Sections

/** Prints a kernel's @p row against the serial kernel @p serial_name, or keeps it as that one. */
inline void log_kernel(environment_t &env, std::optional<row_t> const &row, std::string_view serial_name) {
    if (!row) return;
    if (row->name == serial_name) {
        print(*row);
        env.serial_rows.insert_or_assign(row->name, *row);
    }
    else if (auto const serial = env.serial_rows.find(serial_name); serial != env.serial_rows.end())
        print(*row, baseline_of(serial->second));
    else print(*row);
}

/** Whether the filter keeps the kernel @p name but dropped the serial row it prints against. */
inline bool needs_serial_row(environment_t const &env, std::string_view name, std::string_view serial_name) {
    return name != serial_name && env.settings.regex_filter.selects(name) && !env.serial_rows.contains(serial_name);
}

/** Keeps @p row, timed under a kept kernel's name, as the serial row @p serial_name, unprinted. */
inline void keep_serial_row(environment_t &env, std::optional<row_t> row, std::string_view serial_name) {
    if (!row) return;
    row->name = serial_name;
    env.serial_rows.insert_or_assign(row->name, std::move(*row));
}

/**
 *  @brief Times the kernel @p name over every token, as @c bench_unary does, stress-tested against
 *      @p serial and logged relative to it, unless it is the serial kernel @p serial_name itself.
 */
template <typename serial_type_, typename callable_type_>
void bench_kernel_unary(environment_t &env, corpus_t const &corpus, std::string const &name,
                        std::string const &serial_name, serial_type_ &&serial, callable_type_ &&callable) {
    if (name == serial_name)
        log_kernel(env, bench_unary(env, corpus, name, callable_no_op_t {}, callable), serial_name);
    else {
        if (needs_serial_row(env, name, serial_name))
            keep_serial_row(env, bench_unary(env, corpus, name, callable_no_op_t {}, serial), serial_name);
        log_kernel(env, bench_unary(env, corpus, name, serial, callable), serial_name);
    }
}

/**
 *  @brief Times the kernel @p name over the whole dataset, as @c bench_nullary does, stress-tested
 *      against @p serial and logged relative to it, unless it is the serial kernel @p serial_name.
 */
template <typename serial_type_, typename callable_type_>
void bench_kernel_nullary(environment_t &env, corpus_t const &corpus, std::string const &name,
                          std::string const &serial_name, serial_type_ &&serial, callable_type_ &&callable) {
    if (name == serial_name)
        log_kernel(env, bench_nullary(env, corpus, name, callable_no_op_t {}, callable), serial_name);
    else {
        if (needs_serial_row(env, name, serial_name))
            keep_serial_row(env, bench_nullary(env, corpus, name, callable_no_op_t {}, serial), serial_name);
        log_kernel(env, bench_nullary(env, corpus, name, serial, callable), serial_name);
    }
}

/** The checksum a transforming adapter validates its output with: the library's fastest, as the
 *  timed call includes it, or the serial one in header-only builds, which have no kernel finder. */
inline sz_kernel_bytesum_t output_checksum_kernel() noexcept {
    sz_kernel_punned_t punned = nullptr;
    sz_capability_t capability = 0;
    sz_find_kernel_punned(sz_kernel_bytesum_k, cpu_capabilities_enabled(), &punned, &capability);
    return punned ? reinterpret_cast<sz_kernel_bytesum_t>(punned) : &sz_bytesum_serial;
}

#pragma endregion Cross Sections

#pragma region Find

/** Counts the matches of @p matcher_type_ front to back, as @c sz::find_matches_view does, for the
 *  header-only benchmark, which has no C++ layer to borrow the range from. */
template <typename string_type_, typename matcher_type_>
class forward_matches {
    string_type_ haystack_;
    matcher_type_ matcher_;

  public:
    forward_matches(string_type_ haystack, matcher_type_ matcher) noexcept : haystack_(haystack), matcher_(matcher) {}

    std::size_t size() const noexcept {
        std::size_t count = 0;
        for (string_type_ remaining = haystack_;; ++count) {
            std::size_t const position = matcher_(remaining);
            if (position == string_type_::npos) return count;
            remaining.remove_prefix(position + matcher_.skip_length());
        }
    }
};

/** Counts the matches of @p matcher_type_ back to front, as @c sz::rfind_matches_view does. */
template <typename string_type_, typename matcher_type_>
class reverse_matches {
    string_type_ haystack_;
    matcher_type_ matcher_;

  public:
    reverse_matches(string_type_ haystack, matcher_type_ matcher) noexcept : haystack_(haystack), matcher_(matcher) {}

    std::size_t size() const noexcept {
        std::size_t count = 0;
        for (string_type_ remaining = haystack_;; ++count) {
            std::size_t const position = matcher_(remaining);
            if (position == string_type_::npos) return count;
            remaining.remove_suffix(remaining.size() - position - matcher_.needle_length() + matcher_.skip_length());
        }
    }
};

/** Wraps a substring search kernel into something similar to @c sz::matcher_find and compatible
 *  with @c sz::find_matches_view. */
template <sz_kernel_find_t find_func_>
struct matcher_from_sz_find {
    using size_type = std::size_t;
    std::string_view needle_;

    inline matcher_from_sz_find(std::string_view needle = {}) noexcept : needle_(needle) {}
    inline size_type needle_length() const noexcept { return needle_.size(); }
    inline size_type operator()(std::string_view haystack) const noexcept {
        sz_cptr_t match_pointer = nullptr;
        find_func_(haystack.data(), haystack.size(), needle_.data(), needle_.size(), &match_pointer, nullptr);
        do_not_optimize(match_pointer);
        if (!match_pointer) return std::string_view::npos; // No match found
        return match_pointer - haystack.data();
    }
    constexpr size_type skip_length() const noexcept { return 1; }
};

/** Counts the matches of the @p token_index token, as a needle, across the whole dataset. */
template <template <typename, typename> class range_template_, typename matcher_type_>
auto callable_for_substring_search(corpus_t const &corpus) {
    using matcher_t = matcher_type_;
    using matches_t = range_template_<std::string_view, matcher_t>;
    return [&corpus](std::size_t token_index) -> call_result_t {
        std::string_view haystack = corpus.dataset;
        std::string_view needle = corpus.tokens[token_index];
        matcher_t matcher(needle);
        matches_t matches(haystack, matcher);
        // Drain all matches to ensure the compiler doesn't optimize the search away
        std::size_t count_bytes = haystack.size();
        std::size_t count_matches = matches.size();
        std::size_t count_operations = count_bytes * needle.size();
        do_not_optimize(count_matches);
        return call_result_t {count_bytes, count_matches, count_operations};
    };
}

/** Wraps a byte search kernel into something similar to @c sz::matcher_find and compatible with
 *  @c sz::find_matches_view. */
template <sz_kernel_find_byte_t find_func_>
struct matcher_from_sz_find_byte {
    using size_type = std::size_t;
    char needle_;

    inline matcher_from_sz_find_byte(char needle) noexcept : needle_(needle) {}
    constexpr size_type needle_length() const noexcept { return 1; }
    inline size_type operator()(std::string_view haystack) const noexcept {
        sz_cptr_t match_pointer = nullptr;
        find_func_(haystack.data(), haystack.size(), &needle_, &match_pointer, nullptr);
        do_not_optimize(match_pointer);
        if (!match_pointer) return std::string_view::npos; // No match found
        return match_pointer - haystack.data();
    }
    constexpr size_type skip_length() const noexcept { return 1; }
};

/** Counts the spaces, newlines, and nulls in the @p token_index token, as a haystack. */
template <template <typename, typename> class range_template_, typename matcher_type_>
auto callable_for_byte_search(corpus_t const &corpus) {
    using matcher_t = matcher_type_;
    using matches_t = range_template_<std::string_view, matcher_t>;
    return [&corpus](std::size_t token_index) -> call_result_t {
        std::string_view haystack = corpus.tokens[token_index];
        std::size_t count_whitespaces = matches_t(haystack, matcher_t(' ')).size();
        std::size_t count_newlines = matches_t(haystack, matcher_t('\n')).size();
        std::size_t count_nulls = matches_t(haystack, matcher_t(0)).size();
        // As a checksum, mix the counts together
        std::size_t count_matches = count_whitespaces + count_newlines + count_nulls;
        std::size_t count_bytes = haystack.size() * 3; // We've traversed the input 3 times
        do_not_optimize(count_matches);
        return call_result_t {count_bytes, count_matches};
    };
}

/** Wraps a byteset search kernel into something similar to @c sz::matcher_find and compatible
 *  with @c sz::find_matches_view. */
template <sz_kernel_find_byteset_t find_func_>
struct matcher_from_sz_find_byteset {
    using size_type = std::size_t;
    sz_byteset_t needles_;

    matcher_from_sz_find_byteset(std::string_view needles) noexcept {
        sz_byteset_init(&needles_);
        for (char needle : needles) sz_byteset_add(&needles_, needle);
    }
    constexpr size_type needle_length() const noexcept { return 1; }
    inline size_type operator()(std::string_view haystack) const noexcept {
        sz_cptr_t match_pointer = nullptr;
        find_func_(haystack.data(), haystack.size(), &needles_, &match_pointer, nullptr);
        do_not_optimize(match_pointer);
        if (!match_pointer) return std::string_view::npos; // No match found
        return match_pointer - haystack.data();
    }
    constexpr size_type skip_length() const noexcept { return 1; }
};

/** Counts the tabs, HTML specials, and digits in the @p token_index token, as a haystack. */
template <template <typename, typename> class range_template_, typename matcher_type_>
auto callable_for_byteset_search(corpus_t const &corpus) {
    using matcher_t = matcher_type_;
    using matches_t = range_template_<std::string_view, matcher_t>;

    // Built once, outside the timed calls, so the sets never count toward the measurement.
    matcher_t const matcher_tabs(std::string_view("\n\r\v\f", 4));
    matcher_t const matcher_html(std::string_view("</>&'\"=[]", 9));
    matcher_t const matcher_digits(std::string_view("0123456789", 10));
    return [&corpus, matcher_tabs, matcher_html, matcher_digits](std::size_t token_index) -> call_result_t {
        std::string_view haystack = corpus.tokens[token_index];
        std::size_t count_tabs = matches_t(haystack, matcher_tabs).size();
        std::size_t count_html = matches_t(haystack, matcher_html).size();
        std::size_t count_digits = matches_t(haystack, matcher_digits).size();
        // As a checksum, mix the counts together
        std::size_t count_matches = count_tabs + count_html + count_digits;
        std::size_t count_bytes = haystack.size() * 3; // We've traversed the input 3 times
        do_not_optimize(count_matches);
        return call_result_t {count_bytes, count_matches};
    };
}

/** Times one capability's forward and reverse substring search, each corpus word a needle. */
template <sz_kernel_find_t find_, sz_kernel_find_t rfind_>
void bench_find_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.words();
    bench_kernel_unary(env, corpus, fmt::format("sz_find_{}", kit), "sz_find_serial",
                       callable_for_substring_search<forward_matches, matcher_from_sz_find<sz_find_serial>>(corpus),
                       callable_for_substring_search<forward_matches, matcher_from_sz_find<find_>>(corpus));
    bench_kernel_unary(env, corpus, fmt::format("sz_rfind_{}", kit), "sz_rfind_serial",
                       callable_for_substring_search<reverse_matches, matcher_from_sz_find<sz_rfind_serial>>(corpus),
                       callable_for_substring_search<reverse_matches, matcher_from_sz_find<rfind_>>(corpus));
}

/** Times one capability's forward and reverse byte search, each corpus word a haystack. */
template <sz_kernel_find_byte_t find_byte_, sz_kernel_find_byte_t rfind_byte_>
void bench_find_byte_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.words();
    using serial_t = matcher_from_sz_find_byte<sz_find_byte_serial>;
    using rserial_t = matcher_from_sz_find_byte<sz_rfind_byte_serial>;
    bench_kernel_unary(env, corpus, fmt::format("sz_find_byte_{}", kit), "sz_find_byte_serial",
                       callable_for_byte_search<forward_matches, serial_t>(corpus),
                       callable_for_byte_search<forward_matches, matcher_from_sz_find_byte<find_byte_>>(corpus));
    bench_kernel_unary(env, corpus, fmt::format("sz_rfind_byte_{}", kit), "sz_rfind_byte_serial",
                       callable_for_byte_search<reverse_matches, rserial_t>(corpus),
                       callable_for_byte_search<reverse_matches, matcher_from_sz_find_byte<rfind_byte_>>(corpus));
}

/** Times one capability's forward and reverse byteset search, each corpus word a haystack. */
template <sz_kernel_find_byteset_t find_byteset_, sz_kernel_find_byteset_t rfind_byteset_>
void bench_find_byteset_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.words();
    using kernel_t = matcher_from_sz_find_byteset<find_byteset_>;
    using rkernel_t = matcher_from_sz_find_byteset<rfind_byteset_>;
    bench_kernel_unary(
        env, corpus, fmt::format("sz_find_byteset_{}", kit), "sz_find_byteset_serial",
        callable_for_byteset_search<forward_matches, matcher_from_sz_find_byteset<sz_find_byteset_serial>>(corpus),
        callable_for_byteset_search<forward_matches, kernel_t>(corpus));
    bench_kernel_unary(
        env, corpus, fmt::format("sz_rfind_byteset_{}", kit), "sz_rfind_byteset_serial",
        callable_for_byteset_search<reverse_matches, matcher_from_sz_find_byteset<sz_rfind_byteset_serial>>(corpus),
        callable_for_byteset_search<reverse_matches, rkernel_t>(corpus));
}

#pragma endregion Find

#pragma region Token

/** Wraps a byte-summing kernel into something similar to @c std::accumulate. */
template <sz_kernel_bytesum_t func_>
struct bytesum_from_sz {

    corpus_t const &corpus;
    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index]);
    }

    inline call_result_t operator()(std::string_view buffer) const noexcept {
        sz_u64_t bytesum = 0;
        func_(buffer.data(), buffer.size(), &bytesum, nullptr);
        do_not_optimize(bytesum);
        return {buffer.size(), static_cast<check_value_t>(bytesum), 1};
    }
};

/** Wraps a hashing kernel into something similar to @c std::hash. */
template <sz_kernel_hash_t func_>
struct hash_from_sz {

    corpus_t const &corpus;
    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index]);
    }

    inline call_result_t operator()(std::string_view buffer) const noexcept {
        sz_u64_t hash = 0;
        func_(buffer.data(), buffer.size(), 0, &hash, nullptr);
        do_not_optimize(hash);
        return {buffer.size(), static_cast<check_value_t>(hash), 1};
    }
};

/** Fixed seed schedule shared by the multi-seed hashing baseline and kernels. */
inline std::array<sz_u64_t, 8> multiway_seeds() noexcept {
    return {0u, 1u, 42u, 314159u, 2654435761u, 11400714819323198485ull, 7u, 8u};
}

/** Hashes one token under every seed in a single multi-seed kernel call. */
template <sz_kernel_hash_multiseed_t func_>
struct hash_multiseed_from_sz {
    corpus_t const &corpus;
    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index]);
    }
    inline call_result_t operator()(std::string_view buffer) const noexcept {
        auto seeds = multiway_seeds();
        decltype(seeds) hashes; // Same std::array type - carries the compile-time seed count.
        func_(buffer.data(), buffer.size(), seeds.data(), seeds.size(), hashes.data(), nullptr);
        sz_u64_t mixed = 0;
        for (sz_u64_t hash : hashes) mixed ^= hash;
        do_not_optimize(mixed);
        return {buffer.size() * seeds.size(), static_cast<check_value_t>(mixed), seeds.size()};
    }
};

/** Wraps hash state initialization, streaming, and folding for streaming benchmarks. */
template <sz_kernel_hash_state_init_t init_, sz_kernel_hash_state_update_t stream_, sz_kernel_hash_state_digest_t fold_>
struct hash_stream_from_sz {

    corpus_t const &corpus;
    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index]);
    }

    call_result_t operator()(std::string_view s) const noexcept {
        sz_hash_state_t state;
        init_(&state, 42, nullptr);
        stream_(&state, s.data(), s.size(), nullptr);
        sz_u64_t hash = 0;
        fold_(&state, &hash, nullptr);
        do_not_optimize(hash);
        return {s.size(), static_cast<check_value_t>(hash), 1};
    }
};

/** Wraps SHA256 state initialization, streaming, and digesting for streaming benchmarks. */
template <sz_kernel_sha256_state_init_t init_, sz_kernel_sha256_state_update_t stream_,
          sz_kernel_sha256_state_digest_t fold_>
struct sha256_stream_from_sz {

    corpus_t const &corpus;
    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index]);
    }

    call_result_t operator()(std::string_view s) const noexcept {
        sz_sha256_state_t state;
        init_(&state, nullptr);
        stream_(&state, s.data(), s.size(), nullptr);
        sz_u8_t digest[STRINGZILLA_SHA256_DIGEST_LENGTH];
        fold_(&state, digest, nullptr);
        // Use first 8 bytes of digest as check value
        sz_u64_t check = 0;
        std::memcpy(&check, digest, sizeof(sz_u64_t));
        do_not_optimize(check);
        return {s.size(), static_cast<check_value_t>(check), 1};
    }
};

/** Number of independent messages driven through one multi-state SHA256 call. */
enum : std::size_t { multistate_lanes_k = 16 };

/**
 *  @brief Lane-length policies, trimming the corpus tokens into a chosen shape.
 *
 *  Lanes in a group advance in lockstep, so the spread of lengths within a group is what the
 *  batched kernels are actually sensitive to - a corpus alone only ever shows whatever spread it
 *  happens to have. Every policy trims rather than extends, so lanes stay inside the tokens the
 *  corpus already owns.
 */
struct sha256_lanes_uniform_t {
    static constexpr char const *name_k = "";
    static inline std::size_t length(std::size_t, std::size_t token_length) noexcept { return token_length; }
};

/** One lane far shorter than the rest, which drops its whole group to the scalar kernel. */
struct sha256_lanes_one_short_t {
    static constexpr char const *name_k = "_one_short";
    static inline std::size_t length(std::size_t lane_index, std::size_t token_length) noexcept {
        return lane_index == 0 ? (token_length < 21 ? token_length : 21) : token_length;
    }
};

/** One lane far longer than the rest, the shape lockstep pays the most for. */
struct sha256_lanes_one_long_t {
    static constexpr char const *name_k = "_one_long";
    static inline std::size_t length(std::size_t lane_index, std::size_t token_length) noexcept {
        return lane_index == 0 ? token_length : token_length / 8;
    }
};

/**
 *  @brief Digests a batch of tokens through one multi-state update and digest.
 *
 *  Update and digest come from the same tier on purpose. Goldmont is legacy-SSE SHA-NI while
 *  Skylake and above are AVX-512, and pairing a legacy-SSE update with a wide digest in one loop
 *  makes every SHA-NI instruction pay an AVX-SSE transition, which reads as a slow kernel rather
 *  than as a mixed measurement. The states start from the serial initializer every tier shares.
 */
template <sz_kernel_sha256_multistate_update_t update_, sz_kernel_sha256_multistate_digest_t digest_, typename lanes_>
struct sha256_multistate_from_sz {

    corpus_t const &corpus;
    inline call_result_t operator()(std::size_t token_index) const noexcept {
        sz_string_view_t lanes[multistate_lanes_k];
        sz_sha256_state_t states[multistate_lanes_k];
        sz_u8_t digests[multistate_lanes_k * STRINGZILLA_SHA256_DIGEST_LENGTH];
        std::size_t bytes_passed = 0;
        for (std::size_t lane_index = 0; lane_index != multistate_lanes_k; ++lane_index) {
            std::string_view const token = corpus.tokens[(token_index + lane_index) % corpus.tokens.size()];
            std::size_t const lane_length = lanes_::length(lane_index, token.size());
            lanes[lane_index].start = token.data();
            lanes[lane_index].length = lane_length;
            sz_sha256_state_init_serial(&states[lane_index], nullptr);
            bytes_passed += lane_length;
        }
        sz_strings_view_t texts;
        sz_strings_from_string_views(lanes, multistate_lanes_k, &texts);
        update_(states, &texts, nullptr);
        digest_(states, multistate_lanes_k, digests, nullptr);
        // Multiplied rather than XOR-ed, so two lanes swapping digests cannot cancel out - lane
        // ordering is exactly what a batched kernel gets wrong.
        sz_u64_t mixed = 0;
        for (std::size_t lane_index = 0; lane_index != multistate_lanes_k; ++lane_index) {
            sz_u64_t lane_word;
            std::memcpy(&lane_word, &digests[lane_index * STRINGZILLA_SHA256_DIGEST_LENGTH], sizeof(sz_u64_t));
            mixed = mixed * 31u + lane_word;
        }
        do_not_optimize(mixed);
        call_result_t result;
        result.bytes_passed = bytes_passed;
        result.check_value = static_cast<check_value_t>(mixed);
        result.operations_count = multistate_lanes_k;
        return result;
    }
};

/** Wraps an equality-checking kernel into something similar to @c std::equal_to.
 *  Assuming that almost any random pair of strings would differ in the very first byte, to make
 *  benchmarks more similar to mixed cases, like Hash Table lookups, where during probing we meet
 *  both differing and equivalent strings. */
template <sz_kernel_equal_t func_>
struct equality_from_sz {

    corpus_t const &corpus;
    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index], corpus.tokens[corpus.tokens.size() - 1 - token_index]);
    }

    inline call_result_t operator()(std::string_view a, std::string_view b) const noexcept {
        sz_bool_t ab = sz_false_k, aa = sz_false_k, bb = sz_false_k, ba = sz_false_k;
        func_(a.data(), b.data(), min_of(a.size(), b.size()), &ab, nullptr);
        func_(a.data(), a.data(), a.size(), &aa, nullptr);
        func_(b.data(), b.data(), b.size(), &bb, nullptr);
        func_(b.data(), a.data(), min_of(a.size(), b.size()), &ba, nullptr);
        std::size_t max_bytes_passed = a.size() + b.size() + min_of(a.size(), b.size());
        check_value_t check_value = ab;
        do_not_optimize(ab);
        do_not_optimize(aa);
        do_not_optimize(bb);
        do_not_optimize(ba);
        return {max_bytes_passed, check_value};
    }
};

/** Wraps an order-checking kernel into something similar to @c std::less.
 *  Assuming that almost any random pair of strings would differ in the very first byte, to make
 *  benchmarks more similar to mixed cases, like Hash Table lookups, where during probing we meet
 *  both differing and equivalent strings. */
template <sz_kernel_order_t func_>
struct ordering_from_sz {

    corpus_t const &corpus;
    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index], corpus.tokens[corpus.tokens.size() - 1 - token_index]);
    }

    inline call_result_t operator()(std::string_view a, std::string_view b) const noexcept {
        sz_ordering_t ab = sz_equal_k, aa = sz_equal_k, bb = sz_equal_k, ba = sz_equal_k;
        func_(a.data(), a.size(), b.data(), b.size(), &ab, nullptr);
        func_(a.data(), a.size(), a.data(), a.size(), &aa, nullptr);
        func_(b.data(), b.size(), b.data(), b.size(), &bb, nullptr);
        func_(b.data(), b.size(), a.data(), a.size(), &ba, nullptr);
        std::size_t max_bytes_passed = 4 * min_of(a.size(), b.size());
        check_value_t check_value = ab + aa * 3 + bb * 9 + ba * 27; // Each can have 3 unique values
        do_not_optimize(ab);
        do_not_optimize(aa);
        do_not_optimize(bb);
        do_not_optimize(ba);
        return {max_bytes_passed, check_value};
    }
};

/** Times one capability's byte sum over every line of the corpus. */
template <sz_kernel_bytesum_t bytesum_>
void bench_bytesum_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    bench_kernel_unary(env, corpus, fmt::format("sz_bytesum_{}", kit), "sz_bytesum_serial",
                       bytesum_from_sz<sz_bytesum_serial> {corpus}, bytesum_from_sz<bytesum_> {corpus});
}

/** Times one capability's single-shot hash over every line of the corpus. */
template <sz_kernel_hash_t hash_>
void bench_hash_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    bench_kernel_unary(env, corpus, fmt::format("sz_hash_{}", kit), "sz_hash_serial",
                       hash_from_sz<sz_hash_serial> {corpus}, hash_from_sz<hash_> {corpus});
}

/** Times one capability's multi-seed hash, every seed of @c multiway_seeds in one call. */
template <sz_kernel_hash_multiseed_t hash_multiseed_>
void bench_hash_multiseed_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    bench_kernel_unary(env, corpus, fmt::format("sz_hash_multiseed_{}", kit), "sz_hash_multiseed_serial",
                       hash_multiseed_from_sz<sz_hash_multiseed_serial> {corpus},
                       hash_multiseed_from_sz<hash_multiseed_> {corpus});
}

/** Times one capability's streaming hash: initialization, one update, and the digest. */
template <sz_kernel_hash_state_init_t init_, sz_kernel_hash_state_update_t update_,
          sz_kernel_hash_state_digest_t digest_>
void bench_hash_stream_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    using serial_t =
        hash_stream_from_sz<sz_hash_state_init_serial, sz_hash_state_update_serial, sz_hash_state_digest_serial>;
    bench_kernel_unary(env, corpus, fmt::format("sz_hash_stream_{}", kit), "sz_hash_stream_serial", serial_t {corpus},
                       hash_stream_from_sz<init_, update_, digest_> {corpus});
}

/** Times one capability's SHA256: initialization, one update, and the digest. */
template <sz_kernel_sha256_state_init_t init_, sz_kernel_sha256_state_update_t update_,
          sz_kernel_sha256_state_digest_t digest_>
void bench_sha256_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    using serial_t = sha256_stream_from_sz<sz_sha256_state_init_serial, sz_sha256_state_update_serial,
                                           sz_sha256_state_digest_serial>;
    bench_kernel_unary(env, corpus, fmt::format("sz_sha256_{}", kit), "sz_sha256_serial", serial_t {corpus},
                       sha256_stream_from_sz<init_, update_, digest_> {corpus});
}

/** Times one capability's multi-state SHA256 against one lane-length shape. */
template <sz_kernel_sha256_multistate_update_t update_, sz_kernel_sha256_multistate_digest_t digest_, typename lanes_>
void bench_sha256_multistate_lanes(environment_t &env, corpus_t const &corpus, std::string_view kit) {
    using serial_t =
        sha256_multistate_from_sz<sz_sha256_multistate_update_serial, sz_sha256_multistate_digest_serial, lanes_>;
    bench_kernel_unary(env, corpus, fmt::format("sz_sha256_multistate_{}{}", kit, lanes_::name_k),
                       fmt::format("sz_sha256_multistate_serial{}", lanes_::name_k), serial_t {corpus},
                       sha256_multistate_from_sz<update_, digest_, lanes_> {corpus});
}

/** Times one capability's multi-state SHA256 over uniform lanes, one short lane, and a long one. */
template <sz_kernel_sha256_multistate_update_t update_, sz_kernel_sha256_multistate_digest_t digest_>
void bench_sha256_multistate_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    bench_sha256_multistate_lanes<update_, digest_, sha256_lanes_uniform_t>(env, corpus, kit);
    bench_sha256_multistate_lanes<update_, digest_, sha256_lanes_one_short_t>(env, corpus, kit);
    bench_sha256_multistate_lanes<update_, digest_, sha256_lanes_one_long_t>(env, corpus, kit);
}

/** Times one capability's equality check over pairs of lines of the corpus. */
template <sz_kernel_equal_t equal_>
void bench_equal_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    bench_kernel_unary(env, corpus, fmt::format("sz_equal_{}", kit), "sz_equal_serial",
                       equality_from_sz<sz_equal_serial> {corpus}, equality_from_sz<equal_> {corpus});
}

/** Times one capability's ordering over pairs of lines of the corpus. */
template <sz_kernel_order_t order_>
void bench_order_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    bench_kernel_unary(env, corpus, fmt::format("sz_order_{}", kit), "sz_order_serial",
                       ordering_from_sz<sz_order_serial> {corpus}, ordering_from_sz<order_> {corpus});
}

#pragma endregion Token

#pragma region Sequence

using permute_t = std::vector<sz_size_t>;

/** Helper function to distill a large @b permute_t object down to one comparable hash integer. */
template <typename entries_type_>
bool is_sorting_permutation(entries_type_ const &entries, permute_t const &permute) {
    return std::is_sorted(permute.begin(), permute.end(),
                          [&](std::size_t i, std::size_t j) { return entries[i] < entries[j]; });
}

/** Helper function to accumulate the total length of all strings in a collection. */
inline std::size_t accumulate_lengths(tokens_t const &strings) {
    return std::accumulate(strings.begin(), strings.end(), (std::size_t)0,
                           [](std::size_t sum, std::string_view const &str) { return sum + str.size(); });
}

/** Borrows an accessor-backed collection of @p strings, reading a block of views per call. */
inline sz_strings_view_t strings_view_of_(tokens_t const &strings) {
    sz_strings_view_t view;
    view.layout = sz_strings_accessor_k, view.count = strings.size();
    view.data.accessor.handle = &strings;
    view.data.accessor.get = [](void const *handle, sz_size_t const *indices, sz_size_t count,
                                sz_string_view_t *views) {
        tokens_t const &array = *reinterpret_cast<tokens_t const *>(handle);
        for (sz_size_t position = 0; position != count; ++position) {
            std::string_view const string = array[indices[position]];
            views[position].start = string.data(), views[position].length = string.size();
        }
    };
    return view;
}

template <sz_kernel_sort_order_t func_>
struct sort_order_via_sz {
    tokens_t const &input;
    permute_t &output;

    sort_order_via_sz(tokens_t const &input, permute_t &output) : input(input), output(output) {}
    call_result_t operator()() const {
        std::iota(output.begin(), output.end(), 0);

        sz_strings_view_t const array = strings_view_of_(input);
        sz_allocator_t allocator;
        if (sz_allocator_init_heap(&allocator) != sz_success_k)
            throw std::runtime_error("The heap allocator could not be initialized.");
        if (func_(&array, 0, sz_false_k, output.data(), &allocator, nullptr) != sz_success_k)
            throw std::runtime_error("The sort_order failed.");

        // Prepare stats and hash the permutation to compare with the reference.
        std::size_t ops_performed = input.size() * std::log2(input.size());
        check_value_t checksum = is_sorting_permutation(input, output);
        std::size_t bytes_passed = accumulate_lengths(input);
        return {bytes_passed, checksum, ops_performed};
    }
};

/** Case-fold every token once, so the uncased checksum can validate in folded-byte order without
 *  re-folding on every benchmarked call, which would dominate the measured throughput. */
inline std::vector<std::string> fold_tokens(tokens_t const &tokens) {
    std::vector<std::string> folded(tokens.size());
    std::vector<char> scratch;
    for (std::size_t token_index = 0; token_index != tokens.size(); ++token_index) {
        std::string_view const token = tokens[token_index];
        scratch.resize(token.size() * 3 + 4); // worst-case fold expansion (e.g. ß ⇾ ss, ﬀ ⇾ ff)
        sz_size_t folded_length = 0;
        sz_utf8_uncased_fold_serial(token.data(), token.size(), scratch.data(), &folded_length, nullptr);
        folded[token_index].assign(scratch.data(), folded_length);
    }
    return folded;
}

/** Uncased analogue of @c is_sorting_permutation: validates the permutation orders the strings by
 *  their folded forms. UTF-8 byte order matches code-point order, so the folded-byte `<` serves as
 *  the fold key. */
inline bool is_uncased_sorting_permutation(std::vector<std::string> const &folded, permute_t const &permute) {
    return std::is_sorted(permute.begin(), permute.end(),
                          [&](std::size_t i, std::size_t j) { return folded[i] < folded[j]; });
}

template <sz_kernel_sort_order_t func_>
struct sort_uncased_order_via_sz {
    tokens_t const &input;
    std::vector<std::string> const &folded;
    permute_t &output;

    sort_uncased_order_via_sz(tokens_t const &input, std::vector<std::string> const &folded, permute_t &output)
        : input(input), folded(folded), output(output) {}
    call_result_t operator()() const {
        std::iota(output.begin(), output.end(), 0);

        sz_strings_view_t const array = strings_view_of_(input);
        sz_allocator_t allocator;
        if (sz_allocator_init_heap(&allocator) != sz_success_k)
            throw std::runtime_error("The heap allocator could not be initialized.");
        if (func_(&array, 0, sz_false_k, output.data(), &allocator, nullptr) != sz_success_k)
            throw std::runtime_error("The sort_uncased_order failed.");

        std::size_t ops_performed = input.size() * std::log2(input.size());
        check_value_t checksum = is_uncased_sorting_permutation(folded, output);
        std::size_t bytes_passed = accumulate_lengths(input);
        return {bytes_passed, checksum, ops_performed};
    }
};

/** Two sets to intersect: every distinct token, and a seeded sample of half as many tokens. */
struct intersect_inputs_t {
    tokens_t tokens_a, tokens_b;
    permute_t permute_a, permute_b;

    intersect_inputs_t(corpus_t const &corpus, std::uint64_t seed) {
        std::unordered_set<std::string_view> unique_tokens(corpus.tokens.begin(), corpus.tokens.end());
        tokens_a.assign(unique_tokens.begin(), unique_tokens.end());
        std::mt19937_64 generator(seed);
        std::sample(unique_tokens.begin(), unique_tokens.end(), //
                    std::back_inserter(tokens_b), corpus.tokens.size() / 2, generator);
        std::size_t const max_tokens_in_intersection = min_of(tokens_a.size(), tokens_b.size());
        permute_a.resize(max_tokens_in_intersection), permute_b.resize(max_tokens_in_intersection);
    }
};

template <sz_kernel_intersect_t func_>
struct intersect_strings_via_sz {
    tokens_t const &input_a;
    tokens_t const &input_b;
    permute_t &output_a;
    permute_t &output_b;

    explicit intersect_strings_via_sz(intersect_inputs_t &inputs)
        : input_a(inputs.tokens_a), input_b(inputs.tokens_b), output_a(inputs.permute_a), output_b(inputs.permute_b) {}

    call_result_t operator()() const {
        sz_strings_view_t const array_a = strings_view_of_(input_a), array_b = strings_view_of_(input_b);
        sz_size_t intersections = 0;
        sz_allocator_t allocator;
        if (sz_allocator_init_heap(&allocator) != sz_success_k)
            throw std::runtime_error("The heap allocator could not be initialized.");
        if (func_(&array_a, &array_b, 0, &intersections, output_a.data(), output_b.data(), &allocator, nullptr) !=
            sz_success_k)
            throw std::runtime_error("The intersection failed.");

        // Prepare stats
        check_value_t checksum = static_cast<check_value_t>(intersections);
        std::size_t bytes_passed = accumulate_lengths(input_a) + accumulate_lengths(input_b);
        return {bytes_passed, checksum, input_a.size() + input_b.size()};
    }
};

/** Times one capability's sorting of the corpus words, in byte order and in case-folded order. */
template <sz_kernel_sort_order_t sort_order_, sz_kernel_sort_order_t sort_uncased_order_>
void bench_sort_order_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.words();
    permute_t permute(corpus.tokens.size());
    bench_kernel_nullary(env, corpus, fmt::format("sz_sort_order_{}", kit), "sz_sort_order_serial",
                         sort_order_via_sz<sz_sort_order_serial> {corpus.tokens, permute},
                         sort_order_via_sz<sort_order_> {corpus.tokens, permute});
    std::vector<std::string> const folded = fold_tokens(corpus.tokens);
    bench_kernel_nullary(env, corpus, fmt::format("sz_sort_uncased_order_{}", kit), "sz_sort_uncased_order_serial",
                         sort_uncased_order_via_sz<sz_sort_uncased_order_serial> {corpus.tokens, folded, permute},
                         sort_uncased_order_via_sz<sort_uncased_order_> {corpus.tokens, folded, permute});
}

/** Times one capability's intersection of every distinct corpus word with a sample of them. */
template <sz_kernel_intersect_t intersect_>
void bench_intersect_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.words();
    intersect_inputs_t inputs(corpus, env.settings.seed);
    bench_kernel_nullary(env, corpus, fmt::format("sz_intersect_{}", kit), "sz_intersect_serial",
                         intersect_strings_via_sz<sz_intersect_serial> {inputs},
                         intersect_strings_via_sz<intersect_> {inputs});
}

#pragma endregion Sequence

#pragma region Random Fills

/** A page-aligned copy of the dataset to write into. */
struct dataset_copy_t {
    std::vector<char> storage;

    explicit dataset_copy_t(corpus_t const &corpus) : storage(4096 + corpus.dataset.size()) {
        std::memcpy(data(), corpus.dataset.data(), corpus.dataset.size());
    }
    dataset_copy_t(dataset_copy_t const &) = delete;
    dataset_copy_t &operator=(dataset_copy_t const &) = delete;

    /** The first page boundary inside @c storage, where the copy starts. */
    char *data() noexcept {
        std::uintptr_t const address = reinterpret_cast<std::uintptr_t>(storage.data());
        return storage.data() + (round_up_to_multiple<4096>(address) - address);
    }
};

/** Wraps a @c std::generate -like kernel into a callable for @c bench_unary. */
template <sz_kernel_fill_random_t fill_func_>
struct fill_random_from_sz {

    corpus_t const &corpus;
    sz_ptr_t output;

    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index]);
    }

    inline call_result_t operator()(std::string_view slice) const noexcept {
        std::size_t output_offset = slice.data() - corpus.dataset.data();
        fill_func_(output + output_offset, slice.size(), slice.front(), nullptr);
        char last_random_byte = output[output_offset + slice.size() - 1];
        do_not_optimize(last_random_byte);
        return {slice.size(), static_cast<check_value_t>(last_random_byte)};
    }
};

/** Times one capability's random fill, each line seeded with its own first byte. */
template <sz_kernel_fill_random_t fill_random_>
void bench_fill_random_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    dataset_copy_t output(corpus);
    sz_ptr_t o = output.data();
    bench_kernel_unary(env, corpus, fmt::format("sz_fill_random_{}", kit), "sz_fill_random_serial",
                       fill_random_from_sz<sz_fill_random_serial> {corpus, o},
                       fill_random_from_sz<fill_random_> {corpus, o});
}

#pragma endregion Random Fills

#pragma region Strings

/** The cyclic rotation of the alphabet every lookup benchmark transforms through. */
inline std::array<unsigned char, 256> rotated_alphabet() noexcept {
    std::array<unsigned char, 256> table {};
    std::iota(table.begin(), table.end(), static_cast<unsigned char>(1)); // The last byte wraps around to 0
    return table;
}

/** An escape kind and the name its benchmark rows carry. */
struct escape_kind_named_t {
    char const *name;
    sz_escape_kind_t kind;
};

/** The kinds the escape rows time: JSON and CSV for serializers, HTML for pages, URLs for links. */
inline constexpr escape_kind_named_t strings_escape_kinds[] = {
    {"json", sz_escape_json_k}, {"csv", sz_escape_csv_k}, {"html", sz_escape_html_k}, {"url", sz_escape_url_k}};

/** A normalization form and the name its benchmark rows carry. */
struct normal_form_named_t {
    char const *name;
    sz_normal_form_t form;
};

/** The forms the normalize rows time: NFC for storage, NFKC for identifiers, NFKC_Casefold for
 *  search keys. */
inline constexpr normal_form_named_t strings_normal_forms[] = {
    {"nfc", sz_normal_form_nfc_k}, {"nfkc", sz_normal_form_nfkc_k}, {"nfkc_casefold", sz_normal_form_nfkc_casefold_k}};

/** One strings kernel over every string of a view into a caller tape, other arguments bound, and
 *  the payload bytes that hold any answer over a count of strings and their bytes. */
struct strings_call_t {
    std::function<sz_size_t(sz_size_t, sz_size_t)> capacity;
    std::function<sz_status_t(sz_strings_view_t const *, sz_strings_span_t const *)> write;
};

/** Whether the @p count strings a verb wrote into @p tape fit its payload, as its last offset
 *  says. */
inline bool strings_fit(sz_strings_span_t const &tape, std::size_t count) noexcept {
    std::size_t const needed = tape.layout == sz_strings_u32_tape_k ? tape.data.u32_tape.offsets[count]
                                                                    : tape.data.u64_tape.offsets[count];
    return needed <= tape.payload_bytes;
}

/** Gathers the strings with @p kernel. */
inline strings_call_t strings_to_tape_call(sz_kernel_strings_to_tape_t kernel) {
    return {[](sz_size_t, sz_size_t bytes) { return bytes; },
            [kernel](sz_strings_view_t const *strings, sz_strings_span_t const *tape) {
                return kernel(strings, nullptr, strings->count, tape, nullptr, 0, nullptr);
            }};
}

/** Escapes the strings for @p kind with @p kernel. */
inline strings_call_t strings_escape_call(sz_kernel_strings_escape_t kernel, sz_escape_kind_t kind) {
    // The longest escapes take six bytes a byte, like `\u00XX`, and CSV quotes every string.
    return {[](sz_size_t count, sz_size_t bytes) { return bytes * 6 + count * 2; },
            [kernel, kind](sz_strings_view_t const *strings, sz_strings_span_t const *tape) {
                return kernel(strings, nullptr, strings->count, kind, tape, nullptr, 0, nullptr);
            }};
}

/** Unescapes the strings from @p kind with @p kernel. */
inline strings_call_t strings_unescape_call(sz_kernel_strings_unescape_t kernel, sz_escape_kind_t kind) {
    return {[](sz_size_t, sz_size_t bytes) { return bytes; },
            [kernel, kind](sz_strings_view_t const *strings, sz_strings_span_t const *tape) {
                sz_size_t malformed_index = 0;
                return kernel(strings, nullptr, strings->count, kind, tape, &malformed_index, nullptr, 0, nullptr);
            }};
}

/** Maps the strings through @p lut with @p kernel. */
inline strings_call_t strings_lookup_call(sz_kernel_strings_lookup_t kernel, sz_cptr_t lut) {
    return {[](sz_size_t, sz_size_t bytes) { return bytes; },
            [kernel, lut](sz_strings_view_t const *strings, sz_strings_span_t const *tape) {
                return kernel(strings, nullptr, strings->count, lut, tape, nullptr, 0, nullptr);
            }};
}

/** Brings the strings into @p form with @p kernel. */
inline strings_call_t strings_normalize_call(sz_kernel_strings_normalize_t kernel, sz_normal_form_t form) {
    return {[form](sz_size_t, sz_size_t bytes) { return sz_utf8_normalize_target_capacity(bytes, form); },
            [kernel, form](sz_strings_view_t const *strings, sz_strings_span_t const *tape) {
                return kernel(strings, nullptr, strings->count, form, tape, nullptr, 0, nullptr);
            }};
}

/** A check value over the @p bytes at @p data, so a dropped, extra or changed byte shows. */
inline check_value_t strings_check_value(sz_kernel_bytesum_t checksum, sz_cptr_t data, std::size_t bytes) {
    sz_u64_t sum = 0;
    checksum(data, bytes, &sum, nullptr);
    return static_cast<check_value_t>(sum) * 31 + bytes;
}

/**
 *  @brief The lines of a corpus as one tape, as Apache Arrow and GPU kernels read them, or escaped
 *      as @c escaped_as for the unescape rows.
 *
 *  Built once a kept row asks for it, and shared by the serial adapter and the timed one.
 */
struct strings_input_t {
    corpus_t const &corpus;
    std::optional<sz_escape_kind_t> escaped_as;
    sz_allocator_t heap {};
    sz_strings_span_t tape {};

    explicit strings_input_t(corpus_t const &corpus, std::optional<sz_escape_kind_t> escaped_as = std::nullopt)
        : corpus(corpus), escaped_as(escaped_as) {
        if (sz_allocator_init_heap(&heap) != sz_success_k)
            throw std::runtime_error("The heap allocator could not be initialized.");
    }
    ~strings_input_t() noexcept { sz_strings_span_free(&tape, &heap, sz_cap_serial_k, nullptr); }
    strings_input_t(strings_input_t const &) = delete;
    strings_input_t &operator=(strings_input_t const &) = delete;

    void preprocess() {
        if (tape.count) return;
        std::vector<sz_string_view_t> lines(corpus.tokens.size());
        std::size_t bytes = 0;
        for (std::size_t index = 0; index != lines.size(); ++index)
            lines[index] = {corpus.tokens[index].data(), corpus.tokens[index].size()}, bytes += lines[index].length;
        sz_strings_view_t strings;
        sz_strings_from_string_views(lines.data(), lines.size(), &strings);
        // The serial tier gathers or escapes them, as a header-only build has no dispatch.
        strings_call_t const call = escaped_as ? strings_escape_call(sz_strings_escape_serial, *escaped_as)
                                               : strings_to_tape_call(sz_strings_to_tape_serial);
        sz_size_t const capacity = call.capacity(strings.count, bytes);
        if (sz_strings_span_allocate(&tape, strings.count, capacity, &heap, sz_cap_serial_k, nullptr) != sz_success_k ||
            call.write(&strings, &tape) != sz_success_k || !strings_fit(tape, strings.count))
            throw std::runtime_error("The lines would not gather into a tape.");
    }

    /** Offset @p index of the tape, whichever its width. */
    std::size_t offset(std::size_t index) const noexcept {
        return tape.layout == sz_strings_u32_tape_k ? tape.data.u32_tape.offsets[index]
                                                    : tape.data.u64_tape.offsets[index];
    }

    /** The @p count lines from @p first, viewed in place as a slice of the tape. */
    sz_strings_view_t slice(std::size_t first, std::size_t count) const noexcept {
        sz_strings_view_t strings, slice;
        sz_strings_from_span(&tape, &strings);
        sz_strings_slice(&strings, first, 1, count, nullptr, &slice);
        return slice;
    }
};

/** Runs one strings call over the batch of lines from each token index into a tape it sized once,
 *  and sums the bytes the call wrote. */
struct strings_from_sz_t {
    strings_call_t call;
    strings_input_t &input;
    std::size_t batch;
    sz_allocator_t heap {};
    sz_strings_span_t tape {};
    sz_kernel_bytesum_t checksum = output_checksum_kernel();

    strings_from_sz_t(strings_call_t call, strings_input_t &input, std::size_t batch)
        : call(std::move(call)), input(input), batch(batch) {
        if (sz_allocator_init_heap(&heap) != sz_success_k)
            throw std::runtime_error("The heap allocator could not be initialized.");
    }
    ~strings_from_sz_t() noexcept { sz_strings_span_free(&tape, &heap, sz_cap_serial_k, nullptr); }
    strings_from_sz_t(strings_from_sz_t const &) = delete;
    strings_from_sz_t &operator=(strings_from_sz_t const &) = delete;

    /** Sizes the tape once for the widest batch of lines, so every call fits it. */
    void preprocess() {
        input.preprocess();
        if (tape.count) return;
        std::size_t const lines = input.tape.count;
        std::size_t widest = 0;
        for (std::size_t first = 0; first < lines; ++first)
            widest = max_of(widest, input.offset(min_of(first + batch, lines)) - input.offset(first));
        sz_size_t const capacity = call.capacity(batch, widest);
        if (sz_strings_span_allocate(&tape, batch, capacity, &heap, sz_cap_serial_k, nullptr) != sz_success_k)
            throw std::runtime_error("The output tape could not be allocated.");
    }

    call_result_t operator()(std::size_t token_index) {
        std::size_t const count = min_of(batch, input.tape.count - token_index);
        sz_strings_view_t const strings = input.slice(token_index, count);
        if (call.write(&strings, &tape) != sz_success_k || !strings_fit(tape, count))
            throw std::runtime_error("The strings kernel failed.");
        bool const narrow = tape.layout == sz_strings_u32_tape_k;
        sz_cptr_t const written = narrow ? tape.data.u32_tape.data : tape.data.u64_tape.data;
        std::size_t const written_bytes = narrow ? tape.data.u32_tape.offsets[count]
                                                 : tape.data.u64_tape.offsets[count];
        return {input.offset(token_index + count) - input.offset(token_index),
                strings_check_value(checksum, written, written_bytes)};
    }
};

/** Times one capability's gathering, escaping, unescaping, lookup and normalization over batches
 *  of lines, each checked against the serial kernel of the same verb. */
template <sz_kernel_strings_to_tape_t to_tape_, sz_kernel_strings_escape_t escape_,
          sz_kernel_strings_unescape_t unescape_, sz_kernel_strings_lookup_t lookup_,
          sz_kernel_strings_normalize_t normalize_>
void bench_strings_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    std::size_t const batch = candidates_per_call(env, corpus);
    std::array<unsigned char, 256> const alphabet = rotated_alphabet();
    sz_cptr_t const lut = reinterpret_cast<sz_cptr_t>(alphabet.data());
    strings_input_t lines(corpus);
    bench_kernel_unary(env, corpus, fmt::format("sz_strings_to_tape_{}", kit), "sz_strings_to_tape_serial",
                       strings_from_sz_t {strings_to_tape_call(sz_strings_to_tape_serial), lines, batch},
                       strings_from_sz_t {strings_to_tape_call(to_tape_), lines, batch});
    for (auto const &[name, kind] : strings_escape_kinds) {
        bench_kernel_unary(env, corpus, fmt::format("sz_strings_escape_{}_{}", name, kit),
                           fmt::format("sz_strings_escape_{}_serial", name),
                           strings_from_sz_t {strings_escape_call(sz_strings_escape_serial, kind), lines, batch},
                           strings_from_sz_t {strings_escape_call(escape_, kind), lines, batch});
        strings_input_t escaped(corpus, kind);
        bench_kernel_unary(env, corpus, fmt::format("sz_strings_unescape_{}_{}", name, kit),
                           fmt::format("sz_strings_unescape_{}_serial", name),
                           strings_from_sz_t {strings_unescape_call(sz_strings_unescape_serial, kind), escaped, batch},
                           strings_from_sz_t {strings_unescape_call(unescape_, kind), escaped, batch});
    }
    bench_kernel_unary(env, corpus, fmt::format("sz_strings_lookup_{}", kit), "sz_strings_lookup_serial",
                       strings_from_sz_t {strings_lookup_call(sz_strings_lookup_serial, lut), lines, batch},
                       strings_from_sz_t {strings_lookup_call(lookup_, lut), lines, batch});
    for (auto const &[name, form] : strings_normal_forms)
        bench_kernel_unary(env, corpus, fmt::format("sz_strings_normalize_{}_{}", name, kit),
                           fmt::format("sz_strings_normalize_{}_serial", name),
                           strings_from_sz_t {strings_normalize_call(sz_strings_normalize_serial, form), lines, batch},
                           strings_from_sz_t {strings_normalize_call(normalize_, form), lines, batch});
}

#pragma endregion Strings

#pragma region Columns

/** Folds a column's outputs into one check value, each weighted by its position, so the timed loop
 *  waits on no chain of multiplies. */
template <typename value_type_>
inline check_value_t column_check_value(std::vector<value_type_> const &values) noexcept {
    check_value_t check = 0;
    for (std::size_t position = 0; position != values.size(); ++position)
        check += static_cast<check_value_t>(values[position]) * (position + 1);
    return check;
}

/** Searches the batch of lines from a token index for one corpus word per call, as a filter over a
 *  column does, through @p find_strings_ over the batch's tape. */
template <sz_kernel_find_strings_t find_strings_>
struct find_strings_from_sz {
    strings_input_t &lines;
    corpus_t const &words;
    std::size_t batch;
    std::vector<sz_size_t> positions {};

    void preprocess() { lines.preprocess(); }
    call_result_t operator()(std::size_t token_index) {
        std::size_t const count = min_of(batch, lines.tape.count - token_index);
        std::string_view const needle = words.tokens[token_index % words.tokens.size()];
        sz_strings_view_t const strings = lines.slice(token_index, count);
        positions.resize(count);
        if (find_strings_(&strings, nullptr, count, needle.data(), needle.size(), positions.data(), nullptr) !=
            sz_success_k)
            throw std::runtime_error("The column search failed.");
        return {lines.offset(token_index + count) - lines.offset(token_index), column_check_value(positions)};
    }
};

/** Hashes the batch of tokens from a token index under one seed, as a group-by does, through
 *  @p hash_strings_ over the batch's tape. */
template <sz_kernel_hash_strings_t hash_strings_>
struct hash_strings_from_sz {
    strings_input_t &tokens;
    std::size_t batch;
    std::vector<sz_u64_t> hashes {};

    void preprocess() { tokens.preprocess(); }
    call_result_t operator()(std::size_t token_index) {
        std::size_t const count = min_of(batch, tokens.tape.count - token_index);
        sz_strings_view_t const strings = tokens.slice(token_index, count);
        hashes.resize(count);
        if (hash_strings_(&strings, nullptr, count, 42, hashes.data(), nullptr) != sz_success_k)
            throw std::runtime_error("The column hash failed.");
        return {tokens.offset(token_index + count) - tokens.offset(token_index), column_check_value(hashes)};
    }
};

/** Validates and counts the batch of lines from a token index through @p count_strings_ over the
 *  batch's tape. */
template <sz_kernel_utf8_count_strings_t count_strings_>
struct utf8_count_strings_from_sz {
    strings_input_t &lines;
    std::size_t batch;
    std::vector<sz_size_t> runes {};

    void preprocess() { lines.preprocess(); }
    call_result_t operator()(std::size_t token_index) {
        std::size_t const count = min_of(batch, lines.tape.count - token_index);
        sz_strings_view_t const strings = lines.slice(token_index, count);
        runes.resize(count);
        sz_size_t malformed_index = 0;
        if (count_strings_(&strings, nullptr, count, runes.data(), &malformed_index, nullptr) != sz_success_k)
            throw std::runtime_error("The lines are not well-formed UTF-8.");
        return {lines.offset(token_index + count) - lines.offset(token_index), column_check_value(runes)};
    }
};

/** The tape a split writes into, sized once to the parts a counting call finds over the bytes the
 *  text bounds, the part count, and the check value of what the tape holds. */
struct split_output_t {
    sz_allocator_t heap {};
    sz_strings_span_t tape {};
    sz_size_t count = 0;
    sz_kernel_bytesum_t checksum = output_checksum_kernel();

    split_output_t() {
        if (sz_allocator_init_heap(&heap) != sz_success_k)
            throw std::runtime_error("The heap allocator could not be initialized.");
    }
    ~split_output_t() noexcept { sz_strings_span_free(&tape, &heap, sz_cap_serial_k, nullptr); }
    split_output_t(split_output_t const &) = delete;
    split_output_t &operator=(split_output_t const &) = delete;

    /** Counts the parts through @p split on a tape of none, then allocates them over @p bound
     *  bytes. */
    template <typename split_type_>
    void measure(sz_size_t bound, split_type_ &&split) {
        sz_u64_t first = 0;
        sz_strings_span_t measuring {};
        measuring.layout = sz_strings_u64_tape_k, measuring.data.u64_tape.offsets = &first;
        if (split(measuring) != sz_success_k ||
            sz_strings_span_allocate(&tape, count, bound, &heap, sz_cap_serial_k, nullptr) != sz_success_k)
            throw std::runtime_error("The split could not be measured.");
    }

    /** The bytes of the parts and their count, so a dropped or extra byte or part shows. */
    call_result_t result(std::size_t input_bytes) const {
        bool const narrow = tape.layout == sz_strings_u32_tape_k;
        sz_cptr_t const payload = narrow ? tape.data.u32_tape.data : tape.data.u64_tape.data;
        std::size_t const payload_bytes = narrow ? tape.data.u32_tape.offsets[tape.count]
                                                 : tape.data.u64_tape.offsets[tape.count];
        return {input_bytes, strings_check_value(checksum, payload, payload_bytes) * 31 + tape.count, tape.count};
    }
};

/** Splits the whole corpus at @p delimiters with @p split_, as `bytes.split` does. */
template <sz_kernel_strings_split_t split_>
struct strings_split_from_sz {
    corpus_t const &corpus;
    sz_byteset_t delimiters;
    sz_split_kind_t kind;
    split_output_t output {};

    void preprocess() {
        output.measure(corpus.dataset.size(), [&](sz_strings_span_t const &tape) { return split(tape); });
    }

    call_result_t operator()() {
        if (split(output.tape) != sz_success_k || output.count != output.tape.count)
            throw std::runtime_error("The split failed.");
        return output.result(corpus.dataset.size());
    }

    sz_status_t split(sz_strings_span_t const &tape) {
        return split_(corpus.dataset.data(), corpus.dataset.size(), &delimiters, kind, &tape, &output.count, nullptr);
    }
};

/** Splits the whole corpus at its line breaks with @p split_lines_, as `str.splitlines` does. */
template <sz_kernel_strings_split_lines_t split_lines_>
struct strings_split_lines_from_sz {
    corpus_t const &corpus;
    split_output_t output {};

    void preprocess() {
        output.measure(corpus.dataset.size(), [&](sz_strings_span_t const &tape) { return split(tape); });
    }

    call_result_t operator()() {
        if (split(output.tape) != sz_success_k || output.count != output.tape.count)
            throw std::runtime_error("The line split failed.");
        return output.result(corpus.dataset.size());
    }

    sz_status_t split(sz_strings_span_t const &tape) {
        return split_lines_(corpus.dataset.data(), corpus.dataset.size(), &tape, &output.count, nullptr);
    }
};

/** Joins the corpus lines, gathered into a tape, with @p join_ into one JSON array of unescaped
 *  strings, measuring first: quotes as the frames, commas between rows, and brackets around. */
template <sz_kernel_strings_join_t join_>
struct strings_join_from_sz {
    strings_input_t &lines;
    std::string output {};
    sz_kernel_bytesum_t checksum = output_checksum_kernel();

    void preprocess() { lines.preprocess(); }

    call_result_t operator()() {
        std::size_t const rows = lines.tape.count;
        sz_strings_view_t const column = lines.slice(0, rows);
        sz_string_view_t const frames[2] = {{"\"", 1}, {"\"", 1}};
        sz_string_view_t const between {",", 1};
        sz_size_t length = 0;
        if (join_(&column, 1, rows, frames, between, nullptr, &length, nullptr) != sz_success_k)
            throw std::runtime_error("The join could not be measured.");
        output.resize(length + 2);
        output.front() = '[', output.back() = ']';
        if (join_(&column, 1, rows, frames, between, output.data() + 1, &length, nullptr) != sz_success_k)
            throw std::runtime_error("The join failed.");
        return {lines.offset(rows) - lines.offset(0), strings_check_value(checksum, output.data(), output.size()),
                rows};
    }
};

/** Times one capability's column search over batches of lines, a corpus word per call. */
template <sz_kernel_find_strings_t find_strings_>
void bench_find_strings_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    corpus_t const &words = env.corpora.words();
    std::size_t const batch = candidates_per_call(env, corpus);
    strings_input_t lines(corpus);
    bench_kernel_unary(env, corpus, fmt::format("sz_find_strings_{}", kit), "sz_find_strings_serial",
                       find_strings_from_sz<sz_find_strings_serial> {lines, words, batch},
                       find_strings_from_sz<find_strings_> {lines, words, batch});
}

/** Times one capability's column hash over batches of lines under one seed. */
template <sz_kernel_hash_strings_t hash_strings_>
void bench_hash_strings_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    std::size_t const batch = candidates_per_call(env, corpus);
    strings_input_t lines(corpus);
    bench_kernel_unary(env, corpus, fmt::format("sz_hash_strings_{}", kit), "sz_hash_strings_serial",
                       hash_strings_from_sz<sz_hash_strings_serial> {lines, batch},
                       hash_strings_from_sz<hash_strings_> {lines, batch});
}

/** Times one capability's column validation and count over batches of the multilingual slice. */
template <sz_kernel_utf8_count_strings_t count_strings_>
void bench_utf8_count_strings_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    std::size_t const batch = candidates_per_call(env, corpus);
    strings_input_t lines(corpus);
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_count_strings_{}", kit), "sz_utf8_count_strings_serial",
                       utf8_count_strings_from_sz<sz_utf8_count_strings_serial> {lines, batch},
                       utf8_count_strings_from_sz<count_strings_> {lines, batch});
}

/** Times one capability's splits of the whole corpus, at spaces and at line breaks, and its join of
 *  the corpus lines into one JSON array. */
template <sz_kernel_strings_split_t split_, sz_kernel_strings_split_lines_t split_lines_,
          sz_kernel_strings_join_t join_>
void bench_strings_split_join_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    sz_byteset_t spaces;
    sz_byteset_init(&spaces);
    sz_byteset_add(&spaces, ' ');
    bench_kernel_nullary(env, corpus, fmt::format("sz_strings_split_{}", kit), "sz_strings_split_serial",
                         strings_split_from_sz<sz_strings_split_serial> {corpus, spaces, sz_split_each_k},
                         strings_split_from_sz<split_> {corpus, spaces, sz_split_each_k});
    bench_kernel_nullary(env, corpus, fmt::format("sz_strings_split_lines_{}", kit), "sz_strings_split_lines_serial",
                         strings_split_lines_from_sz<sz_strings_split_lines_serial> {corpus},
                         strings_split_lines_from_sz<split_lines_> {corpus});
    strings_input_t lines(corpus);
    bench_kernel_nullary(env, corpus, fmt::format("sz_strings_join_{}", kit), "sz_strings_join_serial",
                         strings_join_from_sz<sz_strings_join_serial> {lines}, strings_join_from_sz<join_> {lines});
}

#pragma endregion Columns

#pragma region Cipher

/** The message sizes every kernel is measured at, from a short record to a page. */
constexpr std::size_t cipher_message_sizes_[] = {256, 1024, 4096, 16384};

/** Bytes of messages cycled per size, so large that no single message stays in a register file. */
constexpr std::size_t cipher_pool_bytes_ = 1024ull * 1024ull;

/** The chunk sizes the streaming path is measured at, straddling the sixteen-byte block. */
constexpr std::size_t cipher_chunk_sizes_[] = {1, 7, 16, 40};

/** A message pool with a deterministic pattern, since cipher cost never depends on the bytes. */
inline std::vector<char> cipher_pool() {
    std::vector<char> pool(cipher_pool_bytes_ + STRINGZILLA_AES_BLOCK_LENGTH);
    for (std::size_t index = 0; index != pool.size(); ++index) pool[index] = static_cast<char>(index * 31 + 7);
    return pool;
}

/** Counter-mode throughput for one kernel, cycling a pool so each call touches fresh bytes. */
template <sz_kernel_aes256_key_init_t init_, sz_kernel_aes256_ctr_xor_t transform_>
struct ctr_from_sz {

    std::size_t message_bytes;
    std::vector<char> &pool;
    std::vector<char> &target;
    sz_aes256_key_t key;
    sz_u8_t nonce[STRINGZILLA_AES256_NONCE_LENGTH];

    ctr_from_sz(std::size_t configured, std::vector<char> &input, std::vector<char> &output)
        : message_bytes(configured), pool(input), target(output) {
        sz_u8_t secret[STRINGZILLA_AES256_KEY_LENGTH];
        for (std::size_t index = 0; index != STRINGZILLA_AES256_KEY_LENGTH; ++index)
            secret[index] = static_cast<sz_u8_t>(index * 7 + 1);
        for (std::size_t index = 0; index != STRINGZILLA_AES256_NONCE_LENGTH; ++index)
            nonce[index] = static_cast<sz_u8_t>(index * 5 + 2);
        init_(&key, secret, nullptr);
    }

    inline call_result_t operator()(std::size_t call_index) const noexcept {
        std::size_t const messages = cipher_pool_bytes_ / message_bytes;
        std::size_t const offset = (call_index % messages) * message_bytes;
        transform_(&key, nonce, 0, pool.data() + offset, message_bytes, target.data() + offset, nullptr);
        sz_u64_t check = 0;
        std::memcpy(&check, target.data() + offset, sizeof(check));
        do_not_optimize(check);
        call_result_t result;
        result.bytes_passed = message_bytes;
        result.check_value = static_cast<check_value_t>(check);
        result.operations_count = 1;
        return result;
    }
};

/** Authenticated throughput for one kernel, one whole message per call. */
template <sz_kernel_aes256_gcm_key_init_t init_, sz_kernel_aes256_gcm_encrypt_t encrypt_>
struct gcm_from_sz {

    std::size_t message_bytes;
    std::vector<char> &pool;
    std::vector<char> &target;
    sz_aes256_gcm_key_t key;
    sz_u8_t nonce[STRINGZILLA_AES256_NONCE_LENGTH];

    gcm_from_sz(std::size_t configured, std::vector<char> &input, std::vector<char> &output)
        : message_bytes(configured), pool(input), target(output) {
        sz_u8_t secret[STRINGZILLA_AES256_KEY_LENGTH];
        for (std::size_t index = 0; index != STRINGZILLA_AES256_KEY_LENGTH; ++index)
            secret[index] = static_cast<sz_u8_t>(index * 3 + 5);
        for (std::size_t index = 0; index != STRINGZILLA_AES256_NONCE_LENGTH; ++index)
            nonce[index] = static_cast<sz_u8_t>(index + 9);
        init_(&key, secret, nullptr);
    }

    inline call_result_t operator()(std::size_t call_index) const noexcept {
        std::size_t const messages = cipher_pool_bytes_ / message_bytes;
        std::size_t const offset = (call_index % messages) * message_bytes;
        sz_u8_t tag[STRINGZILLA_AES256_TAG_LENGTH];
        encrypt_(&key, nonce, STRINGZILLA_NULL, 0, pool.data() + offset, message_bytes, target.data() + offset, tag,
                 nullptr);
        sz_u64_t check = 0;
        std::memcpy(&check, tag, sizeof(check));
        do_not_optimize(check);
        call_result_t result;
        result.bytes_passed = message_bytes;
        result.check_value = static_cast<check_value_t>(check);
        result.operations_count = 1;
        return result;
    }
};

/**
 *  @brief Seals one message in fixed-size chunks, which is where the partial-block path dominates.
 *
 *  A chunk below the block width leaves bytes staged in the state between calls, so the cost per
 *  byte is the staging rather than the cipher. Sweeping across sixteen shows where the two cross.
 */
template <sz_kernel_aes256_gcm_key_init_t init_, sz_kernel_aes256_gcm_encryptor_init_t begin_,
          sz_kernel_aes256_gcm_encryptor_update_t update_, sz_kernel_aes256_gcm_encryptor_digest_t digest_>
struct gcm_stream_from_sz {

    std::size_t message_bytes;
    std::size_t chunk_bytes;
    std::vector<char> &pool;
    std::vector<char> &target;
    sz_aes256_gcm_key_t key;
    sz_u8_t nonce[STRINGZILLA_AES256_NONCE_LENGTH];

    gcm_stream_from_sz(std::size_t configured, std::size_t chunk, std::vector<char> &input, std::vector<char> &output)
        : message_bytes(configured), chunk_bytes(chunk), pool(input), target(output) {
        sz_u8_t secret[STRINGZILLA_AES256_KEY_LENGTH];
        for (std::size_t index = 0; index != STRINGZILLA_AES256_KEY_LENGTH; ++index)
            secret[index] = static_cast<sz_u8_t>(index * 3 + 5);
        for (std::size_t index = 0; index != STRINGZILLA_AES256_NONCE_LENGTH; ++index)
            nonce[index] = static_cast<sz_u8_t>(index + 9);
        init_(&key, secret, nullptr);
    }

    inline call_result_t operator()(std::size_t call_index) const noexcept {
        std::size_t const messages = cipher_pool_bytes_ / message_bytes;
        std::size_t const offset = (call_index % messages) * message_bytes;
        sz_u8_t tag[STRINGZILLA_AES256_TAG_LENGTH];
        sz_aes256_gcm_encryptor_t encryptor;
        begin_(&encryptor, &key, nonce, nullptr);
        for (std::size_t consumed = 0; consumed < message_bytes; consumed += chunk_bytes) {
            std::size_t const taken = chunk_bytes < message_bytes - consumed ? chunk_bytes : message_bytes - consumed;
            update_(&encryptor, pool.data() + offset + consumed, taken, target.data() + offset + consumed, nullptr);
        }
        digest_(&encryptor, tag, nullptr);
        sz_u64_t check = 0;
        std::memcpy(&check, tag, sizeof(check));
        do_not_optimize(check);
        call_result_t result;
        result.bytes_passed = message_bytes;
        result.check_value = static_cast<check_value_t>(check);
        result.operations_count = 1;
        return result;
    }
};

/** Times one capability's counter mode at every message size. */
template <sz_kernel_aes256_key_init_t key_init_, sz_kernel_aes256_ctr_xor_t ctr_xor_>
void bench_aes256_ctr_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    for (std::size_t message_bytes : cipher_message_sizes_) {
        std::vector<char> pool = cipher_pool();
        std::vector<char> target(pool.size());
        using serial_t = ctr_from_sz<sz_aes256_key_init_serial, sz_aes256_ctr_xor_serial>;
        bench_kernel_unary(env, corpus, fmt::format("sz_aes256_ctr_xor_{}:{}", kit, message_bytes),
                           fmt::format("sz_aes256_ctr_xor_serial:{}", message_bytes),
                           serial_t {message_bytes, pool, target},
                           ctr_from_sz<key_init_, ctr_xor_> {message_bytes, pool, target});
    }
}

/** Times one capability's Galois/counter mode at every message size. */
template <sz_kernel_aes256_gcm_key_init_t key_init_, sz_kernel_aes256_gcm_encrypt_t encrypt_>
void bench_aes256_gcm_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    for (std::size_t message_bytes : cipher_message_sizes_) {
        std::vector<char> pool = cipher_pool();
        std::vector<char> target(pool.size());
        using serial_t = gcm_from_sz<sz_aes256_gcm_key_init_serial, sz_aes256_gcm_encrypt_serial>;
        bench_kernel_unary(env, corpus, fmt::format("sz_aes256_gcm_encrypt_{}:{}", kit, message_bytes),
                           fmt::format("sz_aes256_gcm_encrypt_serial:{}", message_bytes),
                           serial_t {message_bytes, pool, target},
                           gcm_from_sz<key_init_, encrypt_> {message_bytes, pool, target});
    }
}

/** Times one capability's streaming Galois/counter mode over a page, at every chunk size. */
template <sz_kernel_aes256_gcm_key_init_t key_init_, sz_kernel_aes256_gcm_encryptor_init_t begin_,
          sz_kernel_aes256_gcm_encryptor_update_t update_, sz_kernel_aes256_gcm_encryptor_digest_t digest_>
void bench_aes256_gcm_stream_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.lines();
    std::size_t const message_bytes = 4096;
    for (std::size_t chunk_bytes : cipher_chunk_sizes_) {
        std::vector<char> pool = cipher_pool();
        std::vector<char> target(pool.size());
        using serial_t =
            gcm_stream_from_sz<sz_aes256_gcm_key_init_serial, sz_aes256_gcm_encryptor_init_serial,
                               sz_aes256_gcm_encryptor_update_serial, sz_aes256_gcm_encryptor_digest_serial>;
        bench_kernel_unary(
            env, corpus, fmt::format("sz_aes256_gcm_stream_{}:chunk{}", kit, chunk_bytes),
            fmt::format("sz_aes256_gcm_stream_serial:chunk{}", chunk_bytes),
            serial_t {message_bytes, chunk_bytes, pool, target},
            gcm_stream_from_sz<key_init_, begin_, update_, digest_> {message_bytes, chunk_bytes, pool, target});
    }
}

#pragma endregion Cipher

#pragma region Container

/** A @p string_type_ holding the bytes of @p other: views borrow them, and an owning StringZilla
 *  string copies them through its factory, aborting the benchmark when that fails. */
template <typename string_type_, typename other_string_type_, typename view_type_ = string_view_t>
string_type_ string_cast(other_string_type_ const &other) {
    // A dependent view, as `string_slice` is complete only where `stringzilla.hpp` is included.
    if constexpr (requires { string_type_::make(view_type_(other.data(), other.size())); }) {
        auto made = string_type_::make(view_type_(other.data(), other.size()));
        if (!made) throw std::runtime_error("The key could not be copied into an owning string.");
        return std::move(made.value);
    }
    else return string_type_(other.data(), other.size());
}

/**
 *  @brief Helper function-like object to order string-view convertible objects with StringZilla.
 *  @see Similar to `std::less<std::string_view>`: https://en.cppreference.com/w/cpp/utility/functional/less
 *  @note Unlike the @c sz::less_t, the structure below supports different hardware backends.
 */
template <sz_kernel_order_t order_>
struct less_from_sz {
    inline bool operator()(std::string_view a, std::string_view b) const noexcept {
        sz_ordering_t ordering = sz_equal_k;
        order_(a.data(), a.size(), b.data(), b.size(), &ordering, nullptr);
        return ordering < 0;
    }
};

/**
 *  @brief Helper function-like object comparing string-view convertible objects with StringZilla.
 *  @see Similar to `std::equal_to<std::string_view>`: https://en.cppreference.com/w/cpp/utility/functional/equal_to
 *  @note Unlike the @c sz::equal_to_t, the structure below supports different hardware backends.
 */
template <sz_kernel_equal_t equal_>
struct equal_to_from_sz {
    inline bool operator()(std::string_view a, std::string_view b) const noexcept {
        if (a.size() != b.size()) return false;
        sz_bool_t equal = sz_false_k;
        equal_(a.data(), b.data(), b.size(), &equal, nullptr);
        return equal == sz_true_k;
    }
};

/**
 *  @brief Helper function-like object to hash string-view convertible objects with StringZilla.
 *  @see Similar to @c std::hash: https://en.cppreference.com/w/cpp/utility/functional/hash
 *  @note Unlike the @c sz::hash_t, the structure below supports different hardware backends.
 */
template <sz_kernel_hash_t hash_>
struct hasher_from_sz {
    inline std::size_t operator()(std::string_view str) const noexcept {
        sz_u64_t hash = 0;
        hash_(str.data(), str.size(), 0, &hash, nullptr);
        return hash;
    }
};

template <typename container_type_>
struct callable_for_associative_lookups {

    container_type_ container;
    corpus_t const &corpus;

    inline callable_for_associative_lookups(corpus_t const &corpus) noexcept : corpus(corpus) {}
    void preprocess() {
        using key_type = typename container_type_::key_type;
        if (!container.empty()) return;
        for (std::string_view const &key : corpus.tokens) container[string_cast<key_type>(key)]++;
    }

    /** The actual lookup operation to be benchmarked. */
    call_result_t operator()(std::size_t token_index) const {
        std::string_view key = corpus.tokens[token_index];
        auto counter = container.find(key)->second;
        return {key.size(), static_cast<std::size_t>(counter)};
    }
};

/** Times @c std::map lookups of every word, ordered by one capability's ordering kernel. */
template <sz_kernel_order_t order_>
void bench_map_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.words();
    auto callable = callable_for_associative_lookups<std::map<std::string_view, unsigned, less_from_sz<order_>>>(
        corpus);
    log_kernel(env, bench_unary(env, corpus, fmt::format("map<sz_order_{}>::find", kit), callable_no_op_t(), callable),
               "map<sz_order_serial>::find");
}

/** Times @c std::unordered_map lookups of every word, hashed and compared by capability kernels. */
template <sz_kernel_hash_t hash_, sz_kernel_equal_t equal_>
void bench_unordered_map_kernels(environment_t &env, std::string_view hash_kit, std::string_view equal_kit) {
    corpus_t const &corpus = env.corpora.words();
    auto callable = callable_for_associative_lookups<
        std::unordered_map<std::string_view, unsigned, hasher_from_sz<hash_>, equal_to_from_sz<equal_>>>(corpus);
    log_kernel(
        env,
        bench_unary(env, corpus, fmt::format("unordered_map<sz_hash_{}, sz_equal_{}>::find", hash_kit, equal_kit),
                    callable_no_op_t(), callable),
        "unordered_map<sz_hash_serial, sz_equal_serial>::find");
}

#pragma endregion Container

#pragma region Levenshtein

/** The query lengths every sweep runs: the slice's median token, and the 1024 bytes whose match
 *  masks fill a 32 KB L1, where the multi-word regime starts. */
inline std::array<std::size_t, 2> levenshtein_query_lengths(corpus_t const &corpus) {
    return {median_token_bytes(corpus), 1024};
}

inline check_value_t levenshtein_check_value(std::span<sz_size_t const> answers) {
    check_value_t accumulators[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::size_t const count = answers.size();
    std::size_t index = 0;
    for (; index + 8 <= count; index += 8)
        for (std::size_t lane = 0; lane != 8; ++lane)
            accumulators[lane] = accumulators[lane] * 31u + (check_value_t)answers[index + lane];
    for (; index != count; ++index) {
        std::size_t const lane = index % 8;
        accumulators[lane] = accumulators[lane] * 31u + (check_value_t)answers[index];
    }
    check_value_t mixed = 0;
    for (std::size_t lane = 0; lane != 8; ++lane) mixed = mixed * 31u + accumulators[lane];
    return mixed;
}

inline check_value_t levenshtein_check_value_rolling_(std::span<sz_size_t const> answers) {
    check_value_t mixed = 0;
    for (sz_size_t const distance : answers) mixed = mixed * 31u + distance;
    return mixed;
}

/** The engine's init over the CPU's capabilities, in the shape of its init kernels. */
inline sz_status_t levenshtein_engine_init_cpu_(sz_levenshtein_engine_t *engine, sz_strings_view_t const *queries,
                                                sz_levenshtein_symbol_t symbol, sz_allocator_t *allocator,
                                                sz_stream_t stream) {
    return sz_levenshtein_engine_init(engine, queries, symbol, allocator, cpu_capabilities_enabled(), stream);
}

/** A prepared batch over rolling corpus tokens or a borrowed resident tape. */
template <typename function_type_>
struct levenshtein_distances_from_sz {
    function_type_ function;
    check_value_t (*check)(std::span<sz_size_t const>);
    std::variant<std::reference_wrapper<corpus_t const>, sz_strings_view_t> source;
    std::vector<sz_string_view_t> query_views, views;

    /** Host lengths, as the host never reads a device tape's offsets. */
    std::span<sz_string_view_t const> fixed_views;
    std::optional<std::reference_wrapper<device_backend_t const>> runtime;
    sz_kernel_levenshtein_engine_init_t init;
    sz_levenshtein_symbol_t symbol;
    levenshtein_prepared_t engine;
    std::optional<round_output<sz_size_t>> distances;

    /** The round's workspace, sized once for the widest batch the arm scores. */
    device_vector<sz_byte_t> workspace;

    levenshtein_distances_from_sz(sz_kernel_levenshtein_engine_init_t init, function_type_ function,
                                  corpus_t const &corpus, std::size_t query_bytes, std::size_t candidates,
                                  sz_levenshtein_symbol_t symbol)
        : function(function), check(levenshtein_check_value_rolling_), source(std::cref(corpus)), query_views(8),
          views(candidates), init(init), symbol(symbol) {
        for (std::size_t query = 0; query != query_views.size(); ++query) {
            std::string_view const token = corpus.tokens[query % corpus.tokens.size()];
            query_views[query] = {token.data(), min_of(token.size(), query_bytes)};
        }
    }

    /** Both borrowed candidate views must outlive the arm. */
    levenshtein_distances_from_sz(sz_kernel_levenshtein_engine_init_t init, function_type_ function,
                                  std::span<sz_string_view_t const> queries, sz_strings_view_t candidates,
                                  std::span<sz_string_view_t const> candidate_views, sz_levenshtein_symbol_t symbol,
                                  std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : function(function), check(levenshtein_check_value), source(candidates),
          query_views(queries.begin(), queries.end()), fixed_views(candidate_views), runtime(runtime), init(init),
          symbol(symbol) {}

    call_result_t operator()(std::size_t token_index) {
        sz_strings_view_t candidates {};
        std::span<sz_string_view_t const> candidate_views = fixed_views;
        if (auto const *rolling = std::get_if<std::reference_wrapper<corpus_t const>>(&source)) {
            corpus_t const &corpus = rolling->get();
            for (std::size_t candidate = 0; candidate != views.size(); ++candidate) {
                std::string_view const token = corpus.tokens[(token_index + 1 + candidate) % corpus.tokens.size()];
                views[candidate] = {token.data(), token.size()};
            }
            sz_strings_from_string_views(views.data(), views.size(), &candidates);
            candidate_views = views;
        }
        else candidates = std::get<sz_strings_view_t>(source);
        if (function(&engine.raw(), &candidates, nullptr, nullptr, STRINGZILLA_SIZE_MAX, distances->data(),
                     candidates.count * sizeof(sz_size_t), workspace.data(), workspace.size(),
                     engine.stream) != sz_success_k)
            throw std::runtime_error("The cross-product entry failed.");
        std::span<sz_size_t const> const answers = distances->read(engine.raw().capability);
        std::size_t bytes = 0, query_symbols = 0;
        for (sz_string_view_t const &view : candidate_views) bytes += view.length;
        for (sz_string_view_t const &view : query_views) query_symbols += view.length;
        return call_result_t(bytes, check(answers), query_symbols * bytes);
    }

    /** Builds the engine, its answer buffers and its workspace, once the filter keeps the row. */
    void preprocess() {
        if (engine.raw().tables.host) return;
        std::size_t const candidates = std::holds_alternative<sz_strings_view_t>(source)
                                           ? std::get<sz_strings_view_t>(source).count
                                           : views.size();
        sz_allocator_t heap;
        if (sz_allocator_init_heap(&heap) != sz_success_k)
            throw std::runtime_error("The heap allocator could not be initialized.");
        if (candidates && query_views.size() > (std::numeric_limits<std::size_t>::max)() / candidates)
            throw std::bad_alloc();
        sz_stream_t const stream = runtime ? runtime->get().stream : nullptr;
        sz_strings_view_t queries {};
        sz_strings_from_string_views(query_views.data(), query_views.size(), &queries);
        engine = levenshtein_prepared_t(stream);
        if (init(&engine.raw(), &queries, symbol, nullptr, stream) != sz_success_k)
            throw std::runtime_error("The engine could not be prepared.");
        distances.emplace(query_views.size() * candidates, heap, runtime);
        // A rolling batch is bounded by its longest tokens, a borrowed one by its own bytes.
        std::size_t candidates_bytes = 0;
        if (auto const *rolling = std::get_if<std::reference_wrapper<corpus_t const>>(&source)) {
            std::size_t longest = 0;
            for (std::string_view const token : rolling->get().tokens) longest = max_of(longest, token.size());
            candidates_bytes = longest * candidates;
        }
        else
            for (sz_string_view_t const &view : fixed_views) candidates_bytes += view.length;
        sz_workspace_t needed {};
#if STRINGZILLA_HEADER_ONLY
        // A header-only build links no dispatch point, and no CPU tier walks over 64 candidates.
        sz_size_t const verticals_bytes = sz_levenshtein_engine_verticals_bytes_(
            64, sz_levenshtein_engine_words_max_(&engine.raw()), sizeof(sz_levenshtein_vertical_u64x1_serial_t));
        if (sz_levenshtein_engine_workspace_(&engine.raw(), verticals_bytes, candidates, candidates_bytes, &needed) !=
            sz_success_k)
#else
        if (sz_levenshtein_distances_workspace(&engine.raw(), candidates, candidates_bytes, &needed, stream) !=
            sz_success_k)
#endif
            throw std::runtime_error("The workspace could not be sized.");
        bool const separate = runtime && runtime->get().separate();
        sz_allocator_t const scratch = separate ? runtime->get().device : workspace_policy_(engine.raw().capability);
        workspace = device_vector<sz_byte_t>(device_policy_allocator<sz_byte_t>(scratch, stream));
        if (workspace.resize_uninitialized(needed.device.fastest_bytes) != sz::status_t::success_k)
            throw std::runtime_error("The workspace could not be allocated.");
    }
};

/** Times one capability's cross-product sweep at every query length, over bytes or over runes, with
 *  each batch prepared by that capability's own init kernel. */
template <sz_kernel_levenshtein_engine_init_t init_, sz_kernel_levenshtein_distances_t distances_>
void bench_levenshtein_distances_kernels(environment_t &env, std::string_view kit, sz_levenshtein_symbol_t symbol) {
    corpus_t const &corpus = env.corpora.multilingual_lines();
    std::size_t const candidates = candidates_per_call(env, corpus);
    for (std::size_t const query_bytes : levenshtein_query_lengths(corpus)) {
        std::string const suffix = fmt::format("{}:q{}", symbol == sz_levenshtein_runes_k ? ":utf8" : "", query_bytes);
        bench_kernel_unary(
            env, corpus, fmt::format("sz_levenshtein_distances_{}{}", kit, suffix),
            fmt::format("sz_levenshtein_distances_serial{}", suffix),
            levenshtein_distances_from_sz {sz_levenshtein_engine_init_serial, sz_levenshtein_distances_serial, corpus,
                                           query_bytes, candidates, symbol},
            levenshtein_distances_from_sz {init_, distances_, corpus, query_bytes, candidates, symbol});
    }
}

#pragma endregion Levenshtein

#pragma region Overlap

/**
 *  @brief The window width at which a random query window and a random candidate window collide
 *      about once per query, with H₂ the byte collision entropy of the slice:
 *
 *  @verbatim
 *  width = ⌈log₂(query_bytes × mean candidate bytes) / H₂⌉
 *  @endverbatim
 */
inline std::size_t overlap_width_(corpus_t const &corpus, std::size_t query_bytes) {
    double counts[256] = {};
    for (char const byte : corpus.dataset) counts[static_cast<unsigned char>(byte)] += 1.0;
    double collisions = 0.0;
    for (double const count : counts) collisions += count * count;
    double const total = static_cast<double>(corpus.dataset.size());
    double const collision_entropy = -std::log2(collisions / (total * total));
    std::size_t token_bytes = 0;
    for (std::string_view const token : corpus.tokens) token_bytes += token.size();
    double const mean_candidate_bytes = static_cast<double>(token_bytes) / static_cast<double>(corpus.tokens.size());
    double const width = std::ceil(std::log2(static_cast<double>(query_bytes) * mean_candidate_bytes) /
                                   collision_entropy);
    return width > 1.0 ? static_cast<std::size_t>(width) : 1;
}

/** A query assembled from leading tokens at the width derived from the corpus. */
struct overlap_query_t {

    /** The window width every arm extracts and scores at. */
    std::size_t width;

    /** The dataset's leading tokens, concatenated up to the requested byte count. */
    std::string text;

    overlap_query_t(corpus_t const &corpus, std::size_t query_bytes) : width(overlap_width_(corpus, query_bytes)) {
        for (std::string_view const token : corpus.tokens) {
            if (text.size() >= query_bytes) break;
            text.append(token);
        }
    }
};

struct overlap_corpus_t {
    std::vector<sz_string_view_t> views;
    device_strings_t candidates;

    overlap_corpus_t(std::span<sz_string_view_t const> views, device_backend_t const &runtime)
        : views(views.begin(), views.end()), candidates(resident_strings(runtime, host_candidates())) {}
    sz_strings_view_t host_candidates() const noexcept {
        sz_strings_view_t result {};
        sz_strings_from_string_views(views.data(), views.size(), &result);
        return result;
    }
    std::size_t bytes() const noexcept {
        std::size_t total = 0;
        for (sz_string_view_t const &view : views) total += view.length;
        return total;
    }
};

inline check_value_t overlap_check_value_(std::span<sz_f32_t const> shares) {
    check_value_t mixed = 0;
    for (sz_f32_t const share : shares) {
        sz_u32_t bits;
        std::memcpy(&bits, &share, sizeof(bits));
        mixed = mixed * 31u + bits;
    }
    return mixed;
}

/** The engine's init over the CPU's capabilities, in the shape of its init kernels. */
inline sz_status_t ngrams_engine_init_cpu_(sz_ngrams_engine_t *engine, sz_strings_view_t const *queries,
                                           sz_size_t const *window_widths, sz_size_t window_widths_count,
                                           sz_size_t candidates_budget, sz_allocator_t *allocator, sz_stream_t stream) {
    return sz_ngrams_engine_init(engine, queries, window_widths, window_widths_count, candidates_budget, allocator,
                                 cpu_capabilities_enabled(), stream);
}

/** The same prepared tables score rolling corpus tokens or a borrowed resident tape. */
template <typename function_type_>
struct overlaps_from_sz {
    function_type_ function;
    std::variant<std::reference_wrapper<corpus_t const>, sz_strings_view_t> source;
    std::vector<sz_string_view_t> views;

    /** Host lengths, as the host never reads a device tape's offsets. */
    std::span<sz_string_view_t const> fixed_views;
    std::size_t width;
    std::optional<std::reference_wrapper<device_backend_t const>> runtime;
    sz_kernel_ngrams_engine_init_t init;
    std::string_view query;
    ngrams_prepared_t engine;
    std::optional<round_output<sz_f32_t>> shares;

    /** The round's workspace, sized once for the widest batch the arm scores. */
    device_vector<sz_byte_t> workspace;

    overlaps_from_sz(sz_kernel_ngrams_engine_init_t init, function_type_ function, corpus_t const &corpus,
                     overlap_query_t const &query, std::size_t candidates)
        : function(function), source(std::cref(corpus)), views(candidates), width(query.width), init(init),
          query(query.text) {}

    /** The candidate descriptor and the query borrow their memory for the arm's lifetime. */
    overlaps_from_sz(sz_kernel_ngrams_engine_init_t init, function_type_ function, std::string_view query,
                     std::size_t width, sz_strings_view_t candidates, std::span<sz_string_view_t const> candidate_views,
                     std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : function(function), source(candidates), fixed_views(candidate_views), width(width), runtime(runtime),
          init(init), query(query) {}

    call_result_t operator()(std::size_t token_index) {
        sz_strings_view_t candidates {};
        std::span<sz_string_view_t const> candidate_views = fixed_views;
        if (auto const *rolling = std::get_if<std::reference_wrapper<corpus_t const>>(&source)) {
            corpus_t const &corpus = rolling->get();
            for (std::size_t candidate = 0; candidate != views.size(); ++candidate) {
                std::string_view const text = corpus.tokens[(token_index + candidate) % corpus.tokens.size()];
                views[candidate] = {text.data(), text.size()};
            }
            sz_strings_from_string_views(views.data(), views.size(), &candidates);
            candidate_views = views;
        }
        else candidates = std::get<sz_strings_view_t>(source);
        if (function(&engine.raw(), &candidates, 1.0f, shares->data(), shares->host.size() * sizeof(sz_f32_t),
                     sizeof(sz_f32_t), workspace.data(), workspace.size(), engine.stream) != sz_success_k)
            throw std::runtime_error("The engine's round failed.");
        std::span<sz_f32_t const> const answers = shares->read(engine.raw().capability);
        std::size_t bytes = 0, ngrams = 0;
        for (sz_string_view_t const &view : candidate_views) {
            sz_size_t const length = view.length;
            bytes += length;
            ngrams += width <= length ? length - width + 1 : 0;
        }
        return call_result_t(bytes, overlap_check_value_(answers), ngrams);
    }

    /** Builds the tables and their share buffers, once the filter keeps the row. */
    void preprocess() {
        if (engine.raw().tables.host) return;
        std::size_t const candidates = std::holds_alternative<sz_strings_view_t>(source)
                                           ? std::get<sz_strings_view_t>(source).count
                                           : views.size();
        sz_allocator_t heap;
        if (sz_allocator_init_heap(&heap) != sz_success_k)
            throw std::runtime_error("The heap allocator could not be initialized.");
        sz_string_view_t const view {query.data(), query.size()};
        sz_strings_view_t queries {};
        sz_strings_from_string_views(&view, 1, &queries);
        sz_stream_t const stream = runtime ? runtime->get().stream : nullptr;
        shares.emplace(candidates, heap, runtime);
        engine = ngrams_prepared_t(stream);
        if (init(&engine.raw(), &queries, &width, 1, runtime ? std::get<sz_strings_view_t>(source).count : 0, nullptr,
                 stream) != sz_success_k)
            throw std::runtime_error("The query tables could not be prepared.");
        // A rolling batch is bounded by its longest tokens, a borrowed one by its own bytes.
        std::size_t candidates_bytes = 0;
        if (auto const *rolling = std::get_if<std::reference_wrapper<corpus_t const>>(&source)) {
            std::size_t longest = 0;
            for (std::string_view const token : rolling->get().tokens) longest = max_of(longest, token.size());
            candidates_bytes = longest * candidates;
        }
        else
            for (sz_string_view_t const &view : fixed_views) candidates_bytes += view.length;
        sz_workspace_t needed {};
#if STRINGZILLA_HEADER_ONLY
        if (sz_ngrams_overlaps_workspace_host_(&engine.raw(), engine.raw().capability, candidates, candidates_bytes,
                                               &needed, stream) != sz_success_k)
#else
        if (sz_ngrams_overlaps_workspace(&engine.raw(), candidates, candidates_bytes, &needed, stream) != sz_success_k)
#endif
            throw std::runtime_error("The workspace could not be sized.");
        bool const separate = runtime && runtime->get().separate();
        sz_allocator_t const scratch = separate ? runtime->get().device : workspace_policy_(engine.raw().capability);
        workspace = device_vector<sz_byte_t>(device_policy_allocator<sz_byte_t>(scratch, stream));
        if (workspace.resize_uninitialized(needed.device.fastest_bytes) != sz::status_t::success_k)
            throw std::runtime_error("The workspace could not be allocated.");
    }
};

template <sz_kernel_ngrams_engine_init_t init_, sz_kernel_ngrams_overlaps_t overlaps_>
void bench_ngrams_overlaps_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_lines();
    overlap_query_t const query(corpus, median_token_bytes(corpus));
    std::size_t const candidates = candidates_per_call(env, corpus);
    bench_kernel_unary(
        env, corpus, fmt::format("sz_ngrams_overlaps_{}:w{}", kit, query.width),
        fmt::format("sz_ngrams_overlaps_serial:w{}", query.width),
        overlaps_from_sz {sz_ngrams_engine_init_serial, sz_ngrams_overlaps_serial, corpus, query, candidates},
        overlaps_from_sz {init_, overlaps_, corpus, query, candidates});
}

#pragma endregion Overlap

#pragma region Substrings

/** The engine's init over the CPU's capabilities, in the shape of its init kernels. */
inline sz_status_t substrings_engine_init_cpu_(sz_substrings_engine_t *engine, sz_strings_view_t const *needles,
                                               sz_case_sensitivity_t sensitivity, sz_substrings_overlap_policy_t policy,
                                               sz_size_t hot_states, sz_size_t matches_budget,
                                               sz_size_t haystacks_budget, sz_allocator_t *allocator,
                                               sz_stream_t stream) {
    return sz_substrings_engine_init(engine, needles, sensitivity, policy, hot_states, matches_budget, haystacks_budget,
                                     allocator, cpu_capabilities_enabled(), stream);
}

/** One vocabulary slice of the corpus, compiled, with the label every row over it carries. */
struct substrings_vocabulary_t {
    std::string label;
    substrings_dictionary_t dictionary;

    substrings_vocabulary_t(std::string label, std::vector<std::string> needles, sz_case_sensitivity_t sensitivity)
        : label(std::move(label)), dictionary(std::move(needles), sensitivity) {}
};

/**
 *  @brief The vocabulary slices every substrings row runs over: the frequent and the rare cased
 *      words, the frequent words uncased, and substrings sampled from the corpus itself.
 *
 *  Only the slices the filter keeps a @p kit row over are drawn, and the word slices share one
 *  ranking, as ranking sorts every word of the corpus.
 */
inline std::deque<substrings_vocabulary_t> substrings_vocabularies(environment_t const &env, corpus_t const &corpus,
                                                                   std::string_view kit) {
    std::deque<substrings_vocabulary_t> vocabularies;
    std::pair<substrings_slice_t, sz_case_sensitivity_t> const slices[] = {
        {substrings_slice_t::frequent_k, sz_cased_k},
        {substrings_slice_t::rare_k, sz_cased_k},
        {substrings_slice_t::frequent_k, sz_uncased_k},
        {substrings_slice_t::sampled_k, sz_cased_k},
    };
    std::optional<substrings_ranking_t> ranking;
    for (auto const &[slice, sensitivity] : slices) {
        std::string label = substrings_label(slice, sensitivity);
        if (!substrings_selects(env, kit, label)) continue;
        vocabularies.emplace_back(std::move(label), substrings_needles(env, corpus, ranking, slice), sensitivity);
    }
    return vocabularies;
}

/** The suffix of a row over @p vocabulary under @p policy. */
inline std::string substrings_cover(substrings_vocabulary_t const &vocabulary, sz_substrings_overlap_policy_t policy) {
    return vocabulary.label + substrings_policy_name(policy);
}

/** Times one capability's counting, reporting, rewriting, and scoring over every vocabulary, under
 *  every overlap policy each verb accepts. The serial arm walks an engine of its own, as no tier
 *  walks another tier's engine. */
template <sz_kernel_substrings_engine_init_t init_, sz_kernel_substrings_counts_t counts_,
          sz_kernel_substrings_search_t search_, sz_kernel_substrings_replace_t replace_,
          sz_kernel_substrings_bm25_scores_t bm25_>
void bench_substrings_kernels(environment_t &env, std::string_view kit) {
    sz_allocator_t allocator;
    if (sz_allocator_init_heap(&allocator) != sz_success_k)
        throw std::runtime_error("The heap allocator could not be initialized.");
    corpus_t const &corpus = env.corpora.multilingual_lines();
    std::deque<substrings_vocabulary_t> const vocabularies = substrings_vocabularies(env, corpus,
                                                                                     "_" + std::string(kit));
    if (vocabularies.empty()) return;
    substrings_corpus_t const staged(corpus);
    auto const name = [&](char const *verb, std::string_view of, std::string const &cover) {
        return fmt::format("sz_substrings_{}_{}{}", verb, of, cover);
    };
    for (substrings_vocabulary_t const &vocabulary : vocabularies) {
        substrings_dictionary_t const &dictionary = vocabulary.dictionary;
        if (dictionary.needles.empty()) continue;
        for (sz_substrings_overlap_policy_t const policy : substrings_policies_k) {
            substrings_prepared_t engine = compiled_substrings(dictionary, policy, sz_substrings_engine_init_serial,
                                                               allocator);
            substrings_prepared_t timed = compiled_substrings(dictionary, policy, init_, allocator);
            std::string const cover = substrings_cover(vocabulary, policy);
            bench_kernel_unary(
                env, corpus, name("counts", kit, cover), name("counts", "serial", cover),
                substrings_counts_from_sz {sz_substrings_counts_serial, engine, staged, staged.haystacks()},
                substrings_counts_from_sz {counts_, timed, staged, staged.haystacks()});
            bench_kernel_unary(
                env, corpus, name("search", kit, cover), name("search", "serial", cover),
                substrings_search_from_sz {sz_substrings_search_serial, engine, staged, staged.haystacks()},
                substrings_search_from_sz {search_, timed, staged, staged.haystacks()});
        }
        for (sz_substrings_overlap_policy_t const policy : substrings_leftmost_policies_k) {
            substrings_prepared_t engine = compiled_substrings(dictionary, policy, sz_substrings_engine_init_serial,
                                                               allocator);
            substrings_prepared_t timed = compiled_substrings(dictionary, policy, init_, allocator);
            std::string const cover = substrings_cover(vocabulary, policy);
            bench_kernel_unary(
                env, corpus, name("replace", kit, cover), name("replace", "serial", cover),
                substrings_replace_from_sz {sz_substrings_replace_serial, engine, staged, staged.haystacks(),
                                            dictionary.replacements()},
                substrings_replace_from_sz {replace_, timed, staged, staged.haystacks(), dictionary.replacements()});
        }
        substrings_prepared_t engine = compiled_substrings(dictionary, sz_substrings_overlapping_k,
                                                           sz_substrings_engine_init_serial, allocator);
        substrings_prepared_t timed = compiled_substrings(dictionary, sz_substrings_overlapping_k, init_, allocator);
        bench_kernel_unary(
            env, corpus, name("bm25_scores", kit, vocabulary.label), name("bm25_scores", "serial", vocabulary.label),
            substrings_bm25_from_sz {sz_substrings_bm25_scores_serial, engine, staged, staged.haystacks()},
            substrings_bm25_from_sz {bm25_, timed, staged, staged.haystacks()});
    }
}

#pragma endregion Substrings

#pragma region Regex

/** A view of @p text, which the vocabularies below hold in static storage. */
constexpr sz_string_view_t static_view_(std::string_view text) noexcept { return {text.data(), text.size()}; }

/** A fixed vocabulary of regex patterns or subdocument paths, as StringWars spells it, under the
 *  label its rows carry. */
struct vocabulary_t {
    char const *label;
    std::span<sz_string_view_t const> texts;

    sz_strings_view_t strings() const noexcept {
        sz_strings_view_t result {};
        sz_strings_from_string_views(texts.data(), texts.size(), &result);
        return result;
    }
};

inline constexpr sz_string_view_t regex_literal_k[] = {static_view_("government"), static_view_("minister"),
                                                       static_view_("president"), static_view_("police")};
inline constexpr sz_string_view_t regex_plain_k[] = {
    static_view_(R"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"),
    static_view_(R"(https?://[A-Za-z0-9.-]+(?:/[A-Za-z0-9._~%/-]*)?)"),
    static_view_(R"([0-9]{4}-[0-9]{2}-[0-9]{2})"),
    static_view_(R"([0-9]+(?:[.,][0-9]+)*)"),
    static_view_(R"(\b(?:government|minister|president|police)\b)"),
};
inline constexpr sz_string_view_t regex_lookaround_k[] = {
    static_view_(R"((?<=\$)[0-9]+(?:\.[0-9]{2})?)"),
    static_view_(R"([0-9]+(?=%))"),
    static_view_(R"([A-Z][a-z]+(?= [A-Z][a-z]+))"),
    static_view_(R"((?<![A-Za-z])[A-Z]{2,}(?![a-z]))"),
};
inline constexpr sz_string_view_t regex_date_groups_k[] = {static_view_(R"(([0-9]{4})-([0-9]{2})-([0-9]{2}))")};

/** Keywords, everyday patterns and lookarounds, each counted, found and rewritten. */
inline constexpr vocabulary_t regex_vocabularies_k[] = {
    {":literal", regex_literal_k}, {":plain", regex_plain_k}, {":lookaround", regex_lookaround_k}};

/** The one pattern whose groups extraction reads: an ISO date's year, month and day. */
inline constexpr vocabulary_t regex_date_k {":date", regex_date_groups_k};

/** Replacements as StringWars writes them, `<0>` for the first pattern. */
inline constexpr sz_string_view_t regex_replacements_k[] = {
    static_view_("<0>"), static_view_("<1>"), static_view_("<2>"), static_view_("<3>"), static_view_("<4>")};

/** One replacement per pattern of @p vocabulary. */
inline sz_strings_view_t regex_replacements(vocabulary_t const &vocabulary) noexcept {
    sz_strings_view_t result {};
    sz_strings_from_string_views(regex_replacements_k, vocabulary.texts.size(), &result);
    return result;
}

/** Whether the filter keeps any row of @p kit, like @c _haswell, over @p vocabulary, so an
 *  unwanted vocabulary is never compiled. */
inline bool regex_selects(environment_t const &env, std::string_view kit, vocabulary_t const &vocabulary) {
    for (char const *verb : {"engine_init", "counts", "search", "replace", "extract"})
        if (env.settings.regex_filter.selects(fmt::format("sz_regex_{}{}{}", verb, kit, vocabulary.label))) return true;
    return false;
}

/** The engine's init over the CPU's capabilities, in the shape of its init kernels. */
inline sz_status_t regex_engine_init_cpu_(sz_regex_engine_t *engine, sz_strings_view_t const *patterns,
                                          sz_case_sensitivity_t sensitivity, sz_size_t matches_budget,
                                          sz_size_t *malformed_index, sz_allocator_t *allocator, sz_stream_t stream) {
    return sz_regex_engine_init(engine, patterns, sensitivity, matches_budget, malformed_index, allocator,
                                cpu_capabilities_enabled(), stream);
}

/** The workspace @p sizing reports for @p engine over @p corpus, or the dispatch point by the
 *  engine's capability without one, in the memory its device computes in, and the overflow word
 *  every call writes, in host pages the device writes and the host reads after the round. */
struct regex_round_scratch_t {
    device_vector<sz_byte_t> workspace;
    pinned_vector<sz_size_t> overflow;

    regex_round_scratch_t(sz_kernel_regex_workspace_t sizing, regex_prepared_t &engine,
                          substrings_corpus_t const &corpus, sz_stream_t stream)
        : workspace(device_policy_allocator<sz_byte_t>(workspace_policy_(engine.raw().capability), stream)),
          overflow(filled_vector(1, 0, policy_allocator<sz_size_t>(round_policy_(engine.raw().capability), stream))) {
        sz_workspace_t needed {};
#if STRINGZILLA_HEADER_ONLY
        // A header-only build links no dispatch point, and its CPU tiers all size alike.
        if (!sizing) needed.device.fastest_bytes = sz_regex_workspace_bytes_(&engine.raw(), corpus.bytes());
        else
#endif
            if ((sizing ? sizing : &sz_regex_workspace)(&engine.raw(), corpus.views.size(), corpus.bytes(), &needed,
                                                        stream) != sz_success_k)
            throw std::runtime_error("The regex workspace could not be sized.");
        if (workspace.resize_uninitialized(needed.device.fastest_bytes) != sz::status_t::success_k)
            throw std::runtime_error("The regex workspace could not be allocated.");
    }
};

/** Compiles @p vocabulary through @p init, the one kernel a row times. */
inline regex_prepared_t compiled_regex(vocabulary_t const &vocabulary, sz_kernel_regex_engine_init_t init,
                                       sz_allocator_t allocator, sz_stream_t stream = nullptr) {
    regex_prepared_t engine(stream);
    sz_strings_view_t const patterns = vocabulary.strings();
    if (init(&engine.raw(), &patterns, sz_cased_k, 0, nullptr, &allocator, stream) != sz_success_k)
        throw std::runtime_error("The patterns would not compile.");
    return engine;
}

/** Counts every match in the whole corpus, one call per round, into counts it owns. */
template <typename function_type_>
struct regex_counts_from_sz {
    regex_prepared_t &engine;
    function_type_ counts_kernel;
    substrings_corpus_t const &corpus;

    /** Borrowed view of the strings read by this arm. */
    sz_strings_view_t haystacks;

    /** @b [haystacks], what a round fills and the host checks. */
    round_output<sz_size_t> counts;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;
    regex_round_scratch_t scratch;

    regex_counts_from_sz(function_type_ kernel, regex_prepared_t &engine, substrings_corpus_t const &corpus,
                         sz_strings_view_t const &haystacks,
                         std::optional<std::reference_wrapper<device_backend_t const>> runtime = {},
                         sz_kernel_regex_workspace_t sizing = nullptr)
        : engine(engine), counts_kernel(kernel), corpus(corpus), haystacks(haystacks),
          counts(corpus.views.size(), round_policy_(engine.raw().capability), runtime),
          stream(runtime ? runtime->get().stream : nullptr), scratch(sizing, engine, corpus, stream) {}

    call_result_t operator()(std::size_t) {
        if (counts_kernel(&engine.raw(), &haystacks, counts.data(), sizeof(sz_size_t), scratch.overflow.data(),
                          scratch.workspace.data(), scratch.workspace.size(), stream) != sz_success_k)
            throw std::runtime_error("The counting round failed.");
        check_value_t mixed = 0;
        for (sz_size_t const count : counts.read(engine.raw().capability)) mixed = mixed * 31u + (check_value_t)count;
        return corpus.round(mixed);
    }
};

/** Reports every match in the whole corpus, into an array its own backend sized. */
template <typename function_type_>
struct regex_search_from_sz {
    regex_prepared_t &engine;
    function_type_ find_kernel;
    substrings_corpus_t const &corpus;

    /** Borrowed view of the strings read by this arm. */
    sz_strings_view_t haystacks;

    /** @b [haystacks + 1] boundaries into @c matches. */
    pinned_vector<sz_size_t> offsets;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;

    /** Sized by a size query, so a round never grows it. */
    pinned_vector<sz_match_t> matches;
    bool sized = false;
    regex_round_scratch_t scratch;

    regex_search_from_sz(function_type_ kernel, regex_prepared_t &engine, substrings_corpus_t const &corpus,
                         sz_strings_view_t const &haystacks, sz_stream_t stream = nullptr,
                         sz_kernel_regex_workspace_t sizing = nullptr)
        : engine(engine), find_kernel(kernel), corpus(corpus), haystacks(haystacks),
          offsets(filled_vector(corpus.views.size() + 1, {},
                                policy_allocator<sz_size_t>(round_policy_(engine.raw().capability), stream))),
          stream(stream), matches(policy_allocator<sz_match_t>(round_policy_(engine.raw().capability), stream)),
          scratch(sizing, engine, corpus, stream) {}

    /** The size query, a whole walk, run once the filter keeps the row. */
    void preprocess() {
        if (sized) return;
        if (find_kernel(&engine.raw(), &haystacks, nullptr, 0, offsets.data(), scratch.overflow.data(),
                        scratch.workspace.data(), scratch.workspace.size(), stream) != sz_success_k)
            throw std::runtime_error("The reporting round could not be sized.");
        join_engine(engine.raw().capability, stream);
        if (failed(matches.resize_uninitialized(offsets[corpus.views.size()]))) throw std::bad_alloc();
        sized = true;
    }

    call_result_t operator()(std::size_t) {
        if (find_kernel(&engine.raw(), &haystacks, matches.data(), matches.size(), offsets.data(),
                        scratch.overflow.data(), scratch.workspace.data(), scratch.workspace.size(),
                        stream) != sz_success_k)
            throw std::runtime_error("The reporting round failed.");
        join_engine(engine.raw().capability, stream);
        return corpus.round((check_value_t)offsets[corpus.views.size()]);
    }
};

/** Rewrites the whole corpus onto one tape its own backend sized. */
template <typename function_type_>
struct regex_replace_from_sz {
    regex_prepared_t &engine;
    function_type_ replace_kernel;
    substrings_corpus_t const &corpus;

    /** Borrowed view of the strings read by this arm. */
    sz_strings_view_t haystacks;

    /** Borrowed view of the replacements, where the same backend reads them. */
    sz_strings_view_t replacements;

    /** @b [haystacks + 1] rewritten boundaries, the last the total. */
    pinned_vector<sz_size_t> offsets;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;

    /** Sized by a size query, so a round never grows it. */
    pinned_vector<char> tape;
    bool sized = false;
    regex_round_scratch_t scratch;

    regex_replace_from_sz(function_type_ kernel, regex_prepared_t &engine, substrings_corpus_t const &corpus,
                          sz_strings_view_t const &haystacks, sz_strings_view_t const &replacements,
                          sz_stream_t stream = nullptr, sz_kernel_regex_workspace_t sizing = nullptr)
        : engine(engine), replace_kernel(kernel), corpus(corpus), haystacks(haystacks), replacements(replacements),
          offsets(filled_vector(corpus.views.size() + 1, {},
                                policy_allocator<sz_size_t>(round_policy_(engine.raw().capability), stream))),
          stream(stream), tape(policy_allocator<char>(round_policy_(engine.raw().capability), stream)),
          scratch(sizing, engine, corpus, stream) {}

    /** The size query, a whole walk, run once the filter keeps the row. */
    void preprocess() {
        if (sized) return;
        if (replace_kernel(&engine.raw(), &haystacks, &replacements, nullptr, 0, offsets.data(),
                           scratch.overflow.data(), scratch.workspace.data(), scratch.workspace.size(),
                           stream) != sz_success_k)
            throw std::runtime_error("The rewriting round could not be sized.");
        join_engine(engine.raw().capability, stream);
        if (failed(tape.resize_uninitialized(offsets[corpus.views.size()]))) throw std::bad_alloc();
        sized = true;
    }

    call_result_t operator()(std::size_t) {
        if (replace_kernel(&engine.raw(), &haystacks, &replacements, tape.data(), tape.size(), offsets.data(),
                           scratch.overflow.data(), scratch.workspace.data(), scratch.workspace.size(),
                           stream) != sz_success_k)
            throw std::runtime_error("The rewriting round failed.");
        join_engine(engine.raw().capability, stream);
        return corpus.round((check_value_t)offsets[corpus.views.size()]);
    }
};

/** Locates the groups of every haystack's first match of the first pattern, into rows its own
 *  backend sized. */
template <typename function_type_>
struct regex_extract_from_sz {
    regex_prepared_t &engine;
    function_type_ extract_kernel;
    substrings_corpus_t const &corpus;

    /** Borrowed view of the strings read by this arm. */
    sz_strings_view_t haystacks;

    /** @b [haystacks + 1] boundaries into @c rows. */
    pinned_vector<sz_size_t> offsets;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;

    /** Sized by a size query, so a round never grows it. */
    pinned_vector<sz_match_t> rows;
    bool sized = false;
    regex_round_scratch_t scratch;

    regex_extract_from_sz(function_type_ kernel, regex_prepared_t &engine, substrings_corpus_t const &corpus,
                          sz_strings_view_t const &haystacks, sz_stream_t stream = nullptr,
                          sz_kernel_regex_workspace_t sizing = nullptr)
        : engine(engine), extract_kernel(kernel), corpus(corpus), haystacks(haystacks),
          offsets(filled_vector(corpus.views.size() + 1, {},
                                policy_allocator<sz_size_t>(round_policy_(engine.raw().capability), stream))),
          stream(stream), rows(policy_allocator<sz_match_t>(round_policy_(engine.raw().capability), stream)),
          scratch(sizing, engine, corpus, stream) {}

    /** The size query, a whole walk, run once the filter keeps the row. */
    void preprocess() {
        if (sized) return;
        if (extract_kernel(&engine.raw(), &haystacks, 0, nullptr, 0, offsets.data(), scratch.overflow.data(),
                           scratch.workspace.data(), scratch.workspace.size(), stream) != sz_success_k)
            throw std::runtime_error("The extracting round could not be sized.");
        join_engine(engine.raw().capability, stream);
        if (failed(rows.resize_uninitialized(offsets[corpus.views.size()]))) throw std::bad_alloc();
        sized = true;
    }

    call_result_t operator()(std::size_t) {
        if (extract_kernel(&engine.raw(), &haystacks, 0, rows.data(), rows.size(), offsets.data(),
                           scratch.overflow.data(), scratch.workspace.data(), scratch.workspace.size(),
                           stream) != sz_success_k)
            throw std::runtime_error("The extracting round failed.");
        join_engine(engine.raw().capability, stream);
        return corpus.round((check_value_t)offsets[corpus.views.size()]);
    }
};

/** Times one capability's counting, reporting and rewriting over every vocabulary, and its
 *  extraction of the dates' groups, over the multilingual slice. The serial arm walks its own
 *  engine, as no tier walks another's. */
template <sz_kernel_regex_engine_init_t init_, sz_kernel_regex_counts_t counts_, sz_kernel_regex_search_t search_,
          sz_kernel_regex_replace_t replace_, sz_kernel_regex_extract_t extract_>
void bench_regex_kernels(environment_t &env, std::string_view kit) {
    sz_allocator_t allocator;
    if (sz_allocator_init_heap(&allocator) != sz_success_k)
        throw std::runtime_error("The heap allocator could not be initialized.");
    corpus_t const &corpus = env.corpora.multilingual_slice();
    substrings_corpus_t const staged(corpus);
    std::string const of = "_" + std::string(kit);
    auto const name = [&](char const *verb, std::string_view tier, char const *label) {
        return fmt::format("sz_regex_{}_{}{}", verb, tier, label);
    };
    for (vocabulary_t const &vocabulary : regex_vocabularies_k) {
        if (!regex_selects(env, of, vocabulary)) continue;
        regex_prepared_t engine = compiled_regex(vocabulary, sz_regex_engine_init_serial, allocator);
        regex_prepared_t timed = compiled_regex(vocabulary, init_, allocator);
        char const *const label = vocabulary.label;
        bench_kernel_unary(env, corpus, name("counts", kit, label), name("counts", "serial", label),
                           regex_counts_from_sz {sz_regex_counts_serial, engine, staged, staged.haystacks()},
                           regex_counts_from_sz {counts_, timed, staged, staged.haystacks()});
        bench_kernel_unary(env, corpus, name("search", kit, label), name("search", "serial", label),
                           regex_search_from_sz {sz_regex_search_serial, engine, staged, staged.haystacks()},
                           regex_search_from_sz {search_, timed, staged, staged.haystacks()});
        bench_kernel_unary(
            env, corpus, name("replace", kit, label), name("replace", "serial", label),
            regex_replace_from_sz {sz_regex_replace_serial, engine, staged, staged.haystacks(),
                                   regex_replacements(vocabulary)},
            regex_replace_from_sz {replace_, timed, staged, staged.haystacks(), regex_replacements(vocabulary)});
    }
    if (!regex_selects(env, of, regex_date_k)) return;
    regex_prepared_t engine = compiled_regex(regex_date_k, sz_regex_engine_init_serial, allocator);
    regex_prepared_t timed = compiled_regex(regex_date_k, init_, allocator);
    bench_kernel_unary(env, corpus, name("extract", kit, regex_date_k.label),
                       name("extract", "serial", regex_date_k.label),
                       regex_extract_from_sz {sz_regex_extract_serial, engine, staged, staged.haystacks()},
                       regex_extract_from_sz {extract_, timed, staged, staged.haystacks()});
}

#pragma endregion Regex

#pragma region Subdocuments

inline constexpr sz_string_view_t subdocuments_json_pointer_k[] = {
    static_view_("$.type"), static_view_("$.actor.login"), static_view_("$.repo.name")};
inline constexpr sz_string_view_t subdocuments_json_query_k[] = {
    static_view_("$.payload.commits[*].sha"),
    static_view_("$..url"),
    static_view_("$.payload.commits[?@.distinct == true].message"),
};
inline constexpr sz_string_view_t subdocuments_xml_attributes_k[] = {
    static_view_("/row/@Id"), static_view_("/row/@Score"), static_view_("/row/@Tags"),
    static_view_("/row/@OwnerUserId")};

/** JSON pointers' paths and richer queries over GH Archive events. */
inline constexpr vocabulary_t subdocuments_json_vocabularies_k[] = {{":json-pointer", subdocuments_json_pointer_k},
                                                                    {":json-query", subdocuments_json_query_k}};

/** Attributes of Stack Exchange `<row>` elements. */
inline constexpr vocabulary_t subdocuments_xml_vocabularies_k[] = {{":xml-attributes", subdocuments_xml_attributes_k}};

inline std::span<vocabulary_t const> subdocuments_vocabularies(sz_subdocuments_format_t format) noexcept {
    if (format == sz_subdocuments_xml_k) return subdocuments_xml_vocabularies_k;
    return subdocuments_json_vocabularies_k;
}

/** Whether @p corpus holds XML rather than JSON, by its dataset's extension, as StringWars
 *  decides. */
inline sz_subdocuments_format_t subdocuments_format(corpus_t const &corpus) noexcept {
    return std::string_view(corpus.path).ends_with(".xml") ? sz_subdocuments_xml_k : sz_subdocuments_json_k;
}

/** The lines of @p corpus that are whole documents once trimmed, a JSON object or a self-closing
 *  `<row>`, which leaves out an XML dump's header and the line the read limit cut. */
inline std::vector<sz_string_view_t> subdocuments_documents(corpus_t const &corpus) {
    bool const xml = subdocuments_format(corpus) == sz_subdocuments_xml_k;
    std::vector<sz_string_view_t> documents;
    for (std::string_view line : corpus.tokens) {
        while (!line.empty() && std::isspace(static_cast<unsigned char>(line.front()))) line.remove_prefix(1);
        while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.remove_suffix(1);
        if (xml ? line.starts_with("<row") && line.ends_with("/>") : line.starts_with('{') && line.ends_with('}'))
            documents.push_back({line.data(), line.size()});
    }
    return documents;
}

/** Whether the filter keeps any row of @p kit over either format's vocabularies, checked before
 *  the documents are loaded. */
inline bool subdocuments_selects(environment_t const &env, std::string_view kit) {
    for (sz_subdocuments_format_t const format : {sz_subdocuments_json_k, sz_subdocuments_xml_k})
        for (vocabulary_t const &vocabulary : subdocuments_vocabularies(format))
            for (char const *verb : {"counts", "search"})
                if (env.settings.regex_filter.selects(
                        fmt::format("sz_subdocuments_{}{}{}", verb, kit, vocabulary.label)))
                    return true;
    return false;
}

/** The engine's init over the CPU's capabilities, in the shape of its init kernels. */
inline sz_status_t subdocuments_engine_init_cpu_(sz_subdocuments_engine_t *engine, sz_strings_view_t const *paths,
                                                 sz_subdocuments_format_t format, sz_subdocuments_options_t options,
                                                 sz_size_t *malformed_index, sz_allocator_t *allocator,
                                                 sz_stream_t stream) {
    return sz_subdocuments_engine_init(engine, paths, format, options, malformed_index, allocator,
                                       cpu_capabilities_enabled(), stream);
}

/** Compiles @p vocabulary of @p format through @p init, the one kernel a row times. */
inline subdocuments_prepared_t compiled_subdocuments(vocabulary_t const &vocabulary, sz_subdocuments_format_t format,
                                                     sz_kernel_subdocuments_engine_init_t init,
                                                     sz_allocator_t allocator, sz_stream_t stream = nullptr) {
    subdocuments_prepared_t engine(stream);
    sz_strings_view_t const paths = vocabulary.strings();
    if (init(&engine.raw(), &paths, format, sz_subdocuments_options_none_k, nullptr, &allocator, stream) !=
        sz_success_k)
        throw std::runtime_error("The paths would not compile.");
    return engine;
}

/** The workspace the engine's capability reports for @p corpus, in the memory its device computes
 *  in, and the malformed-index and overflow words every call writes, in host pages the device
 *  writes and the host reads after the round. */
struct subdocuments_round_scratch_t {
    device_vector<sz_byte_t> workspace;
    pinned_vector<sz_size_t> words;

    subdocuments_round_scratch_t(subdocuments_prepared_t &engine, substrings_corpus_t const &corpus, sz_stream_t stream)
        : workspace(device_policy_allocator<sz_byte_t>(workspace_policy_(engine.raw().capability), stream)),
          words(filled_vector(2, 0, policy_allocator<sz_size_t>(round_policy_(engine.raw().capability), stream))) {
        sz_workspace_t needed {};
#if STRINGZILLA_HEADER_ONLY
        // A header-only build links no dispatch point, and its CPU tiers all size alike.
        needed.device.fastest_bytes = sz_subdocuments_workspace_bytes_(&engine.raw(), corpus.bytes());
#else
        if (sz_subdocuments_workspace(&engine.raw(), corpus.views.size(), corpus.bytes(), &needed, stream) !=
            sz_success_k)
            throw std::runtime_error("The subdocuments workspace could not be sized.");
#endif
        if (workspace.resize_uninitialized(needed.device.fastest_bytes) != sz::status_t::success_k)
            throw std::runtime_error("The subdocuments workspace could not be allocated.");
    }
    sz_size_t *malformed() noexcept { return words.data(); }
    sz_size_t *overflow() noexcept { return words.data() + 1; }
};

/** Counts every selected node of every document, one call per round, into counts it owns. */
template <typename function_type_>
struct subdocuments_counts_from_sz {
    subdocuments_prepared_t &engine;
    function_type_ counts_kernel;
    substrings_corpus_t const &corpus;

    /** Borrowed view of the documents read by this arm. */
    sz_strings_view_t documents;

    /** @b [documents], what a round fills and the host checks. */
    round_output<sz_size_t> counts;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;
    subdocuments_round_scratch_t scratch;

    subdocuments_counts_from_sz(function_type_ kernel, subdocuments_prepared_t &engine,
                                substrings_corpus_t const &corpus, sz_strings_view_t const &documents,
                                std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : engine(engine), counts_kernel(kernel), corpus(corpus), documents(documents),
          counts(corpus.views.size(), round_policy_(engine.raw().capability), runtime),
          stream(runtime ? runtime->get().stream : nullptr), scratch(engine, corpus, stream) {}

    call_result_t operator()(std::size_t) {
        if (counts_kernel(&engine.raw(), &documents, counts.data(), sizeof(sz_size_t), scratch.malformed(),
                          scratch.overflow(), scratch.workspace.data(), scratch.workspace.size(),
                          stream) != sz_success_k)
            throw std::runtime_error("The counting round failed.");
        check_value_t mixed = 0;
        for (sz_size_t const count : counts.read(engine.raw().capability)) mixed = mixed * 31u + (check_value_t)count;
        return corpus.round(mixed);
    }
};

/** Reports every selected node of every document, into an array its own backend sized. */
template <typename function_type_>
struct subdocuments_search_from_sz {
    subdocuments_prepared_t &engine;
    function_type_ find_kernel;
    substrings_corpus_t const &corpus;

    /** Borrowed view of the documents read by this arm. */
    sz_strings_view_t documents;

    /** @b [documents + 1] boundaries into @c matches. */
    pinned_vector<sz_size_t> offsets;

    /** The stream the engine was compiled on, which every round queues on. */
    sz_stream_t stream;

    /** Sized by a size query, so a round never grows it. */
    pinned_vector<sz_match_t> matches;
    subdocuments_round_scratch_t scratch;
    bool sized = false;

    subdocuments_search_from_sz(function_type_ kernel, subdocuments_prepared_t &engine,
                                substrings_corpus_t const &corpus, sz_strings_view_t const &documents,
                                sz_stream_t stream = nullptr)
        : engine(engine), find_kernel(kernel), corpus(corpus), documents(documents),
          offsets(filled_vector(corpus.views.size() + 1, {},
                                policy_allocator<sz_size_t>(round_policy_(engine.raw().capability), stream))),
          stream(stream), matches(policy_allocator<sz_match_t>(round_policy_(engine.raw().capability), stream)),
          scratch(engine, corpus, stream) {}

    /** The size query, a whole walk, run once the filter keeps the row. */
    void preprocess() {
        if (sized) return;
        if (find_kernel(&engine.raw(), &documents, nullptr, 0, offsets.data(), scratch.malformed(), scratch.overflow(),
                        scratch.workspace.data(), scratch.workspace.size(), stream) != sz_success_k)
            throw std::runtime_error("The reporting round could not be sized.");
        join_engine(engine.raw().capability, stream);
        if (failed(matches.resize_uninitialized(offsets[corpus.views.size()]))) throw std::bad_alloc();
        sized = true;
    }

    call_result_t operator()(std::size_t) {
        if (find_kernel(&engine.raw(), &documents, matches.data(), matches.size(), offsets.data(), scratch.malformed(),
                        scratch.overflow(), scratch.workspace.data(), scratch.workspace.size(), stream) != sz_success_k)
            throw std::runtime_error("The reporting round failed.");
        join_engine(engine.raw().capability, stream);
        return corpus.round((check_value_t)offsets[corpus.views.size()]);
    }
};

/** Times one capability's counting and reporting over every vocabulary of the documents' format.
 *  The serial arm walks its own engine, as no tier walks another's. */
template <sz_kernel_subdocuments_engine_init_t init_, sz_kernel_subdocuments_counts_t counts_,
          sz_kernel_subdocuments_search_t search_>
void bench_subdocuments_kernels(environment_t &env, std::string_view kit) {
    if (!subdocuments_selects(env, "_" + std::string(kit))) return;
    sz_allocator_t allocator;
    if (sz_allocator_init_heap(&allocator) != sz_success_k)
        throw std::runtime_error("The heap allocator could not be initialized.");
    corpus_t const &corpus = env.corpora.documents();
    sz_subdocuments_format_t const format = subdocuments_format(corpus);
    substrings_corpus_t const staged(subdocuments_documents(corpus));
    auto const name = [&](char const *verb, std::string_view tier, char const *label) {
        return fmt::format("sz_subdocuments_{}_{}{}", verb, tier, label);
    };
    for (vocabulary_t const &vocabulary : subdocuments_vocabularies(format)) {
        subdocuments_prepared_t engine = compiled_subdocuments(vocabulary, format, sz_subdocuments_engine_init_serial,
                                                               allocator);
        subdocuments_prepared_t timed = compiled_subdocuments(vocabulary, format, init_, allocator);
        char const *const label = vocabulary.label;
        bench_kernel_unary(
            env, corpus, name("counts", kit, label), name("counts", "serial", label),
            subdocuments_counts_from_sz {sz_subdocuments_counts_serial, engine, staged, staged.haystacks()},
            subdocuments_counts_from_sz {counts_, timed, staged, staged.haystacks()});
        bench_kernel_unary(
            env, corpus, name("search", kit, label), name("search", "serial", label),
            subdocuments_search_from_sz {sz_subdocuments_search_serial, engine, staged, staged.haystacks()},
            subdocuments_search_from_sz {search_, timed, staged, staged.haystacks()});
    }
}

#pragma endregion Subdocuments

#pragma region UTF8 Traverse

/** Counts the codepoints of each token; checksum = codepoint count. */
template <sz_kernel_utf8_count_t func_>
struct utf8_count_from_sz {
    corpus_t const &corpus;
    utf8_count_from_sz(corpus_t const &corpus_) : corpus(corpus_) {}
    inline call_result_t operator()(std::size_t i) const noexcept {
        token_view_t token = corpus.tokens[i];
        sz_size_t count = 0;
        func_(token.data(), token.size(), &count, nullptr);
        do_not_optimize(count);
        return {token.size(), static_cast<check_value_t>(count)};
    }
};

/** Locates the middle codepoint of each token; checksum = byte offset of the located codepoint. */
template <sz_kernel_utf8_seek_t func_>
struct utf8_seek_from_sz {
    corpus_t const &corpus;

    /** The codepoint to locate per token, counted outside the timed call. */
    std::vector<sz_size_t> targets;

    utf8_seek_from_sz(corpus_t const &corpus_) : corpus(corpus_) {
        targets.reserve(corpus.tokens.size());
        for (auto const &token : corpus.tokens) {
            sz_size_t count = 0;
            sz_utf8_count_serial(token.data(), token.size(), &count, nullptr);
            targets.push_back(count / 2);
        }
    }
    inline call_result_t operator()(std::size_t i) const noexcept {
        token_view_t token = corpus.tokens[i];
        sz_cptr_t located = nullptr;
        func_(token.data(), token.size(), targets[i], &located, nullptr);
        do_not_optimize(located);
        check_value_t offset = located ? static_cast<check_value_t>(located - token.data()) : (check_value_t)-1;
        // Throughput counts the bytes scanned to reach the Nth codepoint, not the whole token.
        std::size_t scanned = located ? static_cast<std::size_t>(located - token.data()) : token.size();
        return {scanned, offset};
    }
};

/** Transcodes each token UTF-8 → UTF-32 chunk by chunk; checksum = number of runes produced. */
template <sz_kernel_utf8_decode_t func_>
struct utf8_unpack_from_sz {
    corpus_t const &corpus;
    mutable std::vector<sz_rune_t> runes;
    utf8_unpack_from_sz(corpus_t const &corpus_) : corpus(corpus_) {
        std::size_t max_token = 1;
        for (auto const &token : corpus.tokens) max_token = max_of(max_token, token.size());
        runes.resize(max_token + 1);
    }
    inline call_result_t operator()(std::size_t i) const noexcept {
        token_view_t token = corpus.tokens[i];
        sz_cptr_t cursor = token.data();
        sz_size_t remaining = token.size();
        std::size_t produced = 0;
        while (remaining) {
            sz_size_t unpacked = 0, consumed = 0;
            func_(cursor, remaining, runes.data(), runes.size(), &unpacked, &consumed, nullptr);
            produced += unpacked;
            cursor += consumed;
            remaining -= consumed;
        }
        do_not_optimize(runes.data());
        return {token.size(), static_cast<check_value_t>(produced)};
    }
};

/** Times one capability's codepoint counting over the multilingual slice. */
template <sz_kernel_utf8_count_t count_>
void bench_utf8_count_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_count_{}", kit), "sz_utf8_count_serial",
                       utf8_count_from_sz<sz_utf8_count_serial> {corpus}, utf8_count_from_sz<count_> {corpus});
}

/** Times one capability's Nth-codepoint seeking over the multilingual slice. */
template <sz_kernel_utf8_seek_t seek_>
void bench_utf8_seek_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_seek_{}", kit), "sz_utf8_seek_serial",
                       utf8_seek_from_sz<sz_utf8_seek_serial> {corpus}, utf8_seek_from_sz<seek_> {corpus});
}

/** Times one capability's UTF-8 → UTF-32 transcoding over the multilingual slice. */
template <sz_kernel_utf8_decode_t decode_>
void bench_utf8_decode_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_decode_{}", kit), "sz_utf8_decode_serial",
                       utf8_unpack_from_sz<sz_utf8_decode_serial> {corpus}, utf8_unpack_from_sz<decode_> {corpus});
}

#pragma endregion UTF8 Traverse

#pragma region UTF8 Scan

/** Enumerates every match of a codepoint class (newline, whitespace, delimiter) across each token
 *  via the multistep "find boundaries" API, resuming through the whole token in batches of
 *  @c sz_iterators_default_steps_k; the checksum is the total number of matches. */
template <sz_kernel_utf8_tokenizer_t find_func_>
struct utf8_enumerate_delimiters {
    corpus_t const &corpus;
    utf8_enumerate_delimiters(corpus_t const &corpus_) : corpus(corpus_) {}
    inline call_result_t operator()(std::size_t i) const noexcept {
        token_view_t token = corpus.tokens[i];
        sz_cptr_t text = token.data();
        sz_size_t len = token.size();
        sz_size_t offsets[sz_iterators_default_steps_k], lengths[sz_iterators_default_steps_k];
        sz_size_t pos = 0, total = 0;
        while (pos < len) {
            sz_size_t matches = 0, consumed = 0;
            find_func_(text + pos, len - pos, offsets, lengths, sz_iterators_default_steps_k, &matches, &consumed,
                       nullptr);
            total += matches;
            pos += consumed;
        }
        do_not_optimize(total);
        return {token.size(), static_cast<check_value_t>(total)};
    }
};

/** Times one capability's newline enumeration over the multilingual slice. */
template <sz_kernel_utf8_tokenizer_t newlines_>
void bench_utf8_newlines_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_newlines_{}", kit), "sz_utf8_newlines_serial",
                       utf8_enumerate_delimiters<sz_utf8_newlines_serial> {corpus},
                       utf8_enumerate_delimiters<newlines_> {corpus});
}

/** Times one capability's whitespace enumeration over the multilingual slice. */
template <sz_kernel_utf8_tokenizer_t whitespaces_>
void bench_utf8_whitespaces_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_whitespaces_{}", kit), "sz_utf8_whitespaces_serial",
                       utf8_enumerate_delimiters<sz_utf8_whitespaces_serial> {corpus},
                       utf8_enumerate_delimiters<whitespaces_> {corpus});
}

/** Times one capability's delimiter enumeration over the multilingual slice. */
template <sz_kernel_utf8_tokenizer_t delimiters_>
void bench_utf8_delimiters_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_delimiters_{}", kit), "sz_utf8_delimiters_serial",
                       utf8_enumerate_delimiters<sz_utf8_delimiters_serial> {corpus},
                       utf8_enumerate_delimiters<delimiters_> {corpus});
}

#pragma endregion UTF8 Scan

#pragma region UTF8 Segment

/** Segments each token into UAX-29 words, graphemes, sentences, or UAX-14 line breaks forward; the
 *  checksum is the number of segments. */
template <sz_kernel_utf8_segmenter_t func_>
struct utf8_word_forward_from_sz {
    corpus_t const &corpus;
    mutable std::vector<sz_size_t> lengths;
    utf8_word_forward_from_sz(corpus_t const &corpus_) : corpus(corpus_) {
        std::size_t max_token = 1;
        for (auto const &token : corpus.tokens) max_token = max_of(max_token, token.size());
        lengths.resize(max_token + 1);
    }
    inline call_result_t operator()(std::size_t i) const noexcept {
        token_view_t token = corpus.tokens[i];
        sz_size_t produced = 0;
        if (token.size()) func_(token.data(), token.size(), lengths.data(), lengths.size(), &produced, nullptr);
        do_not_optimize(produced);
        return {token.size(), static_cast<check_value_t>(produced)};
    }
};

/** Times one capability's UAX-29 word segmentation over the multilingual slice. */
template <sz_kernel_utf8_segmenter_t wordbreaks_>
void bench_utf8_wordbreaks_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_wordbreaks_{}", kit), "sz_utf8_wordbreaks_serial",
                       utf8_word_forward_from_sz<sz_utf8_wordbreaks_serial> {corpus},
                       utf8_word_forward_from_sz<wordbreaks_> {corpus});
}

/** Times one capability's UAX-29 grapheme-cluster segmentation over the multilingual slice. */
template <sz_kernel_utf8_segmenter_t graphemes_>
void bench_utf8_graphemes_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_graphemes_{}", kit), "sz_utf8_graphemes_serial",
                       utf8_word_forward_from_sz<sz_utf8_graphemes_serial> {corpus},
                       utf8_word_forward_from_sz<graphemes_> {corpus});
}

/** Times one capability's UAX-29 sentence segmentation over the multilingual slice. */
template <sz_kernel_utf8_segmenter_t sentences_>
void bench_utf8_sentences_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_sentences_{}", kit), "sz_utf8_sentences_serial",
                       utf8_word_forward_from_sz<sz_utf8_sentences_serial> {corpus},
                       utf8_word_forward_from_sz<sentences_> {corpus});
}

/** Times one capability's UAX-14 line-break segmentation over the multilingual slice. */
template <sz_kernel_utf8_segmenter_t linebreaks_>
void bench_utf8_linebreaks_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_linebreaks_{}", kit), "sz_utf8_linebreaks_serial",
                       utf8_word_forward_from_sz<sz_utf8_linebreaks_serial> {corpus},
                       utf8_word_forward_from_sz<linebreaks_> {corpus});
}

#pragma endregion UTF8 Segment

#pragma region UTF8 Normalization

/** Gives the device buffers the allocators of @p backend, which they keep empty until staged. */
inline void utf8_outputs_allocators_(device_backend_t const &backend, device_vector<char> &device_text,
                                     device_vector<char> &device_output, device_vector<sz_size_t> &device_length) {
    device_text = device_vector<char>(device_policy_allocator<char>(backend.device, backend.stream));
    device_output = device_vector<char>(device_policy_allocator<char>(backend.device, backend.stream));
    device_length = device_vector<sz_size_t>(device_policy_allocator<sz_size_t>(backend.device, backend.stream));
}

/** Sizes @p output for @p growth times the longest token and, given a @p runtime, stages the corpus
 *  and the outputs in the device's own memory. */
inline void utf8_outputs_prepare_(corpus_t const &corpus,
                                  std::optional<std::reference_wrapper<device_backend_t const>> runtime,
                                  std::size_t growth, pinned_vector<char> &output, device_vector<char> &device_text,
                                  device_vector<char> &device_output, device_vector<sz_size_t> &device_length) {
    std::size_t longest = 0;
    for (token_view_t const &token : corpus.tokens) longest = max_of(longest, token.size());
    std::size_t const capacity = longest * growth;
    sz_allocator_t heap;
    if (sz_allocator_init_heap(&heap) != sz_success_k)
        throw std::runtime_error("The heap allocator could not be initialized.");
    if (runtime && !runtime->get().separate())
        throw std::runtime_error("The device has no memory of its own to stage the corpus in.");
    device_backend_t const *backend = runtime ? &runtime->get() : nullptr;
    sz_stream_t const stream = backend ? backend->stream : nullptr;
    output = filled_vector(capacity, 0, policy_allocator<char>(backend ? backend->pinned : heap, stream));
    if (!backend) return;
    if (device_text.resize_uninitialized(corpus.dataset.size()) != sz::status_t::success_k ||
        device_output.resize_uninitialized(capacity) != sz::status_t::success_k ||
        device_length.resize_uninitialized(1) != sz::status_t::success_k ||
        backend->copy(device_text.data(), corpus.dataset.data(), corpus.dataset.size(), stream) != sz_success_k ||
        sz_stream_synchronize_best(backend->capabilities, stream) != sz_success_k)
        throw std::runtime_error("The device would not hold the corpus.");
}

/** The output a device call left, copied back into @p output once its length is known. */
inline std::span<char const> utf8_outputs_fetch_(device_backend_t const &backend,
                                                 device_vector<char> const &device_output,
                                                 device_vector<sz_size_t> const &device_length,
                                                 pinned_vector<char> &output) {
    sz_size_t length = 0;
    if (backend.copy(&length, device_length.data(), sizeof(length), backend.stream) != sz_success_k ||
        sz_stream_synchronize_best(backend.capabilities, backend.stream) != sz_success_k ||
        backend.copy(output.data(), device_output.data(), length, backend.stream) != sz_success_k ||
        sz_stream_synchronize_best(backend.capabilities, backend.stream) != sz_success_k)
        throw std::runtime_error("The output would not come back.");
    return {output.data(), length};
}

/** Normalizes every token to NFC on the host or, given a @p runtime, on its device. */
template <typename function_type_>
struct utf8_normalize_from_sz {

    function_type_ function;
    corpus_t const &corpus;
    std::optional<std::reference_wrapper<device_backend_t const>> runtime;
    device_vector<char> device_text, device_output;
    device_vector<sz_size_t> device_length;

    /** Room for the worst NFC growth, @c sz_utf8_normalize_canonical_growth_k per token byte. */
    pinned_vector<char> output;
    sz_kernel_bytesum_t checksum = output_checksum_kernel();

    utf8_normalize_from_sz(function_type_ function, corpus_t const &corpus,
                           std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : function(function), corpus(corpus), runtime(runtime) {
        if (runtime) utf8_outputs_allocators_(runtime->get(), device_text, device_output, device_length);
    }

    /** Sizes the output and stages the corpus on the device, once the filter keeps the row. */
    void preprocess() {
        if (output.size() != 0 || device_text.size() != 0) return;
        utf8_outputs_prepare_(corpus, runtime, sz_utf8_normalize_canonical_growth_k, output, device_text, device_output,
                              device_length);
    }

    call_result_t operator()(std::size_t token_index) {
        token_view_t const token = corpus.tokens[token_index];
        sz_cptr_t const source = device_text.size() == 0 ? token.data()
                                                         : device_text.data() + (token.data() - corpus.dataset.data());
        sz_size_t length = 0;
        if (function(source, token.size(), sz_normal_form_nfc_k,
                     device_output.size() == 0 ? output.data() : device_output.data(),
                     device_length.size() == 0 ? &length : device_length.data(),
                     runtime ? runtime->get().stream : nullptr) != sz_success_k)
            throw std::runtime_error("The normalization failed.");
        std::span<char const> const normalized = device_output.size() == 0
                                                     ? std::span<char const>(output.data(), length)
                                                     : utf8_outputs_fetch_(runtime->get(), device_output, device_length,
                                                                           output);
        sz_u64_t sum = 0;
        checksum(normalized.data(), normalized.size(), &sum, nullptr);
        return {token.size(), static_cast<check_value_t>(sum)};
    }
};

/** Wraps a hardware-specific UTF-8 normalization-violation backend (quick-check scan for NFC). */
template <sz_kernel_utf8_find_denormalized_t func_>
struct utf8_find_denormalized_from_sz {

    corpus_t const &corpus;

    utf8_find_denormalized_from_sz(corpus_t const &corpus_) : corpus(corpus_) {}

    inline call_result_t operator()(std::size_t token_index) const noexcept {
        return operator()(corpus.tokens[token_index]);
    }

    inline call_result_t operator()(std::string_view buffer) const noexcept {
        sz_cptr_t violation = nullptr;
        func_(buffer.data(), buffer.size(), sz_normal_form_nfc_k, &violation, nullptr);
        do_not_optimize(violation);

        // Encode the violation offset (or "no violation") as a validation checksum.
        check_value_t offset = violation ? static_cast<check_value_t>(violation - buffer.data())
                                         : static_cast<check_value_t>(buffer.size());
        return {buffer.size(), offset};
    }
};

/** Times one capability's NFC normalization over the multilingual slice. */
template <sz_kernel_utf8_normalize_t norm_>
void bench_utf8_normalize_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_normalize_{}", kit), "sz_utf8_normalize_serial",
                       utf8_normalize_from_sz {sz_utf8_normalize_serial, corpus},
                       utf8_normalize_from_sz {norm_, corpus});
}

/** Times one capability's NFC quick-check scan over the multilingual slice. */
template <sz_kernel_utf8_find_denormalized_t find_denormalized_>
void bench_utf8_find_denormalized_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_find_denormalized_{}", kit),
                       "sz_utf8_find_denormalized_serial",
                       utf8_find_denormalized_from_sz<sz_utf8_find_denormalized_serial> {corpus},
                       utf8_find_denormalized_from_sz<find_denormalized_> {corpus});
}

#pragma endregion UTF8 Normalization

#pragma region UTF8 Uncased

/** Folds the case of every token on the host or, given a @p runtime, on its device. */
template <typename function_type_>
struct utf8_uncased_fold_from_sz {

    function_type_ function;
    corpus_t const &corpus;
    std::optional<std::reference_wrapper<device_backend_t const>> runtime;
    device_vector<char> device_text, device_output;
    device_vector<sz_size_t> device_length;

    /** Room for the widest fold, three times the longest token. */
    pinned_vector<char> output;
    sz_kernel_bytesum_t checksum = output_checksum_kernel();

    utf8_uncased_fold_from_sz(function_type_ function, corpus_t const &corpus,
                              std::optional<std::reference_wrapper<device_backend_t const>> runtime = {})
        : function(function), corpus(corpus), runtime(runtime) {
        if (runtime) utf8_outputs_allocators_(runtime->get(), device_text, device_output, device_length);
    }

    /** Sizes the output and stages the corpus on the device, once the filter keeps the row. */
    void preprocess() {
        if (output.size() != 0 || device_text.size() != 0) return;
        utf8_outputs_prepare_(corpus, runtime, 3, output, device_text, device_output, device_length);
    }

    call_result_t operator()(std::size_t token_index) {
        token_view_t const token = corpus.tokens[token_index];
        sz_cptr_t const source = device_text.size() == 0 ? token.data()
                                                         : device_text.data() + (token.data() - corpus.dataset.data());
        sz_size_t length = 0;
        if (function(source, token.size(), device_output.size() == 0 ? output.data() : device_output.data(),
                     device_length.size() == 0 ? &length : device_length.data(),
                     runtime ? runtime->get().stream : nullptr) != sz_success_k)
            throw std::runtime_error("The case folding failed.");
        std::span<char const> const folded = device_output.size() == 0
                                                 ? std::span<char const>(output.data(), length)
                                                 : utf8_outputs_fetch_(runtime->get(), device_output, device_length,
                                                                       output);
        sz_u64_t sum = 0;
        checksum(folded.data(), folded.size(), &sum, nullptr);
        return {token.size(), static_cast<check_value_t>(sum)};
    }
};

/** Wraps a hardware-specific UTF-8 uncased find backend. */
template <sz_kernel_utf8_uncased_search_t func_>
struct utf8_uncased_search_from_sz {

    corpus_t const &corpus;

    utf8_uncased_search_from_sz(corpus_t const &corpus_) : corpus(corpus_) {}

    inline call_result_t operator()(std::size_t token_index) const noexcept {
        std::string_view haystack = corpus.dataset;
        std::string_view needle = corpus.tokens[token_index];
        return operator()(haystack, needle);
    }

    inline call_result_t operator()(std::string_view haystack, std::string_view needle) const noexcept {
        sz_size_t match_length = 0;
        std::size_t count_matches = 0;
        sz_cptr_t h = haystack.data();
        sz_size_t haystack_length = haystack.size();
        sz_utf8_uncased_needle_t prepared;
        sz_utf8_uncased_needle_init_serial(needle.data(), needle.size(), &prepared, nullptr);

        // Count all uncased matches
        while (haystack_length >= needle.size()) {
            sz_cptr_t match = nullptr;
            func_(h, haystack_length, &prepared, &match, &match_length, nullptr);
            if (!match) break;
            ++count_matches;
            // Move past the match
            std::size_t offset = (match - h) + (match_length ? match_length : 1);
            h += offset;
            haystack_length -= offset;
        }

        do_not_optimize(count_matches);
        // Operations = haystack_bytes * needle_bytes (worst case comparisons)
        std::size_t count_operations = haystack.size() * needle.size();
        return {haystack.size(), static_cast<check_value_t>(count_matches), count_operations};
    }
};

/** Wraps a hardware-specific UTF-8 uncased ordering backend. */
template <sz_kernel_utf8_uncased_order_t func_>
struct utf8_uncased_order_from_sz {

    corpus_t const &corpus;

    utf8_uncased_order_from_sz(corpus_t const &corpus_) : corpus(corpus_) {}

    inline call_result_t operator()(std::size_t token_index) const noexcept {
        std::string_view a = corpus.tokens[token_index];
        std::string_view b = corpus.tokens[(token_index + 1) % corpus.tokens.size()];
        sz_ordering_t ordering = sz_equal_k;
        func_(a.data(), a.size(), b.data(), b.size(), &ordering, nullptr);
        do_not_optimize(ordering);
        // Worst case is a full case-insensitive scan of both operands.
        std::size_t count_operations = a.size() + b.size();
        // Fold the {-1,0,+1} verdict into a non-negative check value, which SIMD must match.
        return {a.size() + b.size(), static_cast<check_value_t>(ordering + 1), count_operations};
    }
};

/** Times one capability's case folding over the multilingual slice. */
template <sz_kernel_utf8_uncased_fold_t fold_>
void bench_utf8_uncased_fold_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_uncased_fold_{}", kit), "sz_utf8_uncased_fold_serial",
                       utf8_uncased_fold_from_sz {sz_utf8_uncased_fold_serial, corpus},
                       utf8_uncased_fold_from_sz {fold_, corpus});
}

/** Times one capability's uncased substring search, each line a needle in the whole slice. */
template <sz_kernel_utf8_uncased_search_t search_>
void bench_utf8_uncased_search_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_uncased_search_{}", kit), "sz_utf8_uncased_search_serial",
                       utf8_uncased_search_from_sz<sz_utf8_uncased_search_serial> {corpus},
                       utf8_uncased_search_from_sz<search_> {corpus});
}

/** Times one capability's uncased ordering of neighboring lines of the multilingual slice. */
template <sz_kernel_utf8_uncased_order_t order_>
void bench_utf8_uncased_order_kernels(environment_t &env, std::string_view kit) {
    corpus_t const &corpus = env.corpora.multilingual_slice();
    bench_kernel_unary(env, corpus, fmt::format("sz_utf8_uncased_order_{}", kit), "sz_utf8_uncased_order_serial",
                       utf8_uncased_order_from_sz<sz_utf8_uncased_order_serial> {corpus},
                       utf8_uncased_order_from_sz<order_> {corpus});
}

#pragma endregion UTF8 Uncased

} // namespace ashvardanian::stringzilla::bench

#endif // STRINGZILLA_BENCH_CROSS_HPP_
